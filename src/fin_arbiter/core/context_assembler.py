"""多智能体分槽位上下文组装器与预算裁剪模块。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field

from fin_arbiter.core.token_budget import ContextBudget, estimate_text_tokens

SlotPriority = Literal["P0", "P1", "P2"]

_TRUNCATE_SUFFIX = "\n...(已按上下文预算裁剪)"


class ContextSlot(BaseModel):
    """单个上下文输入槽位定义。"""

    name: str
    priority: SlotPriority
    content: str = ""
    truncatable: bool = False


class AssembledContext(BaseModel):
    """分槽位裁剪与 KV-Cache 前缀对齐后的最终提示词产物。"""

    system_prompt: str
    user_prompt: str
    total_input_tokens: int = 0
    slot_tokens: dict[str, int] = Field(default_factory=dict)
    truncated_slots: list[str] = Field(default_factory=list)
    dropped_slots: list[str] = Field(default_factory=list)


def assemble_system_prompt(base_system: str, playbook_text: str | None = None) -> str:
    """将稳定系统提示词与生效 Playbook 拼接为静态前缀，提升 KV-Cache 命中率。"""
    base = base_system.strip()
    pb = playbook_text.strip() if playbook_text and playbook_text.strip() else ""
    if not pb:
        return base
    return f"{base}\n\n{pb}" if base else pb


def _binary_cut_with_suffix(text: str, max_tokens: int, suffix: str) -> str:
    if estimate_text_tokens(suffix) > max_tokens:
        return ""
    lo, hi = 0, len(text)
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = text[:mid].rstrip() + suffix
        if estimate_text_tokens(candidate) <= max_tokens:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    if best <= 0:
        return ""
    return text[:best].rstrip() + suffix


def truncate_text_to_tokens(
    text: str,
    max_tokens: int,
    *,
    suffix: str = _TRUNCATE_SUFFIX,
) -> str:
    """按段落或行边界优先裁剪文本至目标 Token 上限，单条超限则精确二分截断。"""
    clean = text.strip()
    if not clean or max_tokens <= 0:
        return ""
    if estimate_text_tokens(clean) <= max_tokens:
        return clean

    suffix_tokens = estimate_text_tokens(suffix)
    if suffix_tokens >= max_tokens:
        return ""

    units = [p.strip() for p in clean.split("\n\n") if p.strip()]
    joiner = "\n\n"
    if len(units) == 1 or estimate_text_tokens(units[0]) + suffix_tokens > max_tokens:
        line_units = [ln.strip() for ln in clean.splitlines() if ln.strip()]
        if len(line_units) > 1:
            units = line_units
            joiner = "\n"

    kept: list[str] = []
    for unit in units:
        candidate = joiner.join([*kept, unit]) + suffix
        if estimate_text_tokens(candidate) <= max_tokens:
            kept.append(unit)
        else:
            break

    if kept:
        return joiner.join(kept) + suffix
    return _binary_cut_with_suffix(clean, max_tokens, suffix)


def assemble_context(
    *,
    system_prompt: str,
    slots: Sequence[ContextSlot],
    budget: ContextBudget | None = None,
    playbook_text: str | None = None,
    reserved_tokens: int = 0,
    separator: str = "\n\n",
) -> AssembledContext:
    """按 P0→P1→P2 预算分配并依 slots 原始声明顺序拼接 Prompt。"""
    final_system = assemble_system_prompt(system_prompt, playbook_text)
    active_budget = budget or ContextBudget()
    sys_tokens = estimate_text_tokens(final_system)
    input_limit = max(0, active_budget.input_limit - max(0, reserved_tokens))
    available_user = input_limit - sys_tokens

    contents = [slot.content.strip() for slot in slots]
    resolved_content = contents.copy()
    truncated_slots: list[str] = []
    dropped_slots: list[str] = []

    def join_content() -> str:
        return separator.join(part for part in resolved_content if part)

    if estimate_text_tokens(join_content()) > available_user:
        optional = [
            idx
            for idx, slot in enumerate(slots)
            if contents[idx] and (slot.priority == "P2" or (slot.priority == "P1" and slot.truncatable))
        ]
        for idx in optional:
            resolved_content[idx] = ""

        required_tokens = sys_tokens + estimate_text_tokens(join_content())
        if required_tokens > input_limit:
            raise ValueError(
                f"核心上下文需要 {required_tokens} Token，输入预算为 {input_limit} Token"
            )

        for idx in sorted(optional, key=lambda index: slots[index].priority):
            text = contents[idx]
            resolved_content[idx] = text
            if estimate_text_tokens(join_content()) <= available_user:
                continue

            resolved_content[idx] = ""
            remaining = available_user - estimate_text_tokens(join_content())
            while remaining > 0:
                trimmed = truncate_text_to_tokens(text, remaining)
                if not trimmed:
                    break
                resolved_content[idx] = trimmed
                excess = estimate_text_tokens(join_content()) - available_user
                if excess <= 0:
                    truncated_slots.append(slots[idx].name)
                    break
                resolved_content[idx] = ""
                remaining -= excess

            if not resolved_content[idx]:
                dropped_slots.append(slots[idx].name)

    user_prompt = join_content()
    total_input_tokens = sys_tokens + estimate_text_tokens(user_prompt)
    slot_tokens = {
        slot.name: estimate_text_tokens(content)
        for slot, content in zip(slots, resolved_content, strict=True)
        if content
    }
    return AssembledContext(
        system_prompt=final_system,
        user_prompt=user_prompt,
        total_input_tokens=total_input_tokens,
        slot_tokens=slot_tokens,
        truncated_slots=truncated_slots,
        dropped_slots=dropped_slots,
    )
