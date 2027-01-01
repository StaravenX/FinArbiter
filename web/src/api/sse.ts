import type { TaskStatus } from "./types";

export interface SseBusinessFrame {
  seq: number | null;
  event: string;
  stage: string;
  message: string;
  data: Record<string, unknown> | null;
}

export interface SseTaskStatusFrame {
  task_id: string;
  status: TaskStatus;
  error_message: string | null;
  stop_reason?: string | null;
}

export interface SubscribeTaskEventsOptions {
  taskId: string;
  initialSeq?: number;
  signal: AbortSignal;
  onEvent: (frame: SseBusinessFrame) => void;
  onTaskStatus: (frame: SseTaskStatusFrame) => void;
  onError?: (err: Error, willRetry: boolean) => void;
}

const TERMINAL_STATUSES = new Set<string>(["SUCCEEDED", "FAILED", "CANCELLED", "INTERRUPTED"]);

/**
 * 基于 fetch + ReadableStream 订阅任务事件流。
 * 忽略 `: heartbeat` 注释行；无 id 的 `task_status` 控制帧与 `error` 帧不覆盖游标。
 */
export async function subscribeTaskEvents(opts: SubscribeTaskEventsOptions): Promise<void> {
  let lastSeq = opts.initialSeq ?? 0;
  let retryCount = 0;
  const maxRetries = 5;

  while (!opts.signal.aborted) {
    try {
      const headers: Record<string, string> = {
        Accept: "text/event-stream",
      };
      if (lastSeq > 0) {
        headers["Last-Event-ID"] = String(lastSeq);
      }

      const url = `/api/v1/tasks/${opts.taskId}/events?after_seq=${lastSeq}`;
      const res = await fetch(url, {
        method: "GET",
        headers,
        signal: opts.signal,
      });

      if (!res.ok) {
        const msg = await res.text();
        const nonRetryable = res.status === 404 || res.status === 409;
        const err = new Error(msg || `事件流订阅失败 (${res.status})`);
        if (nonRetryable) {
          opts.onError?.(err, false);
          return;
        }
        throw err;
      }

      if (!res.body) {
        throw new Error("响应体不支持流式读取");
      }

      retryCount = 0;
      const reader = res.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";
      let reachedTerminal = false;

      while (!opts.signal.aborted) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
        let splitIdx = buffer.indexOf("\n\n");

        while (splitIdx !== -1) {
          const rawBlock = buffer.slice(0, splitIdx);
          buffer = buffer.slice(splitIdx + 2);
          splitIdx = buffer.indexOf("\n\n");

          const trimmed = rawBlock.trim();
          if (!trimmed || trimmed.startsWith(":")) {
            continue;
          }

          let frameId: string | null = null;
          let eventName = "message";
          const dataLines: string[] = [];

          for (const line of rawBlock.split("\n")) {
            if (!line || line.startsWith(":")) continue;
            if (line.startsWith("id:")) {
              frameId = line.slice(3).trim();
            } else if (line.startsWith("event:")) {
              eventName = line.slice(6).trim();
            } else if (line.startsWith("data:")) {
              dataLines.push(line.slice(5).trimStart());
            }
          }

          if (dataLines.length === 0) continue;
          const payloadText = dataLines.join("\n");
          let parsed: Record<string, unknown>;
          try {
            parsed = JSON.parse(payloadText) as Record<string, unknown>;
          } catch {
            continue;
          }

          if (eventName === "task_status") {
            const statusFrame = parsed as unknown as SseTaskStatusFrame;
            opts.onTaskStatus(statusFrame);
            if (TERMINAL_STATUSES.has(statusFrame.status)) {
              reachedTerminal = true;
            }
            continue;
          }

          let seqNum: number | null = null;
          if (frameId !== null && /^\d+$/.test(frameId)) {
            seqNum = Number(frameId);
            if (seqNum > lastSeq) {
              lastSeq = seqNum;
            }
          }

          opts.onEvent({
            seq: seqNum,
            event: typeof parsed.event === "string" ? parsed.event : eventName,
            stage: typeof parsed.stage === "string" ? parsed.stage : "",
            message: typeof parsed.message === "string" ? parsed.message : "",
            data:
              parsed.data && typeof parsed.data === "object"
                ? (parsed.data as Record<string, unknown>)
                : null,
          });
        }
      }

      if (reachedTerminal || opts.signal.aborted) {
        return;
      }

      // 服务端非终态意外断开时走重连逻辑
      throw new Error("事件流连接已断开");
    } catch (err) {
      if (opts.signal.aborted) {
        return;
      }
      retryCount += 1;
      const willRetry = retryCount <= maxRetries;
      opts.onError?.(err instanceof Error ? err : new Error(String(err)), willRetry);
      if (!willRetry) {
        return;
      }
      const backoffMs = Math.min(1000 * 2 ** (retryCount - 1), 8000);
      await new Promise((resolve) => setTimeout(resolve, backoffMs));
    }
  }
}
