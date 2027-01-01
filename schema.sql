-- 持仓账户、投研档案与交易流水表结构定义

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS portfolio_accounts (
    id UUID PRIMARY KEY,
    name VARCHAR(128) NOT NULL,
    mode VARCHAR(32) NOT NULL,
    version BIGINT NOT NULL DEFAULT 0,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL,
    CONSTRAINT ck_portfolio_accounts_mode CHECK (mode IN ('REAL', 'SIMULATION', 'BACKTEST'))
);

CREATE TABLE IF NOT EXISTS research_archives (
    id UUID PRIMARY KEY,
    query TEXT NOT NULL,
    stock_codes JSONB NOT NULL DEFAULT '[]'::jsonb,
    started_at TIMESTAMP WITH TIME ZONE NOT NULL,
    completed_at TIMESTAMP WITH TIME ZONE NOT NULL,
    request_payload JSONB NOT NULL,
    response_payload JSONB NOT NULL,
    model_info JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS ix_research_archives_completed_id
    ON research_archives (completed_at, id);
CREATE INDEX IF NOT EXISTS ix_research_archives_stock_codes
    ON research_archives USING gin (stock_codes);

CREATE TABLE IF NOT EXISTS decision_archives (
    id UUID PRIMARY KEY,
    research_id UUID NOT NULL REFERENCES research_archives (id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    stock_code VARCHAR(16) NOT NULL,
    rating VARCHAR(32) NOT NULL,
    dates JSONB NOT NULL,
    report_payload JSONB NOT NULL,
    account_id UUID REFERENCES portfolio_accounts (id) ON DELETE SET NULL,
    account_version BIGINT,
    context_source VARCHAR(32),
    CONSTRAINT uq_decision_archives_research_ordinal UNIQUE (research_id, ordinal)
);

CREATE INDEX IF NOT EXISTS ix_decision_archives_research_id
    ON decision_archives (research_id);
CREATE INDEX IF NOT EXISTS ix_decision_archives_stock_code
    ON decision_archives (stock_code);
CREATE INDEX IF NOT EXISTS ix_decision_archives_rating
    ON decision_archives (rating);

CREATE TABLE IF NOT EXISTS ledger_entries (
    id UUID PRIMARY KEY,
    account_id UUID NOT NULL REFERENCES portfolio_accounts (id) ON DELETE CASCADE,
    sequence BIGINT NOT NULL,
    kind VARCHAR(32) NOT NULL,
    amount NUMERIC(28, 8),
    price NUMERIC(28, 8),
    fees NUMERIC(28, 8) NOT NULL DEFAULT 0,
    quantity BIGINT,
    stock_code VARCHAR(16),
    decision_id UUID REFERENCES decision_archives (id) ON DELETE SET NULL,
    reverses_entry_id UUID REFERENCES ledger_entries (id) ON DELETE RESTRICT,
    note TEXT,
    occurred_at TIMESTAMP WITH TIME ZONE NOT NULL,
    CONSTRAINT uq_ledger_entries_account_sequence UNIQUE (account_id, sequence),
    CONSTRAINT ck_ledger_entries_kind CHECK (kind IN ('DEPOSIT', 'WITHDRAW', 'OPENING_POSITION', 'BUY', 'SELL', 'REVERSAL'))
);

CREATE UNIQUE INDEX IF NOT EXISTS ix_ledger_entries_account_reverses
    ON ledger_entries (account_id, reverses_entry_id)
    WHERE reverses_entry_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS ix_ledger_entries_account_occurred_at
    ON ledger_entries (account_id, occurred_at);
CREATE INDEX IF NOT EXISTS ix_ledger_entries_decision_id
    ON ledger_entries (decision_id);

CREATE TABLE IF NOT EXISTS backtest_runs (
    id UUID PRIMARY KEY,
    mode VARCHAR(32) NOT NULL,
    source_account_id UUID REFERENCES portfolio_accounts (id) ON DELETE SET NULL,
    source_account_version BIGINT,
    frozen_input JSONB NOT NULL,
    result_payload JSONB NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL,
    CONSTRAINT ck_backtest_runs_mode CHECK (mode IN ('LEDGER_REPLAY', 'DECISION_SIMULATION'))
);

CREATE INDEX IF NOT EXISTS ix_backtest_runs_mode_created
    ON backtest_runs (mode, created_at);
CREATE INDEX IF NOT EXISTS ix_backtest_runs_source_account
    ON backtest_runs (source_account_id);

CREATE TABLE IF NOT EXISTS agent_memories (
    id UUID PRIMARY KEY,
    decision_id UUID NOT NULL REFERENCES decision_archives (id) ON DELETE CASCADE,
    observation_days INTEGER NOT NULL,
    industry VARCHAR(64) NOT NULL DEFAULT 'UNKNOWN',
    strategy VARCHAR(64) NOT NULL DEFAULT 'UNKNOWN',
    start_date DATE NOT NULL,
    due_date DATE NOT NULL,
    due_at TIMESTAMP WITH TIME ZONE NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'PENDING',
    backtest_run_id UUID REFERENCES backtest_runs (id) ON DELETE SET NULL,
    replay_run_id UUID REFERENCES backtest_runs (id) ON DELETE SET NULL,
    settled_at TIMESTAMP WITH TIME ZONE,
    available_at TIMESTAMP WITH TIME ZONE,
    advice_result JSONB,
    actual_result JSONB,
    data_gaps JSONB NOT NULL DEFAULT '[]'::jsonb,
    reflection_type VARCHAR(32),
    stock_code VARCHAR(16) NOT NULL,
    rating VARCHAR(32) NOT NULL,
    summary TEXT,
    structured_analysis JSONB,
    evidence_limitations JSONB NOT NULL DEFAULT '[]'::jsonb,
    evidence_snapshot JSONB,
    model_name VARCHAR(64),
    embedding vector,
    embedding_model VARCHAR(64),
    created_at TIMESTAMP WITH TIME ZONE NOT NULL,
    updated_at TIMESTAMP WITH TIME ZONE NOT NULL,
    CONSTRAINT ck_agent_memories_status CHECK (status IN ('PENDING', 'INSUFFICIENT_DATA', 'SETTLED')),
    CONSTRAINT ck_agent_memories_reflection_type CHECK (
        reflection_type IS NULL OR reflection_type IN ('FACT_ONLY', 'ANALYZED')
    )
);

CREATE INDEX IF NOT EXISTS ix_agent_memories_decision_id
    ON agent_memories (decision_id);
CREATE INDEX IF NOT EXISTS ix_agent_memories_status_available
    ON agent_memories (status, available_at);
CREATE INDEX IF NOT EXISTS ix_agent_memories_lookup
    ON agent_memories (stock_code, industry, strategy);
CREATE INDEX IF NOT EXISTS ix_agent_memories_embedding_model
    ON agent_memories (embedding_model);

CREATE TABLE IF NOT EXISTS agent_playbooks (
    id UUID PRIMARY KEY,
    rule_id VARCHAR(64) NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    rule_text TEXT NOT NULL,
    applicable_scope VARCHAR(128) NOT NULL DEFAULT 'ALL',
    applicable_regime VARCHAR(16) NOT NULL DEFAULT 'ALL',
    invalidation_conditions JSONB NOT NULL DEFAULT '[]'::jsonb,
    source_memory_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    operation VARCHAR(16) NOT NULL DEFAULT 'ADD',
    replaces_rule_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    helpful_count INTEGER NOT NULL DEFAULT 0,
    contradicted_count INTEGER NOT NULL DEFAULT 0,
    status VARCHAR(16) NOT NULL DEFAULT 'DRAFT',
    effective_at TIMESTAMP WITH TIME ZONE,
    retired_at TIMESTAMP WITH TIME ZONE,
    approved_by VARCHAR(64),
    rationale TEXT,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL,
    updated_at TIMESTAMP WITH TIME ZONE NOT NULL,
    CONSTRAINT uq_agent_playbooks_rule_version UNIQUE (rule_id, version),
    CONSTRAINT ck_agent_playbooks_operation CHECK (operation IN ('ADD', 'MERGE', 'REVISE', 'RETIRE')),
    CONSTRAINT ck_agent_playbooks_status CHECK (status IN ('DRAFT', 'ACTIVE', 'RETIRED'))
);

CREATE INDEX IF NOT EXISTS ix_agent_playbooks_status_effective
    ON agent_playbooks (status, effective_at);

CREATE TABLE IF NOT EXISTS research_tasks (
    id UUID PRIMARY KEY,
    idempotency_key VARCHAR(128) NOT NULL UNIQUE,
    thread_id VARCHAR(128),
    request_payload JSONB NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'PENDING',
    cancelled BOOLEAN NOT NULL DEFAULT false,
    deadline TIMESTAMP WITH TIME ZONE,
    model_calls_count INTEGER NOT NULL DEFAULT 0,
    model_retries_count INTEGER NOT NULL DEFAULT 0,
    stop_reason VARCHAR(64),
    result_payload JSONB,
    error_message TEXT,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL,
    started_at TIMESTAMP WITH TIME ZONE,
    completed_at TIMESTAMP WITH TIME ZONE,
    CONSTRAINT ck_research_tasks_status CHECK (
        status IN ('PENDING', 'RUNNING', 'CANCELLING', 'CANCELLED', 'INTERRUPTED', 'SUCCEEDED', 'FAILED')
    )
);

CREATE INDEX IF NOT EXISTS ix_research_tasks_status
    ON research_tasks (status);
CREATE INDEX IF NOT EXISTS ix_research_tasks_created_at
    ON research_tasks (created_at);
CREATE INDEX IF NOT EXISTS ix_research_tasks_thread_id
    ON research_tasks (thread_id);

CREATE TABLE IF NOT EXISTS research_task_events (
    id UUID PRIMARY KEY,
    task_id UUID NOT NULL REFERENCES research_tasks (id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    stage VARCHAR(64) NOT NULL,
    event VARCHAR(64) NOT NULL,
    message TEXT NOT NULL DEFAULT '',
    payload JSONB,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL,
    CONSTRAINT uq_research_task_events_task_seq UNIQUE (task_id, seq)
);

CREATE INDEX IF NOT EXISTS ix_research_task_events_task_seq
    ON research_task_events (task_id, seq);

CREATE TABLE IF NOT EXISTS langgraph_checkpoints (
    thread_id VARCHAR(128) NOT NULL,
    checkpoint_ns VARCHAR(128) NOT NULL DEFAULT '',
    checkpoint_id VARCHAR(128) NOT NULL,
    parent_checkpoint_id VARCHAR(128),
    checkpoint_type VARCHAR(64) NOT NULL,
    checkpoint_blob BYTEA NOT NULL,
    metadata_type VARCHAR(64) NOT NULL,
    metadata_blob BYTEA NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
);

CREATE INDEX IF NOT EXISTS ix_langgraph_checkpoints_thread_ns_id
    ON langgraph_checkpoints (thread_id, checkpoint_ns, checkpoint_id DESC);

CREATE TABLE IF NOT EXISTS langgraph_checkpoint_writes (
    thread_id VARCHAR(128) NOT NULL,
    checkpoint_ns VARCHAR(128) NOT NULL DEFAULT '',
    checkpoint_id VARCHAR(128) NOT NULL,
    task_id VARCHAR(128) NOT NULL,
    idx INTEGER NOT NULL,
    channel VARCHAR(128) NOT NULL,
    value_type VARCHAR(64) NOT NULL,
    value_blob BYTEA NOT NULL,
    task_path VARCHAR(256) NOT NULL DEFAULT '',
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
);

CREATE TABLE IF NOT EXISTS app_settings (
    key VARCHAR(64) PRIMARY KEY,
    value TEXT NOT NULL DEFAULT '',
    updated_at TIMESTAMP WITH TIME ZONE NOT NULL
);
