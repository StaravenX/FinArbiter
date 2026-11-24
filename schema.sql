-- 持仓账户、投研档案与交易流水表结构定义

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
