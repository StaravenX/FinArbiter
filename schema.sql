-- 持仓账户与交易流水表结构定义

CREATE TABLE IF NOT EXISTS portfolio_accounts (
    id UUID PRIMARY KEY,
    name VARCHAR(128) NOT NULL,
    mode VARCHAR(32) NOT NULL,
    version BIGINT NOT NULL DEFAULT 0,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL,
    CONSTRAINT ck_portfolio_accounts_mode CHECK (mode IN ('REAL', 'SIMULATION', 'BACKTEST'))
);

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
