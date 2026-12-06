# HKJC Market Data Gap Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Audit historical market-data limits and collect future, timestamped HKJC pool observations without changing production predictions or bets.

**Architecture:** Add a read-only historical audit/shadow report over local race results, legacy pool-investment snapshots, and per-runner odds history. Extend the existing odds-history SQLite database for raw HKJC pool observations and call a fail-safe pre-off collector from `raceday live` after prediction refresh and before result merge.

**Tech Stack:** Python, SQLite, existing HKJC GraphQL client, pytest.

**Spec:** `docs/superpowers/specs/2026-12-06-hkjc-market-data-gap-design.md`

## Global Constraints

- Never infer past bet-time prices from a single result-time odds value.
- Do not assume Renavon pool-investment data will continue.
- Save only fields actually returned by the existing HKJC query; do not add speculative GraphQL fields.
- Do not let historical or newly captured market signals change live ranking, probability, ticket, stake, or bankroll logic.
- Skip capture if scheduled off-time is missing/invalid, not in the future in Asia/Hong_Kong, or results are present.
- Capture failures must not block normal `raceday live` behavior.

## Review Focus

- Races with past, invalid, or absent off-times must never be captured.
- A race that has results must never be captured, even if its card time is future.
- Unsupported/missing pool responses must be preserved as missing, not converted to zero odds.
- Persisted source update time must remain distinct from local fetch time.
- A database write or endpoint failure must not prevent prediction refresh or results merge.

### Task 1: Historical Market Data Audit

**Files:** Create `scripts/market_data_audit.py`; create `tests/test_market_data_audit.py`.

**Interfaces:** `build_market_data_report(race_db_path, odds_db_path) -> dict`; CLI `python3 -m scripts.market_data_audit [--json PATH]`.

- [x] Write tests using temporary SQLite databases for date windows, local-HK venue filtering, per-pool snapshot counts, lead-time buckets, missing amount counts, new-capture coverage, and empty/missing source tables.
- [x] Run those tests and confirm the report function is absent/fails as expected.
- [x] Implement a read-only report. Include descriptive pool-volume changes using pre-off snapshots only; explicitly state when data does not support horse-level or ROI conclusions.
- [x] Run focused tests and audit the real local DBs; save the report outside tracked race/model artifacts.

### Task 2: Pool Snapshot Persistence

**Files:** Modify `data/odds_tracker.py`; create `tests/test_pool_market_snapshots.py`.

**Interfaces:** `OddsDatabase.record_pool_snapshot(race_date, race_number, venue, fetched_at, pools, source='hkjc_graphql') -> int`.

- [x] Test exact preservation of pool type, source update time, fetch time, and raw pool JSON in a temporary DB.
- [x] Run the test red before implementation.
- [x] Add a separate append-only table and persistence method; do not change current horse-odds or movement semantics.
- [x] Run the focused persistence tests.

### Task 3: Fail-Safe Pre-Off Collector

**Files:** Create `scripts/capture_pool_markets.py`; modify `scripts/raceday.py`; create `tests/test_capture_pool_markets.py` and update `tests/test_raceday.py` if present.

**Interfaces:** `capture_future_race_pools(races, race_date, api, odds_db, now=None) -> dict`; CLI accepts the race date and reads the generated race-card file.

- [x] Test future-only capture, result-bearing race exclusion, invalid/missing time exclusion, multiple race/pool persistence, endpoint/database exceptions, and empty/malformed responses.
- [x] Run the focused tests red.
- [x] Reuse `HKJCApiClient.fetch_pool_odds_json` and existing supported pool response shape; retain raw response and only normalize fields already present.
- [x] Invoke the collector after successful prediction generation and before results merge; catch/report collector failure without changing the phase exit code.
- [x] Run focused tests and a historical-date dry run that must skip every race without making network requests.

### Task 4: Verification and Results

**Files:** Update the spec/plan ledger only if implementation decisions materially change.

- [x] Run the full test suite.
- [x] Run the local historical market audit and inspect source windows and lead-time coverage.
- [x] Confirm `git diff` contains no model, ticket, or production betting logic changes.
- [x] Summarize limitations and the minimum future sample required before considering any market signal for production.
