# HKJC Market Data Gap Design

## Intent

Use the historical race and partial market data already stored locally, and start collecting reliable timestamped HKJC market observations for future meetings. The purpose is to make later market-movement and cross-pool research possible without leaking post-off information into predictions or betting decisions.

## Current Data

- `race_results` covers 2021-2026 and has one stored WIN-odds value per runner; its event-time semantics must be treated as unverified until source provenance is confirmed.
- `renavon_pool_investments` contains historical pool-level investment snapshots for local races from Jan-Apr 2026. The feed is not expected to continue. Do not fabricate a continuation or treat pool totals as runner-level money.
- `odds_snapshots` contains per-runner WIN/PLACE odds from May-Dec 2026, with sparse and uneven snapshot counts.
- `pool_market_snapshots` is the append-only store introduced here; the audit reports its coverage as new live observations accrue.
- The existing HKJC GraphQL query returns pool odds fields and update metadata. Only persist fields actually returned by that existing query; do not add speculative GraphQL fields for pool volume.

## Approaches

1. Reconstruct historical movement from final odds. Rejected because one final price cannot establish what was known at a pre-off decision time.
2. Collect only new snapshots. Safe but leaves existing historical coverage and pool-investment data unused.
3. Combine a provenance-aware historical audit with an observational live sampler. Selected by the user because it uses available evidence honestly and improves future coverage without changing production betting behavior.

## Goals

- Add a read-only audit of date/race/pool coverage, snapshot density, missing fields, and pre-off/post-off timestamp quality across the local sources.
- Report new pool-snapshot coverage (race count, pool types, fetch window, and source-update timestamp completeness).
- Produce a shadow-only analysis of the Jan-Apr pool totals, clearly limited to race-level pool liquidity/movement and never interpreting it as horse-specific smart money.
- Capture the existing HKJC endpoint's raw pool response and normalized pool/selection odds during `raceday live`, with fetch timestamp, HKJC update timestamp, race identity, pool type/status, and raw payload.
- Capture only while the scheduled off-time is in the future and the race has no results. If time or race status is unknown, skip capture.
- Keep market snapshots disconnected from rank, probability, bet-ticket, stake, and bankroll code.
- Treat empty pool responses separately from successful captures; malformed responses count as capture failures.
- Bound the optional race-day capture subprocess to 60 seconds so it cannot hold up result merging indefinitely.
- Make capture failure non-fatal to the normal race-day workflow and report it clearly.

## Non-Goals

- No claim that historical closing odds are bet-time odds.
- No attempt to obtain new Renavon exports or backfill unobserved historical snapshots.
- No live odds-based ranking or staking changes.
- No pool-volume collection unless the currently supported HKJC response actually supplies it.
- No automatic periodic scheduler in this change; repeated `raceday live` calls provide observations, and future scheduling can be added separately.

## Data and Runtime Rules

- Store capture time in an explicit timezone-aware representation; retain the source's own `lastUpdateTime` separately.
- Preserve source payloads so parsing can be corrected without losing the observation.
- Do not overwrite earlier snapshots; duplicate observations may be retained with distinct fetch times.
- Derive pre-off eligibility from the card's scheduled race time in `Asia/Hong_Kong`; result fields or missing/invalid scheduled times fail closed for capture.
- Keep all historical analysis output labeled retrospective/shadow, and use temporal cutoffs for any outcome comparison.

## Files and Responsibilities

- `data/odds_tracker.py`: schema and persistence for raw/normalized pool observations.
- `scripts/market_data_audit.py`: local source coverage report and historical pool-liquidity shadow summary.
- `scripts/raceday.py`: invoke optional-safe capture after successful prediction refresh and before result merge.
- `core/fetcher.py`: reuse the existing GraphQL request and parse the response without changing its query contract.
- Tests: SQLite persistence, source coverage, capture time guard, raw payload preservation, and capture failure isolation.

## Success Criteria

- A local audit reports exact source windows and warns on post-off, sparse, or unverified timestamps rather than silently treating them as pre-off data.
- A valid future-race response is stored with both fetch time and source update time; races at/after off or with results are skipped.
- A collector failure does not prevent `raceday live` predictions or result merging.
- Empty/malformed responses are not misreported as successful snapshots; the optional capture phase has a 60-second upper bound.
- No production ranking, ticket, stake, bankroll, or saved model artifact changes.
- Focused and full tests pass; market reports remain explicitly exploratory until forward evidence accumulates.

## Open Implementation Choice

Use the existing GraphQL call once per not-started race with supported pool types in one request, preserving raw results. If the API rejects an optional pool type or does not return a pool, record the available response and continue; do not issue speculative schema changes or treat missing pools as zero odds.
