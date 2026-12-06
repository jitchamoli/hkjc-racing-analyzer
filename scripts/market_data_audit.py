"""Read-only coverage audit for local HKJC odds and pool-investment data."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import sqlite3
from pathlib import Path
from statistics import median

import config


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone() is not None


def _open_readonly(path) -> sqlite3.Connection | None:
    path = Path(path)
    if not path.exists():
        return None
    conn = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _local_race_results(conn):
    if conn is None or not _table_exists(conn, 'race_results'):
        return {'table_present': False, 'local_hk_races': 0, 'runner_rows': 0,
                'runner_rows_with_win_odds': 0, 'date_start': None, 'date_end': None}
    local_names = ('Sha Tin', 'Happy Valley', 'ST', 'HV')
    row = conn.execute("""
        SELECT COUNT(*) AS runner_rows,
               COUNT(DISTINCT race_date || '-' || race_number) AS races,
               SUM(CASE WHEN win_odds > 0 THEN 1 ELSE 0 END) AS priced,
               MIN(race_date) AS date_start, MAX(race_date) AS date_end
        FROM race_results
        WHERE UPPER(TRIM(COALESCE(venue, ''))) IN (?,?,?,?)
    """, tuple(v.upper() for v in local_names)).fetchone()
    return {
        'table_present': True,
        'date_start': row['date_start'],
        'date_end': row['date_end'],
        'local_hk_races': row['races'] or 0,
        'runner_rows': row['runner_rows'] or 0,
        'runner_rows_with_win_odds': row['priced'] or 0,
        'odds_timing': 'unverified single stored value per runner',
    }


def _pool_investments(conn):
    empty = {
        'table_present': False, 'date_start': None, 'date_end': None,
        'local_hk_races': 0, 'rows': 0, 'pre_off_rows': 0,
        'post_off_rows': 0, 'unknown_lead_time_rows': 0,
        'horse_level_odds_available': False, 'by_pool': {},
    }
    if conn is None or not _table_exists(conn, 'renavon_pool_investments'):
        return empty

    cols = {r['name'] for r in conn.execute(
        'PRAGMA table_info(renavon_pool_investments)')}
    needed = {'race_date', 'venue_code', 'race_number', 'odds_type', 'pool_id',
              'investment_amount', 'minutes_to_post', 'snapshot_timestamp'}
    if not needed <= cols:
        return {**empty, 'table_present': True, 'schema_usable': False}

    rows = conn.execute("""
        SELECT race_date, race_number, odds_type, pool_id, investment_amount,
               minutes_to_post, snapshot_timestamp
        FROM renavon_pool_investments
        WHERE UPPER(TRIM(COALESCE(venue_code, ''))) IN ('ST','HV')
    """).fetchall()
    pools = defaultdict(lambda: {
        'rows': 0, 'pre_off_rows': 0, 'post_off_rows': 0,
        'unknown_lead_time_rows': 0, 'rows_with_amount': 0,
        'missing_amount_rows': 0,
        'within_5m': 0, 'within_15m': 0, 'within_60m': 0,
        'race_snapshots': defaultdict(list),
    })
    race_ids = set()
    for row in rows:
        pool = str(row['odds_type'] or 'UNKNOWN')
        stats = pools[pool]
        stats['rows'] += 1
        race_id = (row['race_date'], row['race_number'])
        race_ids.add(race_id)
        minutes = row['minutes_to_post']
        amount = row['investment_amount']
        if amount is None:
            stats['missing_amount_rows'] += 1
        if minutes is None:
            stats['unknown_lead_time_rows'] += 1
        elif minutes <= 0:
            stats['post_off_rows'] += 1
        else:
            stats['pre_off_rows'] += 1
            stats['within_5m'] += int(minutes <= 5)
            stats['within_15m'] += int(minutes <= 15)
            stats['within_60m'] += int(minutes <= 60)
            if amount is not None:
                stats['rows_with_amount'] += 1
                stats['race_snapshots'][(race_id, row['pool_id'])].append(
                    (int(minutes), row['snapshot_timestamp'] or '', float(amount)))

    by_pool = {}
    for pool, stats in sorted(pools.items()):
        observations_by_pool = defaultdict(list)
        for (race_id, pool_id), observations in stats['race_snapshots'].items():
            observations_by_pool[pool_id].append(observations)
        changes = []
        multiple = 0
        for pool_id, race_observations in observations_by_pool.items():
            for observations in race_observations:
                observations.sort(key=lambda x: (-x[0], x[1]))
                first = observations[0]
                last = observations[-1]
                if len(observations) > 1:
                    multiple += 1
                delta = last[2] - first[2]
                percent = delta / first[2] * 100 if first[2] > 0 else None
                changes.append((delta, percent))
        pct = sorted(v for _, v in changes if v is not None)
        amount_changes = [delta for delta, _ in changes]
        by_pool[pool] = {
            key: stats[key] for key in (
                'rows', 'pre_off_rows', 'post_off_rows', 'unknown_lead_time_rows',
                'rows_with_amount', 'missing_amount_rows', 'within_5m',
                'within_15m', 'within_60m')
        }
        by_pool[pool].update({
            'races_with_multiple_pre_off_amounts': multiple,
            'pool_amount_change_observations': len(changes),
            'mean_pre_off_amount_change': round(
                sum(amount_changes) / len(amount_changes), 2) if amount_changes else None,
            'median_pre_off_amount_change': round(median(amount_changes), 2)
            if amount_changes else None,
            'median_pre_off_amount_change_pct': round(median(pct), 2) if pct else None,
        })

    # Source snapshots are race/pool-level totals, not runner/combo quotes.
    # Compute source bounds from the filtered observations only.
    bounds = conn.execute("""
        SELECT MIN(race_date), MAX(race_date)
        FROM renavon_pool_investments
        WHERE UPPER(TRIM(COALESCE(venue_code, ''))) IN ('ST','HV')
    """).fetchone()
    return {
        'table_present': True,
        'schema_usable': True,
        'date_start': bounds[0],
        'date_end': bounds[1],
        'local_hk_races': len(race_ids),
        'rows': len(rows),
        'pre_off_rows': sum(v['pre_off_rows'] for v in pools.values()),
        'post_off_rows': sum(v['post_off_rows'] for v in pools.values()),
        'unknown_lead_time_rows': sum(v['unknown_lead_time_rows'] for v in pools.values()),
        'horse_level_odds_available': False,
        'by_pool': by_pool,
    }


def _odds_snapshots(conn):
    empty = {
        'table_present': False, 'date_start': None, 'date_end': None,
        'races': 0, 'runner_rows': 0, 'distinct_timestamps': 0,
        'win_rows': 0, 'place_rows': 0, 'mean_snapshots_per_race': None,
    }
    if conn is None or not _table_exists(conn, 'odds_snapshots'):
        return empty
    row = conn.execute("""
        SELECT COUNT(*) AS rows,
               COUNT(DISTINCT race_date || '-' || race_number) AS races,
               (SELECT AVG(snapshot_count) FROM (
                   SELECT race_date, race_number, COUNT(DISTINCT timestamp) AS snapshot_count
                   FROM odds_snapshots GROUP BY race_date, race_number
               )) AS mean_snapshots_per_race,
               COUNT(DISTINCT timestamp) AS timestamps,
               MIN(race_date) AS date_start, MAX(race_date) AS date_end,
               SUM(CASE WHEN win_odds > 0 THEN 1 ELSE 0 END) AS win_rows,
               SUM(CASE WHEN place_odds > 0 THEN 1 ELSE 0 END) AS place_rows
        FROM odds_snapshots
    """).fetchone()
    return {
        'table_present': True,
        'date_start': row['date_start'],
        'date_end': row['date_end'],
        'races': row['races'] or 0,
        'runner_rows': row['rows'] or 0,
        'distinct_timestamps': row['timestamps'] or 0,
        'win_rows': row['win_rows'] or 0,
        'place_rows': row['place_rows'] or 0,
        'mean_snapshots_per_race': round(row['mean_snapshots_per_race'], 2)
        if row['mean_snapshots_per_race'] is not None else None,
    }


def _captured_pool_snapshots(conn):
    empty = {
        'table_present': False, 'schema_usable': False, 'date_start': None,
        'date_end': None, 'first_fetched_at': None, 'last_fetched_at': None,
        'races': 0, 'rows': 0, 'rows_with_source_update_time': 0, 'by_pool': {},
    }
    if conn is None or not _table_exists(conn, 'pool_market_snapshots'):
        return empty
    columns = {row['name'] for row in conn.execute(
        'PRAGMA table_info(pool_market_snapshots)')}
    required = {'race_date', 'race_number', 'pool_type', 'fetched_at',
                'source_updated_at'}
    if not required <= columns:
        return {**empty, 'table_present': True}

    row = conn.execute('''
        SELECT COUNT(*) AS rows,
               COUNT(DISTINCT race_date || '-' || race_number) AS races,
               COUNT(source_updated_at) AS source_times,
               MIN(race_date) AS date_start, MAX(race_date) AS date_end,
               MIN(fetched_at) AS first_fetched_at,
               MAX(fetched_at) AS last_fetched_at
        FROM pool_market_snapshots
    ''').fetchone()
    pools = conn.execute('''
        SELECT COALESCE(pool_type, 'UNKNOWN'), COUNT(*)
        FROM pool_market_snapshots GROUP BY pool_type ORDER BY pool_type
    ''').fetchall()
    return {
        'table_present': True,
        'schema_usable': True,
        'date_start': row['date_start'],
        'date_end': row['date_end'],
        'first_fetched_at': row['first_fetched_at'],
        'last_fetched_at': row['last_fetched_at'],
        'races': row['races'] or 0,
        'rows': row['rows'] or 0,
        'rows_with_source_update_time': row['source_times'] or 0,
        'by_pool': {pool: count for pool, count in pools},
    }


def build_market_data_report(race_db_path, odds_db_path) -> dict:
    """Summarize local historical outcome, pool-total, and odds-snapshot data."""
    race_conn = _open_readonly(race_db_path)
    odds_conn = _open_readonly(odds_db_path)
    try:
        return {
            'status': 'retrospective descriptive audit; no production signals',
            'race_results': _local_race_results(race_conn),
            'renavon_pool_investments': _pool_investments(race_conn),
            'odds_snapshots': _odds_snapshots(odds_conn),
            'captured_pool_snapshots': _captured_pool_snapshots(odds_conn),
            'limitations': [
                'not a bet-time odds reconstruction',
                'historical race_results odds have unverified event-time semantics',
                'pool investment rows are pool-level and cannot identify horse- or combo-specific support',
                'descriptive pool-volume changes are not ROI or expected-value evidence',
                'Renavon pool-investment data is historical-only and is not assumed to continue',
            ],
        }
    finally:
        if race_conn is not None:
            race_conn.close()
        if odds_conn is not None:
            odds_conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--race-db', type=Path, default=config.DB_PATH)
    parser.add_argument('--odds-db', type=Path, default=config.ODDS_DB_PATH)
    parser.add_argument('--json', type=Path,
                        help='also write the report to this path')
    args = parser.parse_args()
    report = build_market_data_report(args.race_db, args.odds_db)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    print(rendered)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(rendered + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
