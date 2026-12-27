import json
import sqlite3

from data.odds_tracker import OddsDatabase


def test_pool_snapshot_preserves_fetch_source_time_and_raw_pool(tmp_path):
    db = OddsDatabase(str(tmp_path / 'odds.db'))
    pool = {
        'id': 'ST_R1_WIN',
        'oddsType': 'WIN',
        'lastUpdateTime': '2026-12-06T04:01:12Z',
        'status': 'OPEN',
        'oddsNodes': [{'combString': '7', 'oddsValue': '3.4'}],
    }

    count = db.record_pool_snapshot(
        '2026/12/06', 1, 'ST', '2026-12-06T04:01:15+00:00', [pool]
    )
    assert count == 1

    conn = sqlite3.connect(db.db_path)
    row = conn.execute('''
        SELECT race_date, race_number, venue, pool_type, pool_id, fetched_at,
               source_updated_at, source, raw_pool_json
        FROM pool_market_snapshots
    ''').fetchone()
    conn.close()
    assert row[:8] == (
        '2026/12/06', 1, 'ST', 'WIN', 'ST_R1_WIN',
        '2026-12-06T04:01:15+00:00', '2026-12-06T04:01:12Z', 'hkjc_graphql',
    )
    assert json.loads(row[8]) == pool


def test_pool_snapshot_is_append_only_and_does_not_change_horse_odds(tmp_path):
    db = OddsDatabase(str(tmp_path / 'odds.db'))
    db.record_snapshot('2026/12/06', 1, [
        {'number': 7, 'name': 'Horse', 'win_odds': 3.4, 'place_odds': 1.5}
    ])
    pool = {'id': 'ST_R1_WIN', 'oddsType': 'WIN', 'oddsNodes': []}

    db.record_pool_snapshot('2026/12/06', 1, 'ST', 'fetch-1', [pool])
    db.record_pool_snapshot('2026/12/06', 1, 'ST', 'fetch-2', [pool])

    conn = sqlite3.connect(db.db_path)
    pool_count = conn.execute('SELECT COUNT(*) FROM pool_market_snapshots').fetchone()[0]
    odds = conn.execute(
        'SELECT horse_number, win_odds, place_odds FROM odds_snapshots'
    ).fetchall()
    conn.close()
    assert pool_count == 2
    assert odds == [(7, 3.4, 1.5)]


def test_runner_snapshot_returns_hkt_capture_timestamp(tmp_path):
    db = OddsDatabase(str(tmp_path / 'odds.db'))
    captured_at = '2026-12-06T10:02:03+08:00'
    returned_at = db.record_snapshot('2026/12/06', 1, [
        {'number': 7, 'name': 'Horse', 'win_odds': 3.4, 'place_odds': 1.5}
    ], source='generator', captured_at=captured_at)

    conn = sqlite3.connect(db.db_path)
    stored_at = conn.execute('SELECT timestamp FROM odds_snapshots').fetchone()[0]
    conn.close()
    assert returned_at == stored_at == captured_at
