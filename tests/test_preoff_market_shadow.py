import sqlite3
from datetime import datetime
from zoneinfo import ZoneInfo

from scripts.preoff_market_shadow import (
    _movement_bucket, _time_window, evaluate, record_snapshot,
)

HKT = ZoneInfo('Asia/Hong_Kong')


def _race(captured_at, odds, ticket=None, source='generator_before_scheduled_post'):
    return {
        'race_number': 1,
        'odds_snapshot_at': captured_at,
        'odds_snapshot_source': source,
        'bet_ticket': ticket or {'bets': []},
        'horses': [
            {'number': n, 'name': f'Horse {n}', 'rank': n,
             'win_odds': odds[n - 1], 'place_odds': 2.0,
             'pure_prob': 0.2, 'calibrated_prob': 0.2}
            for n in range(1, 5)
        ],
    }


def _init_race_db(path):
    conn = sqlite3.connect(path)
    conn.execute('''CREATE TABLE prediction_log (
        race_date TEXT, race_number INTEGER, horse_number INTEGER,
        horse_name TEXT, actual_position INTEGER, results_filled INTEGER
    )''')
    conn.executemany('INSERT INTO prediction_log VALUES (?, 1, ?, ?, ?, 1)', [
        ('2026/12/29', 1, 'Horse 1', 5),
        ('2026/12/29', 2, 'Horse 2', 1),
        ('2026/12/29', 3, 'Horse 3', 2),
        ('2026/12/29', 4, 'Horse 4', 3),
    ])
    conn.execute('''CREATE TABLE race_dividends (
        race_date TEXT, race_number INTEGER, pool TEXT, combination TEXT,
        dividend REAL
    )''')
    conn.commit()
    conn.close()


def test_time_and_movement_buckets_have_explicit_boundaries():
    assert _time_window(1800) == '15-30m'
    assert _time_window(480) == '5-8m'
    assert _time_window(60) == '0-1m'
    assert _movement_bucket(None) == 'no_prior_quote'
    assert _movement_bucket(20) == 'steam_20%+'
    assert _movement_bucket(-10) == 'drift_10%+'


def test_capture_records_all_runners_and_incremental_odds_move(tmp_path):
    odds_db = tmp_path / 'odds.db'
    post = datetime(2026, 12, 29, 10, 0, tzinfo=HKT)
    first_at = datetime(2026, 12, 29, 9, 40, tzinfo=HKT)
    second_at = datetime(2026, 12, 29, 9, 59, tzinfo=HKT)

    assert record_snapshot(_race(first_at.isoformat(), [10, 8, 6, 4]),
                           '2026/12/29', post, odds_db)
    assert record_snapshot(_race(second_at.isoformat(), [5, 8, 6, 4]),
                           '2026/12/29', post, odds_db)
    assert not record_snapshot(_race(second_at.isoformat(), [5, 8, 6, 4]),
                               '2026/12/29', post, odds_db)
    assert not record_snapshot(_race(post.isoformat(), [5, 8, 6, 4]),
                               '2026/12/29', post, odds_db)
    assert not record_snapshot(_race(second_at.isoformat(), [5, 8, 6, 4],
                                     source='retained_previous'),
                               '2026/12/29', post, odds_db)
    assert not record_snapshot(
        _race('2026-12-29T09:58:00+08:00', [5, 8, 6, 4]), '2026/12/29', post,
        odds_db, refresh_started_at=datetime(2026, 12, 29, 9, 59, tzinfo=HKT),
    )

    conn = sqlite3.connect(odds_db)
    rows = conn.execute('''SELECT horse_number, previous_win_odds, move_pct
        FROM preoff_shadow_runners WHERE snapshot_id=(
            SELECT max(id) FROM preoff_shadow_snapshots) ORDER BY horse_number''').fetchall()
    conn.close()
    assert len(rows) == 4
    assert rows[0] == (1, 10.0, 50.0)
    assert rows[1] == (2, 8.0, 0.0)


def test_report_counts_losers_and_scores_as_of_ticket_roi_and_clv(tmp_path):
    race_db = tmp_path / 'race.db'
    odds_db = tmp_path / 'odds.db'
    _init_race_db(race_db)
    post = datetime(2026, 12, 29, 10, 0, tzinfo=HKT)
    ticket = {'bets': [{
        'label': 'WIN', 'pool': 'WIN', 'legs': [{'number': 1, 'name': 'Horse 1'}],
        'combos': 1, 'amount': 10,
    }]}
    record_snapshot(_race('2026-12-29T09:40:00+08:00', [10, 8, 6, 4], ticket),
                    '2026/12/29', post, odds_db)
    record_snapshot(_race('2026-12-29T09:59:00+08:00', [5, 8, 6, 4], ticket),
                    '2026/12/29', post, odds_db)

    report = evaluate(race_db, odds_db, '2026/12/29')

    assert report['eligible_runner_observations'] == 8
    assert report['evaluated_race_window_samples'] == 2
    assert report['by_time_to_post']['15-30m']['runner_observations'] == 4
    assert report['by_time_to_post']['15-30m']['winner_hit_rate'] == 0.25
    assert report['by_time_to_post']['15-30m']['top3_rate'] == 0.75
    assert report['by_time_to_post']['15-30m']['model_top4_capture'] == 0.75
    assert report['by_time_to_post']['15-30m']['mean_clv_probability_points'] == 2.5
    assert report['by_odds_movement']['steam_20%+']['runner_observations'] == 1
    ticket_roi = report['as_of_ticket_roi_by_time_window']['15-30m']
    assert ticket_roi['tickets_scored'] == 1
    assert ticket_roi['stake'] == 10
    assert ticket_roi['roi'] == -1
    assert report['as_of_ticket_roi_by_movement_size']['no_prior_quote']['tickets_scored'] == 1


def test_report_without_captured_samples_is_empty(tmp_path):
    race_db = tmp_path / 'race.db'
    odds_db = tmp_path / 'odds.db'
    _init_race_db(race_db)
    sqlite3.connect(odds_db).close()

    report = evaluate(race_db, odds_db)

    assert report['eligible_runner_observations'] == 0
    assert report['by_time_to_post'] == {}
    assert report['as_of_ticket_roi_by_time_window'] == {}
