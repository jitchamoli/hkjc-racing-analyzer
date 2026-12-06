import json
import sqlite3
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from scripts.capture_pool_markets import capture_future_race_pools
from data.odds_tracker import OddsDatabase

HKT = ZoneInfo('Asia/Hong_Kong')


class FakeApi:
    def __init__(self, response=None, error=None):
        self.response = response or {'data': {'raceMeetings': [
            {'pmPools': [
                {'id': 'ST_R1_WIN', 'oddsType': 'WIN', 'lastUpdateTime': 'source-ts',
                 'oddsNodes': [{'combString': '2', 'oddsValue': '4.2'}]},
                {'id': 'ST_R1_QPL', 'oddsType': 'QPL', 'lastUpdateTime': 'source-ts-2'},
            ]}
        ]}}
        self.error = error
        self.calls = []

    def fetch_pool_odds_json(self, race_date, race_no, venue, odds_types):
        self.calls.append((race_date, race_no, venue, odds_types))
        if self.error:
            raise self.error
        return self.response


def _race(number, time='15:00', venue='Sha Tin', **extra):
    return {'race_number': number, 'time': time, 'venue': venue,
            'horses': [{'number': 1, 'actual_position': None}], **extra}


def test_captures_future_unresolved_race_pool_snapshots(tmp_path):
    db = OddsDatabase(str(tmp_path / 'odds.db'))
    api = FakeApi()
    now = datetime(2026, 12, 6, 14, 0, tzinfo=HKT)

    result = capture_future_race_pools(
        [_race(1)], '2026/12/06', api, db, now=now,
    )

    assert result['captured_races'] == 1
    assert api.calls == [('2026/12/06', 1, 'ST', ['WIN', 'PLA', 'QIN', 'QPL', 'TRI', 'FF'])]
    conn = sqlite3.connect(db.db_path)
    rows = conn.execute('''SELECT pool_type, fetched_at, source_updated_at, raw_pool_json
                           FROM pool_market_snapshots ORDER BY id''').fetchall()
    conn.close()
    assert [row[0] for row in rows] == ['WIN', 'QPL']
    assert all(row[1] == '2026-12-06T14:00:00+08:00' for row in rows)
    assert rows[0][2] == 'source-ts'
    assert json.loads(rows[0][3])['oddsNodes'][0]['oddsValue'] == '4.2'


@pytest.mark.parametrize('race', [
    _race(1, '13:59'),
    _race(2, ''),
    _race(3, 'bad-time'),
    _race(4, '15:00', venue='Overseas'),
    _race(5, '15:00', results_available=True),
    {'race_number': 6, 'time': '15:00', 'venue': 'ST',
     'horses': [{'actual_position': 1}]},
])
def test_skips_races_without_valid_future_unresolved_hk_off_time(tmp_path, race):
    db = OddsDatabase(str(tmp_path / 'odds.db'))
    api = FakeApi()

    result = capture_future_race_pools(
        [race], '2026/12/06', api, db,
        now=datetime(2026, 12, 6, 14, 0, tzinfo=HKT),
    )

    assert result['captured_races'] == 0
    assert api.calls == []


def test_multiple_eligible_races_are_captured_and_api_failure_is_counted(tmp_path):
    db = OddsDatabase(str(tmp_path / 'odds.db'))
    api = FakeApi(error=RuntimeError('endpoint down'))

    result = capture_future_race_pools(
        [_race(1, '15:00'), _race(2, '16:00', venue='Happy Valley')],
        '2026/12/06', api, db,
        now=datetime(2026, 12, 6, 14, 0, tzinfo=HKT),
    )

    assert result['captured_races'] == 0
    assert result['failed_races'] == 2
    assert [call[2] for call in api.calls] == ['ST', 'HV']


@pytest.mark.parametrize('response, expected_key', [
    ({'data': {'raceMeetings': []}}, 'empty_pool_races'),
    ({'data': {}}, 'failed_races'),
])
def test_empty_or_malformed_response_is_not_counted_as_capture(
        tmp_path, response, expected_key):
    db = OddsDatabase(str(tmp_path / 'odds.db'))
    result = capture_future_race_pools(
        [_race(1)], '2026/12/06', FakeApi(response=response), db,
        now=datetime(2026, 12, 6, 14, 0, tzinfo=HKT),
    )
    assert result['captured_races'] == 0
    assert result[expected_key] == 1


def test_database_failure_is_counted_without_aborting_other_races():
    class FailingDb:
        def record_pool_snapshot(self, *args, **kwargs):
            raise RuntimeError('database unavailable')

    api = FakeApi()
    result = capture_future_race_pools(
        [_race(1)], '2026/12/06', api, FailingDb(),
        now=datetime(2026, 12, 6, 14, 0, tzinfo=HKT),
    )
    assert result['failed_races'] == 1


def test_naive_now_is_interpreted_as_hong_kong_local_time(tmp_path):
    db = OddsDatabase(str(tmp_path / 'odds.db'))
    api = FakeApi()
    result = capture_future_race_pools(
        [_race(1)], '2026/12/06', api, db,
        now=datetime(2026, 12, 6, 14, 0),
    )
    assert result['captured_races'] == 1


def test_each_race_uses_its_actual_fetch_timestamp(monkeypatch, tmp_path):
    import scripts.capture_pool_markets as capture
    stamps = iter([
        datetime(2026, 12, 6, 14, 0, 0, tzinfo=HKT),
        datetime(2026, 12, 6, 14, 0, 5, tzinfo=HKT),
        datetime(2026, 12, 6, 14, 0, 20, tzinfo=HKT),
        datetime(2026, 12, 6, 14, 0, 25, tzinfo=HKT),
    ])

    class ClockDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return next(stamps)

    monkeypatch.setattr(capture, 'datetime', ClockDateTime)
    db = OddsDatabase(str(tmp_path / 'odds.db'))
    result = capture.capture_future_race_pools(
        [_race(1, '15:00'), _race(2, '16:00')], '2026/12/06', FakeApi(), db,
    )
    conn = sqlite3.connect(db.db_path)
    fetched = conn.execute(
        'SELECT DISTINCT fetched_at FROM pool_market_snapshots ORDER BY fetched_at'
    ).fetchall()
    conn.close()
    assert result['captured_races'] == 2
    assert fetched == [
        ('2026-12-06T14:00:05+08:00',),
        ('2026-12-06T14:00:25+08:00',),
    ]


def test_does_not_persist_response_returned_after_scheduled_off(monkeypatch, tmp_path):
    import scripts.capture_pool_markets as capture

    stamps = iter([
        datetime(2026, 12, 6, 14, 59, 59, tzinfo=HKT),
        datetime(2026, 12, 6, 15, 0, 1, tzinfo=HKT),
    ])

    class ClockDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return next(stamps)

    monkeypatch.setattr(capture, 'datetime', ClockDateTime)
    db = OddsDatabase(str(tmp_path / 'odds.db'))
    result = capture.capture_future_race_pools(
        [_race(1, '15:00')], '2026/12/06', FakeApi(), db,
    )
    conn = sqlite3.connect(db.db_path)
    count = conn.execute('SELECT COUNT(*) FROM pool_market_snapshots').fetchone()[0]
    conn.close()
    assert result['skipped_races'] == 1
    assert count == 0


def test_raceday_runs_capture_between_generation_and_result_merge(monkeypatch):
    from scripts import raceday

    calls = []
    outcomes = iter([0, 1, 0])

    def fake_run(label, command, **kwargs):
        calls.append(label)
        if 'pool-market' in label:
            assert kwargs['timeout'] == 60
        return next(outcomes)

    monkeypatch.setattr(raceday, '_run', fake_run)

    assert raceday._live('2026/12/06', []) == 0
    assert calls == [
        'LIVE 1/3 — fresh odds + dashboard',
        'LIVE 2/3 — pre-off pool-market snapshot (optional)',
        'LIVE 3/3 — merge results + strike badges',
    ]


def test_raceday_skips_capture_and_merge_if_prediction_generation_fails(monkeypatch):
    from scripts import raceday

    calls = []
    monkeypatch.setattr(raceday, '_run', lambda label, command: calls.append(label) or 2)
    assert raceday._live('2026/12/06', []) == 2
    assert calls == ['LIVE 1/3 — fresh odds + dashboard']


def test_raceday_continues_to_result_merge_if_capture_process_cannot_start(monkeypatch):
    from scripts import raceday

    calls = []

    def fake_run(label, command, **kwargs):
        calls.append(label)
        if 'pool-market' in label:
            raise OSError('cannot start optional collector')
        return 0

    monkeypatch.setattr(raceday, '_run', fake_run)
    assert raceday._live('2026/12/06', []) == 0
    assert calls == [
        'LIVE 1/3 — fresh odds + dashboard',
        'LIVE 2/3 — pre-off pool-market snapshot (optional)',
        'LIVE 3/3 — merge results + strike badges',
    ]


def test_raceday_runner_maps_optional_subprocess_timeout_to_nonzero(monkeypatch):
    import subprocess
    from scripts import raceday

    def timed_out(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs['timeout'])

    monkeypatch.setattr(raceday.subprocess, 'run', timed_out)
    assert raceday._run('optional capture', ['capture'], timeout=60) == 124
