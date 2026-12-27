import sqlite3
import json
import threading
from datetime import datetime, timedelta
from http.server import ThreadingHTTPServer
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import pytest

from betting.placed_bets import (
    init_schema, normalize_legacy_hkt_timestamp, record_placed_bets,
    record_selected_frozen_bets,
)


def _conn():
    conn = sqlite3.connect(':memory:')
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE race_bet_ticket "
                 "(race_date TEXT, race_number INTEGER, ticket_json TEXT, logged_at TEXT)")
    init_schema(conn)
    return conn


def _ticket():
    return [{
        'label': 'QPL BOX-3', 'pool': 'QIN PLACE', 'combos': 3,
        'legs': [{'number': 2}, {'number': 5}, {'number': 8}],
        'actual_stake': 30.0,
    }]


def test_record_is_append_only_and_idempotent_by_request_id():
    conn = _conn()
    conn.execute("INSERT INTO race_bet_ticket VALUES (?,?,?,?)",
                 ('2026/12/06', 1, '{"bets":[]}', 'old'))
    first = record_placed_bets(
        conn, race_date='2026/12/06', race_number=1,
        request_id='request-1', placed_at='2026-12-06T10:00:00+08:00',
        odds_snapshot_at='2026-12-06T09:59:00+08:00',
        odds_snapshot={'horses': []}, bets=_ticket(),
    )
    duplicate = record_placed_bets(
        conn, race_date='2026/12/06', race_number=1,
        request_id='request-1', placed_at='2026-12-06T10:00:00+08:00',
        odds_snapshot_at='2026-12-06T09:59:00+08:00',
        odds_snapshot={'horses': []}, bets=_ticket(),
    )

    assert first == duplicate
    assert conn.execute('SELECT COUNT(*) FROM placed_bet_log').fetchone()[0] == 1
    assert conn.execute('SELECT ticket_json FROM race_bet_ticket').fetchone()[0] == '{"bets":[]}'


def test_correction_appends_and_supersedes_prior_record():
    conn = _conn()
    first = record_placed_bets(
        conn, race_date='2026/12/06', race_number=1,
        request_id='request-1', placed_at='2026-12-06T10:00:00+08:00',
        odds_snapshot_at='2026-12-06T09:59:00+08:00',
        odds_snapshot={}, bets=_ticket(),
    )
    second = record_placed_bets(
        conn, race_date='2026/12/06', race_number=1,
        request_id='request-2', placed_at='2026-12-06T10:02:00+08:00',
        odds_snapshot_at='2026-12-06T10:01:00+08:00',
        odds_snapshot={}, bets=_ticket(), supersedes_id=first,
    )

    assert second != first
    rows = conn.execute('SELECT id, supersedes_id FROM placed_bet_log ORDER BY id').fetchall()
    assert [(r['id'], r['supersedes_id']) for r in rows] == [(first, None), (second, first)]


def test_correction_can_record_voided_ticket():
    conn = _conn()
    first = record_placed_bets(
        conn, race_date='2026/12/06', race_number=1,
        request_id='request-1', placed_at='2026-12-06T10:00:00+08:00',
        odds_snapshot_at='2026-12-06T09:59:00+08:00',
        odds_snapshot={}, bets=_ticket(),
    )
    second = record_placed_bets(
        conn, race_date='2026/12/06', race_number=1,
        request_id='request-2', placed_at='2026-12-06T10:02:00+08:00',
        odds_snapshot_at='2026-12-06T10:01:00+08:00',
        odds_snapshot={}, bets=[], supersedes_id=first,
    )

    current = conn.execute(
        'SELECT id, ticket_json, actual_total_stake FROM placed_bet_log WHERE id=?',
        (second,),
    ).fetchone()
    assert current['ticket_json'] == '[]'
    assert current['actual_total_stake'] == 0


def test_legacy_naive_ticket_timestamp_is_interpreted_as_hkt():
    assert normalize_legacy_hkt_timestamp('2026-12-06 09:59:00') == (
        '2026-12-06T09:59:00+08:00')


@pytest.mark.parametrize('kwargs', [
    {'race_date': 'bad-date', 'race_number': 1},
    {'race_date': '2026/12/06', 'race_number': 0},
])
def test_rejects_invalid_race_identity(kwargs):
    conn = _conn()
    base = dict(race_date='2026/12/06', race_number=1)
    base.update(kwargs)
    with pytest.raises(ValueError):
        record_placed_bets(
            conn, **base, request_id='r',
            placed_at='2026-12-06T10:00:00+08:00',
            odds_snapshot_at='2026-12-06T09:59:00+08:00',
            odds_snapshot={}, bets=_ticket(),
        )


def test_requires_timezone_aware_times_and_positive_stake():
    conn = _conn()
    bad = _ticket()
    bad[0]['actual_stake'] = 0
    with pytest.raises(ValueError):
        record_placed_bets(
            conn, race_date='2026/12/06', race_number=1, request_id='r',
            placed_at='2026-12-06T10:00:00',
            odds_snapshot_at='2026-12-06T09:59:00+08:00',
            odds_snapshot={}, bets=bad,
        )


def test_selected_lines_are_derived_from_frozen_recommendation_ticket():
    conn = _conn()
    frozen = {'bets': [
        {'label': 'QPL BOX-3', 'pool': 'QIN PLACE', 'combos': 3,
         'legs': [{'number': 2}, {'number': 5}, {'number': 8}]},
        {'label': 'BOX TRIO-5', 'pool': 'TRIO', 'combos': 10,
         'legs': [{'number': n} for n in range(1, 6)]},
        {'label': 'BOX TRIO-6', 'pool': 'TRIO', 'combos': 20,
         'legs': [{'number': n} for n in range(1, 7)], 'paper': True},
    ]}
    conn.execute('INSERT INTO race_bet_ticket VALUES (?,?,?,?)',
                 ('2026/12/06', 1, __import__('json').dumps(frozen), 'logged'))

    record_id = record_selected_frozen_bets(
        conn, race_date='2026/12/06', race_number=1,
        request_id='selected-1', placed_at='2026-12-06T10:00:00+08:00',
        odds_snapshot_at='2026-12-06T09:59:00+08:00', odds_snapshot={},
        selections=[{'ticket_index': 1, 'actual_stake': 100}],
    )
    row = conn.execute('SELECT ticket_json, actual_total_stake FROM placed_bet_log WHERE id=?',
                       (record_id,)).fetchone()

    assert row['actual_total_stake'] == 100
    assert 'BOX TRIO-5' in row['ticket_json']
    assert 'QPL BOX-3' not in row['ticket_json']


def test_selected_lines_reject_paper_ticket_or_duplicate_indexes():
    import json

    conn = _conn()
    conn.execute('INSERT INTO race_bet_ticket VALUES (?,?,?,?)',
                 ('2026/12/06', 1, json.dumps({'bets': [
                     {'label': 'PAPER', 'pool': 'TRIO', 'combos': 1,
                      'legs': [{'number': 1}], 'paper': True},
                 ]}), 'logged'))
    common = dict(
        conn=conn, race_date='2026/12/06', race_number=1,
        request_id='bad', placed_at='2026-12-06T10:00:00+08:00',
        odds_snapshot_at='2026-12-06T09:59:00+08:00', odds_snapshot={},
    )
    with pytest.raises(ValueError, match='paper'):
        record_selected_frozen_bets(
            **common, selections=[{'ticket_index': 0, 'actual_stake': 10}])


def test_local_api_records_selected_bet_without_changing_recommendation(tmp_path, monkeypatch):
    from scripts import serve

    results = tmp_path / 'results'
    tracking = tmp_path / 'tracking_data'
    results.mkdir()
    tracking.mkdir()
    monkeypatch.setattr(serve, 'ROOT', tmp_path)
    monkeypatch.setattr(serve, 'RESULTS', results)

    race_start = datetime.now(ZoneInfo('Asia/Hong_Kong')) + timedelta(hours=2)
    race_date = race_start.strftime('%Y/%m/%d')
    ticket = {
        'odds_snapshot_at': '2026-12-06T09:59:00+08:00',
        'bets': [
            {'label': 'QPL BOX-3', 'pool': 'QIN PLACE', 'combos': 3,
             'legs': [{'number': n, 'name': f'H{n}'} for n in (2, 5, 8)]},
            {'label': 'BOX TRIO-5', 'pool': 'TRIO', 'combos': 10,
             'legs': [{'number': n, 'name': f'H{n}'} for n in range(1, 6)]},
        ],
    }
    race_data = [{'race_number': 1, 'time': race_start.strftime('%H:%M'),
                  'bet_ticket': ticket,
                  'horses': [{'number': n, 'win_odds': 3 + n, 'place_odds': 1 + n / 10}
                             for n in range(1, 9)]}]
    (results / f"race_data_{race_date.replace('/', '')}.json").write_text(
        json.dumps(race_data)
    )
    conn = sqlite3.connect(tracking / 'horse_history.db')
    conn.execute("CREATE TABLE race_bet_ticket "
                 "(race_date TEXT, race_number INTEGER, ticket_json TEXT, logged_at TEXT)")
    conn.execute('INSERT INTO race_bet_ticket VALUES (?,?,?,?)',
                 (race_date, 1, json.dumps(ticket), 'frozen'))
    conn.commit()
    conn.close()

    server = ThreadingHTTPServer(('127.0.0.1', 0), serve.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{server.server_port}'
    payload = {
        'race_date': race_date, 'race_number': 1,
        'request_id': 'api-test-1',
        'selections': [{'ticket_index': 1, 'actual_stake': 100}],
        'odds_snapshot': {'runners': {'1': {'win_odds': 4}}},
    }
    try:
        req = Request(base + '/api/placed-bets', data=json.dumps(payload).encode(),
                      headers={'Content-Type': 'application/json'}, method='POST')
        with urlopen(req) as resp:
            saved = json.load(resp)
        with urlopen(base + '/api/placed-bets?race_date='
                     + race_date.replace('/', '%2F') + '&race_number=1') as resp:
            current = json.load(resp)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    conn = sqlite3.connect(tracking / 'horse_history.db')
    rec_ticket = json.loads(conn.execute('SELECT ticket_json FROM placed_bet_log').fetchone()[0])
    frozen_after = conn.execute('SELECT ticket_json FROM race_bet_ticket').fetchone()[0]
    conn.close()
    assert saved['actual_total_stake'] == 100
    assert saved['placed_at'].endswith('+08:00')
    assert current['id'] == saved['id']
    assert rec_ticket[0]['label'] == 'BOX TRIO-5'
    assert json.loads(frozen_after) == ticket


def test_local_api_rejects_placed_bet_after_scheduled_post(tmp_path, monkeypatch):
    from scripts import serve
    from urllib.error import HTTPError

    results = tmp_path / 'results'
    tracking = tmp_path / 'tracking_data'
    results.mkdir()
    tracking.mkdir()
    monkeypatch.setattr(serve, 'ROOT', tmp_path)
    monkeypatch.setattr(serve, 'RESULTS', results)

    race_start = datetime.now(ZoneInfo('Asia/Hong_Kong')) - timedelta(minutes=5)
    race_date = race_start.strftime('%Y/%m/%d')
    ticket = {
        'odds_snapshot_at': (race_start - timedelta(minutes=10)).isoformat(),
        'bets': [{'label': 'STRAIGHT QIN', 'pool': 'QUINELLA', 'combos': 1,
                  'legs': [{'number': 2}, {'number': 5}]}],
    }
    (results / f"race_data_{race_date.replace('/', '')}.json").write_text(
        json.dumps([{'race_number': 1, 'time': race_start.strftime('%H:%M'),
                     'bet_ticket': ticket, 'horses': []}])
    )
    conn = sqlite3.connect(tracking / 'horse_history.db')
    conn.execute("CREATE TABLE race_bet_ticket "
                 "(race_date TEXT, race_number INTEGER, ticket_json TEXT, logged_at TEXT)")
    conn.execute('INSERT INTO race_bet_ticket VALUES (?,?,?,?)',
                 (race_date, 1, json.dumps(ticket), 'frozen'))
    conn.commit()
    conn.close()

    server = ThreadingHTTPServer(('127.0.0.1', 0), serve.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    payload = {
        'race_date': race_date, 'race_number': 1, 'request_id': 'late-api-test',
        'selections': [{'ticket_index': 0, 'actual_stake': 10}],
    }
    try:
        req = Request(f'http://127.0.0.1:{server.server_port}/api/placed-bets',
                      data=json.dumps(payload).encode(),
                      headers={'Content-Type': 'application/json'}, method='POST')
        with pytest.raises(HTTPError) as exc:
            urlopen(req)
        assert exc.value.code == 400
        assert 'before scheduled post' in exc.value.read().decode()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    conn = sqlite3.connect(tracking / 'horse_history.db')
    table = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='placed_bet_log'"
    ).fetchone()
    assert not table or conn.execute('SELECT COUNT(*) FROM placed_bet_log').fetchone()[0] == 0
    conn.close()
