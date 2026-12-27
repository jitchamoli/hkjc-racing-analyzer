import json
import sqlite3

from scripts.validate_hk import _score_meeting_placed_replay


def test_placed_replay_uses_confirmed_stake_and_ignores_superseded_record():
    conn = sqlite3.connect(':memory:')
    conn.row_factory = sqlite3.Row
    conn.executescript('''
        CREATE TABLE prediction_log (
            race_date TEXT, race_number INTEGER, horse_number INTEGER,
            horse_name TEXT, actual_position INTEGER, results_filled INTEGER
        );
        CREATE TABLE race_dividends (
            race_date TEXT, race_number INTEGER, pool TEXT,
            combination TEXT, dividend REAL
        );
        CREATE TABLE placed_bet_log (
            id INTEGER PRIMARY KEY, race_date TEXT, race_number INTEGER,
            ticket_json TEXT, supersedes_id INTEGER
        );
    ''')
    conn.executemany(
        'INSERT INTO prediction_log VALUES (?, ?, ?, ?, ?, 1)',
        [
            ('2026/12/06', 1, 3, 'WINNER', 1),
            ('2026/12/06', 1, 5, 'SECOND', 2),
        ],
    )
    conn.execute(
        'INSERT INTO race_dividends VALUES (?, ?, ?, ?, ?)',
        ('2026/12/06', 1, 'WIN', '3', 45.0),
    )
    conn.execute(
        'INSERT INTO placed_bet_log VALUES (?, ?, ?, ?, ?)',
        (1, '2026/12/06', 1, json.dumps([
            {'label': 'WIN', 'pool': 'WIN', 'combos': 1,
             'legs': [3], 'actual_stake': 100},
        ]), None),
    )
    conn.execute(
        'INSERT INTO placed_bet_log VALUES (?, ?, ?, ?, ?)',
        (2, '2026/12/06', 1, json.dumps([
            {'label': 'WIN', 'pool': 'WIN', 'combos': 1,
             'legs': [3], 'actual_stake': 10},
        ]), 1),
    )

    replay = _score_meeting_placed_replay(conn, '2026/12/06')

    assert replay['_races'] == 1
    assert replay['labels']['WIN'][:3] == [10.0, 45.0, 1]
    conn.close()


def test_placed_replay_returns_none_without_placed_bet_table():
    conn = sqlite3.connect(':memory:')
    assert _score_meeting_placed_replay(conn, '2026/12/06') is None
    conn.close()


def test_placed_replay_cli_is_read_only(tmp_path, monkeypatch, capsys):
    import sys

    import config
    from scripts.validate_hk import main

    db_path = tmp_path / 'history.db'
    conn = sqlite3.connect(db_path)
    conn.execute('''
        CREATE TABLE placed_bet_log (
            id INTEGER PRIMARY KEY, race_date TEXT, race_number INTEGER,
            ticket_json TEXT, supersedes_id INTEGER
        )
    ''')
    conn.close()
    monkeypatch.setattr(config, 'DB_PATH', db_path)
    monkeypatch.setattr(sys, 'argv', [
        'validate_hk', '--report', '--placed-replay-from', '2026/12/06',
    ])

    assert main() == 0
    assert 'USER-CONFIRMED PLACED-BET REPLAY' in capsys.readouterr().out
    conn = sqlite3.connect(db_path)
    assert conn.execute('SELECT COUNT(*) FROM placed_bet_log').fetchone()[0] == 0
    conn.close()
