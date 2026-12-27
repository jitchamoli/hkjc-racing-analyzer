import sqlite3

import pytest

from ml.features import FeatureEngineering


def test_running_position_uses_local_venue_field_size_only():
    conn = sqlite3.connect(':memory:')
    conn.row_factory = sqlite3.Row
    conn.execute('''
        CREATE TABLE race_results (
            race_date TEXT, race_number INTEGER, venue TEXT, horse_name TEXT,
            running_position TEXT, finish_position INTEGER
        )
    ''')
    conn.executemany(
        'INSERT INTO race_results VALUES (?, ?, ?, ?, ?, ?)',
        [
            ('2026/01/01', 1, 'Sha Tin', 'PACEHORSE', '1 2 2', 2),
            ('2026/01/01', 1, 'Sha Tin', 'LOCALMATE', '2 1 1', 1),
            ('2026/01/01', 1, None, 'UNKNOWNVENUE', '1 1 1', 1),
            ('2026/01/01', 1, 'Overseas', 'OVERSEASRUNNER', '1 1 1', 1),
        ],
    )

    early, late, _ = FeatureEngineering._compute_running_position_features(
        'PACEHORSE', conn, '2026/02/01',
    )

    assert early == pytest.approx(0.5)
    assert late == pytest.approx(0.5)
    conn.close()
