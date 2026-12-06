import sqlite3

from scripts.market_data_audit import build_market_data_report


def _make_databases(tmp_path):
    race_db = tmp_path / 'races.db'
    conn = sqlite3.connect(race_db)
    conn.executescript('''
        CREATE TABLE race_results (
            race_date TEXT, race_number INTEGER, venue TEXT, horse_name TEXT,
            win_odds REAL
        );
        CREATE TABLE renavon_pool_investments (
            race_date TEXT, venue_code TEXT, race_number INTEGER, pool_id TEXT,
            odds_type TEXT, investment_amount REAL, snapshot_timestamp TEXT,
            minutes_to_post INTEGER
        );
        INSERT INTO race_results VALUES
            ('2026/01/04', 1, 'Sha Tin', 'A', 3.2),
            ('2026/01/04', 1, 'Sha Tin', 'B', 8.0),
            ('2026/01/04', 2, 'S1', 'C', 4.0);
        INSERT INTO renavon_pool_investments VALUES
            ('2026/01/04', 'ST', 1, 'ST_R1_WIN', 'WIN', 100, '2026-01-04 12:00:00', 120),
            ('2026/01/04', 'ST', 1, 'ST_R1_WIN', 'WIN', 250, '2026-01-04 13:55:00', 5),
            ('2026/01/04', 'ST', 1, 'ST_R1_WIN', 'WIN', 400, '2026-01-04 14:01:00', -1),
            ('2026/01/04', 'ST', 1, 'ST_R1_TRI', 'TRI', 50, '2026-01-04 13:50:00', 10),
            ('2026/01/04', 'ST', 1, 'ST_R1_TRI', 'TRI', 70, '2026-01-04 13:56:00', 4),
            ('2026/01/04', 'ST', 2, 'ST_R2_WIN', 'WIN', 300, '2026-01-04 14:00:00', 60),
            ('2026/01/04', 'ST', 2, 'ST_R2_WIN', 'WIN', 330, '2026-01-04 14:05:00', 55),
            ('2026/01/04', 'ST', 2, 'ST_R2_QIN', 'QIN', NULL, '2026-01-04 14:05:00', 55),
            ('2026/01/04', 'S1', 1, 'S1_R1_WIN', 'WIN', 900, '2026-01-04 13:55:00', 5);
    ''')
    conn.commit()
    conn.close()

    odds_db = tmp_path / 'odds.db'
    conn = sqlite3.connect(odds_db)
    conn.execute('''CREATE TABLE odds_snapshots (
        race_date TEXT, race_number INTEGER, horse_number INTEGER,
        win_odds REAL, place_odds REAL, timestamp TEXT
    )''')
    conn.executemany('INSERT INTO odds_snapshots VALUES (?,?,?,?,?,?)', [
        ('2026/05/03', 1, 1, 3.0, 1.5, '2026-05-03 12:00:00'),
        ('2026/05/03', 1, 1, 2.8, 1.4, '2026-05-03 12:05:00'),
        ('2026/05/03', 1, 2, 6.0, 2.2, '2026-05-03 12:05:00'),
        ('2026/05/03', 2, 1, 4.0, 1.8, '2026-05-03 12:05:00'),
    ])
    conn.execute('''CREATE TABLE pool_market_snapshots (
        id INTEGER PRIMARY KEY, race_date TEXT, race_number INTEGER, venue TEXT,
        pool_type TEXT, pool_id TEXT, fetched_at TEXT, source_updated_at TEXT,
        source TEXT, raw_pool_json TEXT
    )''')
    conn.executemany('INSERT INTO pool_market_snapshots VALUES (?,?,?,?,?,?,?,?,?,?)', [
        (1, '2026/12/06', 1, 'ST', 'WIN', 'ST_R1_WIN', '2026-12-06T12:00:00+08:00',
         '2026-12-06T11:59:58+08:00', 'hkjc_graphql', '{}'),
        (2, '2026/12/06', 1, 'ST', 'QPL', 'ST_R1_QPL', '2026-12-06T12:00:00+08:00',
         None, 'hkjc_graphql', '{}'),
        (3, '2026/12/06', 2, 'HV', 'WIN', 'HV_R2_WIN', '2026-12-06T12:05:00+08:00',
         '2026-12-06T12:04:59+08:00', 'hkjc_graphql', '{}'),
    ])
    conn.commit()
    conn.close()
    return race_db, odds_db


def test_market_report_filters_overseas_and_summarizes_only_preoff_pool_changes(tmp_path):
    race_db, odds_db = _make_databases(tmp_path)

    report = build_market_data_report(race_db, odds_db)

    assert report['race_results']['local_hk_races'] == 1
    assert report['race_results']['date_start'] == '2026/01/04'
    assert report['race_results']['date_end'] == '2026/01/04'
    assert report['race_results']['runner_rows_with_win_odds'] == 2
    assert report['renavon_pool_investments']['local_hk_races'] == 2
    assert report['renavon_pool_investments']['post_off_rows'] == 1
    assert report['renavon_pool_investments']['by_pool']['WIN']['pre_off_rows'] == 4
    assert report['renavon_pool_investments']['by_pool']['WIN'][
        'mean_pre_off_amount_change'] == 90
    assert report['renavon_pool_investments']['by_pool']['WIN'][
        'pool_amount_change_observations'] == 2
    assert report['renavon_pool_investments']['by_pool']['TRI'][
        'mean_pre_off_amount_change'] == 20
    assert report['renavon_pool_investments']['by_pool']['QIN'][
        'missing_amount_rows'] == 1
    assert report['renavon_pool_investments']['horse_level_odds_available'] is False
    assert report['odds_snapshots']['runner_rows'] == 4
    assert report['odds_snapshots']['races'] == 2
    assert report['odds_snapshots']['date_start'] == '2026/05/03'
    assert report['odds_snapshots']['date_end'] == '2026/05/03'
    assert report['odds_snapshots']['mean_snapshots_per_race'] == 1.5
    assert report['captured_pool_snapshots']['races'] == 2
    assert report['captured_pool_snapshots']['rows'] == 3
    assert report['captured_pool_snapshots']['rows_with_source_update_time'] == 2
    assert report['captured_pool_snapshots']['by_pool'] == {'QPL': 1, 'WIN': 2}
    assert 'not a bet-time odds reconstruction' in report['limitations']


def test_market_report_handles_missing_tables_without_mutating_databases(tmp_path):
    race_db = tmp_path / 'empty_races.db'
    sqlite3.connect(race_db).close()
    odds_db = tmp_path / 'empty_odds.db'
    sqlite3.connect(odds_db).close()

    report = build_market_data_report(race_db, odds_db)

    assert report['race_results']['table_present'] is False
    assert report['renavon_pool_investments']['table_present'] is False
    assert report['odds_snapshots']['table_present'] is False
    assert report['captured_pool_snapshots']['table_present'] is False
    conn = sqlite3.connect(race_db)
    assert conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table'").fetchone()[0] == 0
    conn.close()
