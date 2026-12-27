import sqlite3

from data.stewards_reports import (
    incident_flags, init_schema, parse_report, recent_runs_with_incidents,
    store_report,
)
from scripts.forgive_run_audit import audit


def _report(selected_date='2026/12/26'):
    return f'''
      <select id="selects"><option value="{selected_date}" selected>26/12/2026</option></select>
      <div class="detail"><div class="race">
        <p class="bg_blue moreClum"><span>Race:1 (8)</span></p>
        <table class="table_bd rirr"><tbody>
          <tr><td>1</td><td>7</td><td></td><td><a>HORSE A</a> (K123)</td>
              <td>2</td><td>J Rider</td><td>Held up for clear running.</td></tr>
          <tr><td>4</td><td>8</td><td></td><td><a>HORSE B</a> (K456)</td>
              <td>3</td><td>A Rider</td><td>No report.</td></tr>
        </tbody></table>
      </div></div>
    '''


def test_parser_extracts_runner_number_and_official_incident_text():
    rows = parse_report(_report(), '2026/12/26')

    assert rows == [
        {'race_date': '2026/12/26', 'race_number': 1, 'horse_number': 7,
         'horse_name': 'HORSE A', 'placing': '1',
         'incident_text': 'Held up for clear running.'},
        {'race_date': '2026/12/26', 'race_number': 1, 'horse_number': 8,
         'horse_name': 'HORSE B', 'placing': '4', 'incident_text': 'No report.'},
    ]


def test_parser_rejects_page_for_different_meeting_date():
    assert parse_report(_report('2026/12/23'), '2026/12/26') is None


def test_incident_flags_do_not_treat_sampling_as_running_trouble():
    assert incident_flags('Was checked and held up for clear running.') == ['TRAFFIC']
    assert incident_flags('Raced wide and without cover.') == ['WIDE_TRIP']
    assert incident_flags('Sent for sampling post-race.') == []
    assert incident_flags(
        'A veterinary inspection did not show any significant findings.'
    ) == []
    assert 'VETERINARY' in incident_flags(
        'A veterinary inspection found the horse to be lame.'
    )


def test_incidents_join_to_prior_runs_without_future_leakage():
    conn = sqlite3.connect(':memory:')
    conn.row_factory = sqlite3.Row
    init_schema(conn)
    conn.execute('''CREATE TABLE race_results (
        race_date TEXT, race_number INTEGER, horse_number INTEGER, horse_name TEXT,
        venue TEXT, distance INTEGER, finish_position INTEGER, margin REAL,
        running_position TEXT, sectional_times TEXT
    )''')
    conn.executemany('INSERT INTO race_results VALUES (?,?,?,?,?,?,?,?,?,?)', [
        ('2026/12/20', 2, 7, 'HORSE A', 'Sha Tin', 1200, 6, 2.5, '3 4 5 6', '24 23 24'),
        ('2026/12/26', 1, 7, 'HORSE A', 'Sha Tin', 1400, 1, 0, '4 3 2 1', '24 23 22'),
    ])
    rows = parse_report(_report(), '2026/12/26')
    store_report(conn, '2026/12/26', rows)

    history = recent_runs_with_incidents(conn, 'horse a', '2026/12/26', limit=5)

    assert [row['race_date'] for row in history] == ['2026/12/20']
    assert history[0]['finish_position'] == 6
    assert history[0]['margin'] == 2.5
    assert history[0]['incident_text'] is None
    assert recent_runs_with_incidents(conn, 'horse a', '2026/12/27')[0]['incident_text'] == \
        'Held up for clear running.'
    conn.close()


def test_forgive_run_audit_reports_same_horse_case_control():
    conn = sqlite3.connect(':memory:')
    conn.row_factory = sqlite3.Row
    init_schema(conn)
    conn.execute('''CREATE TABLE race_results (
        race_date TEXT, race_number INTEGER, horse_number INTEGER, horse_name TEXT,
        venue TEXT, finish_position INTEGER, margin REAL
    )''')
    conn.executemany('INSERT INTO race_results VALUES (?,?,?,?,?,?,?)', [
        ('2026/12/20', 1, 4, 'HORSE C', 'Sha Tin', 8, 4),
        ('2026/12/23', 2, 4, 'HORSE C', 'Happy Valley', 9, 5),
        ('2026/12/26', 1, 4, 'HORSE C', 'Sha Tin', 2, 0.5),
    ])
    store_report(conn, '2026/12/20', [{
        'race_date': '2026/12/20', 'race_number': 1, 'horse_number': 4,
        'horse_name': 'HORSE C', 'placing': '8',
        'incident_text': 'Was checked and held up for clear running.',
    }])
    store_report(conn, '2026/12/23', [{
        'race_date': '2026/12/23', 'race_number': 2, 'horse_number': 4,
        'horse_name': 'HORSE C', 'placing': '9', 'incident_text': 'No report.',
    }])

    result = audit(conn)

    assert result['same_horse_comparison']['horses_with_both_types'] == 1
    assert result['same_horse_comparison']['mean_per_horse_top4_rate_difference'] == -1
    conn.close()
