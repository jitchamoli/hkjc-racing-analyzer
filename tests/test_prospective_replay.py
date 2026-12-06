import csv
import json

import pytest

from scripts import validate_hk


def test_filter_prospective_replay_is_inclusive_and_version_scoped():
    rows = [
        {'race_date': '2026/12/05', 'strategy_version': 'baseline-2026-12-06'},
        {'race_date': '2026/12/06', 'strategy_version': 'baseline-2026-12-06'},
        {'race_date': '2026/12/07', 'strategy_version': 'next-strategy'},
        {'race_date': '2026/12/08', 'strategy_version': 'baseline-2026-12-06'},
    ]

    selected = validate_hk.filter_prospective_replay(
        rows, '2026/12/06', 'baseline-2026-12-06')

    assert selected == [rows[1], rows[3]]


@pytest.mark.parametrize('date', ['2026-12-06', '2026/02/30'])
def test_filter_rejects_invalid_date(date):
    with pytest.raises(ValueError):
        validate_hk.filter_prospective_replay([], date, 'v1')


def test_report_only_does_not_modify_replay_csv(tmp_path, monkeypatch, capsys):
    path = tmp_path / 'replay.csv'
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=validate_hk.REPLAY_CSV_COLS)
        writer.writeheader()
        writer.writerow({
            'race_date': '2026/12/06', 'races': 1,
            'ticket_json': json.dumps({'QPL BOX-3': [30, 0, 0, 0]}),
            'metrics_json': json.dumps({'QPL BOX-3': {'tickets': 1, 'profitable': 0}}),
            'strategy_version': 'baseline-2026-12-06',
        })
    before = path.read_bytes()
    monkeypatch.setattr(validate_hk, 'REPLAY_LOG_FILE', path)
    monkeypatch.setattr('sys.argv', [
        'validate_hk', '--report', '--replay-from', '2026/12/06',
        '--replay-version', 'baseline-2026-12-06',
    ])

    assert validate_hk.main() == 0
    assert path.read_bytes() == before
    assert 'PROSPECTIVE FROZEN-TICKET REPLAY' in capsys.readouterr().out
