import json

import config


def test_december_26_results_archive_is_complete_and_results_only():
    path = config.PROJECT_ROOT / 'results' / 'race_results_20261226.json'
    data = json.loads(path.read_text())

    assert data['record_type'] == 'results_only'
    assert data['race_date'] == '2026/12/26'
    assert data['race_count'] == 11
    assert data['runner_count'] == 146
    assert data['dividend_count'] == 177
    assert [race['race_number'] for race in data['races']] == list(range(1, 12))
    assert sum(len(race['runners']) for race in data['races']) == 146
    assert sum(len(race['dividends']) for race in data['races']) == 177

    for race in data['races']:
        numbers = [runner['horse_number'] for runner in race['runners']]
        assert len(numbers) == len(set(numbers))
        assert all(runner['finish_position'] > 0 for runner in race['runners'])
        assert sum(runner['finish_position'] == 1 for runner in race['runners']) == 1
        assert all('rank' not in runner for runner in race['runners'])
