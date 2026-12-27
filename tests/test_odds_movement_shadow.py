from scripts.odds_movement_shadow import _score_race


def test_shadow_uses_only_quotes_at_or_before_ticket_cutoff():
    predictions = [
        {'horse_number': n, 'predicted_rank': n,
         'actual_position': 1 if n == 5 else n + 4}
        for n in range(1, 6)
    ]
    snapshots = []
    for n in range(1, 6):
        snapshots.extend([
            {'horse_number': n, 'win_odds': 10, 'timestamp': '2026-12-06T09:00:00+08:00'},
            {'horse_number': n, 'win_odds': 2 if n == 5 else 10,
             'timestamp': '2026-12-06T09:59:00+08:00'},
            {'horse_number': n, 'win_odds': 1,
             'timestamp': '2026-12-06T10:01:00+08:00'},
        ])

    result = _score_race(predictions, snapshots, '2026-12-06T10:00:00+08:00')

    assert result['model_hits'] == 0
    assert result['movement_hits'] == 1


def test_shadow_rejects_races_without_two_pre_cutoff_quotes_per_runner():
    predictions = [
        {'horse_number': n, 'predicted_rank': n, 'actual_position': n}
        for n in range(1, 5)
    ]
    snapshots = [
        {'horse_number': n, 'win_odds': 4,
         'timestamp': '2026-12-06T10:01:00+08:00'}
        for n in range(1, 5)
    ]

    assert _score_race(predictions, snapshots, '2026-12-06T10:00:00+08:00') is None
