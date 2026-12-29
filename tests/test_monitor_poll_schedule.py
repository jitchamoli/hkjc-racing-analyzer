from datetime import datetime

from monitor.race_day import (
    _has_prior_posted_race, _poll_delay_seconds, _poll_interval_seconds,
)


def test_monitor_uses_five_minute_interval_outside_final_window():
    assert _poll_interval_seconds(301) == 300


def test_monitor_uses_one_minute_interval_inside_final_five_minutes():
    assert _poll_interval_seconds(300) == 60
    assert _poll_interval_seconds(45) == 60


def test_monitor_sleep_accounts_for_refresh_runtime_and_scheduled_post():
    assert _poll_delay_seconds(300, elapsed_seconds=20) == 40
    assert _poll_delay_seconds(20, elapsed_seconds=5) == 15
    assert _poll_delay_seconds(20, elapsed_seconds=30) == 0
    assert _poll_delay_seconds(0, elapsed_seconds=0) == 0


def test_monitor_skips_missed_ticks_after_slow_refresh():
    assert _poll_delay_seconds(300, elapsed_seconds=60) == 60
    assert _poll_delay_seconds(300, elapsed_seconds=75) == 45
    assert _poll_delay_seconds(300, elapsed_seconds=120) == 60


def test_monitor_rechecks_results_during_later_race_refreshes():
    race_times = [
        (1, datetime(2026, 12, 29, 18, 40)),
        (2, datetime(2026, 12, 29, 19, 10)),
    ]

    assert not _has_prior_posted_race(
        race_times, race_times[0][1], datetime(2026, 12, 29, 18, 45))
    assert not _has_prior_posted_race(
        race_times, race_times[1][1], datetime(2026, 12, 29, 18, 39))
    assert _has_prior_posted_race(
        race_times, race_times[1][1], datetime(2026, 12, 29, 18, 45))


def test_raceday_monitor_command_dispatches_standalone_monitor(monkeypatch):
    from scripts import raceday

    calls = []
    monkeypatch.setattr(
        raceday, '_run',
        lambda label, command: calls.append((label, command)) or 0,
    )

    assert raceday._monitor('2026/12/29', []) == 0
    assert calls == [(
        'MONITOR — scheduled pre-race refreshes',
        [raceday.sys.executable, '-m', 'scripts.monitor', '2026/12/29'],
    )]
