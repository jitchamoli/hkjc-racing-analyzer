import asyncio
from datetime import datetime

from core.fetcher import HKJCDataFetcher
from dashboard.results_fetcher import ResultsFetcher


def test_race_number_discovery_uses_official_race_links(monkeypatch):
    fetcher = HKJCDataFetcher(use_playwright=False)
    calls = []
    html = '''
    <a href="RaceCard.aspx?RaceDate=2026/12/29&RaceNo=1">1</a>
    <a href="RaceCard.aspx?RaceDate=2026/12/29&RaceNo=9">9</a>
    <a href="RaceCard.aspx?RaceDate=2026/12/29&RaceNo=2">2</a>
    <a href="RaceCard.aspx?RaceDate=2026/12/29&RaceNo=0">0</a>
    '''
    monkeypatch.setattr(
        fetcher.api, 'fetch_race_card_html',
        lambda date, race_no, venue: calls.append((date, race_no, venue)) or html,
    )

    race_numbers = fetcher.get_race_numbers('2026/12/29', venue='HV')

    assert race_numbers == [1, 2, 9]
    assert calls == [('2026/12/29', 1, 'HV')]


def test_results_fetch_uses_discovered_count_by_default():
    class FakeFetcher:
        def __init__(self):
            self.calls = []

        def get_race_numbers(self, race_date):
            return list(range(1, 10))

        async def get_results(self, race_date, race_no):
            self.calls.append(race_no)
            return [{'position': 1}]

    results_fetcher = ResultsFetcher.__new__(ResultsFetcher)
    results_fetcher.fetcher = FakeFetcher()

    results = asyncio.run(results_fetcher.fetch_day_results('2026/12/29'))

    assert list(results) == list(range(1, 10))
    assert results_fetcher.fetcher.calls == list(range(1, 10))


def test_results_fetch_stop_message_uses_discovered_race_list(caplog):
    caplog.set_level('INFO')

    class FakeFetcher:
        def __init__(self):
            self.calls = []

        def get_race_numbers(self, race_date):
            return list(range(1, 10))

        async def get_results(self, race_date, race_no):
            self.calls.append(race_no)
            return [{'position': 1}] if race_no < 3 else []

    results_fetcher = ResultsFetcher.__new__(ResultsFetcher)
    results_fetcher.fetcher = FakeFetcher()

    results = asyncio.run(results_fetcher.fetch_day_results('2026/12/29'))

    assert list(results) == [1, 2]
    assert results_fetcher.fetcher.calls == [1, 2, 3, 4]
    assert 'official remaining races [5, 6, 7, 8, 9]' in caplog.text
    assert 'None' not in caplog.text


def test_live_results_fetch_skips_races_before_scheduled_post():
    class FakeFetcher:
        def __init__(self):
            self.calls = []

        async def get_results(self, race_date, race_no):
            self.calls.append(race_no)
            return []

        def get_race_numbers(self, race_date):
            raise AssertionError('provided race list should avoid rediscovery')

    results_fetcher = ResultsFetcher.__new__(ResultsFetcher)
    results_fetcher.fetcher = FakeFetcher()
    races = [
        {'race_number': 1, 'time': '18:40', 'horses': []},
        {'race_number': 2, 'time': '19:10', 'horses': []},
        {'race_number': 3, 'time': '19:40', 'horses': []},
    ]

    results = asyncio.run(results_fetcher.fetch_day_results(
        '2026/12/29', races=races,
        now=datetime.fromisoformat('2026-12-29T19:15:00+08:00'),
    ))

    assert results == {}
    assert results_fetcher.fetcher.calls == [1, 2]


def test_live_results_fetch_keeps_saved_results_even_before_scheduled_post():
    class FakeFetcher:
        def __init__(self):
            self.calls = []

        async def get_results(self, race_date, race_no):
            self.calls.append(race_no)
            return []

    results_fetcher = ResultsFetcher.__new__(ResultsFetcher)
    results_fetcher.fetcher = FakeFetcher()
    races = [
        {'race_number': 1, 'time': '18:40', 'horses': []},
        {'race_number': 2, 'time': '19:10', 'results_available': True, 'horses': []},
        {'race_number': 3, 'time': '19:40', 'horses': []},
    ]

    asyncio.run(results_fetcher.fetch_day_results(
        '2026/12/29', races=races,
        now=datetime.fromisoformat('2026-12-29T18:00:00+08:00'),
    ))

    assert results_fetcher.fetcher.calls == [2]


def test_historical_results_fetch_still_checks_all_races():
    class FakeFetcher:
        def __init__(self):
            self.calls = []

        async def get_results(self, race_date, race_no):
            self.calls.append(race_no)
            return []

    results_fetcher = ResultsFetcher.__new__(ResultsFetcher)
    results_fetcher.fetcher = FakeFetcher()
    races = [
        {'race_number': 1, 'time': '18:40', 'horses': []},
        {'race_number': 2, 'time': '19:10', 'horses': []},
        {'race_number': 3, 'time': '19:40', 'horses': []},
    ]

    asyncio.run(results_fetcher.fetch_day_results(
        '2026/12/28', races=races,
        now=datetime.fromisoformat('2026-12-29T18:00:00+08:00'),
    ))

    assert results_fetcher.fetcher.calls == [1, 2, 3]
