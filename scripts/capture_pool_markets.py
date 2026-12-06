"""Capture append-only HKJC pool observations for future, unresolved races."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import logging
from pathlib import Path
from zoneinfo import ZoneInfo

from core.fetcher import HKJCApiClient
from data.odds_tracker import OddsDatabase

logger = logging.getLogger(__name__)
HKT = ZoneInfo('Asia/Hong_Kong')
POOL_TYPES = ['WIN', 'PLA', 'QIN', 'QPL', 'TRI', 'FF']


def _scheduled_off(race_date: str, race: dict):
    raw_time = race.get('time')
    if not isinstance(raw_time, str) or not raw_time.strip():
        return None
    race_day = None
    for fmt in ('%Y/%m/%d', '%Y-%m-%d'):
        try:
            race_day = datetime.strptime(race_date, fmt).date()
            break
        except ValueError:
            pass
    if race_day is None:
        return None
    parsed = None
    for fmt in ('%H:%M', '%I:%M %p'):
        try:
            parsed = datetime.strptime(raw_time.strip(), fmt).time()
            break
        except ValueError:
            pass
    if parsed is None:
        return None
    return datetime.combine(race_day, parsed, tzinfo=HKT)


def _has_results(race: dict) -> bool:
    if race.get('results_available'):
        return True
    for horse in race.get('horses') or []:
        for key in ('actual_position', 'finish_position'):
            value = horse.get(key)
            if value is not None and str(value).strip():
                return True
    return False


def _venue_code(venue: str) -> str | None:
    normalized = str(venue or '').strip().casefold()
    if normalized in {'st', 'sha tin'}:
        return 'ST'
    if normalized in {'hv', 'happy valley'}:
        return 'HV'
    return None


def _response_pools(payload: dict) -> list[dict]:
    data = payload.get('data')
    if not isinstance(data, dict) or not isinstance(data.get('raceMeetings'), list):
        raise ValueError('Malformed HKJC pool response: missing raceMeetings list')
    pools = []
    for meeting in data['raceMeetings']:
        if not isinstance(meeting, dict) or 'pmPools' not in meeting:
            raise ValueError('Malformed HKJC pool response: invalid meeting pools')
        meeting_pools = meeting['pmPools']
        if meeting_pools is None:
            continue
        if not isinstance(meeting_pools, list):
            raise ValueError('Malformed HKJC pool response: pmPools is not a list')
        pools.extend(pool for pool in meeting_pools if isinstance(pool, dict))
    return pools


def capture_future_race_pools(
    races: list[dict], race_date: str, api, odds_db, now: datetime | None = None,
) -> dict:
    """Record available pool observations; unknown/off/results races fail closed."""
    report = {'eligible_races': 0, 'captured_races': 0, 'pool_snapshots': 0,
              'skipped_races': 0, 'failed_races': 0, 'empty_pool_races': 0}

    for race in races:
        current = now or datetime.now(HKT)
        if current.tzinfo is None:
            current = current.replace(tzinfo=HKT)
        current = current.astimezone(HKT)
        off_time = _scheduled_off(race_date, race)
        venue = _venue_code(race.get('venue'))
        if (off_time is None or off_time <= current or _has_results(race)
                or venue is None):
            report['skipped_races'] += 1
            continue
        report['eligible_races'] += 1
        try:
            payload = api.fetch_pool_odds_json(
                race_date, int(race['race_number']), venue, POOL_TYPES,
            )
            if not isinstance(payload, dict):
                report['failed_races'] += 1
                continue
            pools = _response_pools(payload)
            fetched = now or datetime.now(HKT)
            if fetched.tzinfo is None:
                fetched = fetched.replace(tzinfo=HKT)
            fetched = fetched.astimezone(HKT)
            if off_time <= fetched:
                report['skipped_races'] += 1
                continue
            count = odds_db.record_pool_snapshot(
                race_date, int(race['race_number']), venue,
                fetched.isoformat(timespec='seconds'), pools,
            )
            report['pool_snapshots'] += count
            if count:
                report['captured_races'] += 1
            else:
                report['empty_pool_races'] += 1
        except Exception:
            report['failed_races'] += 1
            logger.exception('Pool-market capture failed for R%s', race.get('race_number'))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('race_date', help='Meeting date (YYYY/MM/DD)')
    args = parser.parse_args()
    compact = args.race_date.replace('/', '').replace('-', '')
    path = Path(__file__).resolve().parent.parent / 'results' / f'race_data_{compact}.json'
    with path.open() as stream:
        races = json.load(stream)
    if not isinstance(races, list):
        raise ValueError(f'Race card must be a JSON list: {path}')
    report = capture_future_race_pools(races, args.race_date,
                                       HKJCApiClient(), OddsDatabase())
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report['failed_races'] == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
