"""Sync official HKJC runner incident notes into the local history database."""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time

import config
from data.stewards_reports import fetch_archive_dates, fetch_report, init_schema, store_report


def _local_dates(conn, start_date=None, end_date=None):
    clauses = ["UPPER(TRIM(COALESCE(venue,''))) IN ('SHA TIN','HAPPY VALLEY','ST','HV')"]
    params = []
    if start_date:
        clauses.append('race_date >= ?')
        params.append(start_date)
    if end_date:
        clauses.append('race_date <= ?')
        params.append(end_date)
    return [row[0] for row in conn.execute(
        'SELECT DISTINCT race_date FROM race_results WHERE '
        + ' AND '.join(clauses) + ' ORDER BY race_date', params
    )]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--date', help='Sync one meeting, YYYY/MM/DD')
    parser.add_argument('--start-date', help='Optional inclusive lower date')
    parser.add_argument('--end-date', help='Optional inclusive upper date')
    parser.add_argument('--delay', type=float, default=0.5,
                        help='Seconds between official report requests (default: 0.5)')
    args = parser.parse_args()

    conn = sqlite3.connect(str(config.DB_PATH), timeout=20)
    try:
        init_schema(conn)
        dates = ([args.date] if args.date else
                 _local_dates(conn, args.start_date, args.end_date))
        if not dates:
            print('No local HK race dates found.')
            return 0

        try:
            available = fetch_archive_dates(dates[-1])
        except Exception as exc:
            print(f'Could not read HKJC report archive: {exc}', file=sys.stderr)
            return 1

        stored = skipped = failed = 0
        for race_date in dates:
            if race_date not in available:
                skipped += 1
                continue
            try:
                rows = fetch_report(race_date)
                if rows is None:
                    skipped += 1
                elif rows:
                    stored += store_report(conn, race_date, rows)
                else:
                    skipped += 1
            except Exception as exc:
                failed += 1
                print(f'{race_date}: fetch failed: {exc}', file=sys.stderr)
            if args.delay > 0:
                time.sleep(args.delay)
        print(f'Stewards reports: {stored} runner rows stored; '
              f'{skipped} unavailable/empty dates; {failed} fetch failures.')
        return 1 if failed else 0
    finally:
        conn.close()


if __name__ == '__main__':
    raise SystemExit(main())
