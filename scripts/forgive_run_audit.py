"""Descriptive audit: do official trouble notes precede a better next run?

This is a research report, not a causal estimate or betting rule. It compares
poor finishes with tagged incidents against poor finishes with no tagged note,
using only meetings covered by the official report archive.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import config
from data.stewards_reports import incident_flags


def audit(conn: sqlite3.Connection, start_date: str | None = None) -> dict:
    query = '''
        SELECT rr.race_date, rr.race_number, rr.horse_name,
               rr.finish_position, rr.margin, ir.incident_text,
               (SELECT nx.finish_position FROM race_results nx
                WHERE UPPER(nx.horse_name)=UPPER(rr.horse_name)
                  AND nx.race_date>rr.race_date
                  AND UPPER(TRIM(COALESCE(nx.venue,''))) IN
                      ('SHA TIN','HAPPY VALLEY','ST','HV')
                  AND nx.finish_position>0
                ORDER BY nx.race_date,nx.race_number LIMIT 1) AS next_finish
        FROM race_results rr
        JOIN race_incident_reports ir
          ON ir.race_date=rr.race_date AND ir.race_number=rr.race_number
         AND ir.horse_number=rr.horse_number
        WHERE rr.finish_position>4
          AND UPPER(TRIM(COALESCE(rr.venue,''))) IN ('SHA TIN','HAPPY VALLEY','ST','HV')
    '''
    params = ()
    if start_date:
        query += ' AND rr.race_date>=?'
        params = (start_date,)
    rows = conn.execute(query, params).fetchall()
    groups = {'official_trouble_note': [], 'no_tagged_trouble_note': []}
    by_horse = {}
    flagged_counts = {}
    for row in rows:
        if not row['next_finish']:
            continue
        flags = incident_flags(row['incident_text'])
        trouble = bool(set(flags) & {'TRAFFIC', 'WIDE_TRIP', 'START'})
        key = 'official_trouble_note' if trouble else 'no_tagged_trouble_note'
        groups[key].append(int(row['next_finish']))
        horse_groups = by_horse.setdefault(
            row['horse_name'].upper(), {'official_trouble_note': [],
                                        'no_tagged_trouble_note': []}
        )
        horse_groups[key].append(int(row['next_finish']))
        for flag in flags:
            flagged_counts[flag] = flagged_counts.get(flag, 0) + 1

    def summarize(finishes):
        n = len(finishes)
        return {
            'n': n,
            'next_start_top4_rate': sum(pos <= 4 for pos in finishes) / n if n else None,
            'next_start_win_rate': sum(pos == 1 for pos in finishes) / n if n else None,
        }

    paired_deltas = []
    paired_case_runs = paired_control_runs = 0
    for horse_groups in by_horse.values():
        cases = horse_groups['official_trouble_note']
        controls = horse_groups['no_tagged_trouble_note']
        if cases and controls:
            paired_deltas.append(
                sum(pos <= 4 for pos in cases) / len(cases)
                - sum(pos <= 4 for pos in controls) / len(controls)
            )
            paired_case_runs += len(cases)
            paired_control_runs += len(controls)

    return {
        'official_report_rows_with_next_start': sum(map(len, groups.values())),
        'poor_finish_with_official_trouble_note': summarize(groups['official_trouble_note']),
        'poor_finish_without_tagged_trouble_note': summarize(groups['no_tagged_trouble_note']),
        'same_horse_comparison': {
            'horses_with_both_types': len(paired_deltas),
            'case_runs': paired_case_runs,
            'control_runs': paired_control_runs,
            'mean_per_horse_top4_rate_difference': (
                sum(paired_deltas) / len(paired_deltas) if paired_deltas else None
            ),
        },
        'incident_flag_counts': flagged_counts,
        'interpretation': 'descriptive, unmatched cohorts; not causal or ROI evidence',
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start-date', help='Optional inclusive YYYY/MM/DD lower bound')
    parser.add_argument('--database', type=Path, default=config.DB_PATH)
    args = parser.parse_args()
    conn = sqlite3.connect(f'file:{args.database.resolve()}?mode=ro', uri=True)
    conn.row_factory = sqlite3.Row
    try:
        print(json.dumps(audit(conn, args.start_date), indent=2))
    finally:
        conn.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
