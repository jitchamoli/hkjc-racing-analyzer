"""Read-only shadow diagnostic for pre-ticket runner-odds movement.

Only tickets captured before scheduled post time are eligible; this is not an
exchange-confirmed actual-off timestamp. The report compares the current
model's top-four set with a movement-only top-four set. It never changes
predictions or bet tickets.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import sqlite3
from zoneinfo import ZoneInfo

import config


def _parse_time(value: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=ZoneInfo('Asia/Hong_Kong'))
    return parsed.astimezone(ZoneInfo('Asia/Hong_Kong'))


def _score_race(predictions: list[dict], snapshots: list[dict], cutoff: str) -> dict | None:
    """Score two four-horse sets using only runner quotes at/before cutoff."""
    cutoff_at = _parse_time(cutoff)
    if cutoff_at is None:
        return None
    history = defaultdict(list)
    for row in snapshots:
        seen_at = _parse_time(row.get('timestamp'))
        try:
            number = int(row.get('horse_number') or 0)
            odds = float(row.get('win_odds') or 0)
        except (TypeError, ValueError):
            continue
        if number > 0 and odds > 0 and seen_at and seen_at <= cutoff_at:
            history[number].append((seen_at, odds))

    candidates = []
    for horse in predictions:
        try:
            number = int(horse.get('horse_number') or 0)
            rank = int(horse.get('predicted_rank') or 0)
            finish = int(horse.get('actual_position') or 0)
        except (TypeError, ValueError):
            continue
        quotes = sorted(history.get(number, []))
        if number <= 0 or rank <= 0 or finish <= 0 or len({q[0] for q in quotes}) < 2:
            continue
        opening_odds, latest_odds = quotes[0][1], quotes[-1][1]
        candidates.append({
            'number': number,
            'rank': rank,
            'finish': finish,
            'movement': opening_odds / latest_odds,
        })
    valid_predictions = [h for h in predictions
                         if int(h.get('horse_number') or 0) > 0
                         and int(h.get('predicted_rank') or 0) > 0
                         and int(h.get('actual_position') or 0) > 0]
    if len(candidates) < 4 or len(candidates) != len(valid_predictions):
        return None

    model_set = sorted(candidates, key=lambda h: (h['rank'], h['number']))[:4]
    movement_set = sorted(
        candidates, key=lambda h: (-h['movement'], h['rank'], h['number'])
    )[:4]
    return {
        'model_hits': sum(h['finish'] <= 4 for h in model_set),
        'movement_hits': sum(h['finish'] <= 4 for h in movement_set),
        'runners': len(candidates),
    }


def evaluate(race_db: Path, odds_db: Path, race_date: str | None = None) -> dict:
    race_conn = sqlite3.connect(f'file:{race_db.resolve()}?mode=ro', uri=True)
    odds_conn = sqlite3.connect(f'file:{odds_db.resolve()}?mode=ro', uri=True)
    race_conn.row_factory = sqlite3.Row
    odds_conn.row_factory = sqlite3.Row
    try:
        query = "SELECT race_date, race_number, ticket_json FROM race_bet_ticket"
        params = ()
        if race_date:
            query += " WHERE race_date=?"
            params = (race_date,)
        tickets = race_conn.execute(query, params).fetchall()
        scored = []
        excluded = defaultdict(int)
        for ticket_row in tickets:
            try:
                ticket = json.loads(ticket_row['ticket_json'])
            except (TypeError, json.JSONDecodeError):
                excluded['invalid_ticket'] += 1
                continue
            if ticket.get('odds_snapshot_source') != 'generator_before_scheduled_post':
                excluded['unverified_or_retained_snapshot'] += 1
                continue
            cutoff = ticket.get('odds_snapshot_at')
            if not cutoff:
                excluded['missing_snapshot_time'] += 1
                continue
            key = (ticket_row['race_date'], ticket_row['race_number'])
            predictions = race_conn.execute(
                "SELECT horse_number,predicted_rank,actual_position FROM prediction_log "
                "WHERE race_date=? AND race_number=? AND results_filled=1",
                key,
            ).fetchall()
            snapshots = odds_conn.execute(
                "SELECT horse_number,win_odds,timestamp FROM odds_snapshots "
                "WHERE race_date=? AND race_number=?",
                key,
            ).fetchall()
            result = _score_race([dict(row) for row in predictions],
                                 [dict(row) for row in snapshots], cutoff)
            if result is not None:
                scored.append(result)
            else:
                excluded['prediction_or_runner_snapshot_misaligned'] += 1
    finally:
        race_conn.close()
        odds_conn.close()

    n = len(scored)
    model_hits = sum(row['model_hits'] for row in scored)
    movement_hits = sum(row['movement_hits'] for row in scored)
    denominator = n * 4
    return {
        'eligible_races': n,
        'runner_observations': sum(row['runners'] for row in scored),
        'model_top4_set_capture': model_hits / denominator if denominator else None,
        'movement_only_top4_set_capture': movement_hits / denominator if denominator else None,
        'model_top4_hits': model_hits,
        'movement_only_top4_hits': movement_hits,
        'capture_denominator': denominator,
        'excluded_races': dict(sorted(excluded.items())),
        'interpretation': 'descriptive shadow only; no thresholds or model changes',
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--date', help='Optional race date YYYY/MM/DD')
    parser.add_argument('--race-db', type=Path, default=config.DB_PATH)
    parser.add_argument('--odds-db', type=Path, default=config.ODDS_DB_PATH)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.race_db, args.odds_db, args.date), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
