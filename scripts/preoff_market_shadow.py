"""Capture and evaluate pre-off odds movement without changing live decisions.

Each monitor refresh records every runner and the contemporaneous ticket. The
report is descriptive: it scores only completed starters and uses scheduled
post as the closing cutoff, not an exchange-confirmed off timestamp.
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

HKT = ZoneInfo('Asia/Hong_Kong')
TIME_WINDOWS = (
    ('30m+', 1800, float('inf')),
    ('15-30m', 900, 1800),
    ('8-15m', 480, 900),
    ('5-8m', 300, 480),
    ('1-5m', 60, 300),
    ('0-1m', 0, 60),
)


def _parse_time(value: str | datetime | None) -> datetime | None:
    if isinstance(value, datetime):
        parsed = value
    else:
        try:
            parsed = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
        except (TypeError, ValueError):
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=HKT)
    return parsed.astimezone(HKT)


def _time_window(seconds_to_post: float) -> str | None:
    for label, lower, upper in TIME_WINDOWS:
        if lower < seconds_to_post <= upper:
            return label
    return None


def _movement_bucket(move_pct: float | None) -> str:
    if move_pct is None:
        return 'no_prior_quote'
    if move_pct <= -10:
        return 'drift_10%+'
    if move_pct <= -5:
        return 'drift_5-10%'
    if move_pct < 5:
        return 'flat_+/-5%'
    if move_pct < 10:
        return 'steam_5-10%'
    if move_pct < 20:
        return 'steam_10-20%'
    return 'steam_20%+'


def record_snapshot(race: dict, race_date: str, scheduled_post_at: datetime,
                    odds_db: Path = config.ODDS_DB_PATH,
                    refresh_started_at: datetime | None = None) -> bool:
    """Persist one verified pre-post model/ticket snapshot and all runners."""
    captured_at = _parse_time(race.get('odds_snapshot_at'))
    post_at = _parse_time(scheduled_post_at)
    refresh_started = _parse_time(refresh_started_at)
    if (not captured_at or not post_at or captured_at >= post_at
            or race.get('odds_snapshot_source') != 'generator_before_scheduled_post'):
        return False
    if refresh_started and captured_at.timestamp() < refresh_started.timestamp() - 2:
        return False

    race_number = int(race.get('race_number') or 0)
    horses = [h for h in race.get('horses') or [] if int(h.get('number') or 0) > 0]
    if race_number <= 0 or not horses:
        return False

    conn = sqlite3.connect(str(odds_db), timeout=10)
    try:
        conn.execute('''CREATE TABLE IF NOT EXISTS preoff_shadow_snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            race_date TEXT NOT NULL,
            race_number INTEGER NOT NULL,
            captured_at TEXT NOT NULL,
            scheduled_post_at TEXT NOT NULL,
            seconds_to_post REAL NOT NULL,
            ticket_json TEXT NOT NULL,
            UNIQUE(race_date, race_number, captured_at)
        )''')
        conn.execute('''CREATE TABLE IF NOT EXISTS preoff_shadow_runners (
            snapshot_id INTEGER NOT NULL REFERENCES preoff_shadow_snapshots(id),
            horse_number INTEGER NOT NULL,
            horse_name TEXT,
            win_odds REAL,
            place_odds REAL,
            predicted_rank INTEGER,
            pure_prob REAL,
            calibrated_prob REAL,
            previous_win_odds REAL,
            move_pct REAL,
            PRIMARY KEY(snapshot_id, horse_number)
        )''')
        cur = conn.execute('''INSERT OR IGNORE INTO preoff_shadow_snapshots
            (race_date, race_number, captured_at, scheduled_post_at,
             seconds_to_post, ticket_json)
            VALUES (?, ?, ?, ?, ?, ?)''', (
                race_date, race_number, captured_at.isoformat(timespec='seconds'),
                post_at.isoformat(timespec='seconds'),
                (post_at - captured_at).total_seconds(),
                json.dumps(race.get('bet_ticket') or {}, sort_keys=True),
            ))
        if cur.rowcount == 0:
            return False
        snapshot_id = cur.lastrowid
        runner_rows = []
        for horse in horses:
            number = int(horse['number'])
            prev = conn.execute('''SELECT r.win_odds
                FROM preoff_shadow_runners r
                JOIN preoff_shadow_snapshots s ON s.id=r.snapshot_id
                WHERE s.race_date=? AND s.race_number=? AND r.horse_number=?
                  AND s.captured_at < ?
                ORDER BY s.captured_at DESC LIMIT 1''', (
                    race_date, race_number, number,
                    captured_at.isoformat(timespec='seconds'),
                )).fetchone()
            previous_odds = float(prev[0] or 0) if prev else None
            try:
                odds = float(horse.get('win_odds') or 0)
            except (TypeError, ValueError):
                odds = 0.0
            move_pct = ((previous_odds - odds) / previous_odds * 100
                        if previous_odds and odds > 0 else None)
            runner_rows.append((
                snapshot_id, number, horse.get('name'), odds,
                float(horse.get('place_odds') or 0),
                int(horse.get('rank') or 0),
                float(horse.get('pure_prob') or 0),
                float(horse.get('calibrated_prob') or 0),
                previous_odds, move_pct,
            ))
        conn.executemany('''INSERT INTO preoff_shadow_runners
            (snapshot_id, horse_number, horse_name, win_odds, place_odds,
             predicted_rank, pure_prob, calibrated_prob, previous_win_odds, move_pct)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''', runner_rows)
        conn.commit()
        return True
    finally:
        conn.close()


def record_card(races: list[dict], race_date: str,
                odds_db: Path = config.ODDS_DB_PATH) -> int:
    """Record eligible races from a one-shot prediction refresh."""
    recorded = 0
    for race in races:
        try:
            post_at = datetime.strptime(
                f"{race_date} {race.get('time')}", '%Y/%m/%d %H:%M',
            ).replace(tzinfo=HKT)
            recorded += record_snapshot(race, race_date, post_at, odds_db)
        except (TypeError, ValueError):
            continue
    return recorded


def _read_rows(race_db: Path, odds_db: Path, race_date: str | None):
    race_conn = sqlite3.connect(f'file:{Path(race_db).resolve()}?mode=ro', uri=True)
    odds_conn = sqlite3.connect(f'file:{Path(odds_db).resolve()}?mode=ro', uri=True)
    race_conn.row_factory = sqlite3.Row
    odds_conn.row_factory = sqlite3.Row
    try:
        params = (race_date,) if race_date else ()
        where = 'WHERE s.race_date=?' if race_date else ''
        has_shadow = odds_conn.execute("SELECT 1 FROM sqlite_master "
                                       "WHERE type='table' AND name='preoff_shadow_snapshots'").fetchone()
        snapshots = (odds_conn.execute(f'''SELECT s.*, r.*
                FROM preoff_shadow_snapshots s
                JOIN preoff_shadow_runners r ON r.snapshot_id=s.id
                {where}
                ORDER BY s.race_date, s.race_number, s.captured_at''', params).fetchall()
                     if has_shadow else [])
        result_rows = race_conn.execute('''SELECT race_date, race_number,
            horse_number, horse_name, actual_position
            FROM prediction_log WHERE results_filled=1 AND actual_position>0''').fetchall()
        outcomes = {(r['race_date'], r['race_number'], str(r['horse_number'])): dict(r)
                    for r in result_rows if r['horse_number'] is not None}
        enriched = []
        for row in snapshots:
            item = dict(row)
            outcome = outcomes.get((item['race_date'], item['race_number'],
                                    str(item['horse_number'])))
            if outcome is None:
                continue
            item['actual_position'] = int(outcome['actual_position'])
            close = odds_conn.execute('''SELECT r.win_odds
                FROM preoff_shadow_snapshots s
                JOIN preoff_shadow_runners r ON r.snapshot_id=s.id
                WHERE s.race_date=? AND s.race_number=? AND r.horse_number=?
                  AND s.captured_at<=? AND r.win_odds>0
                ORDER BY s.captured_at DESC LIMIT 1''', (
                    item['race_date'], item['race_number'], item['horse_number'],
                    item['scheduled_post_at'],
                )).fetchone()
            current, closing = float(item['win_odds'] or 0), float(close[0] or 0) if close else 0
            item['clv_pp'] = (100 * (1 / closing - 1 / current)
                              if current > 0 and closing > 0 else None)
            item['time_window'] = _time_window(float(item['seconds_to_post']))
            item['movement_bucket'] = _movement_bucket(item['move_pct'])
            enriched.append(item)
        odds_conn.close()
        return race_conn, enriched
    except Exception:
        race_conn.close()
        odds_conn.close()
        raise


def _latest_per_race_window(rows: list[dict]) -> list[dict]:
    chosen = {}
    for row in rows:
        window = row['time_window']
        if not window:
            continue
        key = (row['race_date'], row['race_number'], window)
        if key not in chosen or row['captured_at'] > chosen[key]['captured_at']:
            chosen[key] = row
    ids = {(row['id'], row['time_window']) for row in chosen.values()}
    return [row for row in rows if (row['id'], row['time_window']) in ids]


def _runner_metrics(rows: list[dict]) -> dict:
    if not rows:
        return {'runner_observations': 0, 'races': 0}
    n = len(rows)
    valid_clv = [r['clv_pp'] for r in rows if r['clv_pp'] is not None]
    return {
        'runner_observations': n,
        'races': len({(r['race_date'], r['race_number']) for r in rows}),
        'mean_seconds_to_post': sum(r['seconds_to_post'] for r in rows) / n,
        'winner_hit_rate': sum(r['actual_position'] == 1 for r in rows) / n,
        'top3_rate': sum(r['actual_position'] <= 3 for r in rows) / n,
        'top4_rate': sum(r['actual_position'] <= 4 for r in rows) / n,
        'mean_predicted_rank': sum(r['predicted_rank'] or 99 for r in rows) / n,
        'mean_calibrated_prob': sum(r['calibrated_prob'] or 0 for r in rows) / n,
        'mean_clv_probability_points': sum(valid_clv) / len(valid_clv) if valid_clv else None,
        'clv_observations': len(valid_clv),
    }


def _top4_capture(rows: list[dict], key_fn) -> float | None:
    by_race = defaultdict(list)
    for row in rows:
        by_race[(row['race_date'], row['race_number'], row['id'])].append(row)
    hits = races = 0
    for runners in by_race.values():
        if len(runners) < 4:
            continue
        selected = sorted(runners, key=key_fn)[:4]
        hits += sum(h['actual_position'] <= 4 for h in selected)
        races += 1
    return hits / (races * 4) if races else None


def _ticket_result(ticket: dict, race: dict, conn, race_date: str) -> tuple[float, float] | None:
    from scripts.stake_ab import _pnl, _score_bet_from_ticket

    total_stake = total_pnl = 0.0
    for bet in ticket.get('bets') or []:
        if bet.get('paper'):
            continue
        stake = float(bet.get('amount') or 0)
        combos = int(bet.get('combos') or 0)
        if stake <= 0 or combos <= 0:
            continue
        hit, dividend = _score_bet_from_ticket(bet, race, conn, race_date)
        if hit and dividend <= 0:
            return None
        total_stake += stake
        total_pnl += _pnl(stake, combos, hit, dividend)
    return (total_stake, total_pnl) if total_stake else (0.0, 0.0)


def evaluate(race_db: Path = config.DB_PATH, odds_db: Path = config.ODDS_DB_PATH,
             race_date: str | None = None) -> dict:
    race_conn, rows = _read_rows(Path(race_db), Path(odds_db), race_date)
    try:
        samples = _latest_per_race_window(rows)
        by_window = {}
        for label, _, _ in TIME_WINDOWS:
            group = [r for r in samples if r['time_window'] == label]
            if not group:
                continue
            by_window[label] = {
                **_runner_metrics(group),
                'model_top4_capture': _top4_capture(
                    group, lambda h: (h['predicted_rank'] or 99, h['horse_number'])),
                'model_probability_top4_capture': _top4_capture(
                    group, lambda h: (-(h['calibrated_prob'] or 0), h['horse_number'])),
                'market_top4_capture': _top4_capture(
                    group, lambda h: (h['win_odds'] or float('inf'), h['horse_number'])),
                'movement_top4_capture': _top4_capture(
                    group, lambda h: (-(h['move_pct'] if h['move_pct'] is not None else -999),
                                     h['horse_number'])),
            }

        by_movement = {}
        by_time_and_movement = {}
        movement_labels = ('no_prior_quote', 'drift_10%+', 'drift_5-10%',
                           'flat_+/-5%', 'steam_5-10%', 'steam_10-20%', 'steam_20%+')
        for label in movement_labels:
            group = [r for r in samples if r['movement_bucket'] == label]
            if group:
                by_movement[label] = _runner_metrics(group)
        for window, _, _ in TIME_WINDOWS:
            for movement in movement_labels:
                group = [r for r in samples if r['time_window'] == window
                         and r['movement_bucket'] == movement]
                if group:
                    by_time_and_movement[f'{window}|{movement}'] = _runner_metrics(group)

        ticket_groups = {
            'time': defaultdict(lambda: {'stake': 0.0, 'pnl': 0.0,
                                         'tickets_scored': 0, 'unpriced_hits': 0}),
            'movement': defaultdict(lambda: {'stake': 0.0, 'pnl': 0.0,
                                             'tickets_scored': 0, 'unpriced_hits': 0}),
            'time_movement': defaultdict(lambda: {'stake': 0.0, 'pnl': 0.0,
                                                  'tickets_scored': 0, 'unpriced_hits': 0}),
        }
        seen_tickets = set()
        for row in samples:
            key = (row['id'], row['time_window'])
            if key in seen_tickets:
                continue
            seen_tickets.add(key)
            ticket = json.loads(row['ticket_json'] or '{}')
            race_horses = [
                {'number': h['horse_number'], 'name': h.get('horse_name') or '',
                 'actual_position': h['actual_position']}
                for h in rows if h['race_date'] == row['race_date']
                and h['race_number'] == row['race_number'] and h['id'] == row['id']
            ]
            scored = _ticket_result(ticket, {'race_number': row['race_number'],
                                              'horses': race_horses},
                                    race_conn, row['race_date'])
            moves_by_number = {h['horse_number']: h['move_pct'] for h in rows
                               if h['race_date'] == row['race_date']
                               and h['race_number'] == row['race_number']
                               and h['id'] == row['id']}
            ticket_numbers = [int(leg['number'])
                              for bet in ticket.get('bets') or [] if not bet.get('paper')
                              for leg in bet.get('legs') or []
                              if leg.get('number') is not None]
            ticket_moves = [moves_by_number[n] for n in ticket_numbers
                            if moves_by_number.get(n) is not None]
            ticket_move = (sum(ticket_moves) / len(ticket_moves)
                           if ticket_moves else None)
            groups = (
                ticket_groups['time'][row['time_window']],
                ticket_groups['movement'][_movement_bucket(ticket_move)],
                ticket_groups['time_movement'][
                    f"{row['time_window']}|{_movement_bucket(ticket_move)}"],
            )
            if scored is None:
                for group in groups:
                    group['unpriced_hits'] += 1
                continue
            stake, pnl = scored
            if stake <= 0:
                continue
            for group in groups:
                group['stake'] += stake
                group['pnl'] += pnl
                group['tickets_scored'] += 1

        def summarize_ticket_groups(groups):
            summary = {}
            for label, values in groups.items():
                summary[label] = {
                    **values,
                    'return': values['stake'] + values['pnl'],
                    'roi': values['pnl'] / values['stake'] if values['stake'] else None,
                }
            return summary

        return {
            'eligible_runner_observations': len(rows),
            'evaluated_race_window_samples': len({(r['race_date'], r['race_number'],
                                                    r['time_window']) for r in samples}),
            'by_time_to_post': by_window,
            'by_odds_movement': by_movement,
            'by_time_and_movement': by_time_and_movement,
            'as_of_ticket_roi_by_time_window': summarize_ticket_groups(ticket_groups['time']),
            'as_of_ticket_roi_by_movement_size': summarize_ticket_groups(ticket_groups['movement']),
            'as_of_ticket_roi_by_time_and_movement': summarize_ticket_groups(
                ticket_groups['time_movement']),
            'interpretation': (
                'Shadow only. Each race contributes its latest snapshot per time window; '
                'runner hit rates include all finish-positioned starters, including losers. '
                'Ticket ROI scores the then-current ticket as if frozen at that snapshot, '
                'not a confirmed placed wager. CLV compares quoted win-odds implied '
                'probability with the last recorded pre-scheduled-post quote.'
            ),
        }
    finally:
        race_conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', action='store_true', help='Evaluate captured snapshots after results land')
    parser.add_argument('--date', help='Optional race date YYYY/MM/DD')
    parser.add_argument('--race-db', type=Path, default=config.DB_PATH)
    parser.add_argument('--odds-db', type=Path, default=config.ODDS_DB_PATH)
    args = parser.parse_args()
    if not args.report:
        parser.error('use --report to evaluate stored shadow snapshots')
    print(json.dumps(evaluate(args.race_db, args.odds_db, args.date), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
