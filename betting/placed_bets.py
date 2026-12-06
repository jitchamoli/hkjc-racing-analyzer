"""Append-only storage for user-confirmed bets, separate from recommendations."""
from __future__ import annotations

import json
import math
import re
import sqlite3
from datetime import datetime
from zoneinfo import ZoneInfo
from typing import Any


def init_schema(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS placed_bet_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            race_date TEXT NOT NULL,
            race_number INTEGER NOT NULL,
            request_id TEXT NOT NULL UNIQUE,
            supersedes_id INTEGER UNIQUE REFERENCES placed_bet_log(id),
            placed_at TEXT NOT NULL,
            odds_snapshot_at TEXT NOT NULL,
            odds_snapshot_json TEXT NOT NULL,
            ticket_json TEXT NOT NULL,
            actual_total_stake REAL NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_placed_bet_date
        ON placed_bet_log(race_date, race_number)
    """)
    conn.commit()


def _validate_timestamp(value: str, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be an ISO-8601 timestamp with timezone")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{field} must be an ISO-8601 timestamp with timezone") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field} must include a timezone offset")
    return value


def normalize_legacy_hkt_timestamp(value: str) -> str:
    """Treat pre-timezone ticket timestamps as HKT, their historical local zone."""
    if not isinstance(value, str):
        raise ValueError("odds_snapshot_at must be a timestamp")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("odds_snapshot_at must be a valid timestamp") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=ZoneInfo('Asia/Hong_Kong'))
    return parsed.isoformat(timespec='seconds')


def _normalize_bets(bets: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], float]:
    if not isinstance(bets, list):
        raise ValueError("bets must be a list")
    normalized = []
    total = 0.0
    for bet in bets:
        if not isinstance(bet, dict) or bet.get('paper'):
            raise ValueError("only non-paper placed bet lines can be recorded")
        label, pool = bet.get('label'), bet.get('pool')
        if not isinstance(label, str) or not label.strip():
            raise ValueError("each placed bet requires a label")
        if pool not in {'WIN', 'PLACE', 'QUINELLA', 'QIN PLACE', 'TRIO', 'FIRST 4'}:
            raise ValueError(f"unsupported placed bet pool: {pool!r}")
        try:
            raw_combos = bet.get('combos')
            combos = int(raw_combos)
            stake = float(bet.get('actual_stake'))
        except (TypeError, ValueError) as exc:
            raise ValueError("combos and actual_stake must be numeric") from exc
        if isinstance(raw_combos, bool) or combos != raw_combos:
            raise ValueError("combos must be a whole number")
        legs = bet.get('legs')
        if combos < 1 or not isinstance(legs, list) or not legs:
            raise ValueError("each bet requires positive combos and non-empty legs")
        numbers = []
        for leg in legs:
            number = leg.get('number') if isinstance(leg, dict) else leg
            if isinstance(number, bool) or not isinstance(number, int) or number < 1:
                raise ValueError("bet legs must contain positive horse numbers")
            numbers.append(number)
        if len(numbers) != len(set(numbers)):
            raise ValueError("bet legs cannot contain duplicate horse numbers")
        if not math.isfinite(stake) or stake <= 0:
            raise ValueError("actual_stake must be positive")
        normalized.append({
            'label': label.strip(), 'pool': pool, 'combos': combos,
            'legs': numbers, 'actual_stake': round(stake, 2),
        })
        total += stake
    return normalized, round(total, 2)


def record_placed_bets(
    conn: sqlite3.Connection, *, race_date: str, race_number: int,
    request_id: str, placed_at: str, odds_snapshot_at: str,
    odds_snapshot: dict[str, Any], bets: list[dict[str, Any]],
    supersedes_id: int | None = None,
) -> int:
    """Append a placed-ticket event; corrections supersede, never overwrite."""
    if not isinstance(race_date, str) or not re.fullmatch(r'\d{4}/\d{2}/\d{2}', race_date):
        raise ValueError("race_date must use YYYY/MM/DD")
    try:
        datetime.strptime(race_date, '%Y/%m/%d')
    except ValueError as exc:
        raise ValueError("race_date must be a real calendar date") from exc
    if not isinstance(race_number, int) or not 1 <= race_number <= 20:
        raise ValueError("race_number must be between 1 and 20")
    if not isinstance(request_id, str) or not request_id.strip() or len(request_id) > 100:
        raise ValueError("request_id is required and must be at most 100 characters")
    placed_at = _validate_timestamp(placed_at, 'placed_at')
    odds_snapshot_at = _validate_timestamp(odds_snapshot_at, 'odds_snapshot_at')
    if datetime.fromisoformat(odds_snapshot_at) > datetime.fromisoformat(placed_at):
        raise ValueError("odds_snapshot_at cannot be later than placed_at")
    if not isinstance(odds_snapshot, dict):
        raise ValueError("odds_snapshot must be an object")
    request_id = request_id.strip()
    normalized, total = _normalize_bets(bets)
    if not normalized and supersedes_id is None:
        raise ValueError("a placed ticket must contain at least one bet")
    snapshot_json = json.dumps(odds_snapshot, sort_keys=True, allow_nan=False)
    ticket_json = json.dumps(normalized, sort_keys=True, allow_nan=False)

    existing = conn.execute(
        "SELECT id, race_date, race_number, supersedes_id, placed_at, "
        "odds_snapshot_at, odds_snapshot_json, ticket_json FROM placed_bet_log "
        "WHERE request_id=?", (request_id,),
    ).fetchone()
    expected = (race_date, race_number, supersedes_id, placed_at,
                odds_snapshot_at, snapshot_json, ticket_json)
    if existing:
        actual = tuple(existing[k] for k in (
            'race_date', 'race_number', 'supersedes_id', 'placed_at',
            'odds_snapshot_at', 'odds_snapshot_json', 'ticket_json'))
        if actual != expected:
            raise ValueError("request_id already exists with different content")
        return int(existing['id'])

    if supersedes_id is not None:
        prior = conn.execute(
            "SELECT race_date, race_number FROM placed_bet_log WHERE id=?",
            (supersedes_id,),
        ).fetchone()
        if not prior or (prior['race_date'], prior['race_number']) != (race_date, race_number):
            raise ValueError("superseded record must belong to the same race")
        if conn.execute(
            "SELECT 1 FROM placed_bet_log WHERE supersedes_id=?", (supersedes_id,)
        ).fetchone():
            raise ValueError("placed-bet record already has a correction")

    cursor = conn.execute("""
        INSERT INTO placed_bet_log (
            race_date, race_number, request_id, supersedes_id, placed_at,
            odds_snapshot_at, odds_snapshot_json, ticket_json, actual_total_stake
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (race_date, race_number, request_id.strip(), supersedes_id, placed_at,
          odds_snapshot_at, snapshot_json, ticket_json, total))
    conn.commit()
    return int(cursor.lastrowid)


def record_selected_frozen_bets(
    conn: sqlite3.Connection, *, race_date: str, race_number: int,
    request_id: str, placed_at: str, odds_snapshot_at: str,
    odds_snapshot: dict[str, Any], selections: list[dict[str, Any]],
    supersedes_id: int | None = None,
) -> int:
    """Record only selected, payable lines from the frozen recommendation ticket."""
    row = conn.execute(
        "SELECT ticket_json FROM race_bet_ticket WHERE race_date=? AND race_number=?",
        (race_date, race_number),
    ).fetchone()
    if not row:
        raise ValueError("no frozen recommendation ticket exists for this race")
    try:
        frozen = json.loads(row['ticket_json'])
    except (json.JSONDecodeError, TypeError, KeyError) as exc:
        raise ValueError("frozen recommendation ticket is invalid") from exc
    if not isinstance(selections, list):
        raise ValueError("selections must be a list")

    bets = []
    seen_indexes = set()
    lines = frozen.get('bets') or []
    for selection in selections:
        if not isinstance(selection, dict):
            raise ValueError("each selection must be an object")
        index = selection.get('ticket_index')
        if not isinstance(index, int) or not 0 <= index < len(lines):
            raise ValueError("ticket_index is outside the frozen ticket")
        if index in seen_indexes:
            raise ValueError("ticket_index cannot be selected twice")
        seen_indexes.add(index)
        line = lines[index]
        if line.get('paper'):
            raise ValueError("paper-only ticket lines cannot be recorded as placed")
        bets.append({
            'label': line.get('label'),
            'pool': line.get('pool'),
            'combos': line.get('combos'),
            'legs': line.get('legs'),
            'actual_stake': selection.get('actual_stake'),
        })
    return record_placed_bets(
        conn, race_date=race_date, race_number=race_number,
        request_id=request_id, placed_at=placed_at,
        odds_snapshot_at=odds_snapshot_at, odds_snapshot=odds_snapshot,
        bets=bets, supersedes_id=supersedes_id,
    )
