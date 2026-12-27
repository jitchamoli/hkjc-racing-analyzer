"""Stop-loss / daily-cap bankroll guard — a stateless discipline layer.

The single biggest gap in the recommendation system (vs. standard bankroll
discipline) was session state: the optimizer sizes each bet from a bankroll
number but never knows how much you've already lost today, so there is no
daily-loss limit and no chase-prevention.

This module recomputes confirmed spend and realised P&L from the active,
user-confirmed `placed_bet_log` records + results on every call. Frozen
`race_bet_ticket` recommendations are used only to estimate planned exposure;
they are not evidence that a bet was placed.

No edge is assumed. With the project's no-demonstrated-edge posture the only
sound staking is small/flat; this guard simply enforces the loss limits and
caps that tip #5 calls for and stops betting once they're hit.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Optional, Tuple

import config


@dataclass
class DailyStatus:
    date: str
    staked: float             # recommended stake estimate, resolved + pending
    placed_staked: float      # confirmed spend from active placed-bet records
    n_placed_bets: int        # confirmed placed-bet lines
    staked_resolved: float    # confirmed stake on races that have results
    returned: float           # returns on confirmed resolved bets
    realized_pnl: float       # returned - confirmed resolved stake
    realized_pnl_pct: float   # realized_pnl / bankroll
    exposure_pct: float       # staked / bankroll
    n_bets: int               # number of bet lines today
    n_resolved_races: int
    bankroll: float
    halted: bool
    halt_reason: str          # "" when not halted

    def banner(self) -> str:
        flag = f"STOP - {self.halt_reason}" if self.halted else "OK"
        if not self.n_placed_bets:
            pnl = "P&L unrecorded"
        elif not self.n_resolved_races:
            pnl = "P&L pending results"
        else:
            pnl = f"P&L ${self.realized_pnl:+.0f} ({self.realized_pnl_pct * 100:+.1f}%)"
        return (f"DAY {self.date}: placed ${self.placed_staked:.0f} "
                f"({self.n_placed_bets} lines) | recommended ${self.staked:.0f} est. "
                f"({self.exposure_pct * 100:.1f}%) | {pnl} | "
                f"{self.n_resolved_races} races resolved | {flag}")


def _open(conn: Optional[sqlite3.Connection]) -> Tuple[sqlite3.Connection, bool]:
    if conn is not None:
        return conn, False
    c = sqlite3.connect(str(config.DB_PATH))
    c.row_factory = sqlite3.Row
    return c, True


def _is_counted_label(label: str) -> bool:
    """Whether a bet line counts toward the guard's stake / P&L.

    Count configured played pools consistently for pending stake and replay.
    WIN/PLACE and legacy QPL banker remain excluded (user decision 2026-10-11).
    """
    lab = (label or "").strip().upper()
    pool = None
    if lab == "STRAIGHT QIN" or lab.startswith("BOX QIN-"):
        pool = 'QUINELLA'
    elif lab == 'STRAIGHT TRIO' or lab.startswith('BOX TRIO-'):
        pool = 'TRIO'
    elif lab == 'F4 SAVER' or lab.startswith('F4 BOX-'):
        pool = 'FIRST 4'
    elif lab == 'QPL BOX-3':
        pool = 'QIN PLACE'
    return pool is not None and pool in config.BANKROLL_COUNTED_POOLS


def _ticket_total_stake(ticket_json: str, counted_only: bool = False) -> Tuple[float, int]:
    """Total $ stake + bet-line count across one ticket.

    Mirrors the stake formula in validate_hk._score_meeting_replay exactly
    (combos x unit_stake, $1 fallback, skip combos<=0 or no usable legs) so the
    pending+resolved total stays consistent with the replay scorer. The replay
    scorer keys legs by number-or-name, so a number-only leg (no name) must still
    count toward exposure — accept a leg with a name OR a number, only drop legs
    that carry neither identifier (audit 2026-06-09 #9). The parity is pinned by
    test_resolved_stake_matches_replay_scorer.

    `counted_only=True` restricts the total to configured played pools.
    This estimates spending from recommendations, not confirmed purchases.
    """
    try:
        ticket = json.loads(ticket_json)
    except (json.JSONDecodeError, TypeError):
        return 0.0, 0
    total = 0.0
    n = 0
    for bet in ticket.get("bets", []) or []:
        if bet.get('paper'):
            continue
        if counted_only and not _is_counted_label(bet.get("label")):
            continue
        combos = int(bet.get("combos", 0) or 0)
        legs = [l for l in (bet.get("legs") or [])
                if l.get("name") or l.get("number") is not None]
        if combos <= 0 or not legs:
            continue
        unit = float(bet.get("unit_stake", 0) or 0) or 1.0
        total += combos * unit
        n += 1
    return total, n


def _counted_replay_totals(replay: Optional[dict]) -> Tuple[float, float, int]:
    """Return counted-pool stake, return, and race count from replay output."""
    if replay is None:
        return 0.0, 0.0, 0

    labels = {
        label: totals for label, totals in replay["labels"].items()
        if _is_counted_label(label)
    }
    staked = sum(totals[0] for totals in labels.values())
    returned = sum(totals[1] for totals in labels.values())
    return staked, returned, replay["_races"]


def _placed_totals(conn: sqlite3.Connection, date: str) -> Tuple[float, int]:
    """Return confirmed configured-pool spend and line count for active records."""
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='placed_bet_log'"
    ).fetchone()
    if not exists:
        return 0.0, 0
    rows = conn.execute(
        "SELECT p.ticket_json FROM placed_bet_log p WHERE p.race_date=? "
        "AND NOT EXISTS (SELECT 1 FROM placed_bet_log n WHERE n.supersedes_id=p.id)",
        (date,),
    ).fetchall()
    total, count = 0.0, 0
    for row in rows:
        try:
            bets = json.loads(row["ticket_json"] if isinstance(row, sqlite3.Row) else row[0])
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(bets, list):
            continue
        for bet in bets:
            if not isinstance(bet, dict) or not _is_counted_label(bet.get("label")):
                continue
            try:
                stake = float(bet.get("actual_stake", 0))
            except (TypeError, ValueError):
                continue
            if stake > 0:
                total += stake
                count += 1
    return total, count


def daily_status(date: str, bankroll: Optional[float] = None,
                 conn: Optional[sqlite3.Connection] = None) -> DailyStatus:
    """Compute the bankroll-guard status for `date` (YYYY/MM/DD)."""
    # Imported lazily — validate_hk pulls in a lot, and this avoids a cycle.
    from scripts.validate_hk import _score_meeting_placed_replay

    bankroll = config.BANKROLL if bankroll is None else bankroll
    c, owned = _open(conn)
    try:
        rows = c.execute(
            "SELECT ticket_json FROM race_bet_ticket WHERE race_date=?", (date,)
        ).fetchall()
        total_staked = 0.0
        n_bets = 0
        for r in rows:
            tj = r["ticket_json"] if isinstance(r, sqlite3.Row) else r[0]
            s, n = _ticket_total_stake(tj, counted_only=True)
            total_staked += s
            n_bets += n

        placed_staked, n_placed_bets = _placed_totals(c, date)
        replay = _score_meeting_placed_replay(c, date)
        staked_resolved, returned, n_resolved = _counted_replay_totals(replay)
    finally:
        if owned:
            c.close()

    realized_pnl = returned - staked_resolved
    loss_cap = bankroll * config.DAILY_LOSS_CAP_PCT
    expo_cap = bankroll * config.DAILY_EXPOSURE_CAP_PCT

    halted, reason = False, ""
    if realized_pnl <= -loss_cap:
        halted, reason = True, f"DAILY LOSS CAP (-{config.DAILY_LOSS_CAP_PCT * 100:.0f}%)"
    elif total_staked >= expo_cap:
        halted, reason = True, f"DAILY EXPOSURE CAP ({config.DAILY_EXPOSURE_CAP_PCT * 100:.0f}%)"

    return DailyStatus(
        date=date,
        staked=total_staked,
        placed_staked=placed_staked,
        n_placed_bets=n_placed_bets,
        staked_resolved=staked_resolved,
        returned=returned,
        realized_pnl=realized_pnl,
        realized_pnl_pct=(realized_pnl / bankroll) if bankroll else 0.0,
        exposure_pct=(total_staked / bankroll) if bankroll else 0.0,
        n_bets=n_bets,
        n_resolved_races=n_resolved,
        bankroll=bankroll,
        halted=halted,
        halt_reason=reason,
    )


def check_new_bet(proposed_stake: float, date: str,
                  bankroll: Optional[float] = None,
                  conn: Optional[sqlite3.Connection] = None) -> Tuple[bool, float, str]:
    """Decide whether a NEW bet of `proposed_stake` may be placed today.

    Returns (allowed, capped_stake, reason):
      - halted day            -> (False, 0.0, "STOP: ...")
      - over per-race cap      -> (True, capped, "capped to N%/race")
      - over remaining expo    -> (True, remaining, "capped to remaining exposure")
                                  or (False, 0.0, "STOP: ...") if nothing left
    """
    bankroll = config.BANKROLL if bankroll is None else bankroll
    st = daily_status(date, bankroll, conn)
    if st.halted:
        return False, 0.0, f"STOP: {st.halt_reason} reached"

    per_race_cap = bankroll * config.MAX_STAKE_PER_RACE_PCT
    expo_cap = bankroll * config.DAILY_EXPOSURE_CAP_PCT
    remaining = expo_cap - st.staked
    if remaining <= 0:
        return False, 0.0, f"STOP: daily exposure cap (${expo_cap:.0f}) reached"

    capped = min(proposed_stake, per_race_cap)
    reason = ""
    if capped < proposed_stake:
        reason = f"capped to {config.MAX_STAKE_PER_RACE_PCT * 100:.0f}%/race (${per_race_cap:.0f})"
    if capped > remaining:
        capped = remaining
        reason = f"capped to remaining daily exposure (${remaining:.0f})"
    return True, round(capped, 1), reason
