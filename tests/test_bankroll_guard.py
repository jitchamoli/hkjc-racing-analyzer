"""Bankroll guard (stop-loss / daily cap) — betting/bankroll_guard.py.

Verifies recommended exposure separately from confirmed placed-bet P&L. The
placed replay scorer is monkeypatched where settlement details are irrelevant;
the scorer has its own prediction_log/dividend tests.
"""
import json
import sqlite3

import scripts.validate_hk as vh
from betting import bankroll_guard as bg


def _bet(combos, unit, names, pool="QUINELLA", label="STRAIGHT QIN"):
    # Default to a QIN-pool bet; exotic-pool tests override pool and label.
    return {"combos": combos, "unit_stake": unit, "pool": pool,
            "label": label, "legs": [{"name": n} for n in names]}


def _ticket(bets):
    return {"bets": bets}


def _db(tickets):
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.execute("CREATE TABLE race_bet_ticket "
              "(race_date TEXT, race_number INTEGER, ticket_json TEXT, logged_at TEXT)")
    c.execute("CREATE TABLE placed_bet_log "
              "(id INTEGER PRIMARY KEY, race_date TEXT, race_number INTEGER, "
              "ticket_json TEXT, actual_total_stake REAL, supersedes_id INTEGER)")
    for rno, tj in tickets:
        c.execute("INSERT INTO race_bet_ticket VALUES (?,?,?,?)",
                  ("2026/06/03", rno, json.dumps(tj), ""))
    c.commit()
    return c


def _record_placed(conn, race_no, bets):
    conn.execute(
        "INSERT INTO placed_bet_log "
        "(race_date,race_number,ticket_json,actual_total_stake) VALUES (?,?,?,?)",
        ("2026/06/03", race_no, json.dumps(bets),
         sum(bet['actual_stake'] for bet in bets)),
    )


# --- pure stake helper ---

def test_ticket_total_stake():
    s, n = bg._ticket_total_stake(json.dumps(_ticket([
        _bet(10, 1.0, ["A", "B", "C"]),   # 10
        _bet(5, 2.0, ["A", "B"]),         # 10
    ])))
    assert s == 20.0 and n == 2


def test_ticket_total_stake_skips_invalid():
    s, n = bg._ticket_total_stake(json.dumps(_ticket([
        {"combos": 0, "legs": [{"name": "A"}]},      # combos<=0 -> skip
        {"combos": 3, "legs": [{"name": None}]},     # no named legs -> skip
    ])))
    assert (s, n) == (0.0, 0)
    assert bg._ticket_total_stake("not json") == (0.0, 0)


def test_ticket_total_stake_counts_number_only_legs():
    # audit 2026-06-09 #9: a leg with a number but no name still counts toward
    # exposure (the replay scorer keys by number-or-name); only legs with neither
    # identifier are dropped.
    s, n = bg._ticket_total_stake(json.dumps(_ticket([
        {"combos": 4, "unit_stake": 1.0, "legs": [{"number": 5}, {"number": 7}]},
    ])))
    assert (s, n) == (4.0, 1)
    # legs with neither name nor number are still skipped
    s2, n2 = bg._ticket_total_stake(json.dumps(_ticket([
        {"combos": 3, "unit_stake": 1.0, "legs": [{"foo": 1}]},
    ])))
    assert (s2, n2) == (0.0, 0)


def test_ticket_total_stake_unit_fallback():
    # missing unit_stake falls back to $1/combo
    s, n = bg._ticket_total_stake(json.dumps(_ticket([
        {"combos": 6, "legs": [{"name": "A"}, {"name": "B"}]},
    ])))
    assert s == 6.0 and n == 1


# --- daily_status ---

def test_not_halted_under_caps(monkeypatch):
    monkeypatch.setattr(vh, "_score_meeting_placed_replay",
                        lambda conn, date: {"_races": 1, "labels": {"STRAIGHT QIN": [12.0, 15.0, 1]}})
    conn = _db([(1, _ticket([_bet(10, 1.0, ["A", "B", "C"])])),
                (2, _ticket([_bet(10, 1.0, ["A", "B", "C"])]))])
    _record_placed(conn, 1, [{"label": "STRAIGHT QIN", "combos": 1,
                              "unit_stake": 12, "legs": [{"number": 1}],
                              "actual_stake": 12}])
    st = bg.daily_status("2026/06/03", bankroll=1000, conn=conn)
    assert st.staked == 20.0  # recommended estimate
    assert st.placed_staked == 12.0
    assert st.realized_pnl == 3.0  # confirmed return $15 - confirmed stake $12
    assert not st.halted


def test_loss_cap_halts(monkeypatch):
    # realised loss 100 on bankroll 1000; loss cap 8% = 80 -> HALT
    monkeypatch.setattr(vh, "_score_meeting_placed_replay",
                        lambda conn, date: {"_races": 3, "labels": {"STRAIGHT QIN": [100.0, 0.0, 0]}})
    conn = _db([(1, _ticket([_bet(100, 1.0, ["A", "B", "C"])]))])
    _record_placed(conn, 1, [{"label": "STRAIGHT QIN", "combos": 100,
                              "unit_stake": 1, "legs": [{"number": 1}],
                              "actual_stake": 100}])
    st = bg.daily_status("2026/06/03", bankroll=1000, conn=conn)
    assert st.halted and "LOSS" in st.halt_reason


def test_exposure_cap_halts(monkeypatch):
    # staked 150 on bankroll 1000; exposure cap 10% = 100 -> HALT (nothing resolved)
    monkeypatch.setattr(vh, "_score_meeting_placed_replay", lambda conn, date: None)
    conn = _db([(1, _ticket([_bet(150, 1.0, ["A", "B", "C"])]))])
    st = bg.daily_status("2026/06/03", bankroll=1000, conn=conn)
    assert st.halted and "EXPOSURE" in st.halt_reason


def test_empty_day(monkeypatch):
    monkeypatch.setattr(vh, "_score_meeting_placed_replay", lambda conn, date: None)
    st = bg.daily_status("2026/06/03", bankroll=1000, conn=_db([]))
    assert st.staked == 0.0 and st.realized_pnl == 0.0 and not st.halted


# --- check_new_bet ---

def test_check_new_bet_caps_per_race(monkeypatch):
    monkeypatch.setattr(vh, "_score_meeting_placed_replay", lambda conn, date: None)
    allowed, capped, reason = bg.check_new_bet(500, "2026/06/03", bankroll=1000, conn=_db([]))
    assert allowed and capped == 30.0   # 3% of 1000, capped down from 500


def test_check_new_bet_blocked_when_halted(monkeypatch):
    monkeypatch.setattr(vh, "_score_meeting_placed_replay",
                        lambda conn, date: {"_races": 1, "labels": {"STRAIGHT QIN": [200.0, 0.0, 0]}})
    conn = _db([(1, _ticket([_bet(200, 1.0, ["A", "B"])]))])
    _record_placed(conn, 1, [{"label": "STRAIGHT QIN", "combos": 200,
                              "unit_stake": 1, "legs": [{"number": 1}],
                              "actual_stake": 200}])
    allowed, capped, reason = bg.check_new_bet(10, "2026/06/03", bankroll=1000, conn=conn)
    assert not allowed and capped == 0.0


def test_resolved_stake_matches_replay_scorer(monkeypatch):
    # Parity: _ticket_total_stake on a fully-resolved meeting must equal the
    # staked sum the replay scorer reports (both use combos x unit_stake).
    labels = {"STRAIGHT QIN": [40.0, 0.0, 0]}   # scorer-reported staked = 40
    monkeypatch.setattr(vh, "_score_meeting_placed_replay",
                        lambda conn, date: {"_races": 1, "labels": labels})
    conn = _db([(1, _ticket([_bet(10, 2.0, ["A", "B", "C"]),    # 20
                             _bet(20, 1.0, ["A", "B"])]))])      # 20  -> total 40
    _record_placed(conn, 1, [{"label": "STRAIGHT QIN", "combos": 10,
                              "unit_stake": 2, "legs": [{"number": 1}],
                              "actual_stake": 20},
                             {"label": "BOX QIN-3", "combos": 20,
                              "unit_stake": 1, "legs": [{"number": 1}],
                              "actual_stake": 20}])
    st = bg.daily_status("2026/06/03", bankroll=1000, conn=conn)
    scorer_staked = sum(v[0] for v in labels.values())
    assert st.staked == scorer_staked == 40.0


# --- Played-pool scoping (user decision 2026-10-11) ---

def test_is_counted_label_played_pools():
    assert bg._is_counted_label("STRAIGHT QIN")
    assert bg._is_counted_label("BOX QIN-3")
    assert bg._is_counted_label("BOX QIN-4 PROTECTION")
    for label in ("BOX TRIO-5", "F4 BOX-5", "BOX TRIO-6", "F4 SAVER", "QPL BOX-3"):
        assert bg._is_counted_label(label)
    for excl in ("WIN", "PLACE", "EDGE PLACE", "QIN PLACE BANKER", "", None):
        assert not bg._is_counted_label(excl), excl


def test_counted_replay_totals_filters_unplayed_pools():
    replay = {
        "_races": 3,
        "labels": {
            "STRAIGHT QIN": [20.0, 25.0, 1],
            "BOX TRIO-5": [50.0, 0.0, 0],
            "WIN": [10.0, 30.0, 1],
        },
    }

    assert bg._counted_replay_totals(replay) == (70.0, 25.0, 3)


def test_counted_replay_totals_empty_replay():
    assert bg._counted_replay_totals(None) == (0.0, 0.0, 0)


def test_daily_status_counts_trio_losses(monkeypatch):
    # QIN profit must not hide a large loss in another played pool.
    monkeypatch.setattr(vh, "_score_meeting_placed_replay", lambda conn, date: {
        "_races": 3,
        "labels": {"STRAIGHT QIN": [30.0, 35.0, 1],   # +5
                   "BOX TRIO-5": [900.0, 0.0, 0]},
    })
    conn = _db([(1, _ticket([
        _bet(3, 10.0, ["A", "B"], label="STRAIGHT QIN"),         # 30, counted
        _bet(10, 90.0, ["A", "B", "C"], pool="TRIO", label="BOX TRIO-5"),
    ]))])
    _record_placed(conn, 1, [
        {"label": "STRAIGHT QIN", "combos": 3, "unit_stake": 10,
         "legs": [{"number": 1}, {"number": 2}], "actual_stake": 30},
        {"label": "BOX TRIO-5", "combos": 10, "unit_stake": 90,
         "legs": [{"number": 1}, {"number": 2}, {"number": 3}],
         "actual_stake": 900},
    ])
    st = bg.daily_status("2026/06/03", bankroll=1000, conn=conn)
    assert st.realized_pnl == -895.0
    assert st.staked == 930.0
    assert st.halted


def test_pool_configuration_can_exclude_exotics(monkeypatch):
    monkeypatch.setattr(bg.config, 'BANKROLL_COUNTED_POOLS', ('QUINELLA',))
    assert bg._is_counted_label('STRAIGHT QIN')
    assert not bg._is_counted_label('BOX TRIO-5')
    assert not bg._is_counted_label('F4 BOX-5')


def test_f4_pending_exposure_excludes_paper_and_win_place(monkeypatch):
    monkeypatch.setattr(vh, '_score_meeting_placed_replay', lambda conn, date: None)
    paper = _bet(20, 10, ['A', 'B', 'C'], pool='TRIO', label='BOX TRIO-6')
    paper['paper'] = True
    conn = _db([(1, _ticket([
        _bet(5, 10, ['A', 'B', 'C', 'D', 'E'], pool='FIRST 4', label='F4 BOX-5'),
        paper,
        _bet(1, 100, ['A'], pool='WIN', label='WIN'),
        _bet(1, 100, ['A'], pool='PLACE', label='PLACE'),
    ]))])
    st = bg.daily_status('2026/06/03', bankroll=1000, conn=conn)
    assert st.staked == 50
    assert st.n_bets == 1


def test_recommendation_loss_is_not_realized_without_confirmed_placement(monkeypatch):
    monkeypatch.setattr(vh, '_score_meeting_replay',
                        lambda conn, date: {"_races": 1,
                                            "labels": {"STRAIGHT QIN": [100, 0, 0]}})
    monkeypatch.setattr(vh, '_score_meeting_placed_replay', lambda conn, date: None)
    conn = _db([(1, _ticket([_bet(90, 1, ['A', 'B'])]))])

    st = bg.daily_status('2026/06/03', bankroll=1000, conn=conn)

    assert st.staked == 90
    assert st.placed_staked == 0
    assert st.realized_pnl == 0
    assert st.n_placed_bets == 0
    assert not st.halted
    assert 'P&L unrecorded' in st.banner()
