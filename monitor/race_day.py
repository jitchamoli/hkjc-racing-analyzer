#!/usr/bin/env python3
"""Poll current race cards and odds before each scheduled post."""

import asyncio
import json
import logging
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.fetcher import HKJCDataFetcher
from core.analyzer import CombinedRaceAnalyzer
from data.database import HorseDatabase
from data.odds_tracker import OddsDatabase
from dashboard.template import generate_html
from dashboard.generator import (
    build_race_data, _merge_with_existing, finalize_tickets_and_stakes,
    backfill_meeting_going,
    preflight_dashboard_ml,
)
from scripts.preoff_market_shadow import record_snapshot as record_preoff_shadow

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [MONITOR] %(message)s',
    datefmt='%H:%M:%S',
)
logger = logging.getLogger(__name__)

import config
POLL_INTERVAL = config.POLL_INTERVAL
PRE_RACE_WINDOW = config.PRE_RACE_WINDOW
FAST_POLL_WINDOW = config.FAST_POLL_WINDOW
FAST_POLL_INTERVAL = config.FAST_POLL_INTERVAL


def _poll_interval_seconds(remaining_seconds: float) -> int:
    if remaining_seconds <= FAST_POLL_WINDOW:
        return FAST_POLL_INTERVAL
    return POLL_INTERVAL


def _poll_delay_seconds(remaining_seconds: float, elapsed_seconds: float) -> float:
    remaining_after_refresh = remaining_seconds - elapsed_seconds
    if remaining_after_refresh <= 0:
        return 0.0

    interval = _poll_interval_seconds(remaining_seconds)
    elapsed_in_interval = max(0.0, elapsed_seconds) % interval
    delay_to_next_tick = interval - elapsed_in_interval
    return min(delay_to_next_tick, remaining_after_refresh)


def _has_prior_posted_race(race_times: list, current_race_time: datetime,
                           now: datetime | None = None) -> bool:
    now = now or datetime.now()
    return any(post_time < current_race_time and post_time <= now
               for _, post_time in race_times)


def _refresh_published_results(race_date: str, context: str) -> None:
    result_script = Path(__file__).resolve().parent.parent / 'results_fetcher.py'
    try:
        result = subprocess.run(
            [sys.executable, str(result_script), race_date],
            check=False, timeout=60,
        )
        if result.returncode:
            logger.warning(f"Results refresh failed during {context} (exit {result.returncode})")
    except subprocess.TimeoutExpired:
        logger.warning(f"Results refresh timed out during {context}")


def _look_up_latest_odds(odds_db, race_date, race_num, horse_num):
    """Peek the most recent win_odds for a horse from odds history.

    Returns 0 if no row is found or the query fails — callers must
    guard against a 0 return (no comparison if prev or curr is 0).
    """
    try:
        conn = odds_db._get_conn()
        try:
            row = conn.execute(
                "SELECT win_odds FROM odds_snapshots "
                "WHERE race_date = ? AND race_number = ? AND horse_number = ? "
                "ORDER BY timestamp DESC LIMIT 1",
                (race_date, race_num, horse_num),
            ).fetchone()
            return row[0] if row else 0
        finally:
            conn.close()
    except Exception:
        return 0


def parse_race_time(time_str: str, race_date: str) -> datetime:
    """Parse race time string like '13:00' into datetime."""
    try:
        date_part = race_date.replace('/', '-')
        return datetime.strptime(f"{date_part} {time_str}", "%Y-%m-%d %H:%M")
    except (ValueError, TypeError):
        return None


async def fetch_race_times(fetcher: HKJCDataFetcher, race_date: str) -> list:
    """Get race times for all races on a given date.

    Returns list of (race_number, race_time_datetime) sorted by time.
    """
    race_times = []
    # Discover the official race list first, then fetch only listed races.
    venue = fetcher.api.detect_venue(race_date)
    race_numbers = fetcher.get_race_numbers(race_date, venue=venue)
    if not race_numbers:
        logger.error(f"Could not discover the official race count for {race_date}")
        return race_times
    logger.info(f"HKJC card count: {len(race_numbers)} races")
    fetched = await asyncio.gather(
        *(fetcher.get_race_card(race_date, rn, venue=venue) for rn in race_numbers),
        return_exceptions=True,
    )
    # Skip an individual transient miss without dropping later official races.
    for race_no, race in zip(race_numbers, fetched):
        if isinstance(race, Exception) or not race or not race.horses:
            logger.warning(f"Race {race_no}: empty/error — skipping (later races still scheduled)")
            continue
        race_time = parse_race_time(race.time, race_date)
        if race_time:
            race_times.append((race_no, race_time))
            logger.info(f"Race {race_no}: {race.time} ({len(race.horses)} runners)")
        else:
            logger.warning(f"Race {race_no}: no time available")
    return race_times


async def snapshot_odds(fetcher: HKJCDataFetcher, race_date: str, race_no: int,
                        odds_db: OddsDatabase = None, venue: str = ""):
    """Fetch and store current odds for a race."""
    owns_db = odds_db is None
    odds_db = odds_db or OddsDatabase()
    try:
        # Pass the pre-detected venue so get_race_card skips its own detect_venue
        # HTTP call on every pre-race snapshot.
        race = await fetcher.get_race_card(race_date, race_no, venue=venue)
        if race and race.horses:
            horses = [
                {
                    'number': h.number,
                    'name': h.name,
                    'win_odds': h.win_odds,
                    'place_odds': h.place_odds,
                }
                for h in race.horses
                if h.number > 0 and h.win_odds > 0
            ]
            if horses:
                odds_db.record_snapshot(race_date, race_no, horses, source='monitor')
                logger.info(f"R{race_no}: Snapshotted odds for {len(horses)} horses")
                return len(horses)
    except Exception as e:
        logger.warning(f"R{race_no}: Failed to snapshot odds: {e}")
    return 0


async def regenerate_dashboard(race_date: str, fetcher: HKJCDataFetcher = None,
                               analyzer: CombinedRaceAnalyzer = None,
                               db: HorseDatabase = None, odds_db: OddsDatabase = None):
    """Regenerate dashboard with auto-refresh enabled."""
    owns_db = db is None
    try:
        fetcher = fetcher or HKJCDataFetcher()
        # fail_closed_ml=True matches the generator's contract: if the ML
        # pickle is missing/corrupt or fails the integrity check, refuse to
        # emit recommendations instead of falling through to rule-only.
        # Monitor used to default fail-open and could silently degrade
        # live recs to rule-only (GPT-5.5 R12 #3 2026-05-25).
        analyzer = analyzer or CombinedRaceAnalyzer(fail_closed_ml=True)
        detected_venue = fetcher.api.detect_venue(race_date)
        race_numbers = fetcher.get_race_numbers(race_date, venue=detected_venue)
        if not race_numbers:
            logger.error(f"Could not discover the official race count for {race_date}")
            return False
        db = db or HorseDatabase()
        odds_db = odds_db or OddsDatabase()

        results_dir = Path(__file__).parent.parent / 'results'
        results_dir.mkdir(exist_ok=True)

        all_races = []

        # Fetch only official cards concurrently; analyze/build stay sequential.
        fetched = await asyncio.gather(
            *(fetcher.get_race_card(race_date, rn, venue=detected_venue)
              for rn in race_numbers),
            return_exceptions=True,
        )
        # Backfill blank per-race going from the meeting modal so detect_chaos
        # fires consistently here too (production-parity — see generator.py).
        backfill_meeting_going(fetched)
        for race_no, race in zip(race_numbers, fetched):
            if isinstance(race, Exception) or not race or not race.horses:
                # Skip, do NOT break: a transient miss must not drop later races.
                logger.warning(f"R{race_no}: empty/error — skipping (later races still rendered)")
                continue
            analyses = analyzer.analyze_race(race)
            race_data = build_race_data(race, analyses, race_date, db, odds_db, analyzer=analyzer)
            all_races.append(race_data)

        # Restore frozen race-level + bet_ticket state from prior JSON
        # BEFORE recomputing tickets. Without this _merge_with_existing
        # step the monitor would re-derive the ticket from scratch every
        # 6-minute refresh — gate flips driven by transient odds drift
        # would silently replace the morning ticket with no archive in
        # superseded_tickets[]. The main generator (generate_predictions.py
        # line ~1227) calls this same merge step before finalize_tickets;
        # without it the monitor violated the "ticket is truth" invariant
        # documented in CLAUDE.md. Locked by
        # tests/test_audit_2026_05_29.py::test_monitor_merges_existing_before_finalize.
        date_str_local = race_date.replace('/', '')
        json_file = str(results_dir / f"race_data_{date_str_local}.json")
        all_races = _merge_with_existing(json_file, all_races, race_date=race_date)

        # Inject tier_stats so the monitor-rendered dashboard's tier
        # track-record trust panel populates, matching the main generator
        # (generator.py _run_generation does this before finalize). Pure
        # read-only display data — load_cached_stats() never mutates
        # (audit-2026-05-29 follow-up D). NOT replicated: log_predictions
        # (would corrupt predicted_rank if re-logged mid-race — the freeze
        # logic exists precisely to prevent that) and compute_alerts (the
        # sharp-move path already spawns a full generate_predictions
        # subprocess that fires alerts; recomputing here would double-fire).
        from betting.tier_stats import load_cached_stats
        tier_stats = load_cached_stats()
        for r in all_races:
            r['tier_stats'] = tier_stats

        # GPT-5.5 R13 #2 2026-05-25 — monitor uses the same stake +
        # bet_ticket pipeline as the main generator. Without this the
        # live monitor dashboard rendered horses with bet_recommendation
        # but no frozen ticket and no suggested stake → WA/detail panel
        # showed SKIP everywhere. Shared finalize fn keeps the contract
        # in one place; both surfaces emit identical ticket structure.
        # finalize_tickets_and_stakes' Layer 2 (_merge_ticket_pre_result)
        # now sees the prior ticket and archives it correctly on any
        # gate flip.
        finalize_tickets_and_stakes(all_races, race_date, analyzer)

        # Snapshot the live trust panels BEFORE closing the DB. Without these,
        # generate_html() defaults both to None and the monitor re-render wipes
        # the EDGE banner + 60-day accuracy footer on every pre-race refresh
        # (same class as the results_fetcher panel-wipe bug, commit 84603e1).
        try:
            accuracy_summary = db.get_accuracy_summary(days=60)
            if isinstance(accuracy_summary, dict) and 'message' in accuracy_summary:
                accuracy_summary = None
        except Exception:
            accuracy_summary = None

        if owns_db:
            db.conn.close()

        edge_stats = None
        try:
            es_path = results_dir.parent / 'tracking_data' / 'edge_stats.json'
            if es_path.exists():
                with open(es_path) as f:
                    edge_stats = json.load(f)
        except (json.JSONDecodeError, IOError, OSError):
            pass

        date_str = race_date.replace('/', '')
        json_data = json.dumps(all_races)
        json_data = json_data.replace('</script>', r'<\/script>').replace('</Script>', r'<\/Script>')
        now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        venue = "Happy Valley" if any(r.get("venue", "").startswith("Happy") for r in all_races) else "Sha Tin"

        html = generate_html(json_data, now, race_date, venue, auto_refresh=True,
                             accuracy_summary=accuracy_summary, edge_stats=edge_stats)

        html_file = results_dir / f"racing_dashboard_{date_str}.html"
        latest_file = results_dir / "racing_dashboard.html"
        # Atomic write so a browser polling the file never sees a half-written
        # HTML during regeneration. os.replace is atomic on POSIX/Windows.
        # try/finally cleans up tmp on write failure so stale .tmp.{pid} files
        # don't accumulate in the results directory.
        for path in (html_file, latest_file):
            tmp = path.with_suffix(path.suffix + f'.tmp.{os.getpid()}')
            try:
                tmp.write_text(html)
                os.replace(tmp, path)
            except Exception:
                try:
                    tmp.unlink()
                except OSError:
                    pass
                raise

        logger.info(f"Dashboard regenerated with {len(all_races)} races")
        return True

    except Exception as e:
        # Surface the failure to the caller instead of returning a silent
        # "success". The atomic writes above mean a crash leaves the prior good
        # dashboard in place; run_monitor logs prominently and continues to the
        # next race rather than aborting the whole meeting on one transient error.
        logger.error(f"Dashboard regeneration failed: {e}", exc_info=True)
        return False


async def run_monitor(race_date: str):
    """Main monitor loop."""
    logger.info(f"Starting race day monitor for {race_date}")
    logger.info(f"Pre-race window: {PRE_RACE_WINDOW}s, Poll interval: {POLL_INTERVAL}s")

    # ML integrity preflight ONCE at startup, mirroring the generator's main():
    # refuse to run a whole meeting against a missing/corrupt model or blend
    # calibrator. The model doesn't change mid-meeting, so one check suffices.
    try:
        preflight_dashboard_ml()
    except Exception as e:
        logger.error(
            "ML integrity preflight failed; refusing to start the monitor: "
            f"{type(e).__name__}: {e}"
        )
        raise SystemExit(2) from e

    fetcher = HKJCDataFetcher()
    # fail_closed_ml=True — see comment in regenerate_dashboard above.
    analyzer = CombinedRaceAnalyzer(fail_closed_ml=True)
    db = HorseDatabase()
    odds_db = OddsDatabase()

    try:
        # Step 1: Get race times
        race_times = await fetch_race_times(fetcher, race_date)
        if not race_times:
            logger.error("No race times found. Waiting 30 minutes then retrying...")
            await asyncio.sleep(1800)
            race_times = await fetch_race_times(fetcher, race_date)
            if not race_times:
                logger.error("Still no race times. Exiting.")
                return

        logger.info(f"Found {len(race_times)} races")

        # Detect the meeting venue once and reuse it for every snapshot (avoids a
        # redundant detect_venue HTTP call per pre-race window).
        meeting_venue = fetcher.api.detect_venue(race_date)

        # Refresh the full card periodically; the current card endpoint carries
        # updated runners, carried weight, horse weight, gear, and win odds.
        for race_no, race_time in race_times:
            wake_time = race_time - timedelta(seconds=PRE_RACE_WINDOW)
            now = datetime.now()

            if now < wake_time:
                sleep_secs = (wake_time - now).total_seconds()
                logger.info(f"Sleeping {sleep_secs:.0f}s until R{race_no} window ({wake_time.strftime('%H:%M')})")
                await asyncio.sleep(sleep_secs)
            elif now > race_time + timedelta(minutes=5):
                logger.info(f"R{race_no} already started 5+ min ago, skipping")
                continue

            while True:
                remaining = (race_time - datetime.now()).total_seconds()
                if remaining <= 0:
                    break

                cycle_started = time.monotonic()
                cycle_started_at = datetime.now(ZoneInfo('Asia/Hong_Kong'))
                logger.info(
                    f"R{race_no}: refresh window active; scheduled post in "
                    f"{remaining:.0f}s"
                )
                await snapshot_odds(
                    fetcher, race_date, race_no,
                    odds_db=odds_db, venue=meeting_venue,
                )

                date_str = race_date.replace('/', '')
                race_data_path = os.path.join(
                    os.path.dirname(os.path.dirname(__file__)),
                    'results', f'race_data_{date_str}.json',
                )
                sharp_move = False
                if os.path.exists(race_data_path):
                    try:
                        with open(race_data_path) as f:
                            prev = json.load(f)
                        prev_races = prev if isinstance(prev, list) else prev.get('races', [])
                        for race_prev in prev_races:
                            for h in race_prev.get('horses', [])[:2]:
                                prev_odds = h.get('win_odds', 0)
                                curr_odds = _look_up_latest_odds(
                                    odds_db, race_date,
                                    race_prev['race_number'], h['number'],
                                )
                                if prev_odds and curr_odds:
                                    pct = (curr_odds - prev_odds) / prev_odds
                                    if pct <= -0.25 or pct >= 0.40:
                                        sharp_move = True
                                        logger.info(
                                            f"Sharp move on R{race_prev['race_number']} "
                                            f"#{h['number']}: {prev_odds} → {curr_odds} "
                                            f"({pct:+.1%}) — forcing re-run"
                                        )
                                        break
                            if sharp_move:
                                break
                    except Exception as e:
                        logger.warning(f"Sharp-move detection failed: {e}")

                if sharp_move:
                    from pathlib import Path
                    gen_script = Path(__file__).resolve().parent.parent / 'generate_predictions.py'
                    subprocess.run(
                        [sys.executable, str(gen_script), race_date],
                        check=False, timeout=300,
                    )
                else:
                    ok = await regenerate_dashboard(
                        race_date, fetcher=fetcher, analyzer=analyzer,
                        db=db, odds_db=odds_db,
                    )
                    if not ok:
                        logger.warning(
                            f"R{race_no}: dashboard refresh failed; retaining prior dashboard"
                        )

                # Persist a separate, immutable shadow sample from this refresh.
                # It is deliberately downstream of prediction/ticket generation;
                # shadow-write failures never alter the live decision path.
                try:
                    with open(race_data_path) as f:
                        current_payload = json.load(f)
                    current_races = (current_payload if isinstance(current_payload, list)
                                     else current_payload.get('races', []))
                    current_race = next(
                        (r for r in current_races
                         if int(r.get('race_number') or 0) == race_no), None,
                    )
                    if current_race and record_preoff_shadow(
                        current_race, race_date, race_time,
                        refresh_started_at=cycle_started_at,
                    ):
                        logger.info(f"R{race_no}: recorded pre-off market shadow sample")
                except Exception as e:
                    logger.warning(f"R{race_no}: shadow snapshot failed: {e}")

                # Result publication often trails the scheduled post. Retry
                # during later races' refresh windows so an early empty check
                # does not leave the previous race unscored until the meeting
                # finish command.
                if _has_prior_posted_race(race_times, race_time):
                    _refresh_published_results(
                        race_date, f"R{race_no} pre-off refresh",
                    )

                elapsed = time.monotonic() - cycle_started
                delay = _poll_delay_seconds(remaining, elapsed)
                if delay <= 0:
                    continue
                logger.info(f"R{race_no}: next refresh in {delay:.0f}s")
                await asyncio.sleep(delay)

            # Make an immediate post-time attempt; subsequent race refreshes
            # retry if HKJC has not published results yet.
            _refresh_published_results(race_date, f"R{race_no} scheduled post")

        logger.info("All races processed. Monitor complete.")
    finally:
        # Close the Playwright browser — without this the chromium subprocess
        # lingers for the whole meeting and after the monitor exits (the
        # generator's main() already does this; the monitor never did).
        try:
            await fetcher.close()
        except Exception as e:
            logger.warning(f"fetcher.close() failed: {e}")
        db.conn.close()


def main():
    import re
    race_date = sys.argv[1] if len(sys.argv) > 1 else datetime.now().strftime('%Y/%m/%d')
    if not re.fullmatch(r'\d{4}/\d{2}/\d{2}', race_date):
        print(f"Invalid date format: {race_date}. Expected YYYY/MM/DD")
        sys.exit(1)
    asyncio.run(run_monitor(race_date))


if __name__ == '__main__':
    main()
