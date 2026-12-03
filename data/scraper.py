#!/usr/bin/env python3
"""
Historical Results Scraper for HKJC Racing Analyzer.
Fetches past race results from HKJC and ingests them into horse_database.
Uses Playwright for JS-rendered pages.

Usage:
    python3 scrape_history.py                  # Last 10 meeting dates
    python3 scrape_history.py --days 30        # Last 30 days of meetings
    python3 scrape_history.py --date 2026/04/09  # Specific date
"""

import asyncio
import argparse
import logging
import re
import sys
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import requests
from bs4 import BeautifulSoup

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)


RESULTS_BASE = "https://racing.hkjc.com/racing/information/English/Racing/LocalResults.aspx"


async def scrape_meeting_results(race_date: str, max_races: int = 12,
                                 cancelled_race_numbers: list[int] | None = None) -> List[Dict]:
    """Scrape all race results for a single meeting date.

    Uses requests + BeautifulSoup (fast, reliable for results pages which are
    server-rendered HTML). Falls back to Playwright only if needed.
    Returns list of race dicts compatible with HorseDatabase.ingest_race_day().
    """
    session = requests.Session()
    session.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
    })
    # Pool sized for the concurrent per-race fetch below (default is 10,
    # but a meeting can have up to `max_races` races fired at once).
    _adapter = requests.adapters.HTTPAdapter(
        pool_connections=max_races + 2, pool_maxsize=max_races + 2
    )
    session.mount("https://", _adapter)
    session.mount("http://", _adapter)

    def _fetch_one(race_no: int):
        """Blocking fetch of one race's results HTML. Returns html str or None."""
        url = f"{RESULTS_BASE}?RaceDate={race_date}&RaceNo={race_no}"
        try:
            resp = session.get(url, timeout=30)
            if resp.status_code != 200 or len(resp.text) < 5000:
                return None
            return resp.text
        except Exception as e:
            logger.warning(f"  Race {race_no}: failed to load ({e})")
            return None

    # Fetch all race pages concurrently (was sequential with 0.5s sleeps
    # between each — the scrape_history bottleneck). Each session.get is
    # blocking, so run them in worker threads via asyncio.to_thread.
    htmls = await asyncio.gather(
        *(asyncio.to_thread(_fetch_one, rn) for rn in range(1, max_races + 1))
    )

    races = []
    consecutive_empty = 0
    EMPTY_TOLERANCE = 2  # tolerate up to 2 consecutive missing races (handles "race just ran, results not yet posted")
    for race_no, html in enumerate(htmls, start=1):
        if html is None:
            if race_no == 1:
                logger.warning("  Race 1: no results or network issue — skipping meeting")
                break
            consecutive_empty += 1
            if consecutive_empty >= EMPTY_TOLERANCE:
                logger.info(f"  Race {race_no}: no results ({consecutive_empty} consecutive empty — end of card)")
                break
            logger.info(f"  Race {race_no}: empty response (transient or end of card), trying next…")
            continue

        soup = BeautifulSoup(html, "html.parser")
        table_data = _extract_table_data(soup)

        # Venue now lives in a 1-row table dropped by the >=3-row filter above;
        # scan the full page text as a fallback (HV checked first — "Sha Tin"
        # can appear in other contexts, "Happy Valley" is unambiguous).
        page_text = soup.get_text(" ", strip=True)
        venue_hint = ("Happy Valley" if "Happy Valley" in page_text
                      else "Sha Tin" if "Sha Tin" in page_text else "")

        race_data = _parse_tables(table_data, race_date, race_no, venue_hint=venue_hint)
        if not race_data or not race_data.get('entries'):
            if _is_cancelled_race_page(page_text):
                if cancelled_race_numbers is not None:
                    cancelled_race_numbers.append(race_no)
                logger.info(f"  Race {race_no}: HKJC confirms cancellation")
                consecutive_empty = 0
                continue
            consecutive_empty += 1
            if consecutive_empty >= EMPTY_TOLERANCE:
                logger.info(f"  Race {race_no}: no results ({consecutive_empty} consecutive empty — end of card)")
                break
            logger.info(f"  Race {race_no}: no entries parsed (transient or end of card), trying next…")
            continue

        consecutive_empty = 0  # reset on successful parse
        races.append(race_data)
        winner = next((e['name'] for e in race_data['entries'] if e.get('actual_position') == 1), '?')
        logger.info(
            f"  Race {race_no}: {len(race_data['entries'])} runners, "
            f"winner = {winner}"
        )

    return races


def _is_cancelled_race_page(page_text: str) -> bool:
    text = (page_text or '').casefold()
    return any(marker in text for marker in (
        'this race has been cancelled',
        'this race has been abandoned',
        'this race is declared abandoned',
        'race has been cancelled',
        'race has been abandoned',
        'has been cancelled',
        'has been abandoned',
        '此場賽事宣佈取消',
        '此場賽事宣布取消',
        '此賽事宣佈取消',
        '此賽事宣布取消',
    ))


def _meeting_is_complete(race_numbers, cancelled_races=()) -> bool:
    """True when the stored race numbers form a contiguous 1..N card.

    `scrape_meeting_results` abandons a card after EMPTY_TOLERANCE consecutive
    unparseable races, so a transient failure can truncate a meeting. The
    re-scrape guard used to skip any date with >0 rows, which froze those
    partial meetings forever (2025/11/15 is missing race 8 permanently).
    Treat a gap — or a missing race 1 — as "re-scrape me".
    """
    numbers = {int(n) for n in race_numbers} | {int(n) for n in cancelled_races}
    if not numbers:
        return False
    return numbers == set(range(1, max(numbers) + 1))


# No HK meeting race in 4,769 stored races has fewer than 5 finishers; every
# race with <=4 rows is a venue=NULL overseas runner. Verified 2026-09-06.
_MIN_HK_FINISHERS = 5


def truncated_races(rows) -> list:
    """Race numbers whose stored result looks PARTIALLY PUBLISHED.

    HKJC posts the first four placings within a minute of the all-clear, with
    win odds still 0.00, and fills the rest of the field several minutes later.
    A race ingested inside that window is frozen forever by the re-scrape
    guard, because `_meeting_is_complete` only checks that race NUMBERS are
    contiguous — the number is present, so the date is skipped. Same freeze
    bug as the missing-race-8 case, one level down.

    `rows` are per-race dicts: race_number, finishers, odds_rows, venue.

    venue=NULL rows are HK horses racing overseas (Dubai/Saudi/Japan). They
    legitimately carry 1-4 rows and no HKJC results page exists to repair
    them, so flagging one would loop the scraper forever — skip them.
    """
    bad = []
    for r in rows:
        if not str(r.get('venue') or '').strip():
            continue
        if (r.get('finishers') or 0) < _MIN_HK_FINISHERS or not (r.get('odds_rows') or 0):
            bad.append(int(r['race_number']))
    return sorted(bad)


def _cell_text(cell) -> str:
    """Flatten one table cell to text, PRESERVING inline-node boundaries.

    HKJC renders multi-valued cells with <br> between the parts — most
    importantly Running Position ("<td>13<br>12<br>10</td>"). A bare
    `get_text(strip=True)` concatenates those into "131210", which
    `FeatureEngineering.parse_running_position` then reads per-character as
    [1,3,1,2,1,0] — inverting `early_speed` for every horse that ran in a
    double-digit position. Separators cannot be recovered downstream, so they
    must be kept here. Mirrors `core/fetcher.py::parse_barrier_trials`.

    Runs of whitespace (including the &nbsp; HKJC sprinkles between calls)
    collapse to a single space so single-valued cells are byte-identical to
    the previous `get_text(strip=True)` output.
    """
    return re.sub(r"\s+", " ", cell.get_text(" ", strip=True)).strip()


def _extract_table_data(soup) -> List[List[List[str]]]:
    """Flatten every >=3-row HTML table into rows of cell strings."""
    table_data = []
    for table in soup.find_all("table"):
        rows = table.find_all("tr")
        if len(rows) >= 3:
            data = []
            for row in rows:
                cells = row.find_all(["td", "th"])
                data.append([_cell_text(c) for c in cells])
            table_data.append(data)
    return table_data


def _parse_tables(table_data: List[List[List[str]]], race_date: str, race_no: int,
                  venue_hint: str = "") -> Optional[Dict]:
    """Parse JS-extracted table data into a race dict.

    table_data is a list of tables, each table is a list of rows,
    each row is a list of cell strings.

    Expected table structure from HKJC:
      Table 0: Race header (class, distance, going, course)
      Table 1: Results (Pla, Horse No, Horse, Jockey, Trainer, Act.Wt, Horse Wt, Dr, LBW, RunPos, Time, Odds)
    """
    if not table_data:
        return None

    venue = ""   # unknown until the header proves it — do NOT silently assume
                 # Sha Tin (a parse miss was mislabeling every HV meeting as ST,
                 # poisoning venue/draw/C&D features). Empty degrades gracefully.
    distance = 1200
    distance_found = False   # lock on the FIRST valid distance match so a stray
                            # 4-digit+M token in a later header row can't clobber
                            # the real race distance (caused a 1800→1400 overwrite
                            # on a re-scrape — review finding 2026-06-08)
    going = "Good"
    class_type = ""
    course = ""

    # --- Parse race header (Table 0) ---
    header_parsed = False
    for table in table_data:
        if header_parsed:
            break
        for row in table[:5]:
            full_text = " ".join(row)
            # Parse ALL header fields from this row — do NOT break on the venue
            # match. HKJC frequently puts venue + distance in the SAME header
            # cell ("Sha Tin, 1650M, Good, Class 4"); the old early-break matched
            # the venue and skipped the distance regex, so distance silently fell
            # back to the 1200 default — corrupting whole meetings (the
            # distance-overwrite bug fixed 2026-06-08). Check Happy Valley FIRST
            # — "Sha Tin" can appear in other contexts (e.g. horse names).
            if not venue:
                if "Happy Valley" in full_text:
                    venue = "Happy Valley"
                elif "Sha Tin" in full_text:
                    venue = "Sha Tin"
            if not distance_found:
                dm = re.search(r"(\d{4})\s*M", full_text)
                if dm and 800 <= int(dm.group(1)) <= 3000:
                    distance = int(dm.group(1))
                    distance_found = True
            for g in ["Good To Firm", "Good To Yielding", "Good", "Yielding To Soft",
                       "Yielding", "Soft", "Heavy", "Wet Fast", "Wet Slow"]:
                if g.lower() in full_text.lower():
                    going = g
                    break
            cm = re.search(r"(Class \d|Griffin|Group \d|Listed)", full_text, re.I)
            if cm:
                class_type = cm.group(0)
            cr = re.search(r'"([A-C](?:\+\d)?)"?\s*Course', full_text)
            if cr:
                course = cr.group(0)
            # Header found once venue proven; keep scanning the rest of this
            # table's rows (cheap) so distance in a later row is still captured.
            if venue:
                header_parsed = True
        if header_parsed:
            break

    # Fallback: HKJC moved the venue into a standalone 1-row table
    # ("Happy Valley:") that the >=3-row table filter drops, so it never
    # reaches table_data — venue detection silently failed for whole meetings
    # (2026/05/24, 05/27, 06/03). The caller passes a page-level hint scanned
    # from the full HTML; use it only when the header didn't prove a venue.
    if not venue and venue_hint:
        venue = venue_hint

    if not venue:
        logger.warning("Venue not detected in race header — storing UNKNOWN "
                       "(was previously defaulting to 'Sha Tin', mislabeling HV meetings)")

    # --- Parse results table ---
    entries = []
    for table in table_data:
        if len(table) < 3:
            continue

        # Check header row
        header = " ".join(table[0]).lower()
        if "pla" not in header or "horse" not in header:
            continue

        # Columns: Pla(0) Horse No(1) Horse(2) Jockey(3) Trainer(4) Act.Wt(5)
        #          Declar.HorseWt(6) Dr(7) LBW(8) RunningPosition(9) FinishTime(10) WinOdds(11)
        for row in table[1:]:
            if len(row) < 8:
                continue

            # Position
            # Placing — accept a dead-heat marker after the digits, e.g.
            # "9 DH"/"9DH" (HKJC marks both tied horses this way). A strict
            # `^\d{1,2}$` silently DROPPED both dead-heating horses, losing
            # them from race_results / training / dividend reconciliation
            # (data-integrity audit 2026-06-05). Still rejects header ("Pla")
            # and non-finishers ("WV", "PU") which don't start with a digit.
            pos_text = row[0].strip().upper()
            pos_match = re.match(r"^(\d{1,2})(?:\s*DH)?$", pos_text)
            if not pos_match:
                continue
            pos = int(pos_match.group(1))
            if pos < 1 or pos > 24:
                continue

            # Horse number
            num_text = re.sub(r"[^\d]", "", row[1])
            if not num_text:
                continue
            horse_num = int(num_text)

            # Horse name — strip ONLY the trailing brand code (contains a digit,
            # e.g. "(K284)"), NOT a country code like "(NZ)". MUST match
            # core/fetcher.py's strip so the same horse keys identically across
            # ingest paths — otherwise "STAR (NZ)" vs "STAR" fragments history
            # for overseas runners. (CLAUDE.md "HKJC parser gotchas".)
            raw_name = (row[2].strip() if len(row) > 2 else "").replace("\xa0", " ")
            name = re.sub(r"\s*\([^)]*\d[^)]*\)\s*$", "", raw_name).strip().upper()
            if not name or len(name) < 2:
                continue

            jockey = row[3].strip() if len(row) > 3 else ""
            trainer = row[4].strip() if len(row) > 4 else ""

            # Actual weight carried (lbs) — column 5
            weight = row[5].strip() if len(row) > 5 else ""

            # Declared horse body weight (lbs) — column 6
            horse_weight = 0
            if len(row) > 6:
                hw_text = re.sub(r"[^\d]", "", row[6])
                if hw_text:
                    val = int(hw_text)
                    if 900 <= val <= 1400:  # HK horse body weights range
                        horse_weight = val

            # Draw — column 7
            draw = 0
            if len(row) > 7:
                dr_text = re.sub(r"[^\d]", "", row[7])
                if dr_text:
                    draw = int(dr_text)

            # LBW (lengths behind winner) — for margin tracking
            margin = 0.0
            if len(row) > 8:
                lbw = row[8].strip()
                if lbw == "-":
                    margin = 0.0  # winner
                else:
                    # Parse "1-1/4", "3/4", "2", "SH", "N", "HD" etc
                    lbw_clean = lbw.replace("\xa0", " ").strip()
                    margin = _parse_lbw(lbw_clean)

            # Running position — column 9 (e.g. "2 1 1" or "10 8 6 3")
            running_position = ""
            if len(row) > 9:
                rp = row[9].strip()
                # Normalize: keep digits and spaces
                rp_clean = re.sub(r"[^\d\s]", " ", rp).strip()
                if rp_clean and any(c.isdigit() for c in rp_clean):
                    running_position = rp_clean

            # Finish time — column 10 (e.g. "0:57.32" or "1:09.84")
            finish_time = ""
            if len(row) > 10:
                ft = row[10].strip()
                if re.match(r"\d+:\d{2}\.\d{1,2}", ft):
                    finish_time = ft

            # Win odds (last column)
            win_odds = 0.0
            if len(row) > 11:
                try:
                    odds_text = row[11].strip()
                    if odds_text and odds_text != "---":
                        win_odds = float(odds_text)
                except (ValueError, IndexError):
                    pass
            # Fallback: try last non-empty column
            if win_odds == 0:
                for cell in reversed(row):
                    cell = cell.strip()
                    try:
                        val = float(cell)
                        if 1.0 < val < 999:
                            win_odds = val
                            break
                    except ValueError:
                        continue

            entries.append({
                "number": horse_num,
                "name": name,
                "jockey": jockey,
                "trainer": trainer,
                "draw": draw,
                "weight": weight,           # Act.Wt (carried weight, lbs)
                "horse_weight": horse_weight,  # Declar.HorseWt (body weight, lbs)
                "rating": 0.0,  # Not available on results page
                "win_odds": win_odds,
                "actual_position": pos,
                "gear": "",
                "margin": margin,
                "running_position": running_position,
                "finish_time": finish_time,
            })

        if entries:
            break

    if not entries:
        return None

    dividends = _parse_dividends(table_data)

    return {
        "date": race_date,
        "race_no": race_no,
        "venue": venue,
        "distance": distance,
        "going": going,
        "class_type": class_type,
        "course": course,
        "entries": entries,
        "dividends": dividends,
    }


_KNOWN_POOLS = {
    "WIN", "PLACE", "QUINELLA", "QUINELLA PLACE", "FORECAST",
    "TIERCE", "TRIO", "FIRST 4", "QUARTET", "SIX UP", "DOUBLE TRIO",
    "TREBLE", "DOUBLE"
}


def _parse_dividends(table_data):
    """Extract HKJC dividend pool payouts from results tables.

    HKJC renders dividends in a 3-column table: Pool | Combination | Dividend.
    Some pools (PLACE, QUINELLA PLACE) have multiple rows with the pool name
    appearing once, then subsequent combination rows with empty pool cell.
    Returns list of {'pool', 'combination', 'dividend'} dicts.
    """
    dividends = []
    for table in table_data:
        # Find dividend table by looking for header containing 'Pool' and 'Dividend'
        if not table:
            continue
        header_text = " ".join(table[0]) if table[0] else ""
        if "Pool" not in header_text and "Dividend" not in header_text:
            continue
        # Skip header rows, start parsing from row 1
        current_pool = None
        combo_raw = ''
        div_raw = ''
        for row in table[1:]:
            if len(row) >= 3:
                pool_raw, combo_raw, div_raw = row[0].strip(), row[1].strip(), row[2].strip()
                # Strip " 1st" / " 2nd" / " 3rd" suffix from old pool labels
                pool_upper = re.sub(r"\s+(1ST|2ND|3RD)$", "", pool_raw.upper()).strip()
                if pool_upper and pool_upper in _KNOWN_POOLS:
                    current_pool = pool_upper
                elif pool_upper:
                    # Unknown pool label — still track to avoid misattribution
                    current_pool = pool_upper
            elif len(row) == 2:
                # Continuation row for a multi-combo pool (PLACE, QUINELLA PLACE,
                # the DOUBLE legs…): HKJC omits the pool cell entirely, so the row
                # is [combination, dividend] and inherits the current pool. The
                # prior `len(row) < 3: continue` silently dropped these — keeping
                # only the FIRST combo of every multi-row pool (so QUINELLA PLACE
                # and PLACE were ~⅓ complete).
                combo_raw, div_raw = row[0].strip(), row[1].strip()
            else:
                continue
            if not current_pool or not combo_raw:
                continue
            try:
                dividend = float(div_raw.replace(",", ""))
            except ValueError:
                continue
            dividends.append({
                "pool": current_pool,
                "combination": combo_raw,
                "dividend": dividend,
            })
    return dividends


def _parse_lbw(lbw: str) -> float:
    """Parse HKJC lengths-behind-winner string to float.

    Examples: '-' → 0, '1' → 1.0, '3/4' → 0.75, '1-1/4' → 1.25,
              'SH' → 0.1, 'HD' → 0.2, 'N' → 0.05, 'NK' → 0.3
    """
    if not lbw or lbw == "-":
        return 0.0

    lbw = lbw.strip().upper()

    # Standard abbreviations
    abbrevs = {"SH": 0.1, "SHD": 0.1, "HD": 0.2, "N": 0.05, "NK": 0.3, "NS": 0.05, "NOSE": 0.05}
    if lbw in abbrevs:
        return abbrevs[lbw]

    # "2-1/4" → 2.25
    m = re.match(r"(\d+)\s*-\s*(\d+)/(\d+)", lbw)
    if m and int(m.group(3)) > 0:
        return int(m.group(1)) + int(m.group(2)) / int(m.group(3))

    # "3/4" → 0.75
    m = re.match(r"(\d+)/(\d+)", lbw)
    if m and int(m.group(2)) > 0:
        return int(m.group(1)) / int(m.group(2))

    # Plain number "2"
    try:
        return float(lbw)
    except ValueError:
        return 0.0


async def get_recent_meeting_dates(n_days: int = 60, max_meetings: int = 10) -> List[str]:
    """Get HKJC meeting dates by checking recent dates with requests.

    HK racing typically runs Wed + Sat/Sun, sometimes with midweek extras.
    We probe each candidate date with a lightweight HTTP request.
    """
    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    })

    dates = []
    today = datetime.now()
    candidates = []

    for i in range(1, n_days):  # Skip today (i=0), start from yesterday
        d = today - timedelta(days=i)
        # HK races most commonly on Wed(2), Sat(5), Sun(6), occasionally others
        if d.weekday() in (0, 1, 2, 3, 5, 6):  # Mon-Thu, Sat, Sun (covers public holidays)
            candidates.append(d.strftime('%Y/%m/%d'))

    if not candidates:
        return []

    for date_str in candidates:
        if len(dates) >= max_meetings:
            break

        url = f"{RESULTS_BASE}?RaceDate={date_str}&RaceNo=1"
        try:
            resp = session.get(url, timeout=15)
            has_data = (resp.status_code == 200
                        and "Jockey" in resp.text
                        and "Trainer" in resp.text
                        and len(resp.text) > 5000)
            if has_data:
                dates.append(date_str)
                logger.info(f"Found meeting: {date_str}")
        except Exception:
            pass
        time.sleep(0.3)  # Be polite

    return dates


async def scrape_jockey_rankings() -> List[Dict]:
    """Scrape full-season jockey rankings from HKJC (JS-rendered page).

    Returns list of dicts: {name, rides, wins, seconds, thirds, fourths,
                            win_rate, place_rate, stakes}.
    """
    from playwright.async_api import async_playwright

    url = "https://racing.hkjc.com/racing/information/English/Jockey/JockeyRanking.aspx"
    results = []

    pw = await async_playwright().start()
    browser = None
    try:
        browser = await pw.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
            viewport={"width": 1440, "height": 900},
        )
        page = await context.new_page()
        await page.goto(url, wait_until="domcontentloaded", timeout=45000)
        # Wait for the ranking table to actually populate, instead of a blind
        # 5s sleep — the table is usually present <1s after domcontentloaded.
        # On timeout, fall through: the evaluate below handles the empty case.
        try:
            await page.wait_for_function(
                """() => {
                    for (const t of document.querySelectorAll('table')) {
                        const txt = t.textContent.toLowerCase();
                        if (t.querySelectorAll('tr').length >= 5 &&
                            txt.includes('jockey') && txt.includes('win')) return true;
                    }
                    return false;
                }""",
                timeout=10000,
            )
        except Exception:
            pass

        table_data = await page.evaluate("""
            () => {
                const tables = document.querySelectorAll('table');
                for (const table of tables) {
                    const rows = table.querySelectorAll('tr');
                    if (rows.length < 5) continue;
                    const text = table.textContent.toLowerCase();
                    if (!text.includes('jockey') || !text.includes('win')) continue;
                    const data = [];
                    for (const row of rows) {
                        const cells = Array.from(row.querySelectorAll('td, th'));
                        data.push(cells.map(c => c.textContent.trim()));
                    }
                    return data;
                }
                return [];
            }
        """)

        if not table_data or len(table_data) < 3:
            logger.warning("No jockey ranking table found")
        else:
            # Header rows: Row 0 = "Jockeys' Ranking", Row 1 = column names
            # Data starts at row 2
            # Columns: Jockey(0) | Win(1) | 2nd(2) | 3rd(3) | 4th(4) | 5th(5) | Total Rides(6) | Stakes(7)
            for row in table_data[2:]:
                if len(row) < 6:
                    continue
                name = row[0].strip()
                if not name or name.lower() in ('total', '', 'jockey'):
                    continue
                try:
                    wins = int(re.sub(r'[^\d]', '', row[1]) or 0)
                    seconds = int(re.sub(r'[^\d]', '', row[2]) or 0)
                    thirds = int(re.sub(r'[^\d]', '', row[3]) or 0)
                    rides = int(re.sub(r'[^\d]', '', row[6]) or 0) if len(row) > 6 else 0
                    if rides == 0:
                        rides = wins + seconds + thirds
                    if rides > 0:
                        results.append({
                            'name': name,
                            'rides': rides,
                            'wins': wins,
                            'places': wins + seconds + thirds,
                            'win_rate': round(wins / rides, 4) if rides else 0,
                            'place_rate': round((wins + seconds + thirds) / rides, 4) if rides else 0,
                        })
                except (ValueError, IndexError):
                    continue

    except Exception as e:
        logger.error(f"Jockey ranking scrape failed: {e}")
    finally:
        # close() must run even when the try body raised mid-scrape, otherwise
        # the headless Chromium process is orphaned (a prior real leak bug).
        if browser is not None:
            try:
                await browser.close()
            except Exception:
                pass
        await pw.stop()

    logger.info(f"Scraped {len(results)} jockey rankings")
    return results


async def scrape_trainer_rankings() -> List[Dict]:
    """Scrape full-season trainer rankings from HKJC (JS-rendered page)."""
    from playwright.async_api import async_playwright

    url = "https://racing.hkjc.com/racing/information/English/Trainers/TrainerRanking.aspx"
    results = []

    pw = await async_playwright().start()
    browser = None
    try:
        browser = await pw.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
            viewport={"width": 1440, "height": 900},
        )
        page = await context.new_page()
        await page.goto(url, wait_until="domcontentloaded", timeout=45000)
        # Wait for the ranking table to populate instead of a blind 5s sleep.
        try:
            await page.wait_for_function(
                """() => {
                    for (const t of document.querySelectorAll('table')) {
                        const txt = t.textContent.toLowerCase();
                        if (t.querySelectorAll('tr').length >= 5 &&
                            txt.includes('trainer') && txt.includes('win')) return true;
                    }
                    return false;
                }""",
                timeout=10000,
            )
        except Exception:
            pass

        table_data = await page.evaluate("""
            () => {
                const tables = document.querySelectorAll('table');
                for (const table of tables) {
                    const rows = table.querySelectorAll('tr');
                    if (rows.length < 5) continue;
                    const text = table.textContent.toLowerCase();
                    if (!text.includes('trainer') || !text.includes('win')) continue;
                    const data = [];
                    for (const row of rows) {
                        const cells = Array.from(row.querySelectorAll('td, th'));
                        data.push(cells.map(c => c.textContent.trim()));
                    }
                    return data;
                }
                return [];
            }
        """)

        if not table_data or len(table_data) < 3:
            logger.warning("No trainer ranking table found")
        else:
            # Same layout as jockey: Row 0 title, Row 1 column names, Row 2+ data
            # Columns: Trainer(0) | Win(1) | 2nd(2) | 3rd(3) | 4th(4) | 5th(5) | Total Runners(6) | Stakes(7)
            for row in table_data[2:]:
                if len(row) < 6:
                    continue
                name = row[0].strip()
                if not name or name.lower() in ('total', '', 'trainer'):
                    continue
                try:
                    wins = int(re.sub(r'[^\d]', '', row[1]) or 0)
                    seconds = int(re.sub(r'[^\d]', '', row[2]) or 0)
                    thirds = int(re.sub(r'[^\d]', '', row[3]) or 0)
                    runners = int(re.sub(r'[^\d]', '', row[6]) or 0) if len(row) > 6 else 0
                    if runners == 0:
                        runners = wins + seconds + thirds
                    if runners > 0:
                        results.append({
                            'name': name,
                            'runners': runners,
                            'wins': wins,
                            'places': wins + seconds + thirds,
                            'win_rate': round(wins / runners, 4) if runners else 0,
                            'place_rate': round((wins + seconds + thirds) / runners, 4) if runners else 0,
                        })
                except (ValueError, IndexError):
                    continue

    except Exception as e:
        logger.error(f"Trainer ranking scrape failed: {e}")
    finally:
        # close() must run even when the try body raised mid-scrape, otherwise
        # the headless Chromium process is orphaned (a prior real leak bug).
        if browser is not None:
            try:
                await browser.close()
            except Exception:
                pass
        await pw.stop()

    logger.info(f"Scraped {len(results)} trainer rankings")
    return results


async def _scrape_and_store_rankings(db):
    """Scrape HKJC rankings and merge into DB stats tables.

    HKJC full-season stats are more accurate than our DB-only stats
    (we only have ~10 meets vs ~80 in a full season). We use HKJC
    numbers when they have more rides/runners than our local data.
    """
    from datetime import datetime
    now = datetime.now().strftime('%Y-%m-%d')
    # Derive the season from the date instead of hardcoding — the literal
    # '2025-26' would mislabel every scraped row once the 2026-27 season opens
    # (~Jul 2026). Matches db.rebuild_stats(), which also uses _current_season().
    season = db._current_season()

    jockeys = await scrape_jockey_rankings()
    if jockeys:
        c = db.conn.cursor()
        for j in jockeys:
            c.execute("""
                INSERT INTO jockey_stats (name, season, rides, wins, places, win_rate, place_rate, last_updated)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    rides=excluded.rides, wins=excluded.wins, places=excluded.places,
                    win_rate=excluded.win_rate, place_rate=excluded.place_rate,
                    last_updated=excluded.last_updated
            """, (j['name'], season, j['rides'], j['wins'], j['places'],
                  j['win_rate'], j['place_rate'], now))
        db.conn.commit()
        logger.info(f"Updated {len(jockeys)} jockey rankings in DB")
    else:
        logger.warning("No jockey rankings scraped")

    trainers = await scrape_trainer_rankings()
    if trainers:
        c = db.conn.cursor()
        for t in trainers:
            c.execute("""
                INSERT INTO trainer_stats (name, season, runners, wins, places, win_rate, place_rate, last_updated)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    runners=excluded.runners, wins=excluded.wins, places=excluded.places,
                    win_rate=excluded.win_rate, place_rate=excluded.place_rate,
                    last_updated=excluded.last_updated
            """, (t['name'], season, t['runners'], t['wins'], t['places'],
                  t['win_rate'], t['place_rate'], now))
        db.conn.commit()
        logger.info(f"Updated {len(trainers)} trainer rankings in DB")
    else:
        logger.warning("No trainer rankings scraped")


async def main():
    parser = argparse.ArgumentParser(description="Scrape HKJC historical results")
    parser.add_argument("--date", help="Specific date (YYYY/MM/DD)")
    parser.add_argument("--days", type=int, default=60, help="Look back N days for meetings")
    parser.add_argument("--rankings", action="store_true", help="Scrape jockey/trainer season rankings")
    args = parser.parse_args()

    from horse_database import HorseDatabase
    db = HorseDatabase()

    if args.rankings:
        await _scrape_and_store_rankings(db)
        db.close()
        return

    if args.date:
        dates = [args.date]
    else:
        logger.info(f"Finding meeting dates in last {args.days} days...")
        dates = await get_recent_meeting_dates(args.days, max_meetings=60)

    if not dates:
        logger.warning("No meeting dates found")
        return

    total_races = 0
    total_runners = 0

    for date_str in dates:
        # Skip only meetings that look COMPLETE (contiguous 1..N races). A
        # truncated card — the signature of a transient mid-scrape failure —
        # must be allowed through, otherwise the gap is frozen forever
        # (2025/11/15 lost race 8 to the old `existing > 0` guard).
        stored = [dict(race_number=r[0], finishers=r[1], odds_rows=r[2], venue=r[3])
                  for r in db.conn.execute(
            """SELECT race_number, COUNT(*),
                      SUM(CASE WHEN win_odds>0 THEN 1 ELSE 0 END), MAX(venue)
               FROM race_results WHERE race_date = ? GROUP BY race_number""",
            (date_str,)
        ).fetchall()]
        stored_races = [r['race_number'] for r in stored]
        # A race ingested during HKJC's first-four partial publish has its
        # number present, so the contiguity check alone calls the card
        # complete and freezes the truncation in place (2026-09-06).
        partial = truncated_races(stored)
        cancelled = db.get_cancelled_races(date_str)
        if stored_races and _meeting_is_complete(stored_races, cancelled) and not partial:
            logger.info(f"Skipping {date_str} — already have "
                        f"{len(stored_races)} races in DB and {len(cancelled)} confirmed cancellations")
            continue
        if partial:
            logger.warning(f"{date_str} has partially-published race(s) "
                           f"{partial} (first-four publish or missing odds) "
                           f"— re-scraping to repair")
        if stored_races:
            missing = sorted(
                set(range(1, max(stored_races) + 1)) - set(stored_races) - cancelled
            )
            logger.warning(f"{date_str} is incomplete (missing race(s) "
                           f"{missing}) — re-scraping to repair")

        logger.info(f"Scraping results for {date_str}...")
        newly_cancelled = []
        races = await scrape_meeting_results(
            date_str, cancelled_race_numbers=newly_cancelled,
        )

        for race in races:
            db.clear_cancelled_race(date_str, race['race_no'])
        for race_number in newly_cancelled:
            db.record_cancelled_race(
                date_str, race_number, reason="confirmed by HKJC results page",
            )

        if races:
            db.ingest_race_day(races)
            n_runners = sum(len(r['entries']) for r in races)
            total_races += len(races)
            total_runners += n_runners
            logger.info(f"  Ingested {len(races)} races, {n_runners} runners")
        else:
            logger.info(f"  No results found for {date_str}")

        time.sleep(2)  # Be polite between meetings

    # Print summary
    total_db = db.conn.execute("SELECT COUNT(*) FROM race_results").fetchone()[0]
    total_dates = db.conn.execute("SELECT COUNT(DISTINCT race_date) FROM race_results").fetchone()[0]
    logger.info(f"\nDone! Scraped {total_races} races, {total_runners} runners")
    logger.info(f"DB now has {total_db} results across {total_dates} meeting dates")


if __name__ == "__main__":
    asyncio.run(main())
