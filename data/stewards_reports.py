"""Fetch and join official HKJC racing-incident reports."""
from __future__ import annotations

from datetime import datetime
import re
import sqlite3
from typing import Iterable
from urllib.parse import quote
from zoneinfo import ZoneInfo

import requests
from bs4 import BeautifulSoup


REPORT_URL = 'https://racing.hkjc.com/en-us/local/information/archive/racereportfull'
_RACE_RE = re.compile(r'Race\s*:\s*(\d+)', re.IGNORECASE)
_BRAND_RE = re.compile(r'\s+\([A-Z]\d+\)\s*$')
_INCIDENT_TERMS = {
    'TRAFFIC': ('checked', 'hampered', 'held up', 'crowded', 'restricted room',
                'clear running', 'interference', 'lost its rightful running',
                'not fully tested', 'could not be tested'),
    'WIDE_TRIP': ('raced wide', 'without cover'),
    'START': ('slow to begin', 'jumped awkwardly', 'jumped only fairly',
              'missed the start', 'blundered', 'became unbalanced'),
    'VETERINARY': ('found to be lame', 'found the horse to be lame', 'bled',
                   'blood in the horse', 'abnormal heart', 'irregular heart',
                   'respiratory noise', 'airway abnormality',
                   'substantial amount of blood'),
    'VET_FOLLOWUP': ('before being allowed to race again',
                     'requires further assessment'),
}


def incident_flags(text: str) -> list[str]:
    """Conservative keyword tags for review; these are not model labels."""
    normalized = (text or '').casefold()
    if ('did not show any significant findings' in normalized
            or 'did not show significant findings' in normalized):
        normalized = re.sub(r'veterinary inspection[^.]*\.', '', normalized)
    return [tag for tag, terms in _INCIDENT_TERMS.items()
            if any(term in normalized for term in terms)]


def init_schema(conn: sqlite3.Connection) -> None:
    conn.execute('''
        CREATE TABLE IF NOT EXISTS race_incident_reports (
            race_date TEXT NOT NULL,
            race_number INTEGER NOT NULL,
            horse_number INTEGER NOT NULL,
            horse_name TEXT NOT NULL,
            placing TEXT NOT NULL DEFAULT '',
            incident_text TEXT NOT NULL,
            source_url TEXT NOT NULL,
            fetched_at TEXT NOT NULL,
            PRIMARY KEY (race_date, race_number, horse_number)
        )
    ''')
    conn.execute('''
        CREATE INDEX IF NOT EXISTS idx_incident_horse_date
        ON race_incident_reports(horse_name, race_date)
    ''')


def parse_report(html: str, race_date: str) -> list[dict] | None:
    """Parse official report rows; None means the page is not for this date."""
    soup = BeautifulSoup(html or '', 'html.parser')
    selected = soup.select_one('#selects option[selected]')
    if selected is None or selected.get('value') != race_date:
        return None

    rows = []
    for table in soup.select('table.rirr'):
        header = table.find_previous('p', class_='moreClum')
        match = _RACE_RE.search(header.get_text(' ', strip=True)) if header else None
        if not match:
            continue
        race_number = int(match.group(1))
        for tr in table.select('tbody tr'):
            cells = tr.find_all('td', recursive=False)
            if len(cells) < 7:
                continue
            horse_number_text = cells[1].get_text(' ', strip=True)
            if not horse_number_text.isdigit():
                continue
            horse_number = int(horse_number_text)
            horse_name = _BRAND_RE.sub('', cells[3].get_text(' ', strip=True)).strip()
            incident = cells[6].get_text(' ', strip=True)
            if not horse_name or not incident:
                continue
            rows.append({
                'race_date': race_date,
                'race_number': race_number,
                'horse_number': horse_number,
                'horse_name': horse_name,
                'placing': cells[0].get_text(' ', strip=True),
                'incident_text': incident,
            })
    return rows


def archive_dates(html: str) -> set[str]:
    """Return meeting dates currently offered by HKJC's report archive."""
    soup = BeautifulSoup(html or '', 'html.parser')
    return {option.get('value', '') for option in soup.select('#selects option')
            if re.fullmatch(r'\d{4}/\d{2}/\d{2}', option.get('value', ''))}


def fetch_report(race_date: str, timeout: float = 30.0) -> list[dict] | None:
    """Fetch one official meeting report, rejecting redirects to another date."""
    response = requests.get(
        REPORT_URL, params={'date': race_date}, timeout=timeout,
        headers={'User-Agent': 'Mozilla/5.0 (compatible; HKJCRacingAnalyzer/1.0)'},
    )
    response.raise_for_status()
    return parse_report(response.text, race_date)


def fetch_archive_dates(reference_date: str, timeout: float = 30.0) -> set[str]:
    response = requests.get(
        REPORT_URL, params={'date': reference_date}, timeout=timeout,
        headers={'User-Agent': 'Mozilla/5.0 (compatible; HKJCRacingAnalyzer/1.0)'},
    )
    response.raise_for_status()
    return archive_dates(response.text)


def store_report(conn: sqlite3.Connection, race_date: str,
                 rows: Iterable[dict]) -> int:
    """Upsert parsed official runner rows and return the number stored."""
    rows = list(rows)
    if not rows:
        return 0
    fetched_at = datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat(timespec='seconds')
    source_url = f'{REPORT_URL}?date={quote(race_date, safe="")}'
    conn.executemany('''
        INSERT INTO race_incident_reports
            (race_date,race_number,horse_number,horse_name,placing,
             incident_text,source_url,fetched_at)
        VALUES (?,?,?,?,?,?,?,?)
        ON CONFLICT(race_date,race_number,horse_number) DO UPDATE SET
            horse_name=excluded.horse_name, placing=excluded.placing,
            incident_text=excluded.incident_text, source_url=excluded.source_url,
            fetched_at=excluded.fetched_at
    ''', [(
        row['race_date'], row['race_number'], row['horse_number'],
        row['horse_name'], row['placing'], row['incident_text'], source_url,
        fetched_at,
    ) for row in rows])
    conn.commit()
    return len(rows)


def recent_runs_with_incidents(conn: sqlite3.Connection, horse_name: str,
                               before_date: str, limit: int = 5) -> list[dict]:
    """Return prior performance and official incident text, newest first."""
    rows = conn.execute('''
        SELECT rr.race_date, rr.race_number, rr.venue, rr.distance,
               rr.finish_position, rr.margin, rr.running_position,
               rr.sectional_times, ir.incident_text
        FROM race_results rr
        LEFT JOIN race_incident_reports ir
          ON ir.race_date=rr.race_date AND ir.race_number=rr.race_number
         AND ir.horse_number=rr.horse_number
        WHERE UPPER(rr.horse_name)=UPPER(?) AND rr.race_date < ?
        ORDER BY rr.race_date DESC, rr.race_number DESC
        LIMIT ?
    ''', (horse_name, before_date, max(1, int(limit)))).fetchall()
    history = [dict(row) if isinstance(row, sqlite3.Row) else {
        'race_date': row[0], 'race_number': row[1], 'venue': row[2],
        'distance': row[3], 'finish_position': row[4], 'margin': row[5],
        'running_position': row[6], 'sectional_times': row[7],
        'incident_text': row[8],
    } for row in rows]
    for run in history:
        run['incident_flags'] = incident_flags(run.get('incident_text'))
    return history
