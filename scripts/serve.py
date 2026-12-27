#!/usr/bin/env python3
"""Local dashboard server with refresh API.

Serves results/racing_dashboard.html at localhost:8080 and exposes:
  GET  /              → serves racing_dashboard.html
  GET  /api/status    → {'refreshing': bool, 'last_refresh': iso_ts, 'race_date': 'YYYY/MM/DD'}
  POST /api/refresh   → kicks off generate_predictions.py in background
                        Header: X-Race-Date: YYYY/MM/DD  (defaults to today)
  GET  /api/refresh/log → tail of last refresh's stdout

The dashboard's refresh button hits /api/refresh then polls /api/status.

Usage:
    python3 -m scripts.serve                    # Port 8080
    python3 -m scripts.serve --port 9000
    python3 -m scripts.serve --open             # Open browser on start
"""

import argparse
import http.server
import ipaddress
import json
import os
import re
import sqlite3
import subprocess
import sys
import threading
import webbrowser
from datetime import datetime
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / 'results'


class State:
    """Mutable server-wide state for refresh tracking."""
    refreshing = False
    lock = threading.Lock()
    last_refresh_ts = None
    last_refresh_date = None
    last_refresh_log = ""
    last_refresh_error = None


def _require_pre_race_entry(race_date: str, race: dict) -> None:
    """Reject placed-bet entry or correction at/after scheduled post or results."""
    if race.get('results_available') or any(
        horse.get('actual_position') not in (None, 0, '')
        for horse in (race.get('horses') or [])
    ):
        raise ValueError("placed bets can only be changed before results are available")
    try:
        race_day = datetime.strptime(race_date, '%Y/%m/%d').date()
        post_time = datetime.strptime(race.get('time', ''), '%H:%M').time()
    except (TypeError, ValueError) as exc:
        raise ValueError("race date and scheduled post time are required") from exc
    scheduled_post = datetime.combine(
        race_day, post_time, tzinfo=ZoneInfo('Asia/Hong_Kong')
    )
    if datetime.now(ZoneInfo('Asia/Hong_Kong')) >= scheduled_post:
        raise ValueError("placed bets can only be changed before scheduled post")


def run_refresh(race_date: str) -> None:
    """Execute generate_predictions.py for the given date."""
    State.last_refresh_log = ""
    State.last_refresh_error = None
    try:
        proc = subprocess.run(
            ['python3', 'generate_predictions.py', race_date],
            cwd=str(ROOT), capture_output=True, text=True, timeout=600,
        )
        State.last_refresh_log = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if proc.returncode != 0:
            State.last_refresh_error = f"exit code {proc.returncode}"
    except Exception as e:
        State.last_refresh_error = str(e)
        State.last_refresh_log = str(e)
    finally:
        State.last_refresh_ts = datetime.now().isoformat(timespec='seconds')
        State.last_refresh_date = race_date
        State.refreshing = False


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(RESULTS), **kwargs)

    def log_message(self, fmt, *args):
        # Quiet default access log except for API and errors
        msg = fmt % args
        if '/api/' in msg or ' 4' in msg[:30] or ' 5' in msg[:30]:
            sys.stderr.write(f"[{self.log_date_time_string()}] {msg}\n")

    def _send_json(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def _is_loopback_client(self):
        try:
            return ipaddress.ip_address(self.client_address[0]).is_loopback
        except ValueError:
            return False

    def do_GET(self):
        if self.path == '/' or self.path == '/dashboard':
            self.path = '/racing_dashboard.html'
        if self.path == '/api/status':
            self._send_json({
                'refreshing': State.refreshing,
                'last_refresh': State.last_refresh_ts,
                'race_date': State.last_refresh_date,
                'error': State.last_refresh_error,
            })
            return
        if self.path == '/api/refresh/log':
            self._send_json({'log': State.last_refresh_log[-4000:]})
            return
        parsed = urlsplit(self.path)
        if parsed.path == '/api/placed-bets':
            if not self._is_loopback_client():
                self._send_json({'error': 'placed-bet records are available only to local clients'}, status=403)
                return
            query = parse_qs(parsed.query)
            conn = None
            try:
                race_date = query.get('race_date', [''])[0]
                race_number_raw = query.get('race_number', [''])[0]
                if not re.fullmatch(r'\d{4}/\d{2}/\d{2}', race_date):
                    raise ValueError("race_date must use YYYY/MM/DD")
                if not re.fullmatch(r'\d{1,2}', race_number_raw):
                    raise ValueError("race_number must be an integer")
                race_number = int(race_number_raw)
                conn = sqlite3.connect(str(ROOT / 'tracking_data' / 'horse_history.db'))
                conn.row_factory = sqlite3.Row
                from betting.placed_bets import init_schema
                init_schema(conn)
                row = conn.execute("""
                    SELECT p.id, p.placed_at, p.ticket_json, p.actual_total_stake,
                           p.odds_snapshot_at
                    FROM placed_bet_log p
                    WHERE p.race_date=? AND p.race_number=?
                      AND NOT EXISTS (
                        SELECT 1 FROM placed_bet_log n WHERE n.supersedes_id=p.id
                      )
                    ORDER BY p.id DESC LIMIT 1
                """, (race_date, race_number)).fetchone()
                self._send_json(dict(row) if row else {'record': None})
            except (ValueError, sqlite3.Error) as exc:
                if conn:
                    conn.close()
                self._send_json({'error': str(exc)}, status=400)
            else:
                if conn:
                    conn.close()
            return
        # Disable caching for the dashboard so refreshes appear instantly
        if self.path.endswith('.html') or self.path.endswith('.json'):
            try:
                fp = Path(str(RESULTS)) / self.path.lstrip('/')
                data = fp.read_bytes()
                self.send_response(200)
                ct = 'text/html; charset=utf-8' if self.path.endswith('.html') else 'application/json'
                self.send_header('Content-Type', ct)
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            except FileNotFoundError:
                pass
        return super().do_GET()

    def do_POST(self):
        if self.path == '/api/placed-bets':
            conn = None
            try:
                if not self._is_loopback_client():
                    self._send_json({'error': 'placed-bet records are available only to local clients'}, status=403)
                    return
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 65536:
                    raise ValueError("request body must be between 1 and 65536 bytes")
                if 'application/json' not in self.headers.get('Content-Type', ''):
                    raise ValueError("Content-Type must be application/json")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("request body must be a JSON object")
                race_date = payload.get('race_date', '')
                race_number = payload.get('race_number')
                if not re.fullmatch(r'\d{4}/\d{2}/\d{2}', race_date):
                    raise ValueError("race_date must use YYYY/MM/DD")
                date_digits = race_date.replace('/', '')
                race_path = RESULTS / f'race_data_{date_digits}.json'
                races = json.loads(race_path.read_text())
                race = next((r for r in races
                             if r.get('race_number') == race_number), None)
                if not race or not race.get('bet_ticket'):
                    raise ValueError("no frozen ticket found in dashboard data")
                _require_pre_race_entry(race_date, race)
                ticket = race['bet_ticket']
                bet_indices = [s.get('ticket_index') for s in payload.get('selections', [])
                               if isinstance(s, dict)]
                chosen = [ticket['bets'][i] for i in bet_indices
                          if isinstance(i, int) and 0 <= i < len(ticket.get('bets', []))]
                leg_numbers = {int(leg['number']) for bet in chosen
                               for leg in bet.get('legs', []) if leg.get('number') is not None}
                odds_by_number = {
                    str(h['number']): {
                        'win_odds': h.get('win_odds'),
                        'place_odds': h.get('place_odds'),
                    }
                    for h in race.get('horses', [])
                    if h.get('number') in leg_numbers
                }
                conn = sqlite3.connect(str(ROOT / 'tracking_data' / 'horse_history.db'))
                conn.row_factory = sqlite3.Row
                from betting.placed_bets import (
                    init_schema, normalize_legacy_hkt_timestamp,
                    record_selected_frozen_bets,
                )
                init_schema(conn)
                has_prediction_log = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' "
                    "AND name='prediction_log'"
                ).fetchone()
                if has_prediction_log and conn.execute(
                    'SELECT 1 FROM prediction_log WHERE race_date=? AND race_number=? '
                    'AND results_filled=1 LIMIT 1', (race_date, race_number),
                ).fetchone():
                    raise ValueError("placed bets cannot be changed after results are recorded")
                db_ticket_row = conn.execute(
                    'SELECT ticket_json FROM race_bet_ticket WHERE race_date=? AND race_number=?',
                    (race_date, race_number),
                ).fetchone()
                if not db_ticket_row:
                    raise ValueError("no frozen ticket exists in the database")
                db_ticket = json.loads(db_ticket_row['ticket_json'])
                if db_ticket.get('bets') != ticket.get('bets'):
                    raise ValueError("dashboard ticket is stale; refresh before recording")
                request_id = payload.get('request_id')
                prior_request = conn.execute(
                    'SELECT id, placed_at, actual_total_stake FROM placed_bet_log WHERE request_id=?',
                    (request_id,),
                ).fetchone()
                record_id = record_selected_frozen_bets(
                    conn, race_date=race_date, race_number=race_number,
                    request_id=request_id,
                    placed_at=(prior_request['placed_at'] if prior_request else
                               datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat(timespec='seconds')),
                    odds_snapshot_at=normalize_legacy_hkt_timestamp(
                        ticket.get('odds_snapshot_at') or ticket.get('generated_at')),
                    odds_snapshot={'runners': odds_by_number},
                    selections=payload.get('selections'),
                    supersedes_id=payload.get('supersedes_id'),
                )
                record = conn.execute(
                    'SELECT actual_total_stake, placed_at FROM placed_bet_log WHERE id=?',
                    (record_id,),
                ).fetchone()
                conn.close()
                conn = None
                self._send_json({'id': record_id,
                                 'actual_total_stake': record['actual_total_stake'],
                                 'placed_at': record['placed_at']})
            except (ValueError, KeyError, TypeError, json.JSONDecodeError,
                    sqlite3.Error, OSError, UnicodeDecodeError) as exc:
                if conn:
                    conn.close()
                self._send_json({'error': str(exc)}, status=400)
            return
        if self.path == '/api/refresh':
            race_date = (self.headers.get('X-Race-Date')
                         or datetime.now().strftime('%Y/%m/%d'))
            # Validate before passing to subprocess — even with shell=False,
            # an unvalidated string lets any loopback caller spawn unlimited
            # background python processes.
            if not re.fullmatch(r'\d{4}/\d{2}/\d{2}', race_date):
                self._send_json({'error': 'invalid race_date, expected YYYY/MM/DD'}, status=400)
                return
            with State.lock:
                if State.refreshing:
                    self._send_json({'error': 'already refreshing'}, status=409)
                    return
                State.refreshing = True
            threading.Thread(target=run_refresh, args=(race_date,), daemon=True).start()
            self._send_json({'status': 'started', 'race_date': race_date})
            return
        self.send_response(404)
        self.end_headers()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--open', action='store_true', help='Open browser on start')
    args = parser.parse_args()

    server = http.server.ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"Dashboard server running at {url}")
    print("Endpoints:")
    print(f"  Dashboard:  {url}")
    print(f"  Status:     {url}api/status")
    print(f"  Refresh:    POST {url}api/refresh (header X-Race-Date: YYYY/MM/DD)")
    print("Press Ctrl+C to stop.\n")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.shutdown()


if __name__ == '__main__':
    main()
