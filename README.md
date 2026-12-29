# HKJC Horse Racing Analyzer

Race-day analysis and decision support for Hong Kong racing. The tool combines
HKJC race data, historical form, market odds and a calibrated ML model to
generate a dashboard and frozen bet tickets.

> No durable positive betting edge has been demonstrated. Treat outputs as
> analysis, not financial advice. Gamble responsibly.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
playwright install chromium
```

## Race Day

Run from the repository root. Use the actual meeting date (`YYYY/MM/DD`):

```bash
./raceday start  YYYY/MM/DD   # generate predictions and shadow records
./raceday live   YYYY/MM/DD   # refresh odds/predictions and merge results
./raceday monitor YYYY/MM/DD  # poll before each race; leave running
./raceday finish YYYY/MM/DD   # finish ingestion, reports and database dump
```

`live` is a one-shot refresh. `monitor` refreshes every five minutes starting
30 minutes before each scheduled post, then every minute in the final five
minutes. It refreshes odds and the current HKJC race-card fields and may update
pre-race tickets; tickets are frozen at scheduled post. Keep the monitor process
running through the meeting. During later races it rechecks results from prior
races after each refresh, so delayed HKJC publication need not wait for finish.
The latest dashboard is `results/racing_dashboard.html`.
Each live generation stores immutable per-refresh runner, odds, rank and ticket
snapshots for shadow analysis (timestamps are second-resolution). After results land, run
`raceday finish` runs the report automatically. To run it manually, use
`python3 -m scripts.preoff_market_shadow --report [--date YYYY/MM/DD]` to compare
hit rates, as-of ticket ROI and closing-line value; this report never changes
production rankings or bets.

## Project Structure

```text
.
├── core/             # Fetching, race analysis, scoring and recommendations
├── ml/               # Feature schema, model training, inference and integrity
├── betting/          # Edge calculations, ticket sizing and bankroll rules
├── dashboard/        # Prediction generation, tickets, HTML and result merging
├── data/             # Database access, scrapers and odds snapshots
├── monitor/          # Race-day odds monitoring
├── scripts/          # Race-day commands, replay, training and diagnostics
├── tests/            # Unit, integration, contract and browser tests
├── models/           # Model artifacts and integrity checksums
├── results/          # Generated dashboards and race records
├── tracking_data/    # Forward logs, reports and database backups
├── training_data/    # Training inputs
└── docs/             # Current references and dated audit reports
```

## Development

```bash
python3 -m pytest -q
python3 -m scripts.validate_hk --report --replay
```

Use `--replay` to score frozen recommendation tickets, or
`--placed-replay-from YYYY/MM/DD` to replay user-confirmed placed bets.
Synthetic top-N backtests are not actual ticket ROI. Backtests using closing
odds can be optimistic compared with prices available before the race.

The feature schema is maintained in `ml/feature_schema.py`. The frozen
`race_bet_ticket` is the recommendation record used for dashboard, WhatsApp and
recommendation replay consistency. `placed_bet_log` stores user-confirmed
wagers and actual stakes; entries and corrections are accepted only before
scheduled post. Official incident reports and odds-movement analysis are
research/shadow data and do not change production rankings. Optional
non-HKJC data integrations may require third-party credentials.

More detail: [model](docs/ml-model.md) · [dashboard](docs/dashboard.md) ·
[betting and validation](docs/betting-strategy.md) · [data](docs/renavon.md).
