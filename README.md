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
./raceday finish YYYY/MM/DD   # finish ingestion, reports and database dump
```

Repeat `live` during the meeting. It can refresh tickets before a race starts;
started races are frozen. The latest dashboard is
`results/racing_dashboard.html`.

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

Use frozen-ticket replay for the recorded recommendations; synthetic top-N
backtests are not actual ticket ROI. Backtests using closing odds can be
optimistic compared with prices available before the race.

The feature schema is maintained in `ml/feature_schema.py`. The frozen
`race_bet_ticket` is the source of truth for dashboard, WhatsApp and replay
consistency. RacingAPI credentials are optional and are not required for the
HKJC workflow; other jurisdiction ingestion currently depends on that inactive
subscription.

More detail: [model](docs/ml-model.md) · [dashboard](docs/dashboard.md) ·
[betting and validation](docs/betting-strategy.md) · [data](docs/renavon.md).
