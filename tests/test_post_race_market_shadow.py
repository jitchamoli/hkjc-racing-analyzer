"""The pre-off movement report runs automatically after results ingestion."""
from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / 'scripts' / 'post_race.py'


def _run_calls():
    tree = ast.parse(SRC.read_text())
    calls = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Name) or node.func.id != '_run':
            continue
        label = node.args[0].value if node.args and isinstance(node.args[0], ast.Constant) else ''
        command = [item.value for item in node.args[1].elts
                   if isinstance(item, ast.Constant)] if len(node.args) > 1 and isinstance(node.args[1], ast.List) else []
        required = next((kw.value.value for kw in node.keywords
                         if kw.arg == 'required' and isinstance(kw.value, ast.Constant)), True)
        calls.append((node.lineno, label, command, required))
    return sorted(calls)


def test_market_shadow_report_runs_after_results_and_before_dump():
    calls = _run_calls()
    ingest = next(call for call in calls if 'results_fetcher.py' in call[2])
    shadow = next(call for call in calls if 'scripts.preoff_market_shadow' in call[2])
    dump = next(call for call in calls if 'dump' in call[1].lower())

    assert '--report' in shadow[2]
    assert '--date' in shadow[2]
    assert shadow[3] is False
    assert ingest[0] < shadow[0] < dump[0]
