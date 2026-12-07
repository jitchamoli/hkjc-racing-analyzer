from pathlib import Path
import os
import subprocess
import sys

import pytest

from train_ml_model import (
    refresh_production_artifacts,
    snapshot_production_artifacts,
    train_and_publish_model,
)
from ml.artifact_lock import persist_artifact_snapshot, production_artifact_lock


def _write_artifacts(model_dir: Path, values: dict[str, str]) -> None:
    model_dir.mkdir()
    for name, value in values.items():
        (model_dir / name).write_text(value)


def test_refresh_keeps_previous_artifacts_when_calibration_fails(tmp_path):
    model_dir = tmp_path / "models"
    old = {
        "hkjc_racing_model.pkl": "old-model",
        "hkjc_racing_model.sha256": "old-model-sha",
        "blend_calibrator.pkl": "old-blend",
        "blend_calibrator.sha256": "old-blend-sha",
        "pure_calibrator.pkl": "old-pure",
        "pure_calibrator.sha256": "old-pure-sha",
    }
    _write_artifacts(model_dir, old)
    snapshot = snapshot_production_artifacts(model_dir)
    (model_dir / "hkjc_racing_model.pkl").write_text("new-model")
    (model_dir / "hkjc_racing_model.sha256").write_text("new-model-sha")

    def refresh(name):
        if name == "scripts.calibrate_pure":
            raise RuntimeError("fit failed")
        (model_dir / "blend_calibrator.pkl").write_text("new-blend")

    try:
        refresh_production_artifacts(model_dir, snapshot, refresh,
                                     validate=lambda: None)
    except RuntimeError:
        pass
    else:
        raise AssertionError("calibration failure should abort the artifact refresh")

    assert {p.name: p.read_text() for p in model_dir.iterdir()} == old


def test_training_failure_restores_model_and_checksum(tmp_path, monkeypatch):
    model_dir = tmp_path / "models"
    old = {
        "hkjc_racing_model.pkl": "old-model",
        "hkjc_racing_model.sha256": "old-checksum",
        "blend_calibrator.pkl": "old-blend",
        "blend_calibrator.sha256": "old-blend-checksum",
        "pure_calibrator.pkl": "old-pure",
        "pure_calibrator.sha256": "old-pure-checksum",
    }
    _write_artifacts(model_dir, old)
    monkeypatch.setattr("config.MODEL_DIR", model_dir)

    class FailingModel:
        MODEL_DIR = model_dir
        MODEL_FILE = model_dir / "hkjc_racing_model.pkl"

        def train(self, *args, **kwargs):
            raise RuntimeError("training failed")

    with pytest.raises(RuntimeError, match="training failed"):
        train_and_publish_model(FailingModel(), [], [], [], [], [])

    assert {name: (model_dir / name).read_text() for name in old} == old
    assert not list(model_dir.glob("*.bak"))
    assert not (model_dir / ".production-artifact-transaction").exists()


def test_pure_calibrator_runs_fit_when_training_holds_artifact_lock(monkeypatch):
    import scripts.calibrate_pure as calibrate_pure

    called = []
    monkeypatch.setenv("HKJC_PRODUCTION_ARTIFACT_LOCK_HELD", "1")
    monkeypatch.setattr(sys, "argv", ["calibrate_pure"])
    monkeypatch.setattr(calibrate_pure, "collect_pairs", lambda last_n: ([], []))
    monkeypatch.setattr(calibrate_pure, "fit_and_save", lambda probs, labels: called.append(True))

    assert calibrate_pure.main() == 0
    assert called == [True]


def test_refresh_keeps_new_artifacts_when_both_calibrators_succeed(tmp_path):
    model_dir = tmp_path / "models"
    old = {
        "hkjc_racing_model.pkl": "old-model",
        "hkjc_racing_model.sha256": "old-model-sha",
        "blend_calibrator.pkl": "old-blend",
        "blend_calibrator.sha256": "old-blend-sha",
        "pure_calibrator.pkl": "old-pure",
        "pure_calibrator.sha256": "old-pure-sha",
    }
    _write_artifacts(model_dir, old)
    snapshot = snapshot_production_artifacts(model_dir)
    for name in ("hkjc_racing_model.pkl", "hkjc_racing_model.sha256"):
        (model_dir / name).write_text("new-" + name)

    def refresh(name):
        artifact = "blend" if name.endswith("blend") else "pure"
        (model_dir / f"{artifact}_calibrator.pkl").write_text(f"new-{artifact}")

    refresh_production_artifacts(model_dir, snapshot, refresh,
                                 validate=lambda: None)

    assert (model_dir / "blend_calibrator.pkl").read_text() == "new-blend"
    assert (model_dir / "pure_calibrator.pkl").read_text() == "new-pure"
    assert not list(model_dir.glob("*.transaction-backup"))


def test_next_artifact_reader_recovers_a_crashed_refresh(tmp_path, monkeypatch):
    model_dir = tmp_path / 'models'
    old = {name: 'prior-' + name for name in (
        'hkjc_racing_model.pkl', 'hkjc_racing_model.sha256',
        'blend_calibrator.pkl', 'blend_calibrator.sha256',
        'pure_calibrator.pkl', 'pure_calibrator.sha256',
    )}
    _write_artifacts(model_dir, old)
    monkeypatch.setattr('config.MODEL_DIR', model_dir)
    persist_artifact_snapshot(model_dir)
    for name in old:
        (model_dir / name).write_text('partial-new-' + name)

    with production_artifact_lock():
        assert {name: (model_dir / name).read_text() for name in old} == old

    assert not (model_dir / '.production-artifact-transaction').exists()


def test_artifact_lock_is_reentrant_for_nested_runtime_loads(tmp_path, monkeypatch):
    monkeypatch.setattr('config.MODEL_DIR', tmp_path / 'models')
    with production_artifact_lock():
        with production_artifact_lock():
            assert True


def test_inherited_lock_marker_avoids_subprocess_deadlock(tmp_path, monkeypatch):
    model_dir = tmp_path / 'models'
    monkeypatch.setattr('config.MODEL_DIR', model_dir)
    env = os.environ.copy()
    env['HKJC_PRODUCTION_ARTIFACT_LOCK_HELD'] = '1'
    env['HKJC_TEST_MODEL_DIR'] = str(model_dir)
    code = (
        'import os, config; from pathlib import Path; '
        'config.MODEL_DIR = Path(os.environ["HKJC_TEST_MODEL_DIR"]); '
        'from ml.artifact_lock import production_artifact_lock; '
        'ctx = production_artifact_lock(); ctx.__enter__(); '
        'ctx.__exit__(None, None, None)'
    )
    with production_artifact_lock():
        subprocess.run([sys.executable, '-c', code], env=env, check=True,
                       timeout=5, capture_output=True, text=True)


def test_training_child_preserves_disabled_calibrator_caches(monkeypatch):
    import betting.edge_calculator as edge_calculator
    import core.analyzer as analyzer_module
    import core.scorer as scorer

    monkeypatch.setenv('HKJC_PRODUCTION_ARTIFACT_LOCK_HELD', '1')
    monkeypatch.setattr(analyzer_module, '_MLAnalyzer', lambda: object())
    scorer._BLEND_CALIBRATOR = None
    scorer._BLEND_CALIBRATOR_LOADED = True
    edge_calculator._PURE_CALIBRATOR = None
    edge_calculator._PURE_CALIBRATOR_LOADED = True
    analyzer = analyzer_module.CombinedRaceAnalyzer()
    try:
        assert scorer._BLEND_CALIBRATOR is None
        assert edge_calculator._PURE_CALIBRATOR is None
    finally:
        analyzer.close()
        scorer.reset_blend_calibrator_cache()
        edge_calculator.reset_pure_calibrator_cache()
