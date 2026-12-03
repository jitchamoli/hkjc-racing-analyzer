import pickle
import stat

import pytest

from scripts import exp_top2_model as experiment


def test_experiment_artifact_uses_private_directory_and_atomic_file(tmp_path, monkeypatch):
    model_dir = tmp_path / "private-cache"
    monkeypatch.setattr(experiment, "TOP2_MODEL_PATH", model_dir / "model.pkl")
    payload = {"model": "model", "calibrator": "calibrator", "metrics": {"n": 1}}

    experiment.save_top2(payload["model"], payload["calibrator"], payload["metrics"])

    assert stat.S_IMODE(model_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(experiment.TOP2_MODEL_PATH.stat().st_mode) == 0o600
    assert experiment.load_top2() == {
        **payload,
        "n_features": experiment.NUM_FEATURES,
        "feature_names": list(experiment.FEATURE_NAMES),
    }
    assert list(model_dir.iterdir()) == [experiment.TOP2_MODEL_PATH]


def test_experiment_loader_rejects_symlinked_pickle(tmp_path, monkeypatch):
    model_dir = tmp_path / "private-cache"
    model_dir.mkdir(mode=0o700)
    target = tmp_path / "external.pkl"
    with target.open("wb") as handle:
        pickle.dump({"model": "attacker payload"}, handle)
    artifact = model_dir / "model.pkl"
    artifact.symlink_to(target)
    monkeypatch.setattr(experiment, "TOP2_MODEL_PATH", artifact)

    with pytest.raises((OSError, ValueError)):
        experiment.load_top2()
