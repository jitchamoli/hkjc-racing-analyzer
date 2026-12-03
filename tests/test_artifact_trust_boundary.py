import hashlib
import pickle

import pytest

from ml.integrity import IntegrityError, _read_verified_pickle, write_checksummed_bytes


def test_verified_artifact_loads_from_user_owned_directory(tmp_path):
    path = tmp_path / "model.pkl"
    write_checksummed_bytes(path, pickle.dumps({"ok": True}))

    assert _read_verified_pickle(path, "test model") == {"ok": True}


def test_group_writable_artifact_is_rejected_before_unpickling(tmp_path, monkeypatch):
    path = tmp_path / "model.pkl"
    raw = pickle.dumps({"ok": True})
    path.write_bytes(raw)
    path.with_suffix(".sha256").write_text(hashlib.sha256(raw).hexdigest())
    path.chmod(0o660)

    def unexpected_load(_raw):
        pytest.fail("pickle.loads ran before the insecure file was rejected")

    monkeypatch.setattr(pickle, "loads", unexpected_load)
    with pytest.raises(IntegrityError, match="group/world-writable"):
        _read_verified_pickle(path, "test model")


def test_group_writable_artifact_directory_is_rejected(tmp_path):
    path = tmp_path / "model.pkl"
    write_checksummed_bytes(path, pickle.dumps({"ok": True}))
    tmp_path.chmod(0o770)
    try:
        with pytest.raises(IntegrityError, match="directory is group/world-writable"):
            _read_verified_pickle(path, "test model")
    finally:
        tmp_path.chmod(0o700)


def test_pickle_symlink_is_rejected(tmp_path):
    actual = tmp_path / "actual.pkl"
    write_checksummed_bytes(actual, pickle.dumps({"ok": True}))
    link = tmp_path / "model.pkl"
    link.symlink_to(actual)
    actual.with_suffix(".sha256").replace(link.with_suffix(".sha256"))

    with pytest.raises(IntegrityError, match="securely read"):
        _read_verified_pickle(link, "test model")


def test_asof_person_stats_only_accept_known_sql_columns(tmp_path):
    from data.database import HorseDatabase

    db = HorseDatabase(str(tmp_path / "races.db"))
    try:
        with pytest.raises(ValueError, match="Unsupported person-stat column"):
            db._person_stats_asof("jockey; DROP TABLE race_results", "Rider", "2026/12/01")
        assert db._person_stats_asof("jockey", "Rider", "2026/12/01") is None
    finally:
        db.conn.close()
