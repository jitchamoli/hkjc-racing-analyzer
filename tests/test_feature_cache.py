"""Backtest feature-cache invariants — opt-in, schema-aware, atomic."""
import numpy as np
import pytest

from data import feature_cache as fc
from ml.feature_schema import NUM_FEATURES

_REAL_DB_SIGNATURE = fc._db_signature


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    """Each test gets its own cache dir + clean state."""
    monkeypatch.setattr(fc, "CACHE_DIR", tmp_path)
    # Force a known db signature so cache_path is deterministic per-test
    monkeypatch.setattr(fc, "_db_signature", lambda: "deadbeef")
    yield
    fc.disable()


class TestCacheOptIn:
    def test_disabled_by_default(self):
        assert fc.is_enabled() is False

    def test_get_returns_none_when_disabled(self):
        assert fc.get("2026/05/13", 1, "PODIUM") is None

    def test_put_is_noop_when_disabled(self):
        # Should not raise; should not store
        fc.put("2026/05/13", 1, "PODIUM", np.zeros(NUM_FEATURES, dtype=np.float32))
        fc.enable()
        assert fc.get("2026/05/13", 1, "PODIUM") is None


class TestCacheRoundtrip:
    def test_put_then_get_returns_same_vector(self):
        fc.enable()
        vec = np.arange(NUM_FEATURES, dtype=np.float32)
        fc.put("2026/05/13", 1, "PODIUM", vec)
        out = fc.get("2026/05/13", 1, "PODIUM")
        assert out is not None
        np.testing.assert_array_equal(out, vec)

    def test_miss_returns_none(self):
        fc.enable()
        assert fc.get("2026/05/13", 99, "MISSING") is None

    def test_wrong_shape_is_rejected(self):
        fc.enable()
        bad = np.zeros(NUM_FEATURES + 5, dtype=np.float32)
        fc.put("2026/05/13", 1, "BAD", bad)
        assert fc.get("2026/05/13", 1, "BAD") is None


class TestCachePersistence:
    def test_save_and_reload_preserves_entries(self, tmp_path):
        fc.enable()
        vecs = {
            ("2026/05/13", 1, "PODIUM"): np.arange(NUM_FEATURES, dtype=np.float32),
            ("2026/05/13", 2, "SETANTA"): np.arange(NUM_FEATURES, dtype=np.float32) * 0.5,
        }
        for (rd, rn, hn), v in vecs.items():
            fc.put(rd, rn, hn, v)
        fc.save()
        # Re-enable on the same dir → loads the file
        fc.disable()
        fc.enable()
        for (rd, rn, hn), v in vecs.items():
            out = fc.get(rd, rn, hn)
            assert out is not None
            np.testing.assert_array_equal(out, v)

    def test_save_is_atomic_no_partial_files_left(self, tmp_path):
        fc.enable()
        fc.put("2026/05/13", 1, "X", np.zeros(NUM_FEATURES, dtype=np.float32))
        fc.save()
        # Only the final .npz file, no .tmp leftovers
        files = sorted(p.name for p in tmp_path.glob("*"))
        assert files == [f"features_v{NUM_FEATURES}_deadbeef.npz"], (
            f"unexpected files: {files}"
        )


class TestCacheInvalidation:
    def test_cache_path_includes_schema_and_signature(self, monkeypatch):
        monkeypatch.setattr(fc, "_db_signature", lambda: "cafebabe")
        path = fc._cache_path()
        assert f"v{NUM_FEATURES}" in path.name  # tied to current schema count
        assert "cafebabe" in path.name  # data signature

    def test_different_signature_writes_to_different_file(self, monkeypatch, tmp_path):
        # Run 1: signature X
        monkeypatch.setattr(fc, "_db_signature", lambda: "sig00001")
        fc.enable()
        fc.put("2026/05/13", 1, "X", np.zeros(NUM_FEATURES, dtype=np.float32))
        fc.save()
        # Run 2: signature changes (simulates new data OR backfill in place)
        monkeypatch.setattr(fc, "_db_signature", lambda: "sig00002")
        fc.disable()
        fc.enable()
        # Cache for the new signature should be empty — different file
        assert fc.get("2026/05/13", 1, "X") is None
        files = sorted(p.name for p in tmp_path.glob("*.npz"))
        assert f"features_v{NUM_FEATURES}_sig00001.npz" in files

    def test_db_signature_changes_when_feature_source_column_changes(self, tmp_path, monkeypatch):
        import sqlite3

        db_path = tmp_path / "history.db"
        conn = sqlite3.connect(db_path)
        conn.executescript("""
            CREATE TABLE race_results (
                race_date TEXT, race_number INTEGER, horse_name TEXT,
                finish_position INTEGER, going TEXT
            );
            CREATE TABLE renavon_horses (horse_name TEXT, sire TEXT);
            INSERT INTO race_results VALUES ('2026/05/13', 1, 'HORSE A', 1, 'GOOD');
            INSERT INTO renavon_horses VALUES ('HORSE A', 'SIRE A');
        """)
        conn.commit()
        conn.close()
        monkeypatch.setattr(fc.config, "DB_PATH", db_path)
        monkeypatch.setattr(fc, "_db_signature", _REAL_DB_SIGNATURE)

        before = fc._db_signature()
        conn = sqlite3.connect(db_path)
        conn.execute("UPDATE race_results SET going='SOFT'")
        conn.commit()
        conn.close()

        assert fc._db_signature() != before

    def test_db_signature_fails_closed_when_database_is_unavailable(self, tmp_path, monkeypatch):
        import sqlite3

        monkeypatch.setattr(fc.config, "DB_PATH", tmp_path / "missing.db")
        monkeypatch.setattr(fc, "_db_signature", _REAL_DB_SIGNATURE)

        with pytest.raises(sqlite3.OperationalError):
            fc._db_signature()
        assert not (tmp_path / "missing.db").exists()
