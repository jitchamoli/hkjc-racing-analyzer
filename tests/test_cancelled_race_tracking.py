from data.database import HorseDatabase


def test_cancelled_races_persist_and_can_be_cleared(tmp_path):
    db = HorseDatabase(str(tmp_path / "history.db"))
    try:
        db.record_cancelled_race("2026/11/14", 6)
        db.record_cancelled_race("2026/11/14", 6)

        assert db.get_cancelled_races("2026/11/14") == {6}

        db.clear_cancelled_race("2026/11/14", 6)
        assert db.get_cancelled_races("2026/11/14") == set()
    finally:
        db.conn.close()
