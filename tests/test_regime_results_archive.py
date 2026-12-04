import os

from regime_model import results_archive as ra


def test_preserve_archives_the_previous_version_and_logs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(ra, "ARCHIVE", tmp_path / "archive")
    monkeypatch.setattr(ra, "LOG", tmp_path / "log.csv")
    out = tmp_path / "result.csv"
    ra.preserve(out).write_text("first")
    ra.preserve(out).write_text("second")
    kept = list((tmp_path / "archive").iterdir())
    assert out.read_text() == "second" and len(kept) == 1 and kept[0].read_text() == "first"
    assert len((tmp_path / "log.csv").read_text().strip().splitlines()) == 3
