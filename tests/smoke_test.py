"""End-to-end smoke test on synthetic audio: python tests/smoke_test.py

Checks that the whole pipeline runs, that broken files are skipped (not fatal), that the
train/validation split never shares a recording, and that results + webpage are produced.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import make_synthetic_data  # noqa: E402
import data  # noqa: E402


def test_group_ids():
    assert data.group_id("[cel][cla]0001__1.wav", "cel") == data.group_id("[cel][cla]0001__2.wav", "cel")
    assert data.group_id("[cel][cla]0001__1.wav", "cel") != data.group_id("[cel][cla]0002__1.wav", "cel")
    assert data.group_id("008__[cel][nod][cla]0058__1.wav", "cel") == "cel:008__0058"
    assert data.group_id("odd name.wav", "flu") == "flu:odd name.wav"


def main():
    test_group_ids()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        train, tests = make_synthetic_data.make(tmp / "data")
        cmd = [sys.executable, str(ROOT / "src" / "train_eval.py"), "--train-dir", str(train), "--test-dirs",
               *map(str, tests), "--cache-dir", str(tmp / "cache"), "--results-dir", str(tmp / "results"),
               "--figures-dir", str(tmp / "docs" / "figures"), "--fast", "--n-jobs", "1", "--lc-repeats", "1"]
        subprocess.run(cmd, check=True)
        res = json.loads((tmp / "results" / "results.json").read_text())
        assert len(res["data"]["unreadable_train_files"]) == 1, "broken file should be reported, not fatal"
        best = res["best_model"]
        assert res["test"][best]["accuracy"] > 0.5, "synthetic data should be easy"
        assert res["test"][best]["accuracy"] > res["test"]["Majority class"]["accuracy"]
        subprocess.run([sys.executable, str(ROOT / "src" / "build_webpage.py"), "--results",
                        str(tmp / "results" / "results.json"), "--findings", str(tmp / "none.md"),
                        "--out", str(tmp / "docs" / "index.html")], check=True)
        assert "<h1>" in (tmp / "docs" / "index.html").read_text()
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
