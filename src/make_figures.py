#!/usr/bin/env python
"""Redraw every figure from results/results.json (no retraining needed)."""
import argparse
import json
from pathlib import Path

import plots

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/results.json")
    ap.add_argument("--figures-dir", default="docs/figures")
    a = ap.parse_args()
    plots.make_all(json.loads(Path(a.results).read_text()), a.figures_dir)
    print("Wrote figures to", a.figures_dir)
