#!/usr/bin/env python3
"""Gate analyses on a finished speclab run (or every run of a campaign).

    python scripts/speclab_analyze.py knee    RUN_OR_CAMPAIGN_DIR   # M01 / gate G1
    python scripts/speclab_analyze.py regimes RUN_OR_CAMPAIGN_DIR   # M04 / gates G4a, G4b
    python scripts/speclab_analyze.py rescue  RUN_OR_CAMPAIGN_DIR   # M03 / gate G3
    python scripts/speclab_analyze.py all     RUN_OR_CAMPAIGN_DIR

Campaigns run all three automatically after every cell; this re-runs them by
hand. Each writes analysis_<name>.json next to the run's summary.json.
Definitions and gates: afterimage/speclab/analysis.py.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from afterimage.speclab.analysis import ANALYSES, runs_in  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("knee", "regimes", "rescue", "all"))
    ap.add_argument("path")
    ap.add_argument("--method", default="chain:k=8", help="method whose passes regimes uses")
    args = ap.parse_args()
    todo = list(ANALYSES) if args.what == "all" else [args.what]
    for run in runs_in(pathlib.Path(args.path)):
        for what in todo:
            fn = ANALYSES[what]
            res = fn(run, args.method) if what == "regimes" else fn(run)
            (run / ("analysis_%s.json" % what)).write_text(json.dumps(res, indent=1),
                                                         encoding="utf-8")
            print("== %s: %s" % (what, run))
            print(json.dumps(res, indent=1)[:1500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
