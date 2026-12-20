"""Run the survey analysis and render Figures 1–7."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", nargs="?", choices=["all", "analysis", "figures", "check"], default="all"
    )
    parser.add_argument("--only", type=int, choices=range(1, 8), nargs="+", help="Figure numbers")
    args = parser.parse_args()
    if args.only and args.stage not in ("all", "figures"):
        parser.error("--only applies to figures")
    if (
        args.stage in ("all", "analysis", "figures")
        and not (ROOT / "data/survey_data.xlsx").is_file()
    ):
        parser.error("Missing data/survey_data.xlsx. See README.md for the input workbook.")
    if args.stage in ("all", "analysis"):
        subprocess.run([sys.executable, "scripts/run_analysis.py"], cwd=ROOT, check=True)
    if args.stage == "check":
        subprocess.run(
            [sys.executable, "scripts/check_against_manuscript.py"], cwd=ROOT, check=True
        )
    if args.stage in ("all", "figures"):
        cmd = [
            sys.executable,
            "figures/make_figures.py",
            "--root",
            ".",
            "--out",
            "outputs/figures_v3",
        ]
        if args.only:
            cmd.extend(["--only", *map(str, args.only)])
        subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
