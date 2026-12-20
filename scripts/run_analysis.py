"""Run the analyses and check the resulting tables."""

from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    for script in (
        "run_structure.py",
        "run_cluster_checks.py",
        "run_models.py",
        "run_pca.py",
        "check_against_manuscript.py",
    ):
        subprocess.run([sys.executable, str(root / "scripts" / script)], cwd=root, check=True)
