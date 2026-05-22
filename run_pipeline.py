"""
run_pipeline.py
---------------
Executes all 6 notebooks in order using nbconvert.
Run from the project root directory:

    python run_pipeline.py

Options:
    --from N    Start from notebook N (1-6). Default: 1
    --to N      Stop after notebook N (1-6).  Default: 6
    --timeout N Cell execution timeout in seconds. Default: 1800

Example — re-run only comparison and clustering after changing AE settings:
    python run_pipeline.py --from 4 --to 5
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent

NOTEBOOKS = [
    (1, "01_eda.ipynb",            120,  "Data loading, EDA, preprocessing"),
    (2, "02_factor_analysis.ipynb", 300,  "EFA with parallel analysis"),
    (3, "03_autoencoder.ipynb",    1800,  "Autoencoder training (30 runs × 5 bottleneck sizes)"),
    (4, "04_comparison.ipynb",      180,  "Structural comparison EFA vs AE"),
    (5, "05_clustering.ipynb",      180,  "K-means clustering + silhouette"),
    (6, "06_stability.ipynb",      1800,  "Stability analysis (30 subsampling iterations)"),
]


def run_notebook(nb_path: Path, timeout: int, label: str) -> bool:
    print(f"\n{'='*60}")
    print(f"Running: {nb_path.name}")
    print(f"Purpose: {label}")
    print(f"Timeout: {timeout}s")
    print(f"{'='*60}")
    t0 = time.time()

    result = subprocess.run(
        [
            sys.executable, "-m", "nbconvert",
            "--to", "notebook",
            "--execute",
            "--inplace",
            f"--ExecutePreprocessor.timeout={timeout}",
            str(nb_path),
        ],
        capture_output=True,
        text=True,
    )

    elapsed = time.time() - t0

    if result.returncode == 0:
        print(f"[OK] Completed in {elapsed:.1f}s")
        return True
    else:
        print(f"[FAILED] after {elapsed:.1f}s")
        # Print the last 30 lines of stderr which usually contains the error
        stderr_lines = result.stderr.strip().splitlines()
        for line in stderr_lines[-30:]:
            print(line)
        return False


def main():
    parser = argparse.ArgumentParser(description="Run the thesis analysis pipeline.")
    parser.add_argument("--from", dest="from_nb", type=int, default=1,
                        help="Start from notebook N (1-6)")
    parser.add_argument("--to",   dest="to_nb",   type=int, default=6,
                        help="Stop after notebook N (1-6)")
    parser.add_argument("--timeout", type=int, default=None,
                        help="Override cell timeout for all notebooks (seconds)")
    args = parser.parse_args()

    selected = [
        (n, name, args.timeout or default_timeout, label)
        for n, name, default_timeout, label in NOTEBOOKS
        if args.from_nb <= n <= args.to_nb
    ]

    if not selected:
        print(f"No notebooks in range {args.from_nb}–{args.to_nb}.")
        sys.exit(1)

    print(f"Running notebooks {args.from_nb}–{args.to_nb}")
    t_start = time.time()
    failed = []

    for n, name, timeout, label in selected:
        nb_path = ROOT / "notebooks" / name
        ok = run_notebook(nb_path, timeout, label)
        if not ok:
            failed.append(name)
            print(f"\n[ABORT] {name} failed. Fix the error before continuing.")
            break   # Stop on first failure — later notebooks depend on earlier outputs

    total = time.time() - t_start
    print(f"\n{'='*60}")
    if not failed:
        print(f"All notebooks completed successfully in {total/60:.1f} min.")
    else:
        print(f"Pipeline stopped at: {failed[0]}")
        print(f"Total elapsed: {total/60:.1f} min.")
        sys.exit(1)


if __name__ == "__main__":
    main()
