"""d14_journal_results - JOURNAL: results dashboard (leaderboard tables + figures) from a runs folder.

  python run_demo.py 14 --runs <path to journal_runs>   (default: journal_runs_reference shipped in the zip)
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo_core import cli, narrate, paths  # noqa: E402


def main(argv=None) -> dict:
    p = cli.parser(__doc__.splitlines()[0])
    p.add_argument("--runs", default=None)
    args = cli.parse(p, argv)
    root = paths.repo_root()
    runs = Path(args.runs) if args.runs else root / "journal_runs_reference"
    narrate.header("JOURNAL RESULTS", str(runs))
    for script in ("stats.py", "plots.py"):
        subprocess.call([sys.executable, str(root / "journal" / "scripts" / script), "--runs", str(runs)],
                        stdout=subprocess.DEVNULL if script == "plots.py" else None)
    figs = sorted((runs / "_figures").glob("*.png"))
    narrate.info(f"{len(figs)} figures in {runs / '_figures'}; tables in {runs / '_tables'}")
    if not args.headless and figs:
        import matplotlib.image as mpimg
        import matplotlib.pyplot as plt
        for f in figs:
            if f.name.startswith(("F1", "F3", "F4", "F5")):
                plt.figure(figsize=(14, 6)); plt.imshow(mpimg.imread(f)); plt.axis("off"); plt.title(f.name); plt.show()
    return {"figures": [str(f) for f in figs]}


if __name__ == "__main__":
    main()
