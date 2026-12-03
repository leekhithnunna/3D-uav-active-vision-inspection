"""d13_journal_3d - JOURNAL: two policies inspect the same 3D bridge (real-image uncertainty), side by side.

Default: coverage planner (CPP) vs NBV information-gain planner. Pass a trained 3D Agent A with
--right path/to/best_model.zip:algo (e.g. journal_runs/3d_A_dqfd_s0/best_model.zip:dqfd).
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo_core import cli, narrate, paths  # noqa: E402


def main(argv=None) -> dict:
    p = cli.parser(__doc__.splitlines()[0])
    p.add_argument("--left", default="cpp")
    p.add_argument("--right", default="nbv")
    p.add_argument("--structure", default="girder_bridge",
                   help="girder_bridge (train) | long_bridge | high_bridge | wide_deck | pier_wall (unseen)")
    args = cli.parse(p, argv)
    sys.path.insert(0, str(paths.repo_root()))
    import shutil
    from journal.demo3d import demo
    narrate.header("JOURNAL DEMO - 3D inspection with real-image uncertainty", f"{args.left} vs {args.right} on {args.structure}")
    res = demo(args.left, args.right, args.structure, seed=10_000 + (0 if args.seed == paths.default_seed() else args.seed),
               out=tempfile.mkdtemp(prefix="uav_journal_"))
    gif = paths.out_dir("gifs") / Path(res["gif"]).name
    png = paths.out_dir("frames") / Path(res["png"]).name
    shutil.copy(res["gif"], gif); shutil.copy(res["png"], png)
    narrate.info(f"saved {gif.name} and {png.name}")
    if not args.headless:
        import matplotlib.image as mpimg
        import matplotlib.pyplot as plt
        plt.figure(figsize=(14, 7)); plt.imshow(mpimg.imread(png)); plt.axis("off"); plt.show()
    return res


if __name__ == "__main__":
    main()
