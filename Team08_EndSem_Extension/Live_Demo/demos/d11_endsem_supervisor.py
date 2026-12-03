"""d11_endsem_supervisor - END-SEM: E3 quality-aware supervisor vs Part I supervisor (Refine usage).

Thin wrapper around endsem/demo_endsem.py (shared with the Colab notebook). Writes a GIF + PNG into
backup/gifs and backup/frames, prints the narration, and opens the PNG unless --headless/--save.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo_core import cli, narrate, paths  # noqa: E402


def main(argv=None) -> dict:
    p = cli.parser(__doc__.splitlines()[0])
    args = cli.parse(p, argv)
    sys.path.insert(0, str(paths.repo_root()))
    import shutil
    from endsem import demo_endsem as D
    narrate.header("END-SEM DEMO - E3 quality-aware supervisor vs Part I supervisor (Refine usage)", "models: endsem_runs/ (reference) or your own runs")
    kw = {} if args.seed == paths.default_seed() else {"seed": args.seed}
    import tempfile
    res = D.demo_supervisor(out=tempfile.mkdtemp(prefix="uav_endsem_"), **kw)
    gif = paths.out_dir("gifs") / Path(res["gif"]).name
    png = paths.out_dir("frames") / Path(res["png"]).name
    shutil.copy(res["gif"], gif)
    shutil.copy(res["png"], png)
    narrate.results(["policy"] + list(next(iter(res["summary"].values())).keys()),
                    [[k] + [f"{v:.3f}" if isinstance(v, float) else str(v) for v in d.values()]
                     for k, d in res["summary"].items()], "live result (same seeds for both policies)")
    narrate.info(f"saved {gif.name} and {png.name}")
    if not args.headless:
        import matplotlib.image as mpimg
        import matplotlib.pyplot as plt
        plt.figure(figsize=(14, 9)); plt.imshow(mpimg.imread(png)); plt.axis("off"); plt.show()
    return res


if __name__ == "__main__":
    main()
