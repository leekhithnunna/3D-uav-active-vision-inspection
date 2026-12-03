"""
Journal statistics: aggregate every run's per-episode TEST results into paper tables.

  python journal/scripts/stats.py --runs OUT/journal_runs --out OUT/journal_tables

For every (world, agent, setting) and every policy (learned algorithm or baseline):
  * mean over training seeds of the per-seed mean, with a 95 % confidence interval
    (t-interval across seeds when >= 2 seeds, otherwise a bootstrap over test episodes, marked "ep")
  * IQM (inter-quartile mean over all test episodes; Agarwal et al., 2021) of the main metric
  * Mann-Whitney U test of each learned algorithm against the BEST baseline on the main metric,
    with Holm correction across the algorithms of that table
Outputs: <world>_<agent>_<setting>.csv / .tex (booktabs) and leaderboard.md (all tables in one file).
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats as st

MAIN = {"A": ("ret", True), "B": ("success", True), "C": ("ret", True), "flat": ("ret", True)}
COLS = {"A": ["success", "steps", "energy_used", "defects_found", "miou", "ret"],
        "B": ["success", "steps", "ret"],
        "C": ["ret", "success", "defects_found", "false_positives", "miou", "energy_used", "refine_share"],
        "flat": ["ret", "success", "defects_found", "false_positives", "miou", "energy_used"]}
NICE = {"ret": "return", "energy_used": "energy", "defects_found": "defects", "false_positives": "FP",
        "refine_share": "refine %", "miou": "mIoU", "steps": "steps", "success": "success"}


def load(runs):
    dfs = []
    for f in glob.glob(os.path.join(runs, "*", "episodes.csv")):
        d = pd.read_csv(f)
        d["kind"] = "baseline" if os.path.basename(os.path.dirname(f)).startswith("baselines_") else "RL"
        dfs.append(d)
    if not dfs:
        raise SystemExit(f"no episodes.csv under {runs}")
    return pd.concat(dfs, ignore_index=True)


def ci(seed_means, episodes):
    seed_means = np.asarray(seed_means, float)
    if len(seed_means) >= 2:
        h = st.t.ppf(0.975, len(seed_means) - 1) * seed_means.std(ddof=1) / np.sqrt(len(seed_means))
        return h, "seeds"
    e = np.asarray(episodes, float)
    if len(e) < 2:
        return np.nan, "n/a"
    rng = np.random.default_rng(0)
    boots = [rng.choice(e, len(e)).mean() for _ in range(2000)]
    return (np.percentile(boots, 97.5) - np.percentile(boots, 2.5)) / 2, "ep"


def iqm(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    return x[n // 4: n - n // 4].mean() if n >= 4 else x.mean()


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def table(df, agent):
    cols = [c for c in COLS[agent] if c in df and df[c].notna().any()]
    main, higher = MAIN[agent]
    rows = []
    for (algo, kind), g in df.groupby(["algo", "kind"]):
        r = {"policy": algo, "kind": kind, "n_seeds": g["seed_train"].nunique(), "n_episodes": len(g)}
        for c in cols:
            per_seed = g.groupby("seed_train")[c].mean()
            h, how = ci(per_seed.values, g[c].values)
            r[c] = per_seed.mean()
            r[c + "_ci"] = h
        r["ci_over"] = how
        r[f"IQM_{main}"] = iqm(g[main])
        rows.append(r)
    t = pd.DataFrame(rows)
    base = t[t.kind == "baseline"]
    if len(base) and main in t:
        best = base.sort_values(main, ascending=not higher).iloc[0]["policy"]
        ref = df[df.algo == best][main].values
        rl = t.kind == "RL"
        p = [st.mannwhitneyu(df[df.algo == a][main].values, ref, alternative="two-sided").pvalue
             if len(df[df.algo == a]) > 1 and len(ref) > 1 else np.nan for a in t.loc[rl, "policy"]]
        t["p_vs_best_baseline"] = np.nan
        if p:
            t.loc[rl, "p_vs_best_baseline"] = holm(np.nan_to_num(p, nan=1.0))
        t["best_baseline"] = best
    return t.sort_values(["kind", main], ascending=[True, not higher]), cols


def fmt(v, h):
    if pd.isna(v):
        return "-"
    return f"{v:.3f}" if pd.isna(h) else f"{v:.3f} ± {h:.3f}"


def to_latex(t, cols, caption):
    head = " & ".join(["Policy"] + [NICE.get(c, c) for c in cols] + ["$p$"]) + r" \\"
    lines = [r"\begin{table}[t]", r"\centering", r"\small", f"\\caption{{{caption}}}",
             r"\begin{tabular}{l" + "c" * (len(cols) + 1) + "}", r"\toprule", head, r"\midrule"]
    for _, r in t.iterrows():
        cells = [str(r["policy"]).replace("_", r"\_") + (" (baseline)" if r["kind"] == "baseline" else "")]
        cells += [fmt(r[c], r[c + "_ci"]).replace("±", r"$\pm$") for c in cols]
        pv = r.get("p_vs_best_baseline", np.nan)
        cells.append("-" if pd.isna(pv) else (f"{pv:.3f}" if pv >= 0.001 else "<0.001"))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="journal_runs")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(a.runs, "_tables")
    os.makedirs(out, exist_ok=True)
    df = load(a.runs)
    md = ["# Journal benchmark - all results (test episodes, real-image detector)\n",
          "mean ± 95 % CI (over training seeds; 'ep' = bootstrap over test episodes when only one seed). "
          "p = Mann-Whitney U vs the best baseline on the main metric, Holm-corrected.\n"]
    for (world, agent, setting), g in df.groupby(["world", "agent", "setting"]):
        t, cols = table(g, agent)
        stem = f"{world}_{agent}_{setting.replace(':', '-').replace('=', '')}"
        t.to_csv(os.path.join(out, stem + ".csv"), index=False)
        cap = f"{world.upper()} Agent {agent}, {setting}, real-image uncertainty"
        open(os.path.join(out, stem + ".tex"), "w").write(to_latex(t, cols, cap))
        md.append(f"\n## {cap}\n")
        md.append("| policy | " + " | ".join(NICE.get(c, c) for c in cols) + " | seeds | p vs best baseline |")
        md.append("|---" * (len(cols) + 3) + "|")
        for _, r in t.iterrows():
            pv = r.get("p_vs_best_baseline", np.nan)
            md.append(f"| {r['policy']}{' (baseline)' if r['kind'] == 'baseline' else ''} | "
                      + " | ".join(fmt(r[c], r[c + '_ci']) for c in cols)
                      + f" | {r['n_seeds']} ({r['ci_over']}) | {'-' if pd.isna(pv) else f'{pv:.3g}'} |")
    open(os.path.join(out, "leaderboard.md"), "w").write("\n".join(md))
    print("\n".join(md))
    print(f"\ntables written to {out}")


if __name__ == "__main__":
    main()
