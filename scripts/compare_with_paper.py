"""Compare the port with the paper and score it the way Open Problems QC does.

Inputs
  results/per_perturbation_scores.csv   from scripts/per_perturbation_scores.py
  perturbation_prediction.xlsx           source_data/ of const-ae/linear_perturbation_prediction-Paper
                                         (sheet "Panel A": per-perturbation l2, r2 = Pearson, r2_delta = Pearson delta)
Outputs (results/)
  paper_vs_port.csv, op_qc_port.csv, op_qc_paper_projection.csv, paper_vs_port.png

    python scripts/compare_with_paper.py --paper_xlsx path/to/perturbation_prediction.xlsx

Notes
- no_change and additive do not depend on the split seed, so per-perturbation values are averaged
  over seeds on both sides and matched by perturbation name (gene order normalised).
- Port data: GEARS-processed Norman; paper: scFoundation-processed Norman.
- OP scaling: scaled = (score - no_change) / (ground_truth - no_change); a score is outside the
  control range if scaled < 0 or > 1. Pearson delta of no_change is undefined; scored 0 only in the port (D5).
  Paper rows with undefined controls are excluded from the denominator.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRICS = [("l2", "l2", "L2 distance"), ("pearson", "r2", "Pearson"), ("pearson_delta", "r2_delta", "Pearson delta")]
COL = {"no_change": "#9a9a9a", "additive": "#3f8f7f", "linear_pca_adapted": "#4b5175"}
LABEL = {"no_change": "no change", "additive": "additive", "linear_pca_adapted": "linear (adapted)"}
BROWN = "#9c5a2a"


def norm(s):
  return "+".join(sorted(g for g in str(s).split("+") if g != "ctrl"))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--scores", default="results/per_perturbation_scores.csv")
  ap.add_argument("--paper_xlsx", required=True)
  ap.add_argument("--out_dir", default="results")
  args = ap.parse_args()
  out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

  port = pd.read_csv(args.scores)
  paper = pd.read_excel(args.paper_xlsx, sheet_name="Panel A")
  paper["method"] = paper["method"].replace({"additive_model": "additive"})
  port["pert"] = port["perturbation"].map(norm)
  paper["pert"] = paper["perturbation"].map(norm)

  # ---- 1. paper vs port, per perturbation
  pairs = []
  for m in ["no_change", "additive"]:
    a = port[port.method == m].groupby("pert")[[x for x, _, _ in METRICS]].mean()
    b = paper[paper.method == m].groupby("pert")[[y for _, y, _ in METRICS]].mean()
    j = a.join(b, how="inner", lsuffix="_port", rsuffix="_paper")
    j["method"] = m
    pairs.append(j.reset_index())
  pairs = pd.concat(pairs)
  pairs.to_csv(out / "paper_vs_port.csv", index=False)
  parity = {}
  for x, y, _ in METRICS:
    d = pairs[[x, y if y != x else f"{y}_paper", "method"]].copy() if False else None
  for x, y, _ in METRICS:
    xc = f"{x}_port" if x == y else x
    yc = f"{y}_paper" if x == y else y
    d = pairs[[xc, yc, "method"]].dropna()
    parity[x] = (np.corrcoef(d[yc], d[xc])[0, 1], len(d), xc, yc)

  # ---- 2. OP QC scaling
  def qc(df, score_cols, controls_pos):
    rows = []
    for seed, g in df.groupby("seed"):
      g = g.set_index("method")
      for col, pos in score_cols:
        neg = g.loc["no_change", col]
        posv = g.loc["ground_truth", col] if controls_pos is None else pos
        if not np.isfinite([neg, posv]).all() or posv == neg:
          continue
        for meth in g.index.drop([i for i in ["no_change", "ground_truth"] if i in g.index]):
          s = (g.loc[meth, col] - neg) / (posv - neg)
          if not np.isfinite(s):
            continue
          rows.append(dict(seed=seed, metric=col, method=meth, scaled=s, outside=bool(s < 0 or s > 1)))
    return pd.DataFrame(rows)

  p2 = port.copy(); p2["pearson_delta"] = p2["pearson_delta"].fillna(0.0)
  port_means = p2.groupby(["seed", "method"])[[x for x, _, _ in METRICS]].mean().reset_index()
  qc_port = qc(port_means, [(x, None) for x, _, _ in METRICS], None)
  qc_port.to_csv(out / "op_qc_port.csv", index=False)

  pp = paper[paper.train == "test"].copy()
  paper_means = pp.groupby(["seed", "method"])[[y for _, y, _ in METRICS]].mean().reset_index()
  qc_paper = qc(paper_means, [("l2", 0.0), ("r2", 1.0), ("r2_delta", 1.0)], True)
  qc_paper.to_csv(out / "op_qc_paper_projection.csv", index=False)

  n_out, n_all = int(qc_port.outside.sum()), len(qc_port)
  p_out, p_all = int(qc_paper.outside.sum()), len(qc_paper)
  p_out_methods = sorted(qc_paper[qc_paper.outside].method.unique())

  # ---- figure
  plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
  fig = plt.figure(figsize=(17, 8.2))
  rs = [parity[x][0] for x, _, _ in METRICS]
  unscalable = [t for x, y, t in METRICS if paper[paper.method == "no_change"][y].isna().all()]
  parts = [f"Baseline agreement with the paper (r {min(rs):.2f}\u2013{max(rs):.2f})"]
  if p_out_methods:
    parts.append(f"Outside controls: {', '.join(m.upper() for m in p_out_methods)}")
  if unscalable:
    parts.append(f"Undefined control for {', '.join(unscalable)}")
  title = parts[0] + ("\n" + "  |  ".join(parts[1:]) if len(parts) > 1 else "")
  fig.text(0.04, 0.955, "Project 07 \u00b7 Porting existing benchmarks to Open Problems", color="#3b4170", fontsize=12, weight="bold")
  fig.text(0.04, 0.845, title, fontsize=22, weight="bold", linespacing=1.15)

  fig.text(0.04, 0.765, "Norman double perturbations: paper (x) vs port (y)", fontsize=15, weight="bold")
  for i, (m, lab) in enumerate([("no_change", "no change"), ("additive", "additive")]):
    fig.text(0.04 + i * 0.09, 0.73, "●", color=COL[m], fontsize=13); fig.text(0.053 + i * 0.09, 0.731, lab, fontsize=11)
  for k, (x, y, title) in enumerate(METRICS):
    ax = fig.add_axes([0.05 + k * 0.17, 0.2, 0.135, 0.46])
    r, n, xc, yc = parity[x]
    d = pairs[[xc, yc, "method"]].dropna()
    for m in ["no_change", "additive"]:
      s = d[d.method == m]
      ax.scatter(s[yc], s[xc], s=14, color=COL[m], alpha=0.8, lw=0)
    lo, hi = np.nanmin(d[[xc, yc]].values), np.nanmax(d[[xc, yc]].values)
    pad = (hi - lo) * 0.05; lo, hi = lo - pad, hi + pad
    ax.plot([lo, hi], [lo, hi], ls="--", color="#888", lw=1); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_title(title, loc="left", weight="bold", fontsize=12)
    ax.text(0.97, 0.04, f"r {r:.3f}", transform=ax.transAxes, ha="right", color=COL["additive"], weight="bold", fontsize=13)
    ax.text(0.03, 0.93, f"n = {n}", transform=ax.transAxes, color="#555", fontsize=9)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=9)
  fig.text(0.04, 0.09, "One dot per held-out double perturbation (mean over seeds 1–5) · dashed: port = paper\n"
           "Port: GEARS-processed Norman · paper: scFoundation-processed Norman · Pearson delta of no change is undefined (not shown)",
           fontsize=9.5, color="#444")

  # right: OP QC
  fig.text(0.58, 0.765, "Projected Open Problems scores", fontsize=15, weight="bold", color=BROWN)
  fig.text(0.58, 0.71, "Scaled score per method and seed · methods should fall in the white band,\n"
           "between no change (0) and ground truth (1)", fontsize=10, color="#444")
  ax = fig.add_axes([0.66, 0.30, 0.25, 0.36])
  names = {"l2": "L2", "pearson": "Pearson", "pearson_delta": "Pearson delta"}
  pmap = {"l2": "l2", "pearson": "r2", "pearson_delta": "r2_delta"}
  allv = np.concatenate([qc_port.scaled.values, qc_paper.scaled.values])
  xmin, xmax = min(-0.3, allv.min() - 0.1), max(1.3, allv.max() + 0.1)
  rng = np.random.default_rng(0)
  for i, (x, _, _) in enumerate(METRICS):
    y0 = len(METRICS) - 1 - i
    ax.add_patch(plt.Rectangle((xmin, y0 - 0.4), xmax - xmin, 0.8, color="#f1ebe6", lw=0))
    ax.add_patch(plt.Rectangle((0, y0 - 0.4), 1, 0.8, color="white", lw=0))
    for b in (0, 1): ax.plot([b, b], [y0 - 0.4, y0 + 0.4], ls=":", color=BROWN, lw=1)
    q = qc_paper[qc_paper.metric == pmap[x]]
    ax.scatter(q.scaled, y0 - 0.2 + rng.uniform(-0.1, 0.1, len(q)), s=16, facecolors="none", edgecolors="#b9b9b9", lw=0.9)
    for m in ["additive", "linear_pca_adapted"]:
      q = qc_port[(qc_port.metric == x) & (qc_port.method == m)]
      ax.scatter(q.scaled, y0 + 0.15 + rng.uniform(-0.08, 0.08, len(q)), s=26, color=COL[m], lw=0)
    k = qc_port[qc_port.metric == x]
    ax.text(xmax + 0.05, y0, f"{int(k.outside.sum())} / {len(k)}", va="center", weight="bold", color=BROWN, fontsize=13)
    ax.text(xmin - 0.05, y0, names[x], va="center", ha="right", fontsize=12)
  ax.set_xlim(xmin, xmax); ax.set_ylim(-0.6, len(METRICS) - 0.4); ax.set_yticks([])
  for sp in ["top", "right", "left"]: ax.spines[sp].set_visible(False)
  ax.tick_params(labelsize=9)
  fig.text(0.66, 0.24, "●", color=COL["additive"], fontsize=11); fig.text(0.672, 0.241, "additive (port)", fontsize=9.5)
  fig.text(0.76, 0.24, "●", color=COL["linear_pca_adapted"], fontsize=11); fig.text(0.772, 0.241, "linear, adapted (port)", fontsize=9.5)
  fig.text(0.66, 0.21, "○", color="#999", fontsize=11); fig.text(0.672, 0.211, "paper's 8 methods, projected from their reported scores", fontsize=9.5)
  fig.add_artist(plt.Line2D([0.58, 0.96], [0.185, 0.185], color="#ddd", lw=1))
  fig.text(0.58, 0.075, f"{n_out} / {n_all}", fontsize=40, weight="bold", color=BROWN)
  fig.text(0.70, 0.075, f"port scores fall outside the control range\n(2 baselines x 5 seeds x 3 metrics; no change's\nPearson delta scored 0, undefined in the paper).\n"
           f"Paper (scalable only): {p_out} / {p_all} outside, all {', '.join(p_out_methods).upper() if p_out_methods else 'none'}.", fontsize=11)
  fig.savefig(out / "paper_vs_port.png", dpi=160)

  print("parity r:", {k: round(v[0], 3) for k, v in parity.items()}, "n:", {k: v[1] for k, v in parity.items()})
  print(f"port outside control range: {n_out}/{n_all}; paper projection: {p_out}/{p_all} {p_out_methods}")


if __name__ == "__main__":
  main()
