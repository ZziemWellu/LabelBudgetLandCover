"""Tables, tests and figures for the v2 experiments.

1. Concentration: mIoU at fixed label count P versus labels per image (ppi).
2. Label-free diverse selection versus a matched random sample.
3. Annotation-time model: for assumed per-click and per-image times, which
   spread gives the best map for a fixed number of annotator hours.
   The times are ASSUMPTIONS, varied over a range; they are not measurements.
4. Fine-tuning versus probe with all matched runs (5 per comparison).
Writes outputs/v2_tables.md and outputs/figures_v2/.
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import OUT

FIG = OUT / "figures_v2"
FIG.mkdir(exist_ok=True)
lines = []
S = {"conc": {}, "conc_tests": {}, "diverse": [], "time": [], "finetune": []}
md = lambda s="": lines.append(s)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj


df = pd.DataFrame([json.loads(l) for l in open(OUT / "v2_sampling.jsonl")])
df["ds"] = np.where(df.exp.str.startswith("DG"), "DeepGlobe", "LoveDA")
df = df[(df.ds == "DeepGlobe") & (df["eval"] == "test") | (df.ds == "LoveDA") & (df["eval"] == "all")]
conc = df[df.method.str.startswith("conc_ppi")].copy()
conc["ppi"] = conc.method.str.replace("conc_ppi", "").astype(int)

# ── 1. concentration ───────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, ds in zip(axes, ["DeepGlobe", "LoveDA"]):
    d = conc[conc.ds == ds]
    md(f"## {ds}: mIoU (%) at a fixed number of labels, by labels per image\n")
    tab = d.groupby(["n", "ppi"]).miou.agg(["mean", "std"]).reset_index()
    piv = tab.pivot(index="ppi", columns="n", values="mean").round(1)
    sd = tab.pivot(index="ppi", columns="n", values="std").round(1)
    out = piv.astype(str) + " ± " + sd.astype(str)
    imgs = d.groupby(["n", "ppi"]).images.mean().unstack("n").round(0)
    md(out.to_markdown()); md()
    S["conc"][ds] = [dict(P=int(r.n), ppi=int(r.ppi), mean=float(r["mean"]), sd=float(r["std"]),
                          images=float(d[(d.n == r.n) & (d.ppi == r.ppi)].images.mean())) for _, r in tab.iterrows()]
    md("Images labelled (mean):\n"); md(imgs.to_markdown()); md()
    # paired tests: most spread (ppi=1) vs most concentrated available
    tests = []
    for P in sorted(d.n.unique()):
        a = d[(d.n == P) & (d.ppi == 1)].set_index(["exp", "seed"]).miou
        hi = d[(d.n == P)].ppi.max()
        b = d[(d.n == P) & (d.ppi == hi)].set_index(["exp", "seed"]).miou
        diff = (a - b).dropna()
        t = stats.ttest_rel(a.loc[diff.index], b.loc[diff.index])
        fold = None
        if ds == "DeepGlobe":
            fm = diff.groupby(level=0).mean()
            fold = (int((fm > 0).sum()), stats.ttest_1samp(fm, 0).pvalue)
        tests.append((P, hi, diff.mean(), diff.mean() / diff.std(ddof=1), t.pvalue, fold))
    adj = holm([t[4] for t in tests])
    md("Most spread (1 label per image) minus most concentrated, paired over folds and draws:\n")
    md("| P | vs ppi | Δ mIoU | d_z | p (Holm) | folds positive / fold-level p |")
    md("|---|---|---|---|---|---|")
    for (P, hi, m, dz, p, fold), pa in zip(tests, adj):
        f = f"{fold[0]}/5, p = {fold[1]:.3f}" if fold else "–"
        md(f"| {P} | {hi} | {m:+.1f} | {dz:.1f} | {pa:.3g} | {f} |")
        S["conc_tests"].setdefault(ds, []).append(dict(P=int(P), vs=int(hi), diff=float(m), dz=float(dz), p_holm=float(pa),
            folds_pos=fold[0] if fold else None, p_fold=float(fold[1]) if fold else None))
    md()
    real = d.groupby(["n", "ppi"]).agg(mean=("miou", "mean"), std=("miou", "std"), images=("images", "mean")).reset_index()
    real["lpi"] = real.n / real.images
    for P in sorted(d.n.unique()):
        s = real[real.n == P].sort_values("lpi").drop_duplicates("lpi")
        ax.errorbar(s.lpi, s["mean"], yerr=s["std"], marker="o", ms=4, capsize=2, label=f"{P:,} labels")
    ax.set_xscale("log"); ax.set_xlabel("Labels per labelled image (log)"); ax.set_title(ds, loc="left")
    ax.grid(alpha=.3); ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("mIoU (%)"); axes[1].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "fig_concentration.png", dpi=300); fig.savefig(FIG / "fig_concentration.pdf")

# ── 2. diverse vs random ───────────────────────────────────────
md("## Label-free diverse selection (k-means, one label per cluster) versus a random sample\n")
md("| Dataset | P | random | diverse | Δ | p | folds positive |"); md("|---|---|---|---|---|---|---|")
for ds in ["DeepGlobe", "LoveDA"]:
    d = df[df.ds == ds]
    for P in sorted(d[d.method == "diverse_kmeans"].n.unique()):
        a = d[(d.method == "diverse_kmeans") & (d.n == P)].set_index(["exp", "seed"]).miou
        b = d[(d.method == "random_sample") & (d.n == P)].set_index(["exp", "seed"]).miou
        diff = (a - b).dropna()
        p = stats.ttest_rel(a.loc[diff.index], b.loc[diff.index]).pvalue
        fp = f"{int((diff.groupby(level=0).mean() > 0).sum())}/5" if ds == "DeepGlobe" else f"{int((diff > 0).sum())}/{len(diff)} draws"
        md(f"| {ds} | {P} | {b.mean():.1f} ± {b.std():.1f} | {a.mean():.1f} ± {a.std():.1f} | {diff.mean():+.1f} | {p:.3g} | {fp} |")
        S["diverse"].append(dict(ds=ds, P=int(P), random=float(b.mean()), random_sd=float(b.std()), diverse=float(a.mean()),
            diverse_sd=float(a.std()), diff=float(diff.mean()), p=float(p), pos=fp))
md()

# ── 3. annotation-time model ───────────────────────────────────
# time(P, ppi) = P * t_click + (P / ppi) * t_image, interpolating mIoU over log P per ppi.
md("## Annotation-time model (assumed times, not measured)\n")
md("time = labels × seconds per label + images opened × seconds per image. For each assumed pair of times "
   "and each budget of annotator hours, the best spread among the tested ones and its mIoU (interpolated over "
   "the tested label counts; budgets outside the tested range are left blank).\n")
T_CLICK = [3, 6, 12]
T_IMAGE = [15, 60, 240]
HOURS = [0.5, 2, 8]
md("Each arm is costed with the number of images actually opened (on DeepGlobe a pool has only 642–643 "
   "images, so the most spread arm holds more than one label per image at 1,000 labels and above). "
   "Arms are named by their realised labels per image at the budget.\n")
for ds in ["DeepGlobe", "LoveDA"]:
    g = conc[conc.ds == ds].groupby(["ppi", "n"]).agg(miou=("miou", "mean"), images=("images", "mean")).reset_index()
    md(f"### {ds}\n"); md("| s/label | s/image | hours | best arm: labels/image | labels | images | mIoU | most spread arm | most concentrated arm |")
    md("|---|---|---|---|---|---|---|---|---|")
    for tc in T_CLICK:
        for ti in T_IMAGE:
            for hrs in HOURS:
                sec = hrs * 3600
                res = {}
                for ppi, s in g.groupby("ppi"):
                    s = s.sort_values("n")
                    t = s.n.values * tc + s.images.values * ti
                    if sec < t.min() or sec > t.max():
                        continue
                    lt = np.log(t)
                    v = float(np.interp(np.log(sec), lt, s.miou.values))
                    P = float(np.exp(np.interp(np.log(sec), lt, np.log(s.n.values))))
                    m = float(np.exp(np.interp(np.log(sec), lt, np.log(s.images.values))))
                    res[ppi] = (v, P, m)
                if not res:
                    md(f"| {tc} | {ti} | {hrs} | – | – | – | – | – | – |"); continue
                best = max(res, key=lambda k: res[k][0])
                v, P, m = res[best]
                lo, hi = min(res), max(res)
                S["time"].append(dict(ds=ds, tc=tc, ti=ti, hours=hrs, best_lpi=P / m, best_labels=P, best_images=m, best=v,
                    spread=res[lo][0], spread_lpi=res[lo][1] / res[lo][2], conc=res[hi][0], conc_lpi=res[hi][1] / res[hi][2]))
                md(f"| {tc} | {ti} | {hrs} | {P / m:.0f} | {P:,.0f} | {m:,.0f} | {v:.1f} | "
                   f"{res[lo][0]:.1f} ({res[lo][1] / res[lo][2]:.0f}/image) | {res[hi][0]:.1f} ({res[hi][1] / res[hi][2]:.0f}/image) |")
    md()

# ── 4. fine-tuning with all matched runs ───────────────────────
ft = pd.DataFrame([json.loads(l) for l in open(OUT / "finetune.jsonl")])
fin = pd.DataFrame([json.loads(l) for l in open(OUT / "final.jsonl")])
md("## Fine-tuned DeepLabV3 versus frozen probe, all matched runs\n")
md("| Dataset | images | runs | fine-tuned | probe | probe − fine-tuned | p |"); md("|---|---|---|---|---|---|---|")
for ds, ev in [("DG", "test"), ("LD", "all")]:
    f = ft[ft.exp.str.startswith(ds) & (ft["eval"] == ev)]
    p_ = fin[fin.exp.str.startswith(ds) & (fin.method == "linear")]
    if ds == "LD":
        p_ = p_[p_.exp == "LD-all"]
        # LoveDA probe rows hold rural/urban; pool them by confusion-free averaging is not
        # possible here, so use the combined row written by finalize ("all").
        p_ = p_[p_["eval"] == "all"]
    else:
        p_ = p_[p_["eval"] == "test"]
    for n in [10, 100]:
        a = f[f.n == n].set_index(["exp", "seed"]).miou
        b = p_[p_.n == n].set_index(["exp", "seed"]).miou
        idx = a.index.intersection(b.index)
        if len(idx) < 2:
            continue
        diff = b.loc[idx] - a.loc[idx]
        p = stats.ttest_rel(b.loc[idx], a.loc[idx]).pvalue
        md(f"| {ds} | {n} | {len(idx)} | {a.loc[idx].mean():.1f} ± {a.loc[idx].std():.1f} | "
           f"{b.loc[idx].mean():.1f} ± {b.loc[idx].std():.1f} | {diff.mean():+.1f} | {p:.2f} |")
        bal = fin[fin.exp.str.startswith(ds) & (fin.method == "linear_balanced") & (fin["eval"] == ev) & (fin.n == n)]
        if ds == "LD":
            bal = bal[bal.exp == "LD-all"]
        bal = bal.set_index(["exp", "seed"]).miou.reindex(idx)
        S["finetune"].append(dict(ds=ds, n=n, runs=len(idx), ft=float(a.loc[idx].mean()), ft_sd=float(a.loc[idx].std()),
            probe=float(b.loc[idx].mean()), probe_sd=float(b.loc[idx].std()), bal=float(bal.mean()), bal_sd=float(bal.std()),
            diff=float(diff.mean()), p=float(p), runs_list=[list(map(str, i)) for i in idx]))
md()
(OUT / "v2_tables.md").write_text("\n".join(lines), encoding="utf-8")
(OUT / "v2_summary.json").write_text(json.dumps(S, indent=1), encoding="utf-8")
print("\n".join(lines))
