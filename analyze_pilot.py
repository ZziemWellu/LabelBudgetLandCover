"""Measured annotation times and label agreement from the timing pilot, and placement under that noise.

For each dataset: time per image = t_image + labels on the image x t_label,
fitted by least squares over scored images (practice images excluded), with
95% bootstrap intervals over images. Also reports label agreement with the
reference masks and the share of 'unsure' answers. Then reruns the paper's
label-placement experiment with labels corrupted by the measured confusion
(run_v2_noise.py). The time model is not rerun: the pilot shows images
instantly, so it measures the cost per label but not the cost per image. Writes outputs/pilot_summary.json and outputs/pilot_tables.md.
"""
import json, os
from pathlib import Path
import numpy as np
import pandas as pd
from common import OUT

PILOT = Path(os.environ.get("PILOT_DIR", OUT / "timing_pilot"))
NAME = {"dg": "DeepGlobe", "ld": "LoveDA"}
rng = np.random.default_rng(0)

recs = [json.loads(l) for f in sorted(PILOT.glob("pilot_*.jsonl")) for l in open(f, encoding="utf8")]
if not recs:
    raise SystemExit(f"no pilot logs in {PILOT}")
lab = pd.DataFrame([r for r in recs if r["type"] == "label"])
img = pd.DataFrame([r for r in recs if r["type"] == "image_done"])
# keep only the completed attempt of each image, and only scored images
img = img[~img.practice]
lab = lab.merge(img[["annotator", "ds", "trial", "attempt"]], on=["annotator", "ds", "trial", "attempt"])


def fit(d):
    X = np.c_[np.ones(len(d)), d.n.values]
    return np.linalg.lstsq(X, d.t.values, rcond=None)[0]   # (t_image, t_label)


S, md = {"datasets": {}}, []
md.append("# Annotation-timing pilot\n")
md.append("| Dataset | annotators | images | labels | t_image s (95% CI) | t_label s (95% CI) | "
          "median gap between labels s | agreement with reference % | unsure % |")
md.append("|---|---|---|---|---|---|---|---|---|")
for ds, d in img.groupby("ds"):
    l = lab[lab.ds == ds]
    a, b = fit(d)
    boot = np.array([fit(d.iloc[rng.integers(0, len(d), len(d))]) for _ in range(2000)])
    ci = np.percentile(boot, [2.5, 97.5], axis=0)
    gaps = l[l.k > 0].dt
    sure = l[l.choice >= 0]
    agree = float((sure.choice == sure.ref).mean() * 100)
    unsure = float((l.choice < 0).mean() * 100)
    S["datasets"][ds] = dict(annotators=sorted(d.annotator.unique()), images=int(len(d)), labels=int(len(l)),
                             t_image=float(a), t_image_ci=[float(ci[0, 0]), float(ci[1, 0])],
                             t_label=float(b), t_label_ci=[float(ci[0, 1]), float(ci[1, 1])],
                             gap_median=float(gaps.median()), agreement=agree, unsure=unsure,
                             per_n={int(n): float(g.t.mean()) for n, g in d.groupby("n")})
    md.append(f"| {NAME[ds]} | {', '.join(S['datasets'][ds]['annotators'])} | {len(d)} | {len(l)} | "
              f"{a:.1f} ({ci[0, 0]:.1f}–{ci[1, 0]:.1f}) | {b:.2f} ({ci[0, 1]:.2f}–{ci[1, 1]:.2f}) | "
              f"{gaps.median():.2f} | {agree:.1f} | {unsure:.1f} |")
md.append("")

# ── placement under the measured label noise (run_v2_noise.py) ──
# The pilot interface shows each image instantly, so it measures the cost per label but
# not the cost of finding and loading an image; the time model is therefore not rerun
# with measured times (its per-image times stay assumed).
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj


def placement(f, pre):
    d = pd.DataFrame([json.loads(l) for l in open(OUT / f)])
    d["ds"] = np.where(d.exp.str.startswith("DG"), "dg", "ld")
    d = d[(d.ds == "dg") & (d["eval"] == "test") | (d.ds == "ld") & (d["eval"] == "all")]
    d = d[d.method.str.startswith(pre)].copy()
    d["ppi"] = d.method.str.replace(pre, "").astype(int)
    return d


from scipy import stats
clean, noisy = placement("v2_sampling.jsonl", "conc_ppi"), placement("v2_noise.jsonl", "noisy_ppi")
md.append("## Label placement with labels corrupted by the measured confusion (run_v2_noise.py)\n")
md.append("| Dataset | labels | clean: most spread | noisy: most spread | noisy: most concentrated | spread − concentrated (noisy) | pHolm | noisy plateau (labels/image within 2 points of best) |")
md.append("|---|---|---|---|---|---|---|---|")
S["noise"] = {}
for ds in ["dg", "ld"]:
    rows, ps = [], []
    for P in sorted(noisy.n.unique()):
        d = noisy[(noisy.ds == ds) & (noisy.n == P)]; c = clean[(clean.ds == ds) & (clean.n == P)]
        hi = d.ppi.max()
        a_ = d[d.ppi == 1].set_index(["exp", "seed"]).miou; b_ = d[d.ppi == hi].set_index(["exp", "seed"]).miou.loc[a_.index]
        p_ = stats.ttest_rel(a_, b_).pvalue; ps.append(p_)
        m = d.groupby("ppi").miou.mean()
        rows.append(dict(P=int(P), clean_spread=float(c[c.ppi == 1].miou.mean()), noisy_spread=float(a_.mean()),
                         noisy_conc=float(b_.mean()), conc_ppi=int(hi), diff=float((a_ - b_).mean()), p=float(p_),
                         noisy_best=float(m.max()), plateau=[int(k) for k in m[m >= m.max() - 2].index]))
    for r, ph in zip(rows, holm(ps)):
        r["p_holm"] = float(ph)
        md.append(f"| {NAME[ds]} | {r['P']:,} | {r['clean_spread']:.1f} | {r['noisy_spread']:.1f} | {r['noisy_conc']:.1f} "
                  f"({r['conc_ppi']}/image) | {r['diff']:+.1f} | {ph:.2g} | {r['plateau'][0]}–{r['plateau'][-1]} |")
    S["noise"][ds] = rows
md.append("")

json.dump(S, open(OUT / "pilot_summary.json", "w"), indent=1)
(OUT / "pilot_tables.md").write_text("\n".join(md), encoding="utf8")
print("\n".join(md))
