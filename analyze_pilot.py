"""Measured annotation times from the timing pilot, and the time model rerun with them.

For each dataset: time per image = t_image + labels on the image x t_label,
fitted by least squares over scored images (practice images excluded), with
95% bootstrap intervals over images. Also reports label agreement with the
reference masks and the share of 'unsure' answers. Then reruns the paper's
annotation-time model with the measured times (point estimate and the two
ends of the intervals). Writes outputs/pilot_summary.json and outputs/pilot_tables.md.
"""
import json, os
from pathlib import Path
import numpy as np
import pandas as pd
from common import OUT

PILOT = Path(os.environ.get("PILOT_DIR", OUT / "timing_pilot"))
HOURS = [0.5, 2, 8]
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

# ── time model with measured times ─────────────────────────────
df = pd.DataFrame([json.loads(l) for l in open(OUT / "v2_sampling.jsonl")])
df["ds"] = np.where(df.exp.str.startswith("DG"), "dg", "ld")
df = df[(df.ds == "dg") & (df["eval"] == "test") | (df.ds == "ld") & (df["eval"] == "all")]
conc = df[df.method.str.startswith("conc_ppi")].copy()
conc["ppi"] = conc.method.str.replace("conc_ppi", "").astype(int)


def best_spread(ds, tc, ti, hrs):
    g = conc[conc.ds == ds].groupby(["ppi", "n"]).agg(miou=("miou", "mean"), images=("images", "mean")).reset_index()
    sec, res = hrs * 3600, {}
    for ppi, s in g.groupby("ppi"):
        s = s.sort_values("n")
        t = s.n.values * tc + s.images.values * ti
        if sec < t.min() or sec > t.max():
            continue
        lt = np.log(t)
        res[ppi] = (float(np.interp(np.log(sec), lt, s.miou.values)),
                    float(np.exp(np.interp(np.log(sec), lt, np.log(s.n.values)))),
                    float(np.exp(np.interp(np.log(sec), lt, np.log(s.images.values)))))
    if not res:
        return None
    best = max(res, key=lambda k: res[k][0]); lo, hi = min(res), max(res)
    v, P, m = res[best]
    return dict(best=v, best_lpi=P / m, labels=P, images=m, spread=res[lo][0], conc=res[hi][0],
                conc_lpi=res[hi][1] / res[hi][2])


md.append("## Time model with measured times\n")
md.append("| Dataset | times used | hours | best labels/image | labels | images | mIoU | most spread | most concentrated |")
md.append("|---|---|---|---|---|---|---|---|---|")
S["time"] = []
for ds, r in S["datasets"].items():
    cases = {"measured": (r["t_label"], r["t_image"]),
             "fast (CI low)": (r["t_label_ci"][0], r["t_image_ci"][0]),
             "slow (CI high)": (r["t_label_ci"][1], r["t_image_ci"][1])}
    for name, (tc, ti) in cases.items():
        tc, ti = max(tc, 0.1), max(ti, 0.0)
        for hrs in HOURS:
            o = best_spread(ds, tc, ti, hrs)
            if o is None:
                md.append(f"| {NAME[ds]} | {name} | {hrs} | – | – | – | – | – | – |")
                continue
            S["time"].append(dict(ds=ds, case=name, tc=tc, ti=ti, hours=hrs, **o))
            md.append(f"| {NAME[ds]} | {name} ({tc:.1f} s/label, {ti:.0f} s/image) | {hrs} | {o['best_lpi']:.0f} | "
                      f"{o['labels']:,.0f} | {o['images']:,.0f} | {o['best']:.1f} | {o['spread']:.1f} | "
                      f"{o['conc']:.1f} ({o['conc_lpi']:.0f}/image) |")
md.append("")

json.dump(S, open(OUT / "pilot_summary.json", "w"), indent=1)
(OUT / "pilot_tables.md").write_text("\n".join(md), encoding="utf8")
print("\n".join(md))
