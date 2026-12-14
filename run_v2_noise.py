"""v2 robustness: label placement under the label noise measured in the timing pilot.

The placement experiment (run_v2_sampling.py) draws each point label from the
reference masks, i.e. it assumes the annotator agrees with the reference. The
timing pilot (pilot_timing.py) showed that a real annotator often does not.
This script repeats the concentration arms (same counts, labels per image,
folds, draws, probe and scoring) but passes every drawn label through the
annotator confusion matrix measured in the pilot: P(answer | reference class),
from the confident answers only (unsure answers are dropped, as an annotator
would skip them), Laplace-smoothed (+1 per cell) because some rows are small.
Writes outputs/v2_noise.jsonl and outputs/v2_noise_confusion.json.
"""
import json, os
import numpy as np
import torch
from common import OUT, NP, N_CLASSES, load_feats
from lab import log, fit_linear, Scorer, finalize, dev

SMOKE = os.environ.get("SMOKE") == "1"
P_LIST = [300, 1000, 3000, 10000]
PPI = [1, 3, 10, 30, 100, 300, 1000]          # labels per image
DG_DRAWS, LD_SEEDS = [0, 1, 2], [0, 1, 2, 3, 4]
if SMOKE:
    P_LIST, PPI, DG_DRAWS, LD_SEEDS = [1000], [1, 100, 1000], [0], [0]
PREFIX = "v2_noise_smoke" if SMOKE else "v2_noise"

splits = json.load(open(OUT / "final_splits.json"))
EXPS = [dict(name=f"DG-f{f}", src="dg", seeds=DG_DRAWS) for f in range(1 if SMOKE else 5)]
EXPS.append(dict(name="LD-all", src="ld_train", seeds=LD_SEEDS))


def draw_labels(H, img, pat, rng):
    """One pixel's class per (image, patch), drawn from the patch histogram."""
    h = H[img, pat].astype(np.float64)
    ok = h.sum(1) > 0
    img, pat, h = img[ok], pat[ok], h[ok]
    cum = h.cumsum(1)
    u = rng.random(len(h)) * cum[:, -1]
    return img, pat, (cum < u[:, None]).sum(1).astype(np.uint8)


def pilot_confusion(ds, C):
    """Row-normalised P(answer | reference) from the pilot logs, Laplace-smoothed."""
    cnt = np.zeros((C, C))
    for f in sorted((OUT / "timing_pilot").glob(f"pilot_{ds}_*.jsonl")):
        for line in open(f, encoding="utf8"):
            r = json.loads(line)
            if r["type"] == "label" and r["choice"] >= 0 and not r["practice"]:
                cnt[r["ref"], r["choice"]] += 1
    if cnt.sum() == 0:
        raise SystemExit(f"no pilot answers for {ds}")
    return cnt, (cnt + 1) / (cnt + 1).sum(1, keepdims=True)


Q = {}
for src, ds in [("dg", "dg"), ("ld_train", "ld")]:
    cnt, q = pilot_confusion(ds, N_CLASSES[src])
    Q[src] = q
    log(f"[{ds}] pilot answers used: {int(cnt.sum())}; mean diagonal of smoothed confusion: {np.diag(q).mean():.3f}; "
        f"expected agreement under reference labels: see v2_noise_confusion.json")
json.dump({k: v.tolist() for k, v in Q.items()}, open(OUT / f"{PREFIX}_confusion.json", "w"), indent=1)


def corrupt(y, q, rng):
    """Replace each reference label y by an annotator answer drawn from row q[y]."""
    cum = q[y].cumsum(1)
    u = rng.random(len(y))[:, None]
    return (cum < u).sum(1).clip(0, q.shape[1] - 1).astype(np.uint8)


def gather(Fm, img, pat):
    rows = img.astype(np.int64) * NP + pat
    o = np.argsort(rows)
    return np.asarray(Fm[rows[o]]), o


def concentrated(Fm, H, pool, P, ppi, seed):
    """P labels: m = ceil(P / ppi) random images, ppi distinct random patches each."""
    rng = np.random.default_rng(40_000 + 97 * seed + ppi)
    ppi = min(ppi, NP)
    m = min(len(pool), int(np.ceil(P / ppi)))
    imgs = rng.choice(pool, m, replace=False)
    per = np.full(m, P // m); per[: P - per.sum()] += 1
    img = np.repeat(imgs, per)
    pat = np.concatenate([rng.choice(NP, k, replace=False) for k in per])
    img, pat, y = draw_labels(H, img, pat, rng)
    X, o = gather(Fm, img, pat)
    return X, y[o], m


models = []
cache = {}
for E in EXPS:
    src, C = E["src"], N_CLASSES[E["src"]]
    pool = np.array(splits[E["name"]]["pool"])
    if src not in cache:
        cache[src] = (load_feats(src), np.load(OUT / f"hist_{src}.npy"))
    Fm, H = cache[src]
    log(f"[{E['name']}] pool={len(pool)}")
    for seed in E["seeds"]:
        for P in P_LIST:
            for ppi in PPI:
                if ppi > P:
                    continue
                X, y, m = concentrated(Fm, H, pool, P, ppi, seed)
                y = corrupt(y, Q[src], np.random.default_rng(70_000 + 97 * seed + 7 * ppi + P))
                W, b = fit_linear(X, y, C, 1e-3)
                models.append(dict(exp=E["name"], pool=len(pool), method=f"noisy_ppi{ppi}", n=P, seed=seed,
                                   kind="lin", W=W, b=b, unit="points", images=int(m)))
        log(f"  seed {seed}: {len(models)} models so far")

indexed = list(enumerate(models))
conf = {}
for src, names, sets in [("dg", [e["name"] for e in EXPS if e["src"] == "dg"], None), ("ld_val", ["LD-all"], None)]:
    C = N_CLASSES[src]
    Fm = load_feats(src)
    H = np.load(OUT / f"hist_{src}.npy")
    for name in names:
        ms = [(i, m) for i, m in indexed if m["exp"] == name]
        if not ms:
            continue
        sets = {"test": splits[name]["test"]} if src == "dg" else {"rural": splits[name]["rural"], "urban": splits[name]["urban"]}
        sc = Scorer(ms, {}, C)
        for sname, idx in sets.items():
            for s in range(0, len(idx), 32):
                ch = idx[s:s + 32]
                X = torch.from_numpy(np.concatenate([np.asarray(Fm[i * NP:(i + 1) * NP]) for i in ch])).to(dev).float()
                h = torch.from_numpy(H[ch].reshape(-1, C).astype(np.float64)).to(dev)
                sc.add(X, h, sname)
        conf.update(sc.conf)
        del sc
        torch.cuda.empty_cache()
        log(f"  scored {name}")

set_names = lambda m: ["test"] if m["exp"].startswith("DG") else ["rural", "urban"]
rows = finalize(indexed, conf, set_names, extra={"backbone": "dinov2_b"}, out_prefix=PREFIX)
img_of = {(m["exp"], m["method"], m["n"], m["seed"]): m["images"] for m in models}
with open(OUT / f"{PREFIX}.jsonl", "w") as f:
    for r in rows:
        r["images"] = img_of[(r["exp"], r["method"], r["n"], r["seed"])]
        f.write(json.dumps(r) + "\n")
log(f"wrote {len(rows)} rows")
