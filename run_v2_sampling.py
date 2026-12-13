"""v2 experiment: WHERE labels go, at a fixed number of labels.

The v1 paper showed that 100 random points beat five fully annotated images,
but it compared different label counts and different spatial spreads at
once. This experiment holds the label count P fixed and varies only how the
P labels are spread:

  concentration arms   P labels in m = P / ppi images, ppi labels per image
                       (ppi = 1 is "one point per image", ppi = all patches
                       is a fully annotated image). Same label noise model
                       for every arm, so only the spread changes.
  diversity arm        label-free selection: k-means on the unlabelled pool
                       features, then one label per cluster (nearest patch to
                       each centre). Deployable: needs no labels to choose.

Labels are single pixels drawn from each patch's reference histogram, exactly
as the v1 point arm. Same folds, draws, probe (lambda 1e-3) and exact scoring
as run_final.py. Writes outputs/v2_sampling.jsonl.
"""
import json, os
import numpy as np
import torch
from common import OUT, NP, N_CLASSES, load_feats
from lab import log, fit_linear, Scorer, finalize, dev, kmeans, nearest

SMOKE = os.environ.get("SMOKE") == "1"
P_LIST = [300, 1000, 3000, 10000]
PPI = [1, 3, 10, 30, 100, 300, 1000]          # labels per image
DIV_P = [300, 1000, 3000]                     # diversity arm (k-means with K = P)
DG_DRAWS, LD_SEEDS = [0, 1, 2], [0, 1, 2, 3, 4]
if SMOKE:
    P_LIST, PPI, DIV_P, DG_DRAWS, LD_SEEDS = [1000], [1, 100, 1000], [300], [0], [0]
PREFIX = "v2_smoke" if SMOKE else "v2_sampling"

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


def diverse(Fm, H, red_sample, pool, P, seed):
    """Label-free: k-means (K = P) on a sample of unlabelled pool patches; label the
    sampled patch nearest each centre."""
    rng = np.random.default_rng(50_000 + seed)
    img_s, pat_s = red_sample
    Xs = np.asarray(Fm[np.sort(img_s.astype(np.int64) * NP + pat_s)])
    order = np.argsort(img_s.astype(np.int64) * NP + pat_s)
    img_s, pat_s = img_s[order], pat_s[order]
    cents = kmeans(Xs, P, seed)
    a = nearest(Xs, cents)
    c = cents.numpy()
    pick = np.full(P, -1)
    best = np.full(P, np.inf)
    for s in range(0, len(Xs), 100_000):
        x = Xs[s:s + 100_000].astype(np.float32)
        aa = a[s:s + 100_000]
        d = ((x - c[aa]) ** 2).sum(1)
        for j in np.unique(aa):
            mloc = aa == j
            k = np.argmin(np.where(mloc, d, np.inf))
            if d[k] < best[j]:
                best[j], pick[j] = d[k], s + k
    pick = pick[pick >= 0]
    img, pat, y = draw_labels(H, img_s[pick], pat_s[pick], rng)
    X, o = gather(Fm, img, pat)
    return X, y[o], len(np.unique(img))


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
                W, b = fit_linear(X, y, C, 1e-3)
                models.append(dict(exp=E["name"], pool=len(pool), method=f"conc_ppi{ppi}", n=P, seed=seed,
                                   kind="lin", W=W, b=b, unit="points", images=int(m)))
        rng = np.random.default_rng(60_000 + seed)
        ns = 60_000
        red_sample = (rng.choice(pool, ns), rng.integers(0, NP, ns))
        for P in DIV_P:
            X, y, m = diverse(Fm, H, red_sample, pool, P, seed)
            W, b = fit_linear(X, y, C, 1e-3)
            models.append(dict(exp=E["name"], pool=len(pool), method="diverse_kmeans", n=P, seed=seed,
                               kind="lin", W=W, b=b, unit="points", images=int(m)))
            # matched random control on the same candidate sample
            pick = rng.choice(ns, P, replace=False)
            img, pat, yy = draw_labels(H, red_sample[0][pick], red_sample[1][pick], rng)
            X, o = gather(Fm, img, pat)
            W, b = fit_linear(X, yy[o], C, 1e-3)
            models.append(dict(exp=E["name"], pool=len(pool), method="random_sample", n=P, seed=seed,
                               kind="lin", W=W, b=b, unit="points", images=int(len(np.unique(img)))))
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
