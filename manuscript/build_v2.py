"""Build the v2 manuscript as an edited COPY of the submitted EcoInf manuscript.

The submitted file (EcoInf_submission/Manuscript_corrected.docx) carries the authors'
hand edits, so v2 is produced by editing a copy of it rather than by rebuilding from
build_manuscript.py. Every new number is read from outputs/v2_summary.json, written by
analyze_v2.py. Run with a Python that has python-docx:

    ~/miniconda3/python.exe -X utf8 manuscript/build_v2.py

Writes v2_submission/Manuscript_v2.docx, Highlights_v2.docx and figures/.
"""
import copy
import json
import re
import shutil
from pathlib import Path

import docx
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Emu

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "EcoInf_submission" / "Manuscript_corrected.docx"
OUT = ROOT / "v2_submission"
OUT.mkdir(exist_ok=True)
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
S = json.load(open(ROOT / "outputs" / "v2_summary.json", encoding="utf-8"))
PI = json.load(open(ROOT / "outputs" / "pilot_summary.json", encoding="utf-8"))   # timing pilot + noise run
pdg, pld = PI["datasets"]["dg"], PI["datasets"]["ld"]
nz = PI["noise"]
nz_rng = {d: (min(r["noisy_spread"] for r in nz[d]), max(r["noisy_spread"] for r in nz[d])) for d in nz}
nz_drop = {d: (min(r["clean_spread"] - r["noisy_spread"] for r in nz[d]),
               max(r["clean_spread"] - r["noisy_spread"] for r in nz[d])) for d in nz}
nz_diff = {d: (min(r["diff"] for r in nz[d]), max(r["diff"] for r in nz[d])) for d in nz}
nz_pmax = max(r["p_holm"] for d in nz for r in nz[d])
nz_plat = (min(r["plateau"][-1] for d in nz for r in nz[d]), max(r["plateau"][-1] for d in nz for r in nz[d]))
agr = (min(pdg["agreement"], pld["agreement"]), max(pdg["agreement"], pld["agreement"]))
drop_all = (min(nz_drop["dg"][0], nz_drop["ld"][0]), max(nz_drop["dg"][1], nz_drop["ld"][1]))
n_pilot = pdg["labels"] + pld["labels"]
assert all(r["diff"] > 0 and r["p_holm"] < 0.05 for d in nz for r in nz[d]), "noise: spread no longer beats concentration"
assert max(nz_rng["dg"][1], nz_rng["ld"][1]) < 20

# ── number helpers ─────────────────────────────────────────────────────────
f1 = lambda x: f"{x:.1f}"
sg = lambda x: f"{x:+.1f}".replace("-", "−")


def fp(p):
    if p < 0.001:
        return "< 0.001"
    return f"= {p:.3f}" if p < 0.01 else f"= {p:.2f}"


def lst(xs, unit=""):
    xs = list(xs)
    return ", ".join(xs[:-1]) + " and " + xs[-1] + unit


conc = {ds: {(r["P"], r["ppi"]): r for r in rows} for ds, rows in S["conc"].items()}
ctest = {ds: {r["P"]: r for r in rows} for ds, rows in S["conc_tests"].items()}
div = {(r["ds"], r["P"]): r for r in S["diverse"]}
time_rows = S["time"]
ft = {(r["ds"], r["n"]): r for r in S["finetune"]}
PS = [300, 1000, 3000, 10000]
PPI = [1, 3, 10, 30, 100, 300, 1000]
DG, LD = "DeepGlobe", "LoveDA"

# Plateau: largest k whose mean is within 2 points of the best placement, per label count.
plateau = {}
for P in PS:
    ks = []
    for ds in (DG, LD):
        best = max(conc[ds][(P, k)]["mean"] for k in PPI if (P, k) in conc[ds])
        ks.append(max(k for k in PPI if (P, k) in conc[ds] and conc[ds][(P, k)]["mean"] >= best - 2))
    plateau[P] = sorted(set(ks))
pl_txt = lambda P: "–".join(str(k) for k in plateau[P])
assert plateau[300] == [3] and plateau[1000] == [10], plateau  # text below assumes this shape

dd = {ds: [ctest[ds][P]["diff"] for P in PS] for ds in (DG, LD)}
dg_fold_p = max(ctest[DG][P]["p_fold"] for P in PS)
dg_folds = min(ctest[DG][P]["folds_pos"] for P in PS)
ph = {ds: max(ctest[ds][P]["p_holm"] for P in PS) for ds in (DG, LD)}
assert ph[DG] < 1e-8 and ph[LD] < 0.01, ph
lpi_real = lambda ds, P: P / conc[ds][(P, 1)]["images"]

tr = [r for r in time_rows]
n_set = len(tr)
in_band = [r for r in tr if 2.5 <= r["best_lpi"] <= 31]
exc = [r for r in tr if r not in in_band]
assert all(r["best_lpi"] > 90 and r["hours"] == 0.5 and r["ti"] == 240 for r in exc), exc
gain_sp = {ds: max(r["best"] - r["spread"] for r in tr if r["ds"] == ds) for ds in (DG, LD)}
gain_cc = (min(r["best"] - r["conc"] for r in tr), max(r["best"] - r["conc"] for r in tr))
ex = next(r for r in tr if r["ds"] == DG and r["tc"] == 3 and r["ti"] == 60 and r["hours"] == 8)

dv = {ds: [div[(ds, P)] for P in (300, 1000, 3000)] for ds in (DG, LD)}
dv_sig = [r for r in S["diverse"] if r["p"] < 0.05]
assert len(dv_sig) == 1 and dv_sig[0]["ds"] == DG and dv_sig[0]["P"] == 1000, dv_sig
dv_lo = min(r["diff"] for r in S["diverse"]); dv_hi = max(r["diff"] for r in S["diverse"])
ld_div_pmin = min(r["p"] for r in dv[LD])

# Fine-tuning: five matched runs expected; the text adapts to the tests.
FT_RUNS = {r["runs"] for r in S["finetune"]}
nrun = min(FT_RUNS)
NRUN = {3: "three", 4: "four", 5: "five"}[nrun]
# Holm adjustment over the four fine-tuning comparisons; significance uses the adjusted value.
_ks = sorted(ft, key=lambda k: ft[k]["p"]); _run = 0.0; ft_ph = {}
for i, k in enumerate(_ks):
    _run = max(_run, min(1.0, (len(_ks) - i) * ft[k]["p"])); ft_ph[k] = _run
ft_sig = [k for k in ft if ft_ph[k] < 0.05]
if not ft_sig:
    ft_abs = (f"In {NRUN} matched runs per comparison, a fine-tuned DeepLabV3 network was not significantly more "
              f"accurate than the frozen probe; this does not establish equivalence.")
    ft_hl = f"Fine-tuned DeepLabV3 gave no significant gain over the frozen probe ({nrun} runs each)."
    ft_verdict = "did not produce a statistically detectable improvement over the frozen probe"
    ft_bullet = (f"In these experiments, a fine-tuned segmentation network was not significantly more accurate at 10 and "
                 f"100 labelled images in {NRUN} matched runs, although {NRUN} runs cannot establish equivalence.")
    ft_concl = (f"The fine-tuning comparison detected no significant difference in {NRUN} matched runs per comparison "
                f"and cannot establish equivalence.")
else:
    def cell(k):
        r = ft[k]; who = "probe" if r["diff"] > 0 else "fine-tuned network"
        return f"{'DeepGlobe' if k[0] == 'DG' else 'LoveDA'} with {k[1]} images ({who} better by {abs(r['diff']):.1f} points)"
    sig_txt = "; ".join(cell(k) for k in ft_sig)
    ft_abs = (f"Against a fine-tuned DeepLabV3 network ({NRUN} matched runs), differences were significant only "
              f"for {sig_txt}.")
    ft_hl = ("Fine-tuning gave no significant gain; the frozen probe won on "
             + ", ".join(f"{'LoveDA' if k[0] == 'LD' else 'DeepGlobe'}, {k[1]} images" for k in ft_sig) + "."
             if all(ft[k]["diff"] > 0 for k in ft_sig) else
             f"Frozen probe versus fine-tuned DeepLabV3: significant in {len(ft_sig)} of 4 comparisons.")
    ft_verdict = f"was significantly different from the frozen probe only for {sig_txt}"
    ft_bullet = (f"In {NRUN} matched runs, a fine-tuned segmentation network differed significantly only for {sig_txt}.")
    ft_concl = f"In {NRUN} matched runs per comparison, fine-tuning differed significantly only for {sig_txt}."

# ── docx helpers ──────────────────────────────────────────────────────────
doc = docx.Document(SRC)
body = doc.element.body


def ptext(p):
    return "".join(t.text or "" for t in p.iter(W + "t"))


def paras():
    return list(body.iter(W + "p"))


def find(prefix, n=1):
    hits = [p for p in paras() if ptext(p).startswith(prefix)]
    assert len(hits) == n, (prefix, len(hits))
    return hits[0] if n == 1 else hits


def set_text(p, text):
    rpr = None
    for r in p.findall(W + "r"):
        if r.find(W + "rPr") is not None:
            rpr = copy.deepcopy(r.find(W + "rPr"))
            rpr.remove(rpr.find(W + "noProof")) if rpr.find(W + "noProof") is not None else None
        break
    for ch in list(p):
        if ch.tag != W + "pPr":
            p.remove(ch)
    if text:
        r = OxmlElement("w:r")
        if rpr is not None:
            r.append(rpr)
        t = OxmlElement("w:t")
        t.set(qn("xml:space"), "preserve")
        t.text = text
        r.append(t)
        p.append(r)
    return p


def rep(p, old, new, count=1):
    s = ptext(p)
    assert s.count(old) == count, (old, s[:120])
    set_text(p, s.replace(old, new))


def clone(template, text):
    return set_text(copy.deepcopy(template), text)


def after(anchor, el):
    anchor.addnext(el)
    return el


# ── 1. renumber existing cross-references (before inserting anything) ─────
def renum_text(s):
    s = re.sub(r"Table (\d+)", lambda m: f"Table {int(m[1]) + 2 if int(m[1]) >= 5 else m[1]}", s)
    s = re.sub(r"Fig\. (\d+)", lambda m: f"Fig. {int(m[1]) + 1 if int(m[1]) >= 4 else m[1]}", s)
    s = re.sub(r"Section 4\.(\d)", lambda m: f"Section 4.{int(m[1]) + 1 if int(m[1]) >= 5 else m[1]}", s)
    s = re.sub(r"Section 5\.(\d)", lambda m: f"Section 5.{int(m[1]) + 1 if int(m[1]) >= 3 else m[1]}", s)
    return s


before = "\n".join(ptext(p) for p in paras())
for t in body.iter(W + "t"):
    if t.text:
        t.text = renum_text(t.text)
for p in paras():  # section headings 4.5-4.9 -> 4.6-4.10, 5.3-5.7 -> 5.4-5.8
    s = ptext(p)
    m = re.match(r"^(4|5)\.(\d)\. ", s)
    if m and ((m[1] == "4" and int(m[2]) >= 5) or (m[1] == "5" and int(m[2]) >= 3)) and len(s) < 90:
        set_text(p, f"{m[1]}.{int(m[2]) + 1}. " + s[m.end():])
after_txt = "\n".join(ptext(p) for p in paras())
assert renum_text(before).count("Table 1") == after_txt.count("Table 1")
for k in ["Table 7", "Table 12", "Fig. 7", "Section 4.8", "Section 5.6"]:  # cross-run splits would break these
    assert renum_text(before).count(k) == after_txt.count(k), k

# Templates (after renumbering; labels below are the NEW numbers).
T_BODY = find("On LoveDA the effect was weaker.")
T_H2_RES = find("5.2. Sparse points versus dense images")
T_H2_MET = find("4.4. Annotation regimes and budgets")
T_TCAP = find("Table 4. Sparse point annotation")
T_TNOTE = find("After the purity rule a fully annotated image")
T_FCAP = find("Fig. 3. Sparse point labels")
T_FIG = T_FCAP.getprevious()
assert T_FIG.find(".//" + W + "drawing") is not None
TBL3 = doc.tables[2]._tbl
TBL2 = doc.tables[1]
TBL_FT = doc.tables[7]._tbl
assert ptext(TBL_FT).startswith("Dataset")

# ── 2. front matter ───────────────────────────────────────────────────────
TITLE = ("Where to put the labels: spreading a fixed annotation effort for land-cover mapping "
         "with frozen self-supervised features")
set_text(paras()[0], TITLE)

c_lo = lambda ds: f1(min(dd[ds])); c_hi = lambda ds: f1(max(dd[ds]))
HL = [
    f"At fixed label counts, accuracy held to 3–30 labels/image, then fell up to {max(dd[DG]):.0f} points.",
    "In a time model, 3–30 labels per opened image gave the best map per annotator hour.",
    f"Pilot: an untrained annotator took ~3 s per label but matched the reference {agr[0]:.0f}–{agr[1]:.0f}%.",
    f"With labels that noisy, spreading still won, but mIoU fell by {drop_all[0]:.0f}–{drop_all[1]:.0f} points.",
    ft_hl,
]
assert all(len(h) <= 85 for h in HL), [len(h) for h in HL]
old_hl = [p for p in paras() if ptext(p).startswith("• ")][:5]
assert ptext(old_hl[0]).startswith("• Frozen DINOv2 reaches")
for p, h in zip(old_hl, HL):
    set_text(p, "• " + h)

ABSTRACT = (
    "Reference labels for very-high-resolution (VHR) land-cover mapping are costly, and an annotation campaign "
    "must decide not only how many labels to collect but where to put them. Using frozen DINOv2 patch features "
    "and a linear probe on DeepGlobe and LoveDA, we separated the number of labels from their spread across "
    "images, varying labels per image from 1 to 1000 at fixed counts of 300 to 10,000. Accuracy stayed within 2 "
    "mean intersection-over-union (mIoU) points of the most spread placement up to 3–30 labels per image and "
    f"then fell steeply: the most concentrated placement lost {c_lo(DG)}–{c_hi(DG)} points on DeepGlobe and "
    f"{c_lo(LD)}–{c_hi(LD)} on LoveDA (all Holm-adjusted p < 0.01). In an annotation-time model with assumed, "
    "widely varied per-label and per-image times, 3–30 labels per opened image gave the most accurate map "
    f"for a fixed number of annotator hours in {len(in_band)} of {n_set} settings, up to "
    f"{max(gain_sp.values()):.1f} points above the most spread placement that fitted the budget and "
    f"{gain_cc[0]:.1f}–{gain_cc[1]:.1f} above the most concentrated. Label-free k-means selection changed "
    f"accuracy by {sg(dv_lo)} to {sg(dv_hi)} points versus random points. With 100 fully annotated images "
    "the probe reached 57.2% and 41.9% mIoU, whereas cluster-then-label "
    f"plateaued at 32–35%. {ft_abs} In a timing pilot, an untrained annotator needed about 3 s per label but "
    f"agreed with the reference for only {agr[0]:.0f}–{agr[1]:.0f}% of points; with labels that noisy, spreading "
    "still beat concentration, but mIoU fell below 20%."
)
assert len(ABSTRACT.split()) <= 250, len(ABSTRACT.split())
set_text(find("Pixel-level reference data are costly to produce"), ABSTRACT)
set_text(find("Keywords:"), "Keywords: Land-cover mapping; Annotation budget; Sampling design; Annotation time; "
                            "Self-supervised learning; DINOv2; Point annotation")

# ── 3. introduction and related work ──────────────────────────────────────
rep(find("For a practitioner planning an annotation campaign"),
    "whether a fixed effort is better spent on complete masks of a few images or on scattered labels across many;",
    "whether a fixed effort is better spent on complete masks of a few images or on scattered labels across many, "
    "and how many labels to place in each image once the time needed to open an image is counted;")
set_text(find("• A controlled comparison of dense image annotation"),
         "• A controlled label-placement experiment that holds the number of labels fixed (300 to 10,000) and varies "
         "only how many fall in each image (1 to 1000), separating the number of labels from their spread; a "
         "comparison of label-free diverse point selection with random points; and an annotation-time model that "
         "converts the measured accuracies into the best spread for a given number of annotator hours under a wide "
         "range of assumed per-label and per-image times, checked by a timing pilot that also measured annotator "
         "agreement and was used to repeat the placement experiment under realistic label noise.")
rep(find("• A robustness check across four frozen backbones"),
    "trained on the identical labelled images.", f"trained on the identical labelled images ({NRUN} matched runs per comparison).")
rep(find("We frame the study around five research questions."),
    "RQ2: Is it better to annotate a few images completely or to spread point labels across many images?",
    "RQ2: Is it better to annotate a few images completely or to spread point labels across many images; at a fixed "
    "number of labels, how much does it matter how many fall in each image; and which spread gives the best map for a "
    "fixed amount of annotator time?")
rep(find("Approaches that reduce annotation for segmentation include"),
    "is spreading them better than concentrating them for frozen foundation-model features?",
    "is spreading them better than concentrating them for frozen foundation-model features? Two further strands bear "
    "on where labels should go. For very small budgets, choosing typical or diverse samples from unlabelled data, for "
    "example by clustering their features, can outperform uncertainty-based active learning (Sener and Savarese, 2018; "
    "Hacohen et al., 2022). And annotation cost depends on the type of supervision: Bearman et al. (2016) timed point "
    "clicks and full masks and compared supervision types at equal annotator time rather than equal label counts. We "
    "adopt both ideas, through a label-free diverse selection of points and a time model with explicit per-label and "
    "per-image costs.")

# ── 4. methods: new Section 4.5 ───────────────────────────────────────────
M = [
    ("h", "4.5. Label placement at a fixed number of labels"),
    ("p", "The comparison of points with whole images (Section 4.4) changes two quantities at once: the number of labels "
          "and the number of images they are spread over. To separate them, we fix the number of labels, P ∈ {300, 1000, "
          "3000, 10,000}, and vary only the target number of labels per image, k ∈ {1, 3, 10, 30, 100, 300, 1000} (k ≤ P). "
          "For each pair, m = ⌈P/k⌉ images are drawn at random from the pool, the P labels are divided as evenly as "
          "possible among them, and within each image the labelled patches are drawn at random without replacement. "
          "Each label takes the class of a random pixel within its patch, as for the points in Section 4.4, so every "
          "placement has the same label-noise model and only the spread changes. When m would exceed the pool "
          "(DeepGlobe: 642–643 images), all pool images are used and each holds more than k labels; we therefore also "
          "report the realised number of labels per labelled image. Small k corresponds to the random points of Section "
          "4.4, and k = 1000 approaches dense annotation of a few images (one image has 1369 patches). Only the linear "
          "probe is fitted, with the same folds, draws and λ as the main experiment."),
    ("p", "Label-free diverse selection. As a deployable alternative to random points, we choose points that cover the "
          "feature space without using any labels. From 60,000 candidate patches sampled at random from the pool, "
          "mini-batch k-means with K = P clusters is fitted (P ∈ {300, 1000, 3000}), and the candidate nearest to each "
          "cluster centre is labelled. The control is P candidates drawn at random from the same 60,000, so the two arms "
          "differ only in how points are chosen, not in the candidate set or the label-noise model."),
    ("p", "Annotation-time model. Equal label counts need not take equal time: each new image must be opened, located "
          "and inspected before its first label is placed. We therefore model the time of a labelling campaign as "
          "T = P·t_label + m·t_image, where m is the number of images opened. Our timing pilot (below) measured the "
          "per-label time but not the per-image time, so we varied both assumptions over a wide range: t_label ∈ {3, 6, 12} s and t_image ∈ {15, 60, 240} s, for "
          "budgets of 0.5, 2 and 8 annotator hours. The lower ends of these ranges are of the order of the click and "
          "image-inspection times reported for natural images (Bearman et al., 2016); the upper ends allow for slower "
          "interpretation of VHR scenes. For each placement k, mean mIoU is interpolated linearly in log T between the "
          "tested label counts, using the realised number of images; budgets outside the tested range are not "
          "extrapolated. For each combination of times and hours we report the most accurate placement and compare it "
          "with the most spread and the most concentrated placements that fit the budget. The model describes the "
          "labelling of individual locations; tracing polygons for dense annotation has different costs that it does "
          "not represent. Choosing the best of up to seven placements from noisy means is slightly optimistic, so we "
          "interpret the pattern across settings rather than single values."),
    ("p", "Timing pilot and annotator noise. To check the per-label time and the assumption that labels agree with the "
          "reference, one author, without prior training on the class definitions, labelled single pixels on 16 scored "
          "images per dataset (after two practice images), drawn at random from the training pools. Each image asked "
          "for 1, 3, 10 or 30 labels (four images each, in random order), so that regressing the time per image on its "
          "number of labels separates a per-label from a per-image cost; 95% intervals come from 2000 bootstrap "
          "resamples of images. A purpose-built interface (released with the code) showed the whole image with the "
          "point circled and a zoomed native-resolution window with a crosshair; answers were given by clicking a class "
          "or 'unsure', and paused time was excluded. Answers were compared with the reference masks at the same pixel. "
          "We then repeated the placement experiment with every simulated label replaced by an answer drawn from the "
          "measured confusion matrix, P(answer | reference class), estimated from the confident answers and "
          "Laplace-smoothed (+1 per cell) because rare classes had few points; counts, placements, replicates, probe "
          "and tests were unchanged."),
]
cur = find("We also report the labelled ground area for dense budgets")
for kind, text in M:
    cur = after(cur, clone(T_H2_MET if kind == "h" else T_BODY, text))

# Table 2: new row, five fine-tuning runs.
rows = TBL2.rows
row_ld = next(r for r in rows if r.cells[0].text.startswith("Main, LoveDA"))
row_tr = next(r for r in rows if r.cells[0].text.startswith("Urban"))
new_tr = copy.deepcopy(row_tr._tr)
for tc, txt in zip(new_tr.findall(W + "tc"), ["Label placement", "As main",
                                                "300–10,000 labels; 1–1000 per image",
                                                "Probe; diverse vs random points", "DG 5 × 3; LD 5"]):
    set_text(tc.find(W + "p"), txt)
row_ld._tr.addnext(new_tr)
row_ft = next(r for r in TBL2.rows if r.cells[0].text.startswith("Fine-tuning"))
set_text(row_ft.cells[-1].paragraphs[0]._p, f"DG {nrun}; LD {nrun}")

rep(find("As a reference for what full network training achieves"),
    "DeepGlobe folds 0–2 and LoveDA draws 0–2", f"DeepGlobe folds 0–{nrun - 1} and LoveDA draws 0–{nrun - 1}")
rep(find("We report means and standard deviations across replicates."),
    "across the nine budgets of each comparison.",
    "across the nine budgets of each comparison. For label placement, the most spread and the most concentrated "
    "placements are compared at each label count, with Holm adjustment over the four counts; diverse and random "
    "selection are compared at each count without adjustment. The four fine-tuning comparisons are Holm-adjusted "
    "together.")
rep(find("All experiments ran on a single laptop"),
    "ran in 77 minutes.",
    "ran in 77 minutes. The label-placement experiment (660 probes, 990 evaluation records) ran in 5.7 hours, most "
    "of it k-means for the diverse selection on the CPU; its repetition with pilot-derived label noise (540 probes) "
    "ran in 23 minutes.")

# ── 5. results: new Section 5.3 with Table 5, Fig. 4 and Table 6 ─────────
def tval(ds, P, k):
    r = conc[ds].get((P, k))
    return "–" if r is None else f"{r['mean']:.1f} ± {r['sd']:.1f}"


def make_table(widths, spec):
    tbl = copy.deepcopy(TBL3)
    grid = tbl.find(W + "tblGrid")
    for g in list(grid):
        grid.remove(g)
    for w in widths:
        g = OxmlElement("w:gridCol"); g.set(qn("w:w"), str(w)); grid.append(g)
    trs = tbl.findall(W + "tr")
    tmpl = {"header": trs[0], "group": trs[1], "body": trs[2], "last": trs[-1]}
    for t in trs:
        tbl.remove(t)
    for kind, cells in spec:
        t = copy.deepcopy(tmpl[kind]); tcs = t.findall(W + "tc")
        for tc in tcs:
            t.remove(tc)
        for i, txt in enumerate(cells):
            tc = copy.deepcopy(tcs[0] if i == 0 else tcs[2])
            tc.find(W + "tcPr").find(W + "tcW").set(qn("w:w"), str(widths[i]))
            set_text(tc.find(W + "p"), txt)
            t.append(tc)
        tbl.append(t)
    return tbl


spec5 = [("header", ["Labels per image", "300 labels", "1000 labels", "3000 labels", "10,000 labels"])]
for ds in (DG, LD):
    spec5.append(("group", [ds, "", "", "", ""]))
    for k in PPI:
        spec5.append(("body", [str(k)] + [tval(ds, P, k) for P in PS]))
    star = lambda P: f"{sg(ctest[ds][P]['diff'])}{'*' if ctest[ds][P]['p_holm'] < 0.05 else ''}"
    spec5.append(("last" if ds == LD else "body", ["Δ 1 − most concentrated"] + [star(P) for P in PS]))
TABLE5 = make_table([1900, 1750, 1750, 1750, 1750], spec5)


def tcell(r, key, lkey):
    return f"{r[key]:.1f} ({r[lkey]:.0f})"


trow = {(r["ds"], r["tc"], r["ti"], r["hours"]): r for r in time_rows}
spec6 = [("header", ["s/label", "s/image", "h", "DG best", "DG most spread", "DG most conc.",
                     "LD best", "LD most spread", "LD most conc."])]
keys6 = [(tc, ti, h) for h in (2, 8) for tc in (3, 6, 12) for ti in (15, 60, 240)]
for i, (tc, ti, h) in enumerate(keys6):
    cells = [str(tc), str(ti), str(h)]
    for ds in (DG, LD):
        r = trow[(ds, tc, ti, h)]
        cells += [tcell(r, "best", "best_lpi"), tcell(r, "spread", "spread_lpi"), tcell(r, "conc", "conc_lpi")]
    spec6.append(("last" if i == len(keys6) - 1 else "body", cells))
TABLE6 = make_table([850, 850, 450, 1080, 1080, 1080, 1080, 1080, 1080], spec6)

c = {ds: ctest[ds] for ds in (DG, LD)}
R = [
    ("h", "5.3. Where to put a fixed number of labels (RQ2)"),
    ("p", "Holding the number of labels fixed isolates the effect of spread (Table 5, Fig. 4). On both datasets accuracy "
          "changed little up to a moderate number of labels per image and then fell steeply. It stayed within 2 points "
          f"of the most spread placement up to {pl_txt(300)} labels per image with 300 labels, {pl_txt(1000)} with 1000 "
          f"labels, and {pl_txt(3000)} and {pl_txt(10000)} with 3000 and 10,000 labels. Beyond that, the losses grew "
          f"quickly: on DeepGlobe with 1000 labels, one label per image (realised {lpi_real(DG, 1000):.1f}, because the "
          f"pool holds 642–643 images) gave {f1(conc[DG][(1000, 1)]['mean'])}%, 10 per image "
          f"{f1(conc[DG][(1000, 10)]['mean'])}%, 100 per image {f1(conc[DG][(1000, 100)]['mean'])}% and all 1000 labels in "
          f"a single image {f1(conc[DG][(1000, 1000)]['mean'])}%. The most concentrated placement was worse than the most "
          f"spread at every label count, by {lst(f1(x) for x in dd[DG])} points on DeepGlobe for 300 to 10,000 labels "
          f"(all pHolm < 10⁻⁸; positive in {dg_folds} of 5 folds, fold-level p {fp(dg_fold_p)}) and by "
          f"{lst(f1(x) for x in dd[LD])} points on LoveDA (pHolm ≤ {ph[LD]:.3f}). The penalty shrank as the count "
          "grew because even the most concentrated placement then spans more images (10 images for 10,000 labels). The "
          "most spread placements reproduced the random points of Table 4 (for example "
          f"{f1(conc[DG][(300, 1)]['mean'])}% against 47.0% for 300 labels on DeepGlobe), as expected, since both put "
          "about one label in each of many images."),
    ("tcap", "Table 5. Linear-probe mIoU (%) at a fixed number of labels as the number of labels per image increases "
             "(mean ± SD; DeepGlobe 15 replicates, LoveDA 5). Δ: most spread (1 per image) minus most concentrated "
             "placement, paired over replicates (* pHolm < 0.05)."),
    ("table5", None),
    ("tnote", f"Images = ⌈labels / labels per image⌉, capped at the pool size. On DeepGlobe the cap means that the "
              f"1-per-image placement holds {lpi_real(DG, 1000):.1f}, {lpi_real(DG, 3000):.1f} and "
              f"{lpi_real(DG, 10000):.1f} labels per labelled image at 1000, 3000 and 10,000 labels; on LoveDA it holds "
              f"{lpi_real(LD, 3000):.1f} and {lpi_real(LD, 10000):.1f} at 3000 and 10,000. 1000 per image is not "
              "defined for 300 labels. Image counts for every cell are in the released results."),
    ("fig", None),
    ("fcap", "Fig. 4. Accuracy at a fixed number of labels as a function of the realised number of labels per labelled "
             "image (log scale), for 300 to 10,000 labels. Points show means and bars ± 1 SD over replicates (DeepGlobe "
             "15, LoveDA 5). On DeepGlobe the pool of 642–643 images forces more than one label per image at 1000 labels "
             "and above, so those curves start further right. Plotted by a Python script written with Claude (Anthropic)."),
    ("p", "Choosing points by label-free k-means rather than at random gave little. On DeepGlobe the change was "
          f"{lst(sg(r['diff']) for r in dv[DG])} points for 300, 1000 and 3000 labels; only the 1000-label gain was "
          f"significant (p {fp(div[(DG, 1000)]['p'])}; positive in {div[(DG, 1000)]['pos']} folds). On LoveDA it was "
          f"{lst(sg(r['diff']) for r in dv[LD])} points (all p ≥ {ld_div_pmin:.2f}). Random points are therefore a "
          "strong default: at these label counts, covering the feature space deliberately added at most about one point."),
    ("p", "Counting annotator time rather than labels refines the advice (Table 6). Because each opened image has a cost, "
          f"the most accurate placement put about 3–30 labels in each opened image in {len(in_band)} of {n_set} settings "
          f"within the tested range; the {len(exc)} exceptions (about 100 labels per image) were the smallest budget with "
          "the slowest images, where only about three images could be opened in half an hour. The best placement was "
          f"0–{gain_sp[DG]:.1f} points more accurate than the most spread placement that fitted the budget on DeepGlobe "
          f"and 0–{gain_sp[LD]:.1f} on LoveDA, and {gain_cc[0]:.1f}–{gain_cc[1]:.1f} points more accurate than the most "
          f"concentrated one. For example, with 3 s per label, 60 s per image and 8 h, about {ex['best_lpi']:.0f} labels "
          f"in each of {ex['best_images']:.0f} DeepGlobe images gave {f1(ex['best'])}%, against {f1(ex['spread'])}% for "
          f"about one label per image and {f1(ex['conc'])}% for 1000 labels per image. Heavy concentration was never the "
          "best choice. These values rest on assumed times (Section 4.5)."),
    ("tcap", "Table 6. Most accurate placement for a fixed number of annotator hours under the annotation-time model "
             "(linear probe, mean mIoU %; realised labels per opened image in parentheses; h: annotator hours). Times per "
             "label (s/label) and per image (s/image) are assumptions, not measurements."),
    ("table6", None),
    ("tnote", "Best: the most accurate tested placement that fits the budget. Most spread and most concentrated: the "
              "placements with the fewest and the most labels per image that fit the budget within the tested label "
              "counts (300–10,000). Results for 0.5 h, where most settings fall outside the tested range, are in the "
              "released results."),
]
cur = T_BODY  # end of Section 5.2
for kind, text in R:
    if kind == "h":
        el = clone(T_H2_RES, text)
    elif kind == "p":
        el = clone(T_BODY, text)
    elif kind == "tcap":
        el = clone(T_TCAP, text)
    elif kind == "tnote":
        el = clone(T_TNOTE, text)
    elif kind == "fcap":
        el = clone(T_FCAP, text)
    elif kind == "table5":
        el = TABLE5
    elif kind == "table6":
        el = TABLE6
    elif kind == "fig":
        tmp = doc.add_paragraph()
        tmp.add_run().add_picture(str(ROOT / "outputs" / "figures_v2" / "fig_concentration.png"), width=Emu(5040000))
        el = tmp._p
        el.remove(el.find(W + "pPr")) if el.find(W + "pPr") is not None else None
        el.insert(0, copy.deepcopy(T_FIG.find(W + "pPr")))
    cur = after(cur, el)

# ── 6. fine-tuning (Section 5.7, Table 10) ────────────────────────────────
dg10, dg100, ld10, ld100 = ft[("DG", 10)], ft[("DG", 100)], ft[("LD", 10)], ft[("LD", 100)]
more_var = [k for k, r in ft.items() if r["ft_sd"] > r["probe_sd"]]
FT_P = (
    f"End-to-end fine-tuning of DeepLabV3 {ft_verdict} in these matched runs (Table 10). On DeepGlobe, fine-tuning "
    f"reached {f1(dg10['ft'])}% with ten images and {f1(dg100['ft'])}% with 100, against {f1(dg10['probe'])}% and "
    f"{f1(dg100['probe'])}% for the probe (probe − fine-tuned {sg(dg10['diff'])} and {sg(dg100['diff'])} points; "
    f"p {fp(dg10['p'])} and {fp(dg100['p']).lstrip('= ')}). On LoveDA, fine-tuning reached {f1(ld10['ft'])}% and {f1(ld100['ft'])}% "
    f"against {f1(ld10['probe'])}% and {f1(ld100['probe'])}% ({sg(ld10['diff'])} and {sg(ld100['diff'])} points; "
    f"p {fp(ld10['p'])} and {fp(ld100['p']).lstrip('= ')}; Holm-adjusted over the four comparisons, "
    + "; ".join(f"p {fp(ft_ph[k])} for {'DeepGlobe' if k[0] == 'DG' else 'LoveDA'} with {k[1]} images" for k in ft_sig)
    + (", others ≥ " + f"{min(ft_ph[k] for k in ft if k not in ft_sig):.2f}" if len(ft_sig) < 4 else "")
    + "). Fine-tuning varied more between runs than the probe in "
    + ("all four comparisons" if len(more_var) == 4 else f"{len(more_var)} of the four comparisons")
    + ", even though its predictions are not limited by the patch ceiling. It needed about 30 "
    "minutes of GPU training per run, whereas the probe is fitted in seconds on cached features. With "
    f"{NRUN} matched runs per comparison the tests remain low-powered; non-significant differences do not establish "
    "equivalence or rule out meaningful differences. The baseline also differs from the probe in architecture and "
    "pretraining (Section 4.8), so the comparison answers a practical question rather than isolating the effect of "
    "fine-tuning itself."
)
set_text(find("End-to-end fine-tuning of DeepLabV3 did not produce"), FT_P)
rep(find("Table 10. End-to-end DeepLabV3-ResNet50 fine-tuning"), "over 3 matched runs", f"over {nrun} matched runs")
rep(find("Table 10. End-to-end DeepLabV3-ResNet50 fine-tuning"), f"over {nrun} matched runs",
    f"over {nrun} matched runs; p from paired t-tests, Holm-adjusted over the four comparisons")
note = find("Training cost per run: fine-tuning")
rep(note, "folds 0–2", f"folds 0–{nrun - 1}"); rep(note, "draws 0–2", f"draws 0–{nrun - 1}")
for tr_ in TBL_FT.findall(W + "tr")[1:]:
    tcs = tr_.findall(W + "tc"); lab = [ptext(t) for t in tcs]
    k_ = ("DG" if lab[0] == "DeepGlobe" else "LD", int(lab[1])); r = ft[k_]
    vals = [f"{r['ft']:.1f} ± {r['ft_sd']:.1f}", f"{r['probe']:.1f} ± {r['probe_sd']:.1f}",
            f"{r['bal']:.1f} ± {r['bal_sd']:.1f}", f"{sg(r['diff'])} ({ft_ph[k_]:.2f})"]
    for t, v in zip(tcs[2:], vals):
        set_text(t.find(W + "p"), v)

# ── pilot results at the end of Section 5.3 ───────────────────────────────
PILOT_P = (
    f"In the timing pilot ({n_pilot} scored points), the median interval between successive labels was "
    + (f"{pdg['gap_median']:.1f} s on both datasets" if f"{pdg['gap_median']:.1f}" == f"{pld['gap_median']:.1f}"
       else f"{pdg['gap_median']:.1f} s on DeepGlobe and {pld['gap_median']:.1f} s on LoveDA")
    + ", and the regression gave "
    f"{pld['t_label']:.1f} s per label on LoveDA (95% interval {pld['t_label_ci'][0]:.1f}–{pld['t_label_ci'][1]:.1f}) "
    f"and {pdg['t_label']:.1f} s on DeepGlobe ({pdg['t_label_ci'][0]:.1f}–{pdg['t_label_ci'][1]:.1f}), at the fast end "
    f"of the assumed 3–12 s. The per-image intercept could not be distinguished from zero (DeepGlobe "
    f"{sg(pdg['t_image'])} s, interval {sg(pdg['t_image_ci'][0])} to {sg(pdg['t_image_ci'][1])}; LoveDA "
    f"{sg(pld['t_image'])} s, {sg(pld['t_image_ci'][0])} to {sg(pld['t_image_ci'][1])}) because the interface "
    "displayed each image instantly; the pilot therefore does not measure the cost of finding and loading imagery, "
    "and the per-image times in Table 6 remain assumptions. Agreement with the reference was low: "
    f"{pdg['agreement']:.1f}% of confident answers on DeepGlobe and {pld['agreement']:.1f}% on LoveDA, with "
    f"{pdg['unsure']:.1f}% and {pld['unsure']:.1f}% of points marked unsure. Most DeepGlobe disagreements were "
    "reference agriculture labelled barren or rangeland, that is, dry or fallow fields; on LoveDA, background and "
    "building points were most often labelled otherwise. With every simulated label corrupted at the measured rates, "
    f"the most spread placement reached only {nz_rng['dg'][0]:.1f}–{nz_rng['dg'][1]:.1f}% mIoU on DeepGlobe and "
    f"{nz_rng['ld'][0]:.1f}–{nz_rng['ld'][1]:.1f}% on LoveDA, {nz_drop['dg'][0]:.1f}–{nz_drop['dg'][1]:.1f} and "
    f"{nz_drop['ld'][0]:.1f}–{nz_drop['ld'][1]:.1f} points below the same placement with reference labels. Spreading "
    f"still beat concentration, by {nz_diff['dg'][0]:.1f}–{nz_diff['dg'][1]:.1f} points on DeepGlobe and "
    f"{nz_diff['ld'][0]:.1f}–{nz_diff['ld'][1]:.1f} on LoveDA (all pHolm ≤ {nz_pmax:.2f}), and the plateau within 2 "
    f"points of the best placement extended to {nz_plat[0]}–{nz_plat[1]} labels per image. Among spread placements, "
    "label quality, not placement, dominated accuracy."
)
after(find("Best: the most accurate tested placement that fits the budget."), clone(T_BODY, PILOT_P))

# ── 7. discussion and conclusions ─────────────────────────────────────────
set_text(find("• Begin with frozen self-supervised features"),
         "• Begin with frozen self-supervised features and a linear probe as a computationally light baseline. " + ft_bullet)
b2 = find("• Distribute reference labels across diverse scenes")
set_text(b2, "• Spread labels over many images, but do not insist on one label per image. At a fixed number of labels, "
             "accuracy changed little up to 3–30 labels per image and fell steeply beyond that, by up to "
             f"{max(dd[DG]):.0f} mIoU points when all labels were packed into a few images. When opening an image costs "
             "time, a few to a few tens of labels per image gave the best map per annotator hour under almost every set "
             "of assumed times we tested. Point sampling also resembles sample-based designs used in map accuracy "
             "assessment (Olofsson et al., 2014), but training and assessment samples must remain separate.")
b3 = after(b2, clone(b2, "• Random point locations are a strong default: choosing points by label-free clustering of the "
                    "features changed accuracy by at most about one point."))
after(b3, clone(b2, "• Train interpreters and check their labels before scaling up. In our pilot, an untrained interpreter "
                    f"agreed with the reference for only {agr[0]:.0f}–{agr[1]:.0f}% of points, and maps trained on labels "
                    f"that noisy lost {drop_all[0]:.0f}–{drop_all[1]:.0f} mIoU points, about as much as packing every label "
                    "into a few images with accurate labels."))
set_text(find("6.3. Why are points so efficient?"), "6.3. Why does spread matter, and how much?")
set_text(find("Neighbouring patches in the same image can be highly redundant"),
         "Neighbouring patches in the same image are highly redundant: they share illumination, season, sensor geometry "
         "and landscape context, and land cover is spatially autocorrelated. The placement experiment measures how "
         "quickly this redundancy sets in. At a fixed number of labels, the first few labels in an image were almost as "
         "informative as labels in new images, but beyond about 10–30 labels per image further labels from the same "
         "image added little, so concentrated placements lost accuracy steeply. A fully annotated image, with about "
         "1300 patch labels, lies far beyond this point, which explains why random points beat whole images at much "
         "smaller label counts in Section 5.2. The penalty for concentration was larger on DeepGlobe, where one image "
         "covers about 1.5 km², than on LoveDA, where it covers about 0.09 km²; this is consistent with an "
         "image-footprint effect, although the datasets also differ in legend, geography and class distribution. "
         "Spatial dependence also matters for evaluation: training and test samples that are geographically close can "
         "inflate apparent accuracy (Karasiak et al., 2022).")
set_text(find("The observed accuracy pairs can be expressed as conditional break-even"),
         "The time model turns this into planning advice. Because the first label in an image carries the cost of "
         "opening and inspecting it, the cheapest accuracy comes from placing several labels in each opened image, up to "
         "the edge of the plateau, rather than one label in as many images as possible. This held across a sixteen-fold "
         "range of assumed per-image times and a four-fold range of per-label times, so the advice does not hinge on "
         "precise timings. The model's numbers do: the best spread and its accuracy depend on the local tool, imagery "
         "and interpreter. Our pilot fixed only the per-label time, at about 3–6 s; a timing study in the production "
         "tool, including finding and loading imagery and involving several interpreters, would fix the per-image "
         "input for a given workflow. The model does not cover dense "
         "annotation by polygon tracing, whose cost per label is very different; comparing it with point labelling at "
         "equal time requires measured times for both.")
_dtm = find("The time model turns this into planning advice.")
after(_dtm, clone(_dtm,
    "The pilot's main lesson concerns label quality. A single untrained interpreter agreed with the reference for "
    f"about a third of points, and labels that noisy cost {drop_all[0]:.0f}–{drop_all[1]:.0f} mIoU points, about as "
    "much as packing every label into a few images with accurate labels and far more than the differences among "
    "spread placements. Part of the disagreement lies in the "
    "references: DeepGlobe masks are drawn as coarse polygons, so a pixel inside an agriculture polygon may show bare "
    "soil, and LoveDA's background class is heterogeneous. Either way, the interpreters who label training data and the "
    "reference against which maps are judged must share class definitions, which is why good practice for reference "
    "data stresses a documented labelling protocol and checks of interpreter consistency (Olofsson et al., 2014). "
    "Placement still mattered under noisy labels, so the two pieces of advice combine: train and check interpreters, "
    "then spread their labels."))
rep(find("Several of our findings agree with earlier work"),
    "as is common in that literature (Ji et al., 2019; Hamilton et al., 2022).",
    "as is common in that literature (Ji et al., 2019; Hamilton et al., 2022). Diversity-based selection has helped "
    "most at the smallest budgets in natural-image classification (Hacohen et al., 2022); with frozen DINOv2 features "
    "and 300 or more point labels, random sampling already covered the feature space well enough that label-free "
    "diverse selection added at most about one point.")
lim = find("Several limitations bound these conclusions.")
rep(lim, "(iv) Simulated points assume perfectly accurate annotators and do not model the different time costs of a "
         "point and a mask; we compare label counts and spatial distributions, not annotation hours or monetary costs.",
    "(iv) The main placement and time-model results simulate labels that agree with the reference masks. The pilot "
    f"that tested this involved one author, without training, labelling {n_pilot} points; it showed much noisier "
    "labels, but one interpreter cannot show how far training or a second opinion would reduce the noise, and the "
    "smoothed confusion matrices rest on few points for rare classes. The per-image times of the time model remain "
    "assumed, because the pilot interface displayed images instantly; the model covers point labelling but not "
    "polygon tracing, and selects the best of several placements from noisy means, so its numbers should be "
    "re-derived with locally measured times.")
rep(lim, "and only three matched runs per comparison;", f"and only {NRUN} matched runs per comparison;")
rep(lim, "which may improve all methods.",
    "which may improve all methods. (x) Only one label-free selection strategy (k-means on frozen features) was "
    "tested; active learning with a model in the loop was not.")
rep(find("Three extensions follow directly."),
    "Third, selecting points actively, rather than at random, and measuring real annotation times would turn the "
    "per-label comparison into a per-hour cost model.",
    "Third, timing several trained interpreters for point and dense annotation of the same images in a production "
    "tool would replace the assumed per-image times, measure how far training reduces label noise, and allow active "
    "selection with a model in the loop to be compared with random points at equal annotator time.")
set_text(find("We evaluated label budgets for land-cover mapping"),
         "We separated how many land-cover labels are collected from where they are placed, using frozen DINOv2 "
         "features and repeated experiments on DeepGlobe and LoveDA. At a fixed number of labels, accuracy changed "
         "little up to 3–30 labels per image and fell steeply beyond that; packing labels into a few images cost up "
         f"to {c_hi(DG)} mIoU points on DeepGlobe and {c_hi(LD)} on LoveDA. Under an annotation-time model with "
         "assumed, widely varied times, a few to a few tens of labels per opened image gave the best map for a fixed "
         "number of hours, while heavy concentration was never best. Label-free diverse selection changed accuracy by "
         "at most about one point relative to random points. Across dense budgets, a linear probe reached 57.2% and "
         "41.9% mIoU with 100 labelled images and 64.1% and 45.9% with the full pools, while cluster-then-label "
         f"plateaued at approximately 32–35%. {ft_concl} Rural-to-urban transfer was stronger than urban-to-rural "
         "transfer within LoveDA. In a timing pilot, point labels took about 3 s each, but an untrained interpreter "
         f"agreed with the reference for only {agr[0]:.0f}–{agr[1]:.0f}% of points; with labels that noisy, spreading "
         f"still helped, but maps lost {drop_all[0]:.0f}–{drop_all[1]:.0f} points. All results come from two Asian "
         "benchmarks, and per-image annotation times were assumed. For applications in agricultural monitoring, "
         "ecosystem management, urban planning and disaster-risk reduction, the practical implication is to start "
         "from frozen features, train and check interpreters, spread their labels over many images with several "
         "labels each, and time local annotation before fixing a campaign design.")

# AI declaration: DRAFT for the authors and Prof. Mensah to confirm before submission.
set_text(find("During the preparation of this work the authors used"),
         "During the preparation of this work the authors used Claude (Anthropic), including the Claude Code coding "
         "assistant, to write, debug and run the experiment and analysis code and to draft and edit manuscript text, and "
         "ChatGPT (OpenAI) to support editorial revision of an earlier version. All reported values were computed by the "
         "released code from the public datasets; none was generated by a language model. The figures and the graphical "
         "abstract were produced by Python (matplotlib) scripts from the experimental results and public imagery; no "
         "image-generation tool was used. After using these tools, the authors reviewed and edited the content as needed "
         "and take full responsibility for the content of the published article.")

# ── 8. references ─────────────────────────────────────────────────────────
ref_t = find("Hamilton, M., Zhang, Z.")
ref_t.addprevious(clone(ref_t, "Hacohen, G., Dekel, A., Weinshall, D., 2022. Active learning on a budget: Opposite "
                               "strategies suit high and low budgets, in: Proceedings of the 39th International "
                               "Conference on Machine Learning, PMLR 162, pp. 8175–8195."))
ref_s = find("Settles, B., 2009.")
ref_s.addprevious(clone(ref_s, "Sener, O., Savarese, S., 2018. Active learning for convolutional neural networks: A "
                               "core-set approach, in: International Conference on Learning Representations (ICLR)."))

out = OUT / "Manuscript_v2.docx"
doc.save(out)

# ── 9. highlights file and figures ────────────────────────────────────────
h = docx.Document(ROOT / "EcoInf_submission" / "Highlights.docx")
bul = [p for p in h.paragraphs if p.style.name == "List Bullet"]
assert len(bul) == 5
for p, t in zip(bul, HL):
    for r in p.runs[1:]:
        r._r.getparent().remove(r._r)
    p.runs[0].text = t
h.save(OUT / "Highlights_v2.docx")

fd = OUT / "figures"; fd.mkdir(exist_ok=True)
src_fig = ROOT / "EcoInf_submission" / "figures"
for i in (1, 2, 3):
    shutil.copy(src_fig / f"Figure_{i}.pdf", fd / f"Figure_{i}.pdf")
shutil.copy(ROOT / "outputs" / "figures_v2" / "fig_concentration.pdf", fd / "Figure_4.pdf")
for i in (4, 5, 6):
    shutil.copy(src_fig / f"Figure_{i}.pdf", fd / f"Figure_{i + 1}.pdf")
print("wrote", out, "| fine-tune runs per cell:", sorted(FT_RUNS), "| significant FT cells:", ft_sig)
