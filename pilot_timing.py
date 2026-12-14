"""Annotation-timing pilot: measure seconds per label and seconds per image.

The time model in the paper assumes T = labels x t_label + images x t_image.
This tool measures both on the study's own images and label type (one pixel's
class, as in the point arms). Each image asks for 1, 3, 10 or 30 labels, mixed
in random order, so a regression of time per image on labels per image gives
t_image (intercept) and t_label (slope).

Run (one dataset per session, about 25-30 minutes each):
    python -X utf8 pilot_timing.py --dataset dg --annotator EW
    python -X utf8 pilot_timing.py --dataset ld --annotator EW

Answer with a number key or by clicking a colour box; x (or the grey box) = unsure, p = pause/resume, q = save and quit.
Quitting is safe: run the same command again to continue where you stopped.
The time between showing an image and your last label on it is recorded;
time spent paused is excluded. Writes outputs/timing_pilot/pilot_<dataset>_<annotator>.jsonl.
"""
import argparse, json, os, time, uuid
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
if os.environ.get("PILOT_HEADLESS") == "1":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
for _k in [k for k in plt.rcParams if k.startswith("keymap.")]:
    plt.rcParams[_k] = []      # our keys (numbers, x, p, q) must not trigger matplotlib's own shortcuts
from matplotlib.patches import Rectangle
from common import IMG, IGNORE, DG_CLASSES, LD_CLASSES, list_items, decode_mask

PPI = [1, 3, 10, 30]          # labels per image, as in the paper's best range
PER_ARM = 4                   # images per labels-per-image value
PRACTICE = 2                  # unscored warm-up images, 5 labels each
ZOOM = 160                    # native-resolution window around the point (pixels)
COLORS = {  # legend colours only; the image itself is shown as is
    "dg": ["#00ffff", "#ffff00", "#ff00ff", "#00ff00", "#0000ff", "#ffffff"],
    "ld": ["#bbbbbb", "#ff0000", "#ffff00", "#0000ff", "#9f8146", "#00aa00", "#ffc000"],
}
OUT_DIR = Path(os.environ.get("PILOT_DIR", Path(__file__).resolve().parent / "outputs" / "timing_pilot"))


def plan(ds, seed=2026):
    """Fixed, reproducible list of (image index, labels, practice) and the points to label."""
    src = "dg" if ds == "dg" else "ld_train"
    items = list_items(src)
    rng = np.random.default_rng(seed + (0 if ds == "dg" else 1))
    order = rng.permutation(len(items))
    arms = [5] * PRACTICE + list(rng.permutation(np.repeat(PPI, PER_ARM)))
    trials = []
    for k, n in enumerate(arms):
        ip, mp, dom = items[order[k]]
        ref = decode_mask(src, mp)
        ok = np.flatnonzero(ref.ravel() != IGNORE)
        pts = rng.choice(ok, size=min(int(n), len(ok)), replace=False)
        trials.append(dict(trial=k, practice=k < PRACTICE, n=int(n), image=str(ip), domain=dom,
                           points=[(int(p // IMG), int(p % IMG)) for p in pts],
                           ref=[int(ref.ravel()[p]) for p in pts]))
    return trials


class Pilot:
    def __init__(self, ds, annotator, clock=time.perf_counter):
        self.ds, self.ann, self.clock = ds, annotator, clock
        self.classes = DG_CLASSES if ds == "dg" else LD_CLASSES
        self.trials = plan(ds)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        self.log = OUT_DIR / f"pilot_{ds}_{annotator}.jsonl"
        done = set()
        if self.log.exists():
            for line in open(self.log, encoding="utf8"):
                r = json.loads(line)
                if r["type"] == "image_done":
                    done.add(r["trial"])
        self.todo = [t for t in self.trials if t["trial"] not in done]
        self.fig = plt.figure(figsize=(13, 7.2))
        self.ax = self.fig.add_axes([0.02, 0.12, 0.55, 0.80])
        self.az = self.fig.add_axes([0.60, 0.30, 0.38, 0.62])
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.status = self.fig.text(0.02, 0.95, "", fontsize=12)
        legend = ("Press a number key or click a box.   " + "   ".join(f"{i + 1} = {c}" for i, c in enumerate(self.classes))
                  + "   x = unsure   p = pause   q = quit")
        self.fig.text(0.02, 0.04, legend, fontsize=11)
        self.boxes = []            # (x0, x1, choice) in figure fractions; clicking a box = pressing its key
        for i, c in enumerate(self.classes + ["Unsure"]):
            x0 = 0.60 + 0.049 * i
            col, choice, key = (COLORS[ds][i], i, str(i + 1)) if c != "Unsure" else ("#808080", -1, "x")
            self.fig.patches.append(Rectangle((x0, 0.20), 0.042, 0.05, transform=self.fig.transFigure,
                                              facecolor=col, edgecolor="k"))
            self.fig.text(x0 + 0.021, 0.17, f"{key}\n{c}", ha="center", va="top", fontsize=9)
            self.boxes.append((x0, x0 + 0.042, choice))
        self.paused, self.finished = False, False
        self.next_image()

    def write(self, rec):
        with open(self.log, "a", encoding="utf8") as f:
            f.write(json.dumps(rec) + "\n")

    def now(self):
        return self.clock() - self.t0 - self.pause_total

    def next_image(self):
        if not self.todo:
            self.finished = True
            self.status.set_text("Finished. Thank you - close this window.")
            self.fig.canvas.draw_idle()
            return
        self.t = self.todo.pop(0)
        self.k, self.attempt = 0, uuid.uuid4().hex[:8]
        im = Image.open(self.t["image"]).convert("RGB")
        self.native = np.asarray(im)
        self.scale = self.native.shape[0] / IMG
        self.ax.clear(); self.ax.imshow(self.native); self.ax.set_axis_off()
        self.marker, = self.ax.plot([], [], "o", ms=16, mfc="none", mec="red", mew=2.5)
        self.draw_point()
        self.fig.canvas.draw(); self.fig.canvas.flush_events()
        self.t0, self.pause_total, self.last = self.clock(), 0.0, 0.0

    def draw_point(self):
        r, c = self.t["points"][self.k]
        y, x = (r + 0.5) * self.scale, (c + 0.5) * self.scale
        self.marker.set_data([x], [y])
        h = ZOOM // 2
        y0, x0 = int(max(0, min(y - h, self.native.shape[0] - ZOOM))), int(max(0, min(x - h, self.native.shape[1] - ZOOM)))
        self.az.clear(); self.az.imshow(self.native[y0:y0 + ZOOM, x0:x0 + ZOOM], interpolation="nearest")
        cy, cx, g, L = y - y0, x - x0, 5, 25      # crosshair with a gap so the pixel itself stays visible
        for (xa, xb, ya, yb) in [(cx - L, cx - g, cy, cy), (cx + g, cx + L, cy, cy), (cx, cx, cy - L, cy - g), (cx, cx, cy + g, cy + L)]:
            self.az.plot([xa, xb], [ya, yb], color="red", lw=2.5)
        self.az.set_xlim(-0.5, ZOOM - 0.5); self.az.set_ylim(ZOOM - 0.5, -0.5)
        self.az.set_axis_off()
        left = len(self.todo) + 1
        tag = "PRACTICE (not scored)" if self.t["practice"] else f"image {len(self.trials) - left + 1} of {len(self.trials)}"
        self.status.set_text(f"{tag}   -   label {self.k + 1} of {self.t['n']}   -   what class is the pixel at the red cross?")

    def on_key(self, ev):
        if self.finished or ev.key is None:
            return
        if ev.key == "q":
            plt.close(self.fig); return
        if ev.key == "p":
            if not self.paused:
                self.paused, self.p0 = True, self.clock()
                self.status.set_text("PAUSED - press p to continue")
            else:
                self.paused = False; self.pause_total += self.clock() - self.p0
                self.draw_point()
            self.fig.canvas.draw_idle(); return
        if self.paused:
            return
        if ev.key == "x":
            self.choose(-1, "key")
        elif ev.key.isdigit() and 1 <= int(ev.key) <= len(self.classes):
            self.choose(int(ev.key) - 1, "key")

    def on_click(self, ev):
        if self.finished or self.paused:
            return
        fx, fy = self.fig.transFigure.inverted().transform((ev.x, ev.y))
        for x0, x1, choice in self.boxes:
            if x0 <= fx <= x1 and 0.20 <= fy <= 0.25:
                self.choose(choice, "click")

    def choose(self, choice, how):
        t = self.now()
        self.write(dict(type="label", ds=self.ds, annotator=self.ann, trial=self.t["trial"], attempt=self.attempt,
                        practice=self.t["practice"], n=self.t["n"], k=self.k, t=round(t, 4), dt=round(t - self.last, 4),
                        choice=choice, ref=self.t["ref"][self.k], point=self.t["points"][self.k], domain=self.t["domain"],
                        image=Path(self.t["image"]).name, input=how))
        self.last, self.k = t, self.k + 1
        if self.k < self.t["n"]:
            self.draw_point(); self.fig.canvas.draw_idle()
        else:
            self.write(dict(type="image_done", ds=self.ds, annotator=self.ann, trial=self.t["trial"], attempt=self.attempt,
                            practice=self.t["practice"], n=self.t["n"], t=round(t, 4), domain=self.t["domain"],
                            image=Path(self.t["image"]).name, when=time.strftime("%Y-%m-%d %H:%M:%S")))
            self.next_image()


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--dataset", choices=["dg", "ld"], required=True)
    a.add_argument("--annotator", required=True, help="initials, e.g. EW")
    args = a.parse_args()
    p = Pilot(args.dataset, args.annotator)
    print(f"{len(p.todo)} of {len(p.trials)} images to go. Log: {p.log}")
    plt.show()
