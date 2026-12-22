"""Run the authors' unmodified test_univad.py with the compatibility layer (shims.py) and a fixed seed.
The released script sets no seed, although k-means and the core-set sampler use random numbers for classes with several components.
Per-image scores are written to <save_path>/<dataset>/scores_<class or all>.csv in addition to the authors' log.
usage (repository root): python reproduction/run_univad.py --seed 0 -- <arguments of test_univad.py>"""
import argparse, atexit, csv, os, runpy, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shims

ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("rest", nargs=argparse.REMAINDER)
a = ap.parse_args()
sys.argv = ["test_univad.py"] + [x for x in a.rest if x != "--"]
shims.patch_clip_cache(); shims.seed_all(a.seed)
import UniVAD as U
shims.patch_memory()
rows, gates = [], {}
_f, _s = U.UniVAD.forward, U.UniVAD.setup


def forward(self, batch, image_path, image_pil=None):
    r = _f(self, batch, image_path, image_pil)
    rows.append((image_path, self.class_name, self.gate.name, float(r["pred_score"])))
    return r


def setup(self, data, *x, **k):
    _s(self, data, *x, **k); print(f"GATE {self.class_name}: {self.gate.name}", flush=True)


U.UniVAD.forward, U.UniVAD.setup = forward, setup
print("SEED", a.seed, flush=True)
runpy.run_path("test_univad.py", run_name="__main__")


def arg(n, d):
    return sys.argv[sys.argv.index(n) + 1] if n in sys.argv else d


out = os.path.join(arg("--save_path", "./results/"), arg("--dataset", "mvtec"), "scores.csv")
with open(out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["image", "class", "gate", "score"]); w.writerows(rows)
