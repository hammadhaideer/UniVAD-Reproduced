"""Smoke + determinism test of eval_protocol.py: 1 MVTec AD category, 2 reference images,
10 queries (5 normal, 5 anomalous, taken in file-name order). Labels are used ONLY here, to build the query set and to check the result;
eval_protocol.py never sees them.
usage: python tests/smoke_test.py --mvtec <MVTec AD root> [--category bottle] [--device cuda:0]"""
import argparse, csv, json, math, os, shutil, subprocess, sys, tempfile

ap = argparse.ArgumentParser()
ap.add_argument("--mvtec", required=True); ap.add_argument("--category", default="bottle")
ap.add_argument("--device", default="cuda:0")
a = ap.parse_args()
root = os.path.join(a.mvtec, a.category)
tmp = tempfile.mkdtemp()
def pick(src, n, dst, prefix):
    os.makedirs(dst, exist_ok=True)
    files = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(src) for f in fs if f.lower().endswith(".png"))[:n]
    for i, f in enumerate(files):
        shutil.copy(f, os.path.join(dst, f"{prefix}{i:02d}.png"))
    return [f"{prefix}{i:02d}.png" for i in range(len(files))]
ref = pick(os.path.join(root, "train", "good"), 2, os.path.join(tmp, "ref"), "ref")
normal = pick(os.path.join(root, "test", "good"), 5, os.path.join(tmp, "query"), "n")
bad = [d for d in sorted(os.listdir(os.path.join(root, "test"))) if d != "good"]
anom = pick(os.path.join(root, "test", bad[0]), 5, os.path.join(tmp, "query"), "a")
ok = True
def check(c, msg):
    global ok; ok &= bool(c); print(("PASS " if c else "FAIL ") + msg)
def run(out):
    cmd = [sys.executable, "eval_protocol.py", "--ref_dir", os.path.join(tmp, "ref"), "--query_dir", os.path.join(tmp, "query"), "--out_dir", out,
           "--category", a.category, "--shots", "2", "--seed", "0", "--device", a.device, "--img_size", "448"]
    print("$", " ".join(cmd)); subprocess.run(cmd, check=True)
    return {r["filename"]: float(r["image_score"]) for r in csv.DictReader(open(os.path.join(out, "scores.csv")))}
s1 = run(os.path.join(tmp, "o1"))
check(len(s1) == 10, f"scores.csv has {len(s1)} rows (expected 10)")
check(all(math.isfinite(v) for v in s1.values()), "all scores finite")
check(all(os.path.exists(os.path.join(tmp, "o1", "maps", os.path.splitext(n)[0] + ".npy")) for n in s1), "one map per query")
import numpy as np
m = np.load(os.path.join(tmp, "o1", "maps", "a00.npy")); check(m.dtype == np.float16 and np.isfinite(m.astype(float)).all(), f"map float16 and finite, shape {m.shape}")
info = json.load(open(os.path.join(tmp, "o1", "run_info.json"))); check(all(k in info for k in ("method", "official_commit", "checkpoints", "seed", "torch", "wall_clock_seconds")), "run_info.json complete")
mn, ma = np.mean([s1[n] for n in normal]), np.mean([s1[n] for n in anom])
check(ma > mn, f"mean anomalous score {ma:.4f} > mean normal score {mn:.4f}")
s2 = run(os.path.join(tmp, "o2"))
check(s1 == s2, "determinism: identical scores for the same seed run twice")
print("SMOKE TEST", "PASSED" if ok else "FAILED"); shutil.rmtree(tmp, ignore_errors=True); sys.exit(0 if ok else 1)
