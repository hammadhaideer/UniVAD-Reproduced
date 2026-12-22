"""results/logs/<dataset>_<K>shot_seed<S>/<dataset>/{log.txt,scores.csv} -> results/metrics.json and tables/summary.csv.
Pixel AUROC is read from the authors' log (one decimal). Image AUROC is recomputed from the per-image scores with two decimals, and every class must
agree with the authors' rounded value."""
import csv, glob, json, os, re
from sklearn.metrics import roc_auc_score

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
paper = json.load(open(os.path.join(ROOT, "paper_values.json"))); out, rows = {}, []
for ds in ("mvtec", "visa"):
    for d in sorted(glob.glob(os.path.join(ROOT, "results", "logs", f"{ds}_*shot_seed0", ds))):
        k = re.search(r"_(\d+)shot", d).group(1)
        log = {m[0].strip().replace(" ", "_"): (float(m[1]), float(m[2])) for m in re.findall(r"\| ([\w ]+?) +\| +([\d.]+) +\| +([\d.]+) +\|", open(os.path.join(d, "log.txt")).read())}
        if "mean" not in log:
            continue
        cls = {}
        for r in csv.DictReader(open(os.path.join(d, "scores.csv"))):
            cls.setdefault(r["class"].replace(" ", "_"), []).append((r["image"].split("/")[-2] != "good", float(r["score"])))
        au = {c: 100 * roc_auc_score(*zip(*v)) for c, v in cls.items()}
        assert set(au) == set(log) - {"mean"}, (set(au), set(log))
        for c in au:
            assert abs(au[c] - log[c][0]) < 0.0501, (c, au[c], log[c])
        out[f"{ds}_{k}shot"] = {c: {"I-AUROC": round(au[c], 2), "P-AUROC": log[c][1]} for c in au}
        mean = [sum(au.values()) / len(au), log["mean"][1]]
        for m, p, v, dec in zip(paper["metrics"], paper[ds][k], mean, (2, 1)):
            rows.append(dict(dataset=ds, shots=k, metric=m, paper=p, mine=f"{v:.{dec}f}", diff=f"{v - p:+.{dec}f}"))
json.dump(out, open(os.path.join(ROOT, "results", "metrics.json"), "w"), indent=1)
os.makedirs(os.path.join(ROOT, "tables"), exist_ok=True)
with open(os.path.join(ROOT, "tables", "summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["dataset", "shots", "metric", "paper", "mine", "diff"], lineterminator="\n"); w.writeheader(); w.writerows(rows)
for r in rows:
    print("| {dataset} | {metric} | {shots} | {paper} | {mine} | {diff} |".format(**r))
