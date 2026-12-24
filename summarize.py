import csv
import numpy as np

rows = list(csv.DictReader(open("final_quality.csv")))


def avg(rows, key):
    a = [float(r[key]) for r in rows if r[key] != ""]
    return np.mean(a) if a else np.nan


def report(s, stage, m):
    group = [
        r
        for r in rows
        if (s in [r["scene"], r["split"], "all"])
        and r["stage"] == stage
        and r["method"] == m
    ]
    acc = [r for r in group if r["accepted"] == "1"]
    line = [s, stage, m, len(group), len(group) - len(acc), avg(group, "coverage")]
    for typ in ["raw", "align"]:
        a = group if typ == "raw" else acc
        line.extend(
            [10 * np.log10(255**2 / avg(a, "mse_" + typ)), avg(a, "ssim_" + typ)]
        )
    line.extend(
        [
            avg(group, k)
            for k in ("diff", "contrast", "overshoot", "trail", "motion_coverage")
        ]
    )
    return [round(float(i), 5) if isinstance(i, float) else i for i in line]


with open("final_summary.csv", "x") as f:
    wr = csv.writer(f)
    wr.writerow(
        "scene stage method n rejected coverage rawPSNR rawSSIM alignPSNR alignSSIM flicker edge overshoot movingMAE flowCoverage".split()
    )
    for s in ["all", "train", "val", "test"] + list(map(str, range(10))):
        for stage in ["pre", "video"]:
            for m in ["cubic", "v14", "off", "on", "adaptive", "cnn"]:
                line = report(s, stage, m)
                wr.writerow(line)
                if s == "test":
                    print(*line)
