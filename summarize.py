import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import false_discovery_control, ttest_rel


TEST_METRICS = [
    f"{metric}_{side}"
    for metric in ("dice", "ppv", "recall", "iou", "hd95", "assd")
    for side in ("left", "right")
]


def summarize(methods):
    first = next(iter(methods.values()))[0]
    case_ids = sorted(first["cases"])
    if not case_ids:
        raise ValueError("No cases to summarize")
    ratio, split = first["split_ratio"], first["eval_split"]
    report = {"split_ratio": ratio, "eval_split": split, "num_cases": len(case_ids), "methods": {}}
    paired = {}
    for name, runs in methods.items():
        if len(runs) != 3:
            raise ValueError(f"{name} needs three runs")
        for run in runs:
            if (run["split_ratio"], run["eval_split"]) != (ratio, split) or sorted(run["cases"]) != case_ids:
                raise ValueError("All runs must share the same ratio, split and case IDs")
        keys = sorted(runs[0]["cases"][case_ids[0]])
        for run in runs:
            if any(sorted(row) != keys for row in run["cases"].values()):
                raise ValueError(f"Inconsistent case metrics for {name}")
        summaries, paired[name] = {}, {}
        for key in keys:
            values = np.array([[run["cases"][case][key] for case in case_ids] for run in runs], dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite {key} in {name}")
            run_means = values.mean(axis=1)
            summaries[key] = {
                "runs": run_means.tolist(),
                "mean": float(run_means.mean()),
                "sd": float(run_means.std(ddof=1)),
            }
            paired[name][key] = values.mean(axis=0)
        report["methods"][name] = summaries

    if len(methods) == 1:
        return report
    baselines = [name for name in methods if name != "APRNet"]
    if "APRNet" not in methods or len(case_ids) < 2:
        raise ValueError("Paired tests require APRNet and at least two cases")
    tests = {}
    for key in TEST_METRICS:
        best = min if key.startswith(("hd95_", "assd_")) else max
        baseline = best(baselines, key=lambda name: paired[name][key].mean())
        ours, other = paired["APRNet"][key], paired[baseline][key]
        diff = ours - other
        p = None if np.ptp(diff) == 0 else float(ttest_rel(ours, other).pvalue)
        tests[key] = {"baseline": baseline, "aprnet_minus_baseline": float(diff.mean()), "p": p}

    adjusted = false_discovery_control([t["p"] if t["p"] is not None else 1.0 for t in tests.values()])
    for test, q in zip(tests.values(), adjusted):
        test["q"] = float(q) if test["p"] is not None else None
    report["paired_tests"] = tests
    return report


def main():
    parser = argparse.ArgumentParser(description='Summarize three runs per method for a single dataset and labeling ratio.')
    parser.add_argument("--runs", action="append", nargs=4, required=True, metavar=("METHOD", "RUN1", "RUN2", "RUN3"))
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()
    methods = {}
    for name, *paths in args.runs:
        if name in methods or len(set(paths)) != 3:
            parser.error("Use one --runs group per method and three distinct input files")
        methods[name] = [json.loads(Path(path).read_text()) for path in paths]
    result = json.dumps(summarize(methods), indent=2, allow_nan=False)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(result + "\n")
    else:
        print(result)


if __name__ == "__main__":
    main()
