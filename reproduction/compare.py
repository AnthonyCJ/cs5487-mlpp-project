"""Compare a completed reproduction with the supplied scientific results and report."""
import argparse
import csv
import hashlib
import json
import math
import re
from decimal import Decimal
from pathlib import Path


EXPERIMENT = Path("experiments/sms-formal-001")
REFERENCE = Path(__file__).resolve().parents[1] / EXPERIMENT
ABS_TOL, REL_TOL = 2e-12, 1e-12
CELL = ("seed", "size", "method")
TABLES = {
    "subsets.csv": ("seed", "size", "position"),
    "subset-intersections.csv": ("seed_a", "size_a", "seed_b", "size_b"),
    "selection-scores.csv": (*CELL, "order"),
    "development-predictions.csv": ("run_id", "split", "sample_id"),
    "evaluation-inputs.csv": ("sample_id",),
    "final-predictions.csv": ("model_id", "sample_id"),
    "features/coverage-samples.csv": ("feature_id", "split", "sample_id"),
    "features/coverage-summary.csv": ("feature_id", "split"),
    "metrics.csv": ("split", "model_id"),
    "main-by-seed.csv": CELL, "main-2000.csv": ("method",), "main-summary.csv": ("size", "method"),
    "scale-curves.csv": CELL, "paired-errors.csv": CELL, "paired-errors-summary.csv": ("size", "method"),
    "paired-error-changes.csv": (*CELL, "sample_id"),
    "main-pairwise.csv": ("seed", "size", "left_method", "right_method"),
    "main-pairwise-samples.csv": ("seed", "size", "left_method", "right_method", "sample_id"),
    "main-common-errors.csv": ("seed", "size"), "main-common-error-samples.csv": ("seed", "size", "sample_id"),
    "case-selection.csv": ("category",), "cases.csv": ("category",),
}
INTEGER = re.compile(r"-?\d+$")
MARGINS = {"score", "reference_score", "main_score", "left_score", "right_score",
           "nb_score", "lr_score", "svm_score"}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def index(records, keys):
    indexed = {tuple(row[k] for k in keys): row for row in records}
    if len(records) != len(indexed):
        raise ValueError(f"Duplicate row for key {keys}")
    return indexed


def representations(root):
    records = rows(root / "features/index.csv")
    names = {r["feature_id"]: f"{r['seed']}/{r['size']}" for r in records}
    if len(records) != 9 or len(names) != 9 or len(set(names.values())) != 9:
        raise ValueError("Expected one representation for each of the nine training subsets")
    return names


def aligned_table(root, name, keys, features):
    data = rows(root / name)
    # The hash in a feature ID identifies a local fitted artifact. Its scientific condition is the draw and size.
    for r in data:
        if r.get("feature_id"):
            r["feature_id"] = features[r["feature_id"]]
    return index(data, keys)


def compare_table(name, expected, actual, differences):
    before = len(differences)
    maximum = 0.0
    for key in sorted(expected.keys() | actual.keys()):
        left, right = expected.get(key), actual.get(key)
        if left is None or right is None:
            differences.append(dict(table=name, key=key, field="row", expected=left, actual=right))
            continue
        for field in left.keys() | right.keys():
            a, b = left.get(field), right.get(field)
            if a == b:
                continue
            if a is not None and b is not None:
                try:
                    x, y = float(a), float(b)
                except ValueError:
                    pass
                else:
                    maximum = max(maximum, abs(x - y))
                    if INTEGER.fullmatch(a):
                        if Decimal(a) == Decimal(b):
                            continue
                    elif math.isclose(x, y, rel_tol=REL_TOL, abs_tol=ABS_TOL):
                        continue
            differences.append(dict(table=name, key=key, field=field, expected=a, actual=b))
    return dict(table=name, expected_rows=len(expected), actual_rows=len(actual),
                differences=len(differences) - before, max_absolute_numeric_delta=maximum)


def displayed(values, metric, digits, factor):
    return [f"{factor * float(values[f'{metric}_{s}']):.{digits}f}" for s in ("mean", "min", "max")]


def check_report(actual, differences):
    # Transcribed at the report's displayed precision (Table 1, page 5).
    printed = {
        "NB": ["0.9556 0.9480 0.9610", "0.152 0.000 0.342", "13.59 10.77 16.15"],
        "LR": ["0.9588 0.9480 0.9651", "0.114 0.000 0.228", "12.82 10.77 16.15"],
        "SVM": ["0.9678 0.9605 0.9748", "0.114 0.000 0.228", "10.00 8.46 12.31"],
        "baseline": ["0.4655", "0.000", "100.00"],
    }
    table = {}
    for r in rows(actual / "main-2000.csv"):
        method = r["method"]
        lines = [displayed(r, metric, digits, factor) for metric, digits, factor in
                 (("macro_f1", 4, 1), ("fpr", 3, 100), ("fnr", 2, 100))]
        formatted = [" ".join(line[:1] if method == "baseline" else line) for line in lines]
        table[method] = formatted
        if formatted != printed.get(method) or int(r["n_values"]) != (1 if method == "baseline" else 3):
            differences.append(dict(table="Report Table 1", key=method, expected=printed.get(method), actual=formatted,
                                    actual_n_values=int(r["n_values"])))
    if set(table) != set(printed):
        differences.append(dict(table="Report Table 1", field="methods", expected=sorted(printed), actual=sorted(table)))

    main = {(int(r["seed"]), r["method"]): r for r in rows(actual / "main-by-seed.csv") if r["size"] == "2000"}
    fp_sets = {}
    for r in rows(actual / "final-predictions.csv"):
        if r["y_true"] == "ham" and r["y_pred"] == "spam":
            fp_sets.setdefault(r["model_id"], set()).add(r["sample_id"])
    anchor = []
    for seed, fp, lr_fn, svm_fn in ((20261120, 2, 14, 12), (20261121, 1, 21, 16), (20261122, 0, 15, 11)):
        lr, svm = main[seed, "LR"], main[seed, "SVM"]
        lr_ids, svm_ids = (sorted(fp_sets.get(r["model_id"], set())) for r in (lr, svm))
        measured = [int(lr["fp"]), int(svm["fp"]), int(lr["fn"]), int(svm["fn"])]
        expected = [fp, fp, lr_fn, svm_fn]
        item = dict(seed=seed, lr_fp=measured[0], svm_fp=measured[1], lr_fn=measured[2], svm_fn=measured[3],
                    svm_fewer_misses=measured[2] - measured[3], lr_fp_ids=lr_ids, svm_fp_ids=svm_ids,
                    identical_fp_ids=lr_ids == svm_ids)
        anchor.append(item)
        if measured != expected or lr_ids != svm_ids or len(lr_ids) != fp:
            differences.append(dict(table="Report p. 5 section 4.1 after Table 1", key=seed,
                                    expected=expected, actual=item))
    return dict(table_1_macro_f1_fpr_pct_fnr_pct=table, paragraph_after_table_1=anchor)


def is_margin_difference(item):
    if item.get("field") not in MARGINS:
        return False
    try:
        return all(math.isfinite(float(item[k])) for k in ("expected", "actual"))
    except (TypeError, ValueError):
        return False


def compare(output):
    actual = output / EXPERIMENT
    receipt = read_json(output / "run-summary.json")
    lock_hash = hashlib.sha256((actual / "selection-lock.json").read_bytes()).hexdigest()
    if receipt["status"] != "complete" or receipt["lock_sha256"] != lock_hash or actual.resolve() == REFERENCE:
        raise ValueError("A completed independent run and its verified lock are required")
    differences, checks = [], []
    ref_features, new_features = representations(REFERENCE), representations(actual)
    for filename, keys in TABLES.items():
        expected = aligned_table(REFERENCE, filename, keys, ref_features)
        measured = aligned_table(actual, filename, keys, new_features)
        checks.append(compare_table(filename, expected, measured, differences))
        del expected, measured
    ref_lock, new_lock = (read_json(root / "selection-lock.json") for root in (REFERENCE, actual))
    role_fields = ("seed", "size", "method", "role", "param", "model_id", "run_id", "parameter_source_run_id")
    role_keys = (*CELL, "role")
    indexed = [index([{k: str(r[k]) for k in role_fields} for r in lock["roles"]], role_keys)
               for lock in (ref_lock, new_lock)]
    checks.append(compare_table("selection-lock.json roles", *indexed, differences))
    for field in ("r_sample_ids", "r_expected_counts", "baseline_rule", "case_rules"):
        if ref_lock[field] != new_lock[field]:
            differences.append(dict(table="selection-lock.json", field=field, expected=ref_lock[field], actual=new_lock[field]))
    report = check_report(actual, differences)
    margins = sum(is_margin_difference(d) for d in differences)
    other = len(differences) - margins
    status, code = "match", 0
    if other:
        status, code = "different_results", 1
    elif margins:
        status, code = "score_differences_only", 2
    result = dict(status=status, exit_code=code, abs_tol=ABS_TOL, rel_tol=REL_TOL,
                  tables=checks, report=report, difference_count=len(differences), decision_score_differences=margins,
                  other_differences=other, differences=differences)
    temporary = output / "comparison.json.tmp"
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(output / "comparison.json")
    for d in report["paragraph_after_table_1"]:
        print(f"{d['seed']}: FP LR/SVM {d['lr_fp']}/{d['svm_fp']}, FN {d['lr_fn']}/{d['svm_fn']}, "
              f"identical FP identities: {d['identical_fp_ids']}")
    print(f"{status.upper()}: {len(checks)} table/role comparisons; {margins} decision score fields and "
          f"{other} other differences. See comparison.json.")
    return code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="completed reproduction directory")
    raise SystemExit(compare(parser.parse_args().output.resolve()))
