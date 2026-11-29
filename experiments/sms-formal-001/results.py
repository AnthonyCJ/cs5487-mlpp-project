"""Derive the formal experiment's tables from saved predictions, after joint R verification."""
import argparse
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path
from statistics import fmean

from sklearn.metrics import average_precision_score

from support import OUT, demand, read_csv, read_json, sha_file, write_csv


SEEDS = (20261120, 20261121, 20261122)
SIZES = (160, 800, 2000)
METHODS = ("NB", "LR", "SVM")
LABELS = ("ham", "spam")
BASELINE = "baseline-all-ham"
Z95 = 1.95996398454
CASE_CATEGORIES = ("common_fn", "any_fp", "any_disagreement", "all_correct_spam", "all_correct_ham")
IDENTITY_FIELDS = ("sample_id", "group_id", "family_id", "representative_line")
SUMMARY_METRICS = ("fp", "fn", "macro_f1", "fpr", "fnr", "spam_recall", "accuracy", "ap")
LARGE_DELTAS = ("delta_fp_vs_2000", "delta_fn_vs_2000", "delta_macro_f1_vs_2000",
                "delta_fpr_pp_vs_2000", "delta_fnr_pp_vs_2000")
PAIR_COUNTS = ("ham_corrected", "ham_introduced", "spam_corrected", "spam_introduced")
PAIR_DELTAS = ("delta_fp", "delta_fn", "delta_macro_f1", "delta_fpr_pp", "delta_fnr_pp")
META_FIELDS = ("model_id", "run_id", "attempt_id", "feature_id", "seed", "size", "method", "param", "score_name")
PAIR_SAMPLE_FIELDS = ("seed", "size", "method", "feature_id", "reference_model_id", "main_model_id",
                      "reference_run_id", "main_run_id", *IDENTITY_FIELDS, "y_true", "direction",
                      "reference_pred", "main_pred", "reference_score", "main_score",
                      "reference_score_name", "main_score_name")
METHOD_PAIR_SAMPLE_FIELDS = ("seed", "size", "feature_id", "left_method", "right_method", "left_model_id",
                             "right_model_id", "left_run_id", "right_run_id", *IDENTITY_FIELDS, "y_true",
                             "direction", "left_pred", "right_pred", "left_score", "right_score",
                             "left_score_name", "right_score_name")
THREE_MODEL_FIELDS = tuple(f"{method.lower()}_{key}" for method in METHODS
                           for key in ("model_id", "run_id", "pred", "score", "score_name"))
COMMON_SAMPLE_FIELDS = ("seed", "size", "feature_id", *IDENTITY_FIELDS, "y_true", "error", *THREE_MODEL_FIELDS)


def wilson(k, n):
    if n == 0:
        return None, None
    p = k / n
    z2 = Z95 * Z95
    divisor = 1 + z2 / n
    center = (p + z2 / (2 * n)) / divisor
    half = Z95 * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / divisor
    return (0.0 if k == 0 else max(0.0, center - half),
            1.0 if k == n else min(1.0, center + half))


def calculate_metrics(rows):
    counts = Counter()
    truth, scores = [], []
    for row in rows:
        actual, predicted = row["y_true"], row["y_pred"]
        score = float(row["score"])
        demand(actual in LABELS and predicted in LABELS and math.isfinite(score), "Invalid prediction or score")
        counts[actual, predicted] += 1
        truth.append(int(actual == "spam"))
        scores.append(score)

    tn, fp = (counts["ham", label] for label in LABELS)
    fn, tp = (counts["spam", label] for label in LABELS)
    n_ham, n_spam = tn + fp, fn + tp
    n = n_ham + n_spam
    result = dict(n=n, n_ham=n_ham, n_spam=n_spam, n_pred_ham=tn + fn, n_pred_spam=fp + tp,
                  tn=tn, fp=fp, fn=fn, tp=tp)
    reasons = {}
    rates = {
        "fpr": (fp, n_ham, "no_true_ham"), "fnr": (fn, n_spam, "no_true_spam"),
        "spam_recall": (tp, n_spam, "no_true_spam"), "accuracy": (tn + tp, n, "no_samples"),
        "spam_precision": (tp, tp + fp, "no_predicted_spam"),
        "spam_f1": (2 * tp, 2 * tp + fp + fn, "no_true_or_predicted_spam"),
        "ham_f1": (2 * tn, 2 * tn + fp + fn, "no_true_or_predicted_ham"),
    }
    for name, (numerator, denominator, reason) in rates.items():
        result[name] = numerator / denominator if denominator else None
        if not denominator:
            reasons[name] = reason
    if result["ham_f1"] is None or result["spam_f1"] is None:
        result["macro_f1"] = None
        reasons["macro_f1"] = "undefined_class_f1"
    else:
        result["macro_f1"] = (result["ham_f1"] + result["spam_f1"]) / 2
    result["macro_f1_valid"] = int(result["macro_f1"] is not None)
    result["ap"] = float(average_precision_score(truth, scores)) if n else None
    if not n:
        reasons["ap"] = "no_samples"
    for name, errors, denominator, reason in (("fpr", fp, n_ham, "no_true_ham"),
                                               ("fnr", fn, n_spam, "no_true_spam")):
        low, high = wilson(errors, denominator)
        result[f"{name}_wilson_low"], result[f"{name}_wilson_high"] = low, high
        if not denominator:
            reasons[f"{name}_wilson_low"] = reasons[f"{name}_wilson_high"] = reason
    result["undefined_reasons"] = json.dumps(reasons, sort_keys=True, separators=(",", ":"))
    return result


def unique_index(rows, key):
    index = {}
    for row in rows:
        value = row[key]
        demand(value not in index, f"Duplicate {key} {value}")
        index[value] = row
    return index


def decode_lock(lock, candidates):
    demand(lock.get("baseline_model_id", BASELINE) == BASELINE, "Unexpected baseline")
    roles = {}
    for role in lock["roles"]:
        key = (int(role["seed"]), int(role["size"]), role["method"], role["role"])
        demand(key not in roles, f"Duplicate role {key}")
        model = candidates[role["model_id"]]
        match = ((int(model["seed"]), int(model["size"]), model["method"]) == key[:3]
                 and model["valid"] == "1" and model["run_id"] == role["run_id"]
                 and model["feature_id"] == role["feature_id"] and float(model["param"]) == float(role["param"]))
        demand(match, f"Candidate differs from locked role {key}")
        roles[key] = model
    expected = {(s, n, m, "main") for s, n, m in product(SEEDS, SIZES, METHODS)}
    expected.update((s, n, m, "reference") for s, n, m in product(SEEDS, SIZES[:-1], METHODS))
    demand(roles.keys() == expected, "Incomplete or extra locked roles")
    for s, n, m in product(SEEDS, SIZES[:-1], METHODS):
        main, ref, large = roles[s, n, m, "main"], roles[s, n, m, "reference"], roles[s, 2000, m, "main"]
        demand(float(ref["param"]) == float(large["param"]) and ref["feature_id"] == main["feature_id"],
               "Reference differs from large-scale parameter or small-scale representation")
        demand((float(main["param"]) == float(ref["param"])) == (main["run_id"] == ref["run_id"]),
               "Same-parameter reference must use the same fitted run")
    return roles


def model_metrics(model, split, rows):
    meta = {name: model[name] for name in META_FIELDS}
    demand(all(r["score_name"] == model["score_name"] for r in rows), "Score name differs within a model")
    direction = "constant_zero" if model["model_id"] == BASELINE else "higher_is_spam"
    return {"split": split, **meta, "score_direction": direction, **calculate_metrics(rows)}


def development_metrics(candidates):
    runs = unique_index(candidates.values(), "run_id")
    groups = defaultdict(list)
    for row in read_csv("development-predictions.csv"):
        run, split = row["run_id"], row["split"]
        demand(run in runs and split in ("train", "E"), "Unknown development prediction key")
        if runs[run]["valid"] == "1":
            groups[run, split].append(row)
    metrics = []
    for run, model in runs.items():
        if model["valid"] != "1":
            continue
        for split in ("train", "E"):
            rows = groups.pop((run, split), [])
            demand(len(unique_index(rows, "sample_id")) == (600 if split == "E" else int(model["size"])),
                   f"Incomplete development predictions {run}/{split}")
            metrics.append(model_metrics(model, split, rows))
    return metrics


def final_inputs(lock, roles, candidates):
    reps = unique_index((row for row in read_csv("membership.csv")
                         if row["role"] == "R" and row["is_representative"] == "1"), "sample_id")
    demand(len(reps) == 1006 and set(lock["r_sample_ids"]) == reps.keys(), "Final representative population")
    ordered = sorted(reps, key=lambda sid: int(reps[sid]["representative_line"]))
    by_model = defaultdict(dict)
    for row in read_csv("final-predictions.csv"):
        sid = row["sample_id"]
        bucket = by_model[row["model_id"]]
        demand(sid in reps and sid not in bucket and row["group_id"] == reps[sid]["group_id"], "Final identity")
        bucket[sid] = row
    expected = {r["model_id"] for r in roles.values()} | {BASELINE}
    demand(expected == by_model.keys(), "Final models differ from the lock")
    baseline = by_model[BASELINE]
    demand(baseline.keys() == reps.keys(), "Baseline missing representatives")
    demand(all(row["y_pred"] == "ham" and float(row["score"]) == 0 for row in baseline.values()), "Invalid baseline")
    baseline_meta = dict.fromkeys(META_FIELDS, "")
    baseline_meta.update(model_id=BASELINE, method="baseline", score_name=baseline[ordered[0]]["score_name"])
    metrics = {}
    for mid, indexed in by_model.items():
        demand(indexed.keys() == reps.keys(), f"Incomplete final predictions {mid}")
        demand(all(r["y_true"] == baseline[sid]["y_true"] for sid, r in indexed.items()), f"Final labels {mid}")
        metric = model_metrics(baseline_meta if mid == BASELINE else candidates[mid], "R", list(indexed.values()))
        demand((metric["n_ham"], metric["n_spam"]) == (876, 130), "Final class denominators")
        metrics[mid] = metric
    return reps, ordered, by_model, metrics


def statistics_for(rows, fields):
    result = {}
    for field in fields:
        values = [row[field] for row in rows]
        demand(all(v is not None for v in values), f"Cannot aggregate undefined {field}")
        result[f"{field}_mean"], result[f"{field}_min"], result[f"{field}_max"] = fmean(values), min(values), max(values)
    return result


def main_tables(roles, metrics):
    per_seed, points = [], []
    for seed, size, method in product(SEEDS, SIZES, METHODS):
        main = metrics[roles[seed, size, method, "main"]["model_id"]]
        large = metrics[roles[seed, 2000, method, "main"]["model_id"]]
        ref = metrics[roles[seed, size, method, "reference"]["model_id"]] if size != 2000 else main
        row = {**main, "large_model_id": large["model_id"], "large_run_id": large["run_id"],
               "large_param": large["param"], "large_fp": large["fp"], "large_fn": large["fn"],
               "large_macro_f1": large["macro_f1"], "reference_model_id": ref["model_id"],
               "reference_run_id": ref["run_id"], "reference_param": ref["param"]}
        for name in ("fp", "fn", "macro_f1"):
            row[f"delta_{name}_vs_2000"] = main[name] - large[name]
            row[f"delta_{name}_vs_reference"] = main[name] - ref[name]
        for name in ("fpr", "fnr"):
            row[f"delta_{name}_pp_vs_2000"] = 100 * (main[name] - large[name])
        per_seed.append(row)
        points.append(scale_point(main, size))
    baseline = metrics[BASELINE]
    points.extend(scale_point(baseline, size) for size in SIZES)

    groups, maximum = [], []
    for size, method in product(SIZES, METHODS):
        selected = [r for r in per_seed if int(r["size"]) == size and r["method"] == method]
        stats = statistics_for(selected, SUMMARY_METRICS + LARGE_DELTAS +
                               ("delta_fp_vs_reference", "delta_fn_vs_reference", "delta_macro_f1_vs_reference"))
        groups.append(dict(size=size, method=method, n_seeds=len(selected), n_ham=876, n_spam=130, **stats))
        if size == 2000:
            first = next(r for r in selected if int(r["seed"]) == SEEDS[0])
            maximum.append(main_2000_row(selected, first, size))
    maximum.append(main_2000_row([baseline], baseline, 2000))
    return per_seed, groups, maximum, points


def scale_point(metric, size):
    return dict(seed=metric["seed"], size=size, method=metric["method"], model_id=metric["model_id"],
                run_id=metric["run_id"], n_ham=metric["n_ham"], n_spam=metric["n_spam"], fp=metric["fp"],
                fn=metric["fn"], fpr_pct=100 * metric["fpr"], fnr_pct=100 * metric["fnr"])


def main_2000_row(values, first, size):
    row = dict(size=size, method=first["method"], n_seeds=0 if first["model_id"] == BASELINE else len(values),
               n_values=len(values), n_ham=first["n_ham"], n_spam=first["n_spam"])
    for field in ("seed", "model_id", "run_id", "param", "tn", "fp", "fn", "tp"):
        row[f"first_{field}"] = first[field]
    row.update(statistics_for(values, ("macro_f1", "fpr", "fnr", "spam_recall")))
    return row


def identity(rep):
    return {field: rep[field] for field in IDENTITY_FIELDS}


def two_model_predictions(left_name, left, right_name, right):
    output = {"y_true": left["y_true"]}
    for prefix, record in ((left_name, left), (right_name, right)):
        for field, source in (("pred", "y_pred"), ("score", "score"), ("score_name", "score_name")):
            output[f"{prefix}_{field}"] = record[source]
    return output


def compensation_status(large, reference, main, higher_better):
    # Orient the three values so larger is better. Apply §5.2 separately to each measure.
    if not higher_better:
        large, reference, main = -large, -reference, -main
    if reference >= large:
        return "no_reference_decline"
    if main < reference:
        return "widened_gap"
    if main == reference:
        return "unchanged_gap"
    if main < large:
        return "partially_reduced"
    if main == large:
        return "restored"
    return "surpassed"


def adapted_tables(roles, metrics, predictions, reps, ordered):
    pairs, changed = [], []
    for seed, size, method in product(SEEDS, SIZES[:-1], METHODS):
        main = metrics[roles[seed, size, method, "main"]["model_id"]]
        ref = metrics[roles[seed, size, method, "reference"]["model_id"]]
        large = metrics[roles[seed, 2000, method, "main"]["model_id"]]
        anchor = dict(seed=seed, size=size, method=method, feature_id=main["feature_id"],
                      reference_model_id=ref["model_id"], main_model_id=main["model_id"],
                      reference_run_id=ref["run_id"], main_run_id=main["run_id"])
        counts = Counter()
        for sid in ordered:
            old, new = predictions[ref["model_id"]][sid], predictions[main["model_id"]][sid]
            if old["y_pred"] == new["y_pred"]:
                continue
            label = old["y_true"]
            if new["y_pred"] == label:
                direction, field = "reference_wrong_main_correct", f"{label}_corrected"
            else:
                direction, field = "reference_correct_main_wrong", f"{label}_introduced"
            counts[field] += 1
            changed.append({**anchor, **identity(reps[sid]), **two_model_predictions("reference", old, "main", new),
                            "direction": direction})

        row = dict(**anchor, same_run=int(main["run_id"] == ref["run_id"]), main_param=main["param"],
                   reference_param=ref["param"], large_model_id=large["model_id"], large_run_id=large["run_id"],
                   large_param=large["param"], n_ham=main["n_ham"], n_spam=main["n_spam"],
                   n_label_changes=sum(counts.values()))
        for name in ("fp", "fn", "macro_f1"):
            row[f"main_{name}"], row[f"reference_{name}"], row[f"large_{name}"] = main[name], ref[name], large[name]
            row[f"delta_{name}"] = main[name] - ref[name]
            row[f"compensation_{name}"] = compensation_status(large[name], ref[name], main[name], name == "macro_f1")
        for name in ("fpr", "fnr"):
            row[f"main_{name}"], row[f"reference_{name}"] = main[name], ref[name]
            row[f"delta_{name}_pp"] = 100 * (main[name] - ref[name])
        row.update((field, counts[field]) for field in PAIR_COUNTS)
        demand(counts["ham_introduced"] - counts["ham_corrected"] == row["delta_fp"] and
               counts["spam_introduced"] - counts["spam_corrected"] == row["delta_fn"], "Paired net changes")
        pairs.append(row)

    summary_fields = ("main_fp", "reference_fp", "main_fn", "reference_fn", "main_macro_f1", "reference_macro_f1",
                      "n_label_changes", *PAIR_COUNTS, *PAIR_DELTAS)
    summaries = []
    for size, method in product(SIZES[:-1], METHODS):
        selected = [r for r in pairs if r["size"] == size and r["method"] == method]
        summaries.append(dict(size=size, method=method, n_seeds=len(selected), n_ham=876, n_spam=130,
                              **statistics_for(selected, summary_fields)))
    return pairs, changed, summaries


def ensemble_roles(roles, seed, size):
    models = {method: roles[seed, size, method, "main"] for method in METHODS}
    demand(len({m["feature_id"] for m in models.values()}) == 1, "Main methods must share one representation")
    return models


def prediction_details(models, predictions, sid):
    result = {}
    for method, model in models.items():
        record = predictions[model["model_id"]][sid] if sid else {}
        prefix = method.lower()
        result.update({f"{prefix}_model_id": model["model_id"], f"{prefix}_run_id": model["run_id"],
                       f"{prefix}_pred": record.get("y_pred", ""), f"{prefix}_score": record.get("score", ""),
                       f"{prefix}_score_name": model["score_name"]})
    return result


def pairwise_tables(roles, metrics, predictions, reps, ordered):
    comparisons, details = [], []
    for seed, size in product(SEEDS, SIZES):
        models = ensemble_roles(roles, seed, size)
        for left_name, right_name in combinations(METHODS, 2):
            left, right = models[left_name], models[right_name]
            anchor = dict(seed=seed, size=size, feature_id=left["feature_id"], left_method=left_name,
                          right_method=right_name, left_model_id=left["model_id"], right_model_id=right["model_id"],
                          left_run_id=left["run_id"], right_run_id=right["run_id"])
            counts = Counter()
            for sid in ordered:
                a, b = predictions[left["model_id"]][sid], predictions[right["model_id"]][sid]
                label = a["y_true"]
                correct = (a["y_pred"] == label, b["y_pred"] == label)
                direction = {(True, True): "both_correct", (False, False): "both_wrong",
                             (False, True): "left_wrong_right_correct", (True, False): "left_correct_right_wrong"}[correct]
                counts[label, direction] += 1
                if direction != "both_correct":
                    details.append({**anchor, **identity(reps[sid]), **two_model_predictions("left", a, "right", b),
                                    "direction": direction})
            a, b = metrics[left["model_id"]], metrics[right["model_id"]]
            row = dict(**anchor, left_param=a["param"], right_param=b["param"], n_ham=a["n_ham"], n_spam=a["n_spam"])
            for name in ("fp", "fn", "macro_f1"):
                row[f"left_{name}"], row[f"right_{name}"] = a[name], b[name]
                row[f"delta_{name}"] = b[name] - a[name]
            for label in LABELS:
                for event in ("left_wrong_right_correct", "left_correct_right_wrong", "both_wrong", "both_correct"):
                    row[f"{label}_{event}"] = counts[label, event]
            row["n_label_changes"] = sum(counts[label, event] for label in LABELS
                                         for event in ("left_wrong_right_correct", "left_correct_right_wrong"))
            demand(row["delta_fp"] == row["ham_left_correct_right_wrong"] - row["ham_left_wrong_right_correct"] and
                   row["delta_fn"] == row["spam_left_correct_right_wrong"] - row["spam_left_wrong_right_correct"],
                   "Method-pair error directions disagree with the net changes")
            comparisons.append(row)
    return comparisons, details


def ensemble_outcomes(models, predictions, sid):
    rows = [predictions[models[method]["model_id"]][sid] for method in METHODS]
    actual = rows[0]["y_true"]
    n_correct = sum(row["y_pred"] == actual for row in rows)
    return actual, n_correct


def common_tables(roles, predictions, reps, ordered):
    summaries, details = [], []
    for seed, size in product(SEEDS, SIZES):
        models = ensemble_roles(roles, seed, size)
        anchor = dict(seed=seed, size=size, feature_id=models["NB"]["feature_id"])
        counts = Counter()
        for sid in ordered:
            actual, n_correct = ensemble_outcomes(models, predictions, sid)
            if n_correct == 0:
                key = "common_fp" if actual == "ham" else "common_fn"
                details.append({**anchor, **identity(reps[sid]), "y_true": actual, "error": key,
                                **prediction_details(models, predictions, sid)})
            elif n_correct == len(METHODS):
                key = f"all_correct_{actual}"
            else:
                key = f"disagreement_{actual}"
            counts[key] += 1
        row = dict(**anchor, n_ham=876, n_spam=130)
        for method, model in models.items():
            row[f"{method.lower()}_model_id"], row[f"{method.lower()}_run_id"] = model["model_id"], model["run_id"]
        for name in ("common_fp", "common_fn", "disagreement_ham", "disagreement_spam", "all_correct_ham", "all_correct_spam"):
            row[name] = counts[name]
        summaries.append(row)
    return summaries, details


def case_categories(actual, n_correct):
    return {"common_fn": actual == "spam" and n_correct == 0,
            "any_fp": actual == "ham" and n_correct < len(METHODS),
            "any_disagreement": 0 < n_correct < len(METHODS),
            "all_correct_spam": actual == "spam" and n_correct == len(METHODS),
            "all_correct_ham": actual == "ham" and n_correct == len(METHODS)}


def select_cases(models, predictions, reps, ordered, coverage):
    eligibles = {name: [] for name in CASE_CATEGORIES}
    feature_id = models["NB"]["feature_id"]
    demand(coverage.keys() == set(ordered), "Case representation coverage does not match the R population")
    for sid in ordered:
        for name, is_eligible in case_categories(*ensemble_outcomes(models, predictions, sid)).items():
            if is_eligible:
                eligibles[name].append(sid)
    used_samples, used_families = set(), set()
    cases = []
    for case_order, category in enumerate(CASE_CATEGORIES, 1):
        population = eligibles[category]
        previously_selected = sum(sid in used_samples for sid in population)
        family_excluded = sum(sid not in used_samples and reps[sid]["family_id"] in used_families for sid in population)
        available = [sid for sid in population if sid not in used_samples and reps[sid]["family_id"] not in used_families]
        sid = available[0] if available else ""
        empty_reason = "" if sid else ("previously_selected_sample_or_family" if population else "no_eligible_sample")
        row = dict(case_order=case_order, category=category, eligible_total=len(population), eligible_remaining=len(available),
                   excluded_selected_sample=previously_selected, excluded_family=family_excluded, empty_reason=empty_reason,
                   seed=SEEDS[0], size=800, feature_id=feature_id, score_direction="higher_is_spam")
        row.update(identity(reps[sid]) if sid else dict.fromkeys(IDENTITY_FIELDS, ""))
        row["text_sha256"] = reps[sid]["text_sha256"] if sid else ""
        row["y_true"] = predictions[models["NB"]["model_id"]][sid]["y_true"] if sid else ""
        row.update(prediction_details(models, predictions, sid))
        cov = coverage.get(sid, {})
        row["coverage_source"] = "features/coverage-samples.csv" if sid else ""
        row["coverage_split"] = "R" if sid else ""
        for field in ("hit_tokens", "total_tokens", "coverage", "reason", "nnz", "zero_vector"):
            row["coverage" if field == "coverage" else f"coverage_{field}"] = cov.get(field, "")
        cases.append(row)
        if sid:
            used_samples.add(sid)
            used_families.add(reps[sid]["family_id"])
    return cases


def derive_tables():
    log = read_json("evaluation-log.json")
    demand(log["status"] in {"predictions_verified", "complete"}, "All final predictions must be verified first")
    demand(log["lock_sha256"] == sha_file("selection-lock.json"), "Selection lock fingerprint changed")
    lock = read_json("selection-lock.json")
    candidates = unique_index(read_csv("candidates.csv"), "model_id")
    roles = decode_lock(lock, candidates)
    metrics = development_metrics(candidates)
    reps, ordered, predictions, final_metrics = final_inputs(lock, roles, candidates)
    metrics.extend(final_metrics.values())
    split_order = {"train": 0, "E": 1, "R": 2}
    metrics.sort(key=lambda row: (split_order[row["split"]], row["model_id"]))

    main, main_summary, maximum, points = main_tables(roles, final_metrics)
    pairs, changed, pair_summary = adapted_tables(roles, final_metrics, predictions, reps, ordered)
    method_pairs, method_details = pairwise_tables(roles, final_metrics, predictions, reps, ordered)
    common, common_details = common_tables(roles, predictions, reps, ordered)
    case_models = ensemble_roles(roles, SEEDS[0], 800)
    feature_id = case_models["NB"]["feature_id"]
    coverage = unique_index((r for r in read_csv("features/coverage-samples.csv")
                             if r["feature_id"] == feature_id and r["split"] == "R"), "sample_id")
    cases = select_cases(case_models, predictions, reps, ordered, coverage)
    return {
        "metrics.csv": (metrics, None),
        "main-by-seed.csv": (main, None), "main-summary.csv": (main_summary, None),
        "main-2000.csv": (maximum, None), "scale-curves.csv": (points, None),
        "paired-errors.csv": (pairs, None), "paired-error-changes.csv": (changed, PAIR_SAMPLE_FIELDS),
        "paired-errors-summary.csv": (pair_summary, None),
        "main-pairwise.csv": (method_pairs, None), "main-pairwise-samples.csv": (method_details, METHOD_PAIR_SAMPLE_FIELDS),
        "main-common-errors.csv": (common, None), "main-common-error-samples.csv": (common_details, COMMON_SAMPLE_FIELDS),
        "case-selection.csv": (cases, None),
    }


def publish(tables):
    # Publish without replacing a concurrent writer. Windows rename rejects an existing destination.
    with tempfile.TemporaryDirectory(prefix=".derived-", dir=OUT) as tmp:
        staging = Path(tmp)
        for name, (rows, fields) in tables.items():
            write_csv(staging / name, rows, fields)
        for name in tables:
            target = OUT / name
            if target.exists():
                demand(sha_file(target) == sha_file(staging / name), f"Existing result differs, preserving {name}")
        for name in tables:
            try:
                if os.name == "nt":
                    os.rename(staging / name, OUT / name)
                else:
                    os.link(staging / name, OUT / name)
            except FileExistsError:
                # Identical existing files can be retained when completing an interrupted publication.
                demand(sha_file(OUT / name) == sha_file(staging / name), f"Concurrent result differs, preserving {name}")


def known_answers():
    def record(actual, predicted, score):
        return dict(y_true=actual, y_pred=predicted, score=score, score_name="synthetic")

    baseline = calculate_metrics([record(label, "ham", 0.0) for label in ("ham", "ham", "ham", "spam")])
    demand((baseline["tn"], baseline["fp"], baseline["fn"], baseline["tp"]) == (3, 0, 1, 0), "Baseline counts")
    demand(baseline["spam_precision"] is None and baseline["spam_f1"] == 0 and baseline["ap"] == 0.25,
           "Undefined precision, defined zero F1, constant-score AP")
    demand(baseline["macro_f1"] == 3 / 7 and baseline["fpr_wilson_low"] == 0 < baseline["fpr_wilson_high"],
           "Macro average and positive Wilson upper bound")
    only_spam = calculate_metrics([record("spam", "spam", 1.0)])
    demand(only_spam["macro_f1"] is None and not only_spam["macro_f1_valid"] and only_spam["fpr_wilson_low"] is None,
           "Absent class must keep undefined F1, selection score and interval")
    demand(compensation_status(5, 7, 6, False) == "partially_reduced" and
           compensation_status(5, 7, 4, False) == "surpassed" and
           compensation_status(5, 5, 4, False) == "no_reference_decline", "Scale compensation direction")

    models = {method: dict(model_id=method, run_id=method, score_name="synthetic", feature_id="synthetic-features")
              for method in METHODS}
    examples = [("10", "A", "spam", ("ham", "ham", "ham")), ("20", "B", "ham", ("spam", "ham", "ham")),
                ("21", "B", "ham", ("ham", "spam", "ham")), ("30", "C", "spam", ("spam", "spam", "spam")),
                ("40", "D", "ham", ("ham", "ham", "ham"))]
    reps, predictions = {}, {method: {} for method in METHODS}
    for sid, family, actual, labels in examples:
        reps[sid] = dict(sample_id=sid, group_id=sid, family_id=family, representative_line=sid, text_sha256="synthetic")
        for method, predicted in zip(METHODS, labels, strict=True):
            predictions[method][sid] = record(actual, predicted, 1.0 if predicted == "spam" else -1.0)
    cases = select_cases(models, predictions, reps, list(reps), {sid: {} for sid in reps})
    demand([row["sample_id"] for row in cases] == ["10", "20", "", "30", "40"], "Fixed category and family order")
    unavailable = cases[2]
    demand((unavailable["eligible_total"], unavailable["eligible_remaining"], unavailable["excluded_selected_sample"],
            unavailable["excluded_family"], unavailable["empty_reason"]) == (2, 0, 1, 1, "previously_selected_sample_or_family"),
           "A filled earlier category and its family must be counted separately")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="check in-memory known answers without opening an archive")
    args = parser.parse_args()
    if args.self_test:
        known_answers()
        print("Synthetic metric, compensation and case-selection checks passed.")
    else:
        tables = derive_tables()
        publish(tables)
        print(json.dumps({name: len(rows) for name, (rows, _) in tables.items()}, sort_keys=True))
