"""Reconcile the frozen prediction ledgers with the research-edition result tables."""
import argparse
import csv
import io
import itertools
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile


OUT = Path(__file__).resolve().parent
SRC = OUT.parents[1] / "experiments/sms-formal-001"
options = argparse.ArgumentParser(description=__doc__)
options.add_argument("--rebuild", action="store_true", help="rewrite the six derived reconciliation files")
args = options.parse_args()
VERSION = "sms-formal-001/1.0 · research-1"
METHODS = ("NB", "LR", "SVM")
SEEDS = (20261120, 20261121, 20261122)
SIZES = (160, 800, 2000)
CELL = ("seed", "size", "method")
checks = []


def read(name):
    with (SRC / name).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def check_or_save(name, contents):
    path = OUT / name
    contents = contents.replace("\r\n","\n").encode("utf-8")
    if not args.rebuild:
        if path.read_bytes().replace(b"\r\n",b"\n") != contents:
            raise ValueError(f"saved derived file differs: {name}")
        return
    with NamedTemporaryFile(mode="wb", dir=OUT, prefix=path.stem+"-", suffix=".tmp", delete=False) as target:
        target.write(contents)
        staging = Path(target.name)
    staging.replace(path)


def write(name, rows):
    target = io.StringIO(newline="")
    writer = csv.DictWriter(target, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    check_or_save(name,target.getvalue())


def index(rows, keys):
    result = {}
    for row in rows:
        key = tuple(str(row[k]) for k in keys)
        if key in result:
            raise ValueError(f"duplicate {keys}: {key}")
        result[key] = row
    return result


def equal(a, b):
    if a is None or a == "":
        return b is None or b == ""
    if isinstance(a, int):
        return str(a) == str(b)
    if isinstance(a, float):
        return b not in ("", None) and math.isclose(a, float(b), rel_tol=1e-12, abs_tol=2e-12)
    return a == b


def compare(name, calculated, stored, keys):
    first, second = index(calculated, keys), index(stored, keys)
    differences = []
    comparisons = 0
    matched_keys = sorted(first.keys() & second.keys())
    for key in matched_keys:
        for field, value in first[key].items():
            if field not in second[key]:
                if field in {"cell_status","pair_status","missing_reason"} or field.endswith("_lines"):
                    continue
                raise ValueError(f"{name}: saved table lacks column {field}")
            comparisons += 1
            if not equal(value, second[key][field]):
                differences.append((key, field, value, second[key][field]))
    missing = sorted(first.keys() - second.keys())
    unexpected = sorted(second.keys() - first.keys())
    checks.append(dict(table=name, key=list(keys), reconstructed_rows=len(first), saved_rows=len(second),
                       matched_keys=len(matched_keys), compared_fields_total=comparisons,
                       differing_fields=len(differences), missing_keys=missing, extra_keys=unexpected,
                       differences=differences))
    if differences or missing or unexpected:
        print(name, "differences", differences[:4], "missing", missing[:2], "extra", unexpected[:2])


def wilson(k, n):
    z = 1.95996398454
    p = k / n
    scale = 1 + z*z/n
    centre = (p + z*z/(2*n)) / scale
    radius = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / scale
    return max(0., centre-radius), min(1., centre+radius)


def metrics(records):
    records = list(records)
    counts = Counter((p["y_true"], p["y_pred"]) for p in records)
    tn, fp = counts["ham", "ham"], counts["ham", "spam"]
    fn, tp = counts["spam", "ham"], counts["spam", "spam"]
    n_ham, n_spam = tn+fp, fn+tp
    spam_f1 = 2*tp/(2*tp+fp+fn)
    ham_f1 = 2*tn/(2*tn+fp+fn)
    # AP requires a common threshold for every tied score.
    ranked = sorted(records, key=lambda p: float(p["score"]), reverse=True)
    seen, true_spam, ap = 0, 0, 0.
    for _, group in itertools.groupby(ranked, key=lambda p: float(p["score"])):
        block = list(group)
        n_positive = sum(p["y_true"] == "spam" for p in block)
        true_spam += n_positive
        seen += len(block)
        ap += n_positive/n_spam * true_spam/seen
    fl, fh = wilson(fp, n_ham)
    nl, nh = wilson(fn, n_spam)
    return dict(n=len(records), n_ham=n_ham, n_spam=n_spam, n_pred_ham=tn+fn, n_pred_spam=fp+tp,
                tn=tn, fp=fp, fn=fn, tp=tp, fpr=fp/n_ham, fnr=fn/n_spam, spam_recall=tp/n_spam,
                accuracy=(tn+tp)/len(records), spam_precision=tp/(tp+fp) if tp+fp else None,
                spam_f1=spam_f1, ham_f1=ham_f1, macro_f1=(spam_f1+ham_f1)/2, macro_f1_valid=1,
                ap=ap, fpr_wilson_low=fl, fpr_wilson_high=fh, fnr_wilson_low=nl, fnr_wilson_high=nh)


def summary(rows, fields):
    result = {}
    for field in fields:
        values = [r[field] for r in rows]
        result[field+"_mean"] = statistics.fmean(values)
        result[field+"_min"] = min(values)
        result[field+"_max"] = max(values)
    return result


def compensation(large, ref, main, higher_better):
    direction = 1 if higher_better else -1
    big, old, new = (direction*v for v in (large, ref, main))
    if old >= big:
        return "no_reference_decline"
    if new == old:
        return "unchanged_gap"
    if new < old:
        return "widened_gap"
    if new < big:
        return "partially_reduced"
    return "restored" if new == big else "surpassed"


lock = json.loads((SRC / "selection-lock.json").read_text(encoding="utf-8-sig"))
baseline = lock["baseline_model_id"]
roles = {(r["seed"],r["size"],r["method"],r["role"]):r for r in lock["roles"]}
members = {r["sample_id"]:r for r in read("membership.csv") if r["role"] == "R" and r["is_representative"] == "1"}
assert set(members) == set(lock["r_sample_ids"]) and len(members) == len(lock["r_sample_ids"]) == 1006
truth_rows = read("evaluation-inputs.csv")
assert len(truth_rows) == len(members) and {r["sample_id"] for r in truth_rows} == set(members)
for truth in truth_rows:
    member = members[truth["sample_id"]]
    assert member["label"] == "" and truth["y_true"] in ("ham","spam")
    assert all(member[k] == truth[k] for k in ("group_id","family_id","representative_line","text_sha256"))
    # The pre-evaluation membership ledger masks R labels. Use the saved evaluation ledger's truth.
    member["label"] = truth["y_true"]
pred = defaultdict(dict)
for row in read("final-predictions.csv"):
    mid, sid = row["model_id"], row["sample_id"]
    member = members[sid]
    assert sid not in pred[mid] and row["group_id"] == member["group_id"] and row["y_true"] == member["label"]
    assert row["y_pred"] in ("ham","spam") and math.isfinite(float(row["score"]))
    pred[mid][sid] = row
assert set(pred) == set(lock["model_ids"]) | {baseline}
assert all(set(items) == set(members) for items in pred.values())
assert all(p["y_pred"] == "ham" and float(p["score"]) == 0 for p in pred[baseline].values())
model_metrics = {mid:metrics(items.values()) for mid,items in pred.items()}
assert {(m["n_ham"],m["n_spam"]) for m in model_metrics.values()} == {(876,130)}
saved_metrics = read("metrics.csv")
compare("metrics.csv / R", [dict(model_id=mid, **m) for mid,m in model_metrics.items()],
        [r for r in saved_metrics if r["split"] == "R"], ("model_id",))

primary, points, pairs, changes = [], [], [], []
pairwise, pairwise_cases, common, common_cases = [], [], [], []


def evidence(sid):
    row = members[sid]
    return dict(sample_id=sid, group_id=row["group_id"], family_id=row["family_id"],
                representative_line=int(row["representative_line"]), y_true=row["label"])


def two_records(left_name, left, right_name, right):
    result = {}
    for name, record in ((left_name,left), (right_name,right)):
        result[name+"_pred"] = record["y_pred"]
        result[name+"_score"] = float(record["score"])
        result[name+"_score_name"] = record["score_name"]
    return result


def compare_group(seed, size):
    group = {m:roles[seed,size,m,"main"] for m in METHODS}
    feature = group["NB"]["feature_id"]
    assert len({(r["feature_id"],r["vectorizer_sha256"],r["training_sha256"]) for r in group.values()}) == 1
    for lm, rm in itertools.combinations(METHODS,2):
        left, right = group[lm], group[rm]
        ids = dict(seed=seed,size=size,feature_id=feature,left_method=lm,right_method=rm,
                   left_model_id=left["model_id"],right_model_id=right["model_id"],
                   left_run_id=left["run_id"],right_run_id=right["run_id"])
        tally = Counter()
        for sid, member in members.items():
            l, r = pred[left["model_id"]][sid], pred[right["model_id"]][sid]
            truth = member["label"]
            flags = (l["y_pred"] == truth, r["y_pred"] == truth)
            kind = {(True,True):"both_correct", (False,False):"both_wrong",
                    (True,False):"left_correct_right_wrong", (False,True):"left_wrong_right_correct"}[flags]
            tally[truth+"_"+kind] += 1
            if kind != "both_correct":
                pairwise_cases.append(dict(**ids, **evidence(sid), direction=kind,
                                           **two_records("left",l,"right",r)))
        for truth in ("ham","spam"):
            for kind in ("both_correct","both_wrong","left_correct_right_wrong","left_wrong_right_correct"):
                tally.setdefault(truth+"_"+kind,0)
        counts = {}
        for metric in ("fp","fn","macro_f1"):
            a,b = (model_metrics[r["model_id"]][metric] for r in (left,right))
            counts.update({f"left_{metric}":a, f"right_{metric}":b, f"delta_{metric}":b-a})
        num_changed=sum(value for key,value in tally.items() if "left_" in key)
        pairwise.append(dict(**ids,left_param=left["param"],right_param=right["param"],n_ham=876,n_spam=130,
                             **counts,**tally,n_label_changes=num_changed))
    tally = Counter()
    group_ids = {}
    for m,r in group.items():
        group_ids[m.lower()+"_model_id"] = r["model_id"]
        group_ids[m.lower()+"_run_id"] = r["run_id"]
    for sid, member in members.items():
        truth = member["label"]
        triples = {m.lower():pred[r["model_id"]][sid] for m,r in group.items()}
        correct = sum(p["y_pred"] == truth for p in triples.values())
        if correct == 0:
            error = "common_fp" if truth == "ham" else "common_fn"
            outputs = {}
            for name,record in triples.items():
                outputs.update({name+"_pred":record["y_pred"], name+"_score":float(record["score"]),
                                name+"_score_name":record["score_name"]})
            common_cases.append(dict(seed=seed,size=size,feature_id=feature,**evidence(sid),
                                     error=error,**group_ids,**outputs))
        elif correct == 3:
            error = "all_correct_"+truth
        else:
            error = "disagreement_"+truth
        tally[error] += 1
    for k in ("common_fp","common_fn","all_correct_ham","all_correct_spam","disagreement_ham","disagreement_spam"):
        tally.setdefault(k,0)
    common.append(dict(seed=seed,size=size,feature_id=feature,n_ham=876,n_spam=130,**group_ids,**tally))


for seed,size in itertools.product(SEEDS,SIZES):
    compare_group(seed,size)
    for method in METHODS:
        main = roles[seed,size,method,"main"]
        large = roles[seed,2000,method,"main"]
        ref = roles[seed,size,method,"reference"] if size < 2000 else main
        assert ref["param"] == large["param"] and ref["parameter_source_run_id"] == large["run_id"]
        assert all(main[k] == ref[k] for k in ("feature_id","vectorizer_sha256","training_sha256"))
        mm, rr, ll = [model_metrics[role["model_id"]] for role in (main,ref,large)]
        ids = {k:main[k] for k in ("model_id","run_id","attempt_id","feature_id","seed","size","method","param","score_name")}
        row = dict(split="R",cell_status="observed",missing_reason="",**ids,**mm,large_model_id=large["model_id"],large_run_id=large["run_id"],
                   large_param=large["param"],large_fp=ll["fp"],large_fn=ll["fn"],large_macro_f1=ll["macro_f1"],
                   reference_model_id=ref["model_id"],reference_run_id=ref["run_id"],reference_param=ref["param"])
        for metric in ("fp","fn","macro_f1"):
            row["delta_"+metric+"_vs_2000"] = mm[metric]-ll[metric]
            row["delta_"+metric+"_vs_reference"] = mm[metric]-rr[metric]
        for rate in ("fpr","fnr"):
            row["delta_"+rate+"_pp_vs_2000"] = 100*(mm[rate]-ll[rate])
        primary.append(row)
        points.append(dict(seed=seed,size=size,method=method,model_id=main["model_id"],run_id=main["run_id"],
                           n_ham=876,n_spam=130,fp=mm["fp"],fn=mm["fn"],fpr_pct=100*mm["fpr"],fnr_pct=100*mm["fnr"]))
        if size == 2000:
            continue
        bound = dict(seed=seed,size=size,method=method,feature_id=main["feature_id"],
                     reference_model_id=ref["model_id"],main_model_id=main["model_id"],
                     reference_run_id=ref["run_id"],main_run_id=main["run_id"])
        flips = {k:[] for k in ("ham_corrected","ham_introduced","spam_corrected","spam_introduced")}
        for sid, member in members.items():
            a, b = pred[ref["model_id"]][sid],pred[main["model_id"]][sid]
            if a["y_pred"] == b["y_pred"]:
                continue
            correct = b["y_pred"] == member["label"]
            direction = "reference_wrong_main_correct" if correct else "reference_correct_main_wrong"
            flips[member["label"]+("_corrected" if correct else "_introduced")].append(int(member["representative_line"]))
            changes.append(dict(**bound,**evidence(sid),direction=direction,**two_records("reference",a,"main",b)))
        pair = dict(**bound,pair_status="observed",missing_reason="",main_param=main["param"],reference_param=ref["param"],large_param=large["param"],
                    large_model_id=large["model_id"],large_run_id=large["run_id"],
                    same_run=int(ref["run_id"]==main["run_id"]),n_ham=876,n_spam=130,
                    n_label_changes=sum(len(items) for items in flips.values()))
        for k,lines in flips.items():
            pair[k] = len(lines)
            pair[k+"_lines"] = " ".join(str(x) for x in sorted(lines))
        for metric in ("fp","fn","macro_f1"):
            x,y,z = (r[metric] for r in (ll,rr,mm))
            pair.update({"large_"+metric:x,"reference_"+metric:y,"main_"+metric:z,"delta_"+metric:z-y,
                         "compensation_"+metric:compensation(x,y,z,metric=="macro_f1")})
        for rate in ("fpr","fnr"):
            pair.update({"reference_"+rate:rr[rate],"main_"+rate:mm[rate],"delta_"+rate+"_pp":100*(mm[rate]-rr[rate])})
        assert pair["delta_fp"] == pair["ham_introduced"]-pair["ham_corrected"]
        assert pair["delta_fn"] == pair["spam_introduced"]-pair["spam_corrected"]
        pairs.append(pair)

base = model_metrics[baseline]
for size in SIZES:
    points.append(dict(seed="",size=size,method="baseline",model_id=baseline,run_id="",n_ham=876,n_spam=130,
                       fp=base["fp"],fn=base["fn"],fpr_pct=100*base["fpr"],fnr_pct=100*base["fnr"]))

main_2000 = []
for method in (*METHODS,"baseline"):
    if method == "baseline":
        sample = [dict(**base,model_id=baseline,run_id="",param="",seed="")]
    else:
        sample = [r for r in primary if r["size"] == 2000 and r["method"] == method]
    first = sample[0]
    first_fields = {"first_"+k:first[k] for k in ("seed","model_id","run_id","param","tn","fp","fn","tp")}
    main_2000.append(dict(size=2000,method=method,n_seeds=0 if method=="baseline" else len(sample),
                          n_values=len(sample),n_ham=876,n_spam=130,**first_fields,
                          **summary(sample,("macro_f1","fpr","fnr","spam_recall"))))

pair_summaries = []
for size,method in itertools.product(SIZES[:2],METHODS):
    sample = [r for r in pairs if r["size"] == size and r["method"] == method]
    fields = ("main_fp","reference_fp","main_fn","reference_fn","main_macro_f1","reference_macro_f1",
              "n_label_changes","ham_corrected","ham_introduced","spam_corrected","spam_introduced",
              "delta_fp","delta_fn","delta_macro_f1","delta_fpr_pp","delta_fnr_pp")
    pair_summaries.append(dict(size=size,method=method,n_seeds=len(sample),n_ham=876,n_spam=130,**summary(sample,fields)))
scale_summary = []
for size,method in itertools.product(SIZES,METHODS):
    sample = [r for r in primary if r["size"] == size and r["method"] == method]
    fields = ("fp","fn","macro_f1","fpr","fnr","spam_recall","accuracy","ap",
              "delta_fp_vs_2000","delta_fn_vs_2000","delta_macro_f1_vs_2000","delta_fpr_pp_vs_2000",
              "delta_fnr_pp_vs_2000","delta_fp_vs_reference","delta_fn_vs_reference","delta_macro_f1_vs_reference")
    scale_summary.append(dict(size=size,method=method,n_seeds=len(sample),n_ham=876,n_spam=130,**summary(sample,fields)))

for name, calculated, keys in (
    ("main-by-seed.csv",primary,CELL),("main-2000.csv",main_2000,("method",)),
    ("main-summary.csv",scale_summary,("size","method")),("scale-curves.csv",points,CELL),
    ("paired-errors.csv",pairs,CELL),("paired-errors-summary.csv",pair_summaries,("size","method")),
    ("paired-error-changes.csv",changes,(*CELL,"sample_id")),
    ("main-pairwise.csv",pairwise,("seed","size","left_method","right_method")),
    ("main-pairwise-samples.csv",pairwise_cases,("seed","size","left_method","right_method","sample_id")),
    ("main-common-errors.csv",common,("seed","size")),
    ("main-common-error-samples.csv",common_cases,("seed","size","sample_id"))):
    compare(name,calculated,read(name),keys)

anchor = next(r for r in pairs if (r["seed"],r["size"],r["method"])==(SEEDS[0],160,"SVM"))
equal_fp_example = [dict(representative_line=r["representative_line"], sample_id=r["sample_id"],
                         actual=r["y_true"],nb=r["left_pred"],svm=r["right_pred"],direction=r["direction"])
                    for r in pairwise_cases if (r["seed"],r["size"],r["left_method"],r["right_method"],r["y_true"])
                    ==(SEEDS[1],800,"NB","SVM","ham") and r["direction"] != "both_wrong"]
anchor_method_pair = next(r for r in pairwise if (r["seed"],r["size"],r["left_method"],r["right_method"])
                          == (SEEDS[1],800,"NB","SVM"))
assert len(equal_fp_example) == (anchor_method_pair["ham_left_wrong_right_correct"]
                                 + anchor_method_pair["ham_left_correct_right_wrong"])
evidence_model = roles[SEEDS[0],2000,"SVM","main"]["model_id"]
e_items = [r for r in read("development-predictions.csv") if r["split"] == "E" and r["run_id"] == evidence_model]
e_members = {r["sample_id"]:r for r in read("membership.csv") if r["role"]=="E" and r["is_representative"]=="1"}
assert len(e_items)==len(e_members)==600 and {r["sample_id"] for r in e_items}==set(e_members)
assert all(r["y_true"]==e_members[r["sample_id"]]["label"] and r["group_id"]==e_members[r["sample_id"]]["group_id"] for r in e_items)
e_metric = metrics(e_items)
compare("metrics.csv / E selected illustration", [dict(model_id=evidence_model,**e_metric)],
        [r for r in saved_metrics if r["split"]=="E" and r["model_id"]==evidence_model], ("model_id",))

for name, table in (("main-2000.csv",main_2000),("by-seed.csv",primary),("scale-points.csv",points),
                    ("adaptation.csv",pairs),("adaptation-summary.csv",pair_summaries)):
    write(name,[dict(version=VERSION,**row) for row in table])
verified = dict(version=VERSION, sources=["membership.csv","evaluation-inputs.csv","selection-lock.json","final-predictions.csv",
                                         "development-predictions.csv (fixed E illustration)"],
                absolute_tolerance=2e-12, relative_tolerance=1e-12,
                compared_integer_and_sample_keys="exact",model_count=len(pred),r_per_model=len(members),
                prediction_rows=sum(len(v) for v in pred.values()),comparisons=checks,
                baseline=base,scale_summary=scale_summary,common_by_seed=common,
                paired_change_occurrences=len(changes),unique_paired_change_samples=len({r["sample_id"] for r in changes}),
                large_structural_identities=sum(r["model_id"]==r["reference_model_id"] and
                                                r["delta_fp_vs_reference"]==r["delta_fn_vs_reference"]==0
                                                for r in primary if r["size"]==2000),
                anchor_adaptation=anchor, equal_fp_pair=anchor_method_pair, equal_fp_different_samples=equal_fp_example,
                development_example=dict(model_id=evidence_model,E=e_metric,R=model_metrics[evidence_model]))
check_or_save("results-verification.json",json.dumps(verified,ensure_ascii=False,indent=2)+"\n")
issues=sum(c["differing_fields"] + len(c["missing_keys"])+len(c["extra_keys"]) for c in checks)
print(f"{len(pred)} models/baseline; {len(primary)} main roles; {len(pairs)} small comparisons; "
      f"{len(changes)} flips; {len(pairwise_cases)} pairwise and {len(common_cases)} common-error rows; "
      f"{len(checks)} table reconciliations; {issues} differences")
if issues:
    raise SystemExit(1)
