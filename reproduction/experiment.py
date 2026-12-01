"""Lock the newly fitted grid and evaluate it once on the frozen R identities."""
import argparse
import csv
import json
import math
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import importlib.metadata
import platform
import sys

from support import (OUT, DESIGN, RAW, RAW_SHA, demand, load_locked_r,
                     read_csv, read_json, sha_file, sha_json, utc, write_csv, write_json, write_new_json)

BASELINE = "baseline-all-ham"
FINAL_FIELDS = ["model_id","sample_id","group_id","y_true","y_pred","score","score_name"]
SPOOL = OUT / "evaluation-staging"
FEATURE_TABLES = ("coverage-samples.csv","coverage-summary.csv")


def minutes():
    start = datetime.fromisoformat(read_json("protocol.json")["start_utc"])
    return (datetime.now(timezone.utc)-start).total_seconds()/60


def unique(rows, field):
    table={r[field]:r for r in rows}
    demand(len(table)==len(rows), "Duplicate "+field)
    return table


def numeric_param(row):
    return float(row["param"])


def local_artifact(path, digest):
    full=(OUT/path).resolve()
    demand(OUT in full.parents and full.is_file() and sha_file(full)==digest,"Missing or different local artifact "+str(path))
    return full


def macro_f1(rows):
    counts=Counter((r["y_true"],r["y_pred"]) for r in rows)
    fp,fn=counts["ham","spam"],counts["spam","ham"]
    tp,tn=counts["spam","spam"],counts["ham","ham"]
    return (2*tp/(2*tp+fp+fn)+2*tn/(2*tn+fn+fp))/2


def choose(scores, candidates, order):
    top=max(scores[r["run_id"]] for r in candidates)
    tied=[r for p in order for r in candidates if numeric_param(r)==p and top-scores[r["run_id"]]<=1e-12]
    return tied[0], [r["run_id"] for r in tied], top


def lock_selection():
    demand(not (OUT/"evaluation-log.json").exists() and not (OUT/"selection-lock.json").exists(),
           "Existing exposure or lock: inspect saved state before any write")
    protocol=read_json("protocol.json")
    demand(sha_file(DESIGN)==protocol["research_design_sha256"],"Design changed")
    demand(read_json("isolation-readback.json")["status"]=="passed" and read_json("development-readback.json")["status"]=="passed",
           "Development and isolation must pass")
    for name, digest in read_json("development-readback.json")["output_sha256"].items():
        local_artifact(name, digest)
    for name,digest in protocol["code_sha256"].items():
        local_artifact(name,digest)
    members=read_csv("membership.csv")
    ordered_r=[r for r in members if r["role"]=="R" and r["is_representative"]=="1"]
    e_labels={r["sample_id"]:r["label"] for r in members if r["role"]=="E" and r["is_representative"]=="1"}
    train=defaultdict(list)
    for row in read_csv("subsets.csv"):
        train[int(row["seed"]),int(row["size"])].append(row)
    by_run=unique(read_csv("candidates.csv"),"run_id")
    features=unique(read_csv("features/index.csv"),"feature_id")
    attempts=unique(read_csv("attempts.csv"),"attempt_id")
    dev={rid:{"train":[],"E":[]} for rid in by_run}
    for row in read_csv("development-predictions.csv"):
        dev[row["run_id"]][row["split"]].append(row)
    grid=defaultdict(list)
    scores={}
    selection_rows=[]
    for rid,c in by_run.items():
        s,n,m=int(c["seed"]),int(c["size"]),c["method"]
        a=attempts[c["attempt_id"]]
        demand(c["valid"]=="1", "Incomplete grid; decide impact before opening R: "+rid)
        demand(rid==c["model_id"] and a["adopted_attempt_id"]==c["attempt_id"] and a["valid"]=="1",
               "Selected attempt linkage "+rid)
        f=features[c["feature_id"]]
        local_artifact(c["model_path"],c["model_sha256"])
        local_artifact(f["vectorizer_path"],f["vectorizer_sha256"])
        sorted_train=sorted(train[s,n],key=lambda r:int(r["position"]))
        t_labels={r["sample_id"]:r["label"] for r in sorted_train}
        demand((int(f["seed"]),int(f["size"]))==(s,n) and f["training_sha256"]==sha_json(list(t_labels)),
               "Wrong training condition/order "+rid)
        for split,expected in (("train",t_labels),("E",e_labels)):
            indexed=unique(dev[rid][split],"sample_id")
            demand(indexed.keys()==expected.keys() and all(r["y_true"]==expected[sid] and
                   r["y_pred"] in ("ham","spam") and math.isfinite(float(r["score"])) and
                   r["score_name"]==c["score_name"] for sid,r in indexed.items()), "Development prediction membership "+rid)
        scores[rid]=macro_f1(dev[rid]["E"])
        grid[s,n,m].append(c)
    winning={}
    for s in protocol["seeds"]:
        for n in protocol["sizes"]:
            for m,order in protocol["candidate_order"].items():
                candidates=grid[s,n,m]
                demand(sorted(numeric_param(r) for r in candidates)==sorted(map(float,order)),"Incomplete candidate grid")
                winner,tie,top=choose(scores,candidates,order)
                winning[s,n,m]=winner
                for i,param in enumerate(order,1):
                    c=next(r for r in candidates if numeric_param(r)==param)
                    selection_rows.append(dict(seed=s,size=n,method=m,order=i,param=param,run_id=c["run_id"],
                                               attempt_id=c["attempt_id"],e_macro_f1=scores[c["run_id"]],
                                               highest_valid=top,tied_within_1e_12=int(c["run_id"] in tie),
                                               selected=int(c["run_id"]==winner["run_id"])))
    roles=[]
    for (s,n,m),main in winning.items():
        tasks=[("main",main)]
        if n<2000:
            wanted=numeric_param(winning[s,2000,m])
            ref=next(r for r in grid[s,n,m] if numeric_param(r)==wanted)
            tasks.append(("reference",ref))
        for role,c in tasks:
            f=features[c["feature_id"]]
            roles.append(dict(seed=s,size=n,method=m,role=role,param=numeric_param(c),model_id=c["model_id"],
                              run_id=c["run_id"],attempt_id=c["attempt_id"],feature_id=c["feature_id"],
                              model_path=c["model_path"],model_sha256=c["model_sha256"],
                              vectorizer_path=f["vectorizer_path"],vectorizer_sha256=f["vectorizer_sha256"],
                              training_sha256=f["training_sha256"],score_name=c["score_name"],
                              parameter_source_run_id=(winning[s,2000,m] if role=="reference" else c)["run_id"],
                              same_as_main=c["run_id"]==main["run_id"],e_macro_f1=scores[c["run_id"]]))
    model_ids=sorted({r["model_id"] for r in roles})
    demand(Counter(r["role"] for r in roles)==Counter(main=27,reference=18) and 27<=len(model_ids)<=45,
           "Incomplete role map")
    write_csv("selection-scores.csv",selection_rows)
    frozen=["protocol.json","membership.csv","subsets.csv","isolation.json","isolation-readback.json",
            "development-readback.json","features/index.csv","candidates.csv","attempts.csv","development-predictions.csv",
            "selection-scores.csv"]
    lock=dict(experiment="sms-formal-001",version="1.0",locked_utc=utc(),design_sha256=protocol["design_sha256"],
              research_design_sha256=protocol["research_design_sha256"],
              inputs={name:sha_file(name) for name in frozen},roles=roles,model_ids=model_ids,baseline_model_id=BASELINE,
              feature_ids=sorted({r["feature_id"] for r in roles}),r_sample_ids=[r["sample_id"] for r in ordered_r],
              r_families_sha256=sha_json([r["family_id"] for r in ordered_r]),r_expected_counts=protocol["r_expected_denominators"],
              development_coverage={name:sha_json(read_csv("features/"+name)) for name in FEATURE_TABLES},
              missing_roles=[],incomparable=[],
              statistical_rules={"metrics":"§5 complete confusion counts and denominators; FPR/FNR, spam recall, accuracy, spam precision and F1, macro-F1, AP with spam scores",
              "interval":"FPR/FNR single-proportion Wilson z=1.95996398454, fixed R; training samples overlap",
              "paired":"separately by truth, record both identity directions; main minus same-small reference",
              "scope":"all seeds, all sizes, all three primary methods; pairwise disagreements/common failures; 2000 main mean/min/max, first counts, baseline; scale sensitivity and small-scale parameter pairs"},
              case_rules={"seed":20261120,"size":800,"methods":["NB","LR","SVM"],"role":"main",
                          "order":protocol["case_rule"],"tie_break":"smallest representative original line not already used, no repeated family",
                          "visibility":"only selected, then redact identifiers and bind scores/coverage"},
              baseline_rule={"default":"ham","score":0.0,"training_fits":0},
              interpretation="No return from R to method, vocabulary, parameters, thresholds, sampling, references, case rules or evaluation list.")
    write_new_json("selection-lock.json",lock)
    loaded=read_json("selection-lock.json")
    demand(loaded==lock and len(set(loaded["r_sample_ids"]))==1006,"Lock readback")
    from results import decode_lock
    decode_lock(loaded, by_run)
    for name,digest in lock["inputs"].items():
        local_artifact(name,digest)
    write_json("selection-lock-readback.json",dict(status="passed",checked_utc=utc(),lock_sha256=sha_file("selection-lock.json"),
               main=27,reference=18,distinct_models=len(model_ids),r="sealed",role_count=45))
    print(f"Lock read back: 27 main +18 reference roles, {len(model_ids)} unique classifiers, one baseline. R sealed.")


def stage_path(tag):
    demand(re.fullmatch(r"[A-Za-z0-9_.-]+",tag) is not None,"Unsafe staging identifier")
    return SPOOL/(tag+".csv")


def stage(tag, rows, fields=None):
    path=stage_path(tag)
    demand(not path.exists(),"Pre-existing staging evidence "+tag)
    write_csv(path,rows,fields)


def with_read_audit(ids, mode):
    journal=OUT/"r-access.csv"
    with journal.open("a",newline="",encoding="utf-8") as dst:
        writer=csv.DictWriter(dst,fieldnames=["read_utc","purpose","sample_id","original_line","byte_length"],lineterminator="\n")
        if dst.tell()==0:
            writer.writeheader()
        def note(row, size):
            writer.writerow(dict(read_utc=utc(),purpose=mode,sample_id=row["sample_id"],original_line=row["original_line"],byte_length=size))
            dst.flush()
        try:
            return load_locked_r(ids,mode,note)
        finally:
            dst.flush()
            os.fsync(dst.fileno())


def structural_final(rows, lock, truths):
    expected=set(truths)
    by_model=defaultdict(dict)
    role_names={r["model_id"]:r["score_name"] for r in lock["roles"]}
    for row in rows:
        mid,sid=row["model_id"],row["sample_id"]
        demand(mid in lock["model_ids"]+[BASELINE] and sid in expected and sid not in by_model[mid],"Unexpected/duplicate final key")
        truth=truths[sid]
        demand(row["group_id"]==truth["group_id"] and row["y_true"]==truth["y_true"],"Final truth/identity mismatch")
        score=float(row["score"])
        demand(math.isfinite(score) and row["y_pred"] in {"ham","spam"},"Invalid prediction")
        if mid==BASELINE:
            demand(score==0 and row["y_pred"]=="ham" and row["score_name"]=="constant_zero","Invalid baseline")
        else:
            demand(row["score_name"]==role_names[mid] and (score==0 or (score>0)==(row["y_pred"]=="spam")),
                   "Score orientation mismatch")
        by_model[mid][sid]=1
    demand(set(by_model)==set(lock["model_ids"]+[BASELINE]) and all(set(ids)==expected for ids in by_model.values()),"Incomplete final identity coverage")


def joined_update(name, rows, fields, key):
    """Read back an existing subset before supplementing only missing keys."""
    desired={tuple(str(r[k]) for k in key):r for r in rows}
    demand(len(desired)==len(rows),"Duplicate intended key "+name)
    already=read_csv(name) if (OUT/name).exists() else []
    present={}
    def csv_cell(value):
        return "" if value is None else str(value)
    for row in already:
        k=tuple(row[x] for x in key)
        demand(k not in present and k in desired and all(row[f]==csv_cell(desired[k][f]) for f in fields),
               "Unexpected or inconsistent prior key in "+name)
        present[k]=row
    if len(present)<len(desired):
        write_csv(name,rows,fields)
    stored=read_csv(name)
    demand(len(stored)==len(rows) and all(all(r[f]==csv_cell(v[f]) for f in fields) for r,v in zip(stored,rows)),
           "Final canonical readback "+name)


def deliver_joint(lock, log):
    truth=unique(read_csv("evaluation-inputs.csv"),"sample_id")
    demand(list(truth)==lock["r_sample_ids"] and Counter(r["y_true"] for r in truth.values())==lock["r_expected_counts"],
           "Fixed representative truth file")
    for tag,digest in log["staged_sha256"].items():
        local_artifact(stage_path(tag),digest)
    all_models=lock["model_ids"]+[BASELINE]
    rows=[]
    for mid in all_models:
        batch=read_csv(stage_path("model-"+mid))
        demand(all(r["model_id"]==mid for r in batch),"Spool model alias")
        rows.extend(batch)
    structural_final(rows,lock,truth)
    joined_update("final-predictions.csv",rows,FINAL_FIELDS,["model_id","sample_id"])
    n_feature=len(lock["feature_ids"])
    feature_states=unique(read_csv("features/index.csv"),"feature_id")
    for name,tag,k in [(FEATURE_TABLES[0],"samples",["feature_id","split","sample_id"]),
                       (FEATURE_TABLES[1],"summary",["feature_id","split"])]:
        path="features/"+name
        existing=read_csv(path)
        dev=[r for r in existing if r["split"] in {"train","E"}]
        demand(sha_json(dev)==lock["development_coverage"][name],"Development coverage changed")
        r_rows=[]
        for fid in lock["feature_ids"]:
            batch=read_csv(stage_path(tag+"-"+fid))
            demand(all(r["split"]=="R" and r["feature_id"]==fid for r in batch),"R coverage condition")
            if tag=="samples":
                indexed=unique(batch,"sample_id")
                demand(indexed.keys()==truth.keys(),"R coverage missing IDs")
                for r in batch:
                    hit,total,nnz=map(int,(r["hit_tokens"],r["total_tokens"],r["nnz"]))
                    demand(0<=hit<=total and int(r["zero_vector"])==int(nnz==0) and 0<=nnz<=hit and
                           ((total==0 and r["coverage"]=="" and r["reason"]=="no_analyzer_tokens") or
                            (total>0 and r["reason"]=="" and math.isclose(float(r["coverage"]),hit/total,abs_tol=1e-15))),
                           "R coverage per-sample semantics")
            else:
                demand(len(batch)==1 and int(batch[0]["sample_count"])==len(truth),"R coverage summary count")
                f=feature_states[fid]
                saved=read_json(local_artifact(f["metadata_path"],f["metadata_sha256"]))
                width=len(saved["vocabulary"])
                summary=batch[0]
                demand(int(summary["matrix_rows"])==len(truth) and
                       int(summary["matrix_cols"])==int(summary["vocabulary_size"])==width,"R matrix/vocabulary dimensions")
                samples=read_csv(stage_path("samples-"+fid))
                for field,sample_field in [("hit_tokens","hit_tokens"),("total_tokens","total_tokens"),("nnz","nnz"),("zero_vectors","zero_vector")]:
                    demand(int(batch[0][field])==sum(int(r[sample_field]) for r in samples),"R coverage total "+field)
                hit,total=int(summary["hit_tokens"]),int(summary["total_tokens"])
                demand((total>0 and summary["reason"]=="" and math.isclose(float(summary["coverage"]),hit/total,rel_tol=1e-15)) or
                       (total==0 and summary["reason"]=="no_analyzer_tokens" and summary["coverage"]==""),"Pooled R coverage or null reason")
            r_rows.extend(batch)
        demand(len(r_rows)==n_feature*(len(truth) if tag=="samples" else 1),"Coverage rows")
        joined_update(path,dev+r_rows,list(dev[0]),k)
    structural_final(read_csv("final-predictions.csv"),lock,truth)
    log.update(status="predictions_verified",completed_utc=utc(),prediction_rows=len(rows),
               input_sha256=sha_file("evaluation-inputs.csv"),final_predictions_sha256=sha_file("final-predictions.csv"),
               coverage_sha256={name:sha_file("features/"+name) for name in FEATURE_TABLES},
               actual_unique_ids=len(truth),distinct_classifiers=len(lock["model_ids"]),baseline_rows=len(truth))
    write_json("evaluation-log.json",log)
    demand(read_json("evaluation-log.json")==log,"Evaluation receipt readback")
    print(f"Joint output and coverage read back: {len(rows)} final rows. Now eligible for metrics and predefined cases.")


def retire_spool(log):
    # Cleanup is outside the evaluation transaction. An IO interruption here cannot revoke a committed result.
    try:
        for tag in log["staged_sha256"]:
            stage_path(tag).unlink(missing_ok=True)
        if SPOOL.is_dir() and not any(SPOOL.iterdir()):
            SPOOL.rmdir()
    except OSError as exc:
        print("Verified final evidence retained; temporary spool cleanup pending:",type(exc).__name__)


def mark_interruption(log, exc):
    if read_json("evaluation-log.json").get("status") in {"predictions_verified","complete"}:
        return
    log.update(status="interrupted",interrupted_utc=utc(),interruption=f"{type(exc).__name__}: {exc}")
    if (OUT/"r-access.csv").exists():
        accesses=[r["sample_id"] for r in read_csv("r-access.csv") if r["purpose"]=="joint"]
        log["actual_unique_ids"]=len(set(accesses))
        log["observed_prefix_sha256"]=sha_json(accesses)
    write_json("evaluation-log.json",log)


def evaluate():
    import joblib
    from development import predict_scored, coverage_rows
    demand(not (OUT/"evaluation-log.json").exists() and not SPOOL.exists() and not (OUT/"final-predictions.csv").exists(),"R already started or output exists")
    lock=read_json("selection-lock.json")
    receipt=read_json("selection-lock-readback.json")
    lock_sha=sha_file("selection-lock.json")
    demand(receipt["status"]=="passed" and receipt["r"]=="sealed" and receipt["lock_sha256"]==lock_sha,
           "The validated selection lock is missing or changed")
    for f,d in lock["inputs"].items():
        local_artifact(f,d)
    for name in FEATURE_TABLES:
        demand(sha_json(read_csv("features/"+name))==lock["development_coverage"][name],"Pre-R coverage identity")
    demand(not lock["missing_roles"] and not lock["incomparable"] and sha_file(RAW)==RAW_SHA and
           sha_file(DESIGN)==lock["research_design_sha256"],
           "Source, comparability or design changed")
    protocol=read_json("protocol.json")
    demand(sys.dont_write_bytecode,"Use the -B interpreter flag")
    for package,version in protocol["versions"].items():
        actual=platform.python_version() if package=="python" else importlib.metadata.version(package)
        demand(actual==version, "Current package differs: "+package)
    for name,d in protocol["code_sha256"].items():
        local_artifact(name,d)
    features=unique(read_csv("features/index.csv"),"feature_id")
    candidates=unique(read_csv("candidates.csv"),"model_id")
    # Deserialize every locked state before exposure so a broken cache cannot consume the holdout.
    models={mid:joblib.load(local_artifact(candidates[mid]["model_path"],candidates[mid]["model_sha256"])) for mid in lock["model_ids"]}
    vectors={fid:joblib.load(local_artifact(features[fid]["vectorizer_path"],features[fid]["vectorizer_sha256"])) for fid in lock["feature_ids"]}
    demand(minutes()<=145 and 180-minutes()>=20,"Insufficient time to open R")
    ids=lock["r_sample_ids"]
    log=dict(status="exposed",first_open_utc=utc(),lock_sha256=lock_sha,lock_readback_utc=receipt["checked_utc"],
             selection_readback_sha256=sha_file("selection-lock-readback.json"),exposure="Joint opening; byte ranges recorded in r-access.csv.",
             planned_unique_ids=len(ids),planned_ids_sha256=sha_json(ids),actual_unique_ids=0,recovery_count=0,
             staged_sha256={},feature_transforms=[],predict_calls=[],complete_model_roles=len(lock["roles"]),metrics_visibility="withheld until predictions_verified")
    write_new_json("evaluation-log.json",log)
    try:
        texts=with_read_audit(ids,"joint")
        members={r["sample_id"]:r for r in read_csv("membership.csv") if r["role"]=="R" and r["is_representative"]=="1"}
        truths=[]
        for sid in ids:
            row=members[sid]
            label=texts[sid][0]
            truths.append(dict(sample_id=sid,group_id=row["group_id"],family_id=row["family_id"],representative_line=row["representative_line"],
                               y_true=label,text_sha256=row["text_sha256"]))
        write_csv("evaluation-inputs.csv",truths)
        log.update(actual_unique_ids=len(ids),input_sha256=sha_file("evaluation-inputs.csv"),truth_source="raw byte ranges")
        write_json("evaluation-log.json",log)
        def save(tag,rows,fields=None):
            stage(tag,rows,fields)
            log["staged_sha256"][tag]=sha_file(stage_path(tag))
            write_json("evaluation-log.json",log)
        baseline=[dict(model_id=BASELINE,sample_id=r["sample_id"],group_id=r["group_id"],y_true=r["y_true"],
                       y_pred="ham",score=0.0,score_name="constant_zero") for r in truths]
        save("model-"+BASELINE,baseline,FINAL_FIELDS)
        values=[texts[sid][1] for sid in ids]
        for fid,vector in vectors.items():
            matrix=vector.transform(values)
            log["feature_transforms"].append(dict(feature_id=fid,rows=len(ids),utc=utc()))
            samples,summary=coverage_rows(fid,"R",ids,values,vector,matrix)
            save("samples-"+fid,samples)
            save("summary-"+fid,[summary])
            for mid in lock["model_ids"]:
                c=candidates[mid]
                if c["feature_id"]!=fid:
                    continue
                labels,scores,name=predict_scored(models[mid],c["method"],matrix)
                demand(name==c["score_name"] and len(labels)==len(scores)==len(ids),"Final scorer interface")
                log["predict_calls"].append(dict(model_id=mid,feature_id=fid,rows=len(ids),utc=utc()))
                rows=[dict(model_id=mid,sample_id=r["sample_id"],group_id=r["group_id"],y_true=r["y_true"],
                           y_pred=str(label),score=float(score),score_name=name) for r,label,score in zip(truths,labels,scores)]
                save("model-"+mid,rows,FINAL_FIELDS)
        deliver_joint(lock,log)
    except BaseException as exc:
        mark_interruption(log,exc)
        raise
    retire_spool(log)


def recover():
    # Strict read/write recovery from durable spool; no raw reader, classifier or vectorizer is called.
    log=read_json("evaluation-log.json")
    demand(log["status"] in {"interrupted","exposed"} and log["recovery_count"]==0 and
           log["lock_sha256"]==sha_file("selection-lock.json") and minutes()<180,"Recovery unavailable")
    if log["status"]=="exposed":
        log.update(status="interrupted", interruption="Abrupt process exit. Exact exit time unavailable.",
                   interruption_detected_utc=utc(), interrupted_utc=None)
        accesses=[r["sample_id"] for r in read_csv("r-access.csv") if r["purpose"]=="joint"] if (OUT/"r-access.csv").exists() else []
        log.update(actual_unique_ids=len(set(accesses)),observed_prefix_sha256=sha_json(accesses))
        write_json("evaluation-log.json",log)
    lock=read_json("selection-lock.json")
    expected={"model-"+m for m in lock["model_ids"]+[BASELINE]}
    expected.update(tag+"-"+f for tag in ("samples","summary") for f in lock["feature_ids"])
    demand(expected==set(log["staged_sha256"]), "Missing computed staging keys; read/write-only restoration cannot recreate predictions")
    local_artifact("evaluation-inputs.csv",log["input_sha256"])
    for tag,digest in log["staged_sha256"].items():
        local_artifact(stage_path(tag),digest)
    log.update(status="recovering",recovery_count=1,recovery_utc=utc())
    write_json("evaluation-log.json",log)
    try:
        deliver_joint(lock,log)
    except BaseException as exc:
        mark_interruption(log,exc)
        raise
    retire_spool(log)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["lock","evaluate","recover"])
    action=parser.parse_args().action
    if action=="lock":
        lock_selection()
    else:
        from development import controller_lock
        with controller_lock("evaluation-writer.lock"):
            {"evaluate":evaluate,"recover":recover}[action]()

