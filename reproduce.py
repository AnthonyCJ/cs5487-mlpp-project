"""Reproduce sms-formal-001 in an empty directory using only the specified inputs."""
import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
EXPERIMENT = Path("experiments/sms-formal-001")
RAW = Path("data/raw/uci-sms-spam-collection/SMSSpamCollection")
DESIGN = Path("docs/research/formal-experiment-design.md")
ARCHIVE_CODE = ("support.py", "development_worker.py", "results.py", "case_evidence.py")
RUN_CODE = ("preflight.py", "development.py", "experiment.py")
THREAD_SETTINGS = {key: "1" for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                                        "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}
STAGES = (("preflight", ["preflight.py"]), ("training_and_E_selection_inputs", ["development.py"]),
          ("selection_lock", ["experiment.py", "lock"]), ("joint_R", ["experiment.py", "evaluate"]),
          ("result_tables", ["results.py"]), ("five_cases", ["case_evidence.py"]))


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def stage_inputs(output):
    inputs = [(ROOT / RAW, RAW), (ROOT / DESIGN, DESIGN)]
    inputs.extend((ROOT / EXPERIMENT / name, Path("inputs") / name) for name in ("membership.csv", "protocol.json"))
    inputs.extend((ROOT / EXPERIMENT / name, EXPERIMENT / name) for name in ARCHIVE_CODE)
    inputs.extend((ROOT / "reproduction" / name, EXPERIMENT / name) for name in RUN_CODE)
    hashes = {}
    for source, relative in inputs:
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        hashes[relative.as_posix()] = hashlib.sha256(target.read_bytes()).hexdigest()
    return hashes


def reproduce(output):
    output = output.resolve()
    if output == ROOT or ROOT.is_relative_to(output) or any(
        output.is_relative_to(p) for p in ROOT.iterdir() if p.is_dir()
    ):
        raise ValueError("Choose a separate output directory, for example ../sms-reproduction")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Output must be empty. Existing run files are preserved.")
    started = time.perf_counter()
    with (output / "run-start.json").open("x", encoding="utf-8") as stream:
        json.dump({"utc": utc(), "experiment": "sms-formal-001"}, stream)
    experiment = output / EXPERIMENT
    report = dict(status="started", platform=platform.platform(), python=platform.python_version(),
                  thread_settings=THREAD_SETTINGS, stages=[])
    try:
        report["input_sha256"] = stage_inputs(output)
        environment = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
                           **THREAD_SETTINGS)
        for name, args in STAGES:
            stage = dict(name=name, started_utc=utc(), command=["python", "-B", *args])
            report["stages"].append(stage)
            write_json(output / "run-summary.json", report)
            print(f"\n[{name}]", flush=True)
            stage_start = time.perf_counter()
            process = subprocess.run([sys.executable, "-B", *args], cwd=experiment, env=environment)
            stage.update(seconds=round(time.perf_counter() - stage_start, 3), exit_code=process.returncode)
            process.check_returncode()
        development = read_json(experiment / "development-readback.json")
        receipt = read_json(experiment / "selection-lock-readback.json")
        evaluation = read_json(experiment / "evaluation-log.json")
        cases = read_json(experiment / "case-readback.json")
        lock_sha = hashlib.sha256((experiment / "selection-lock.json").read_bytes()).hexdigest()
        with (experiment / "r-access.csv").open(encoding="utf-8", newline="") as stream:
            accesses = list(csv.DictReader(stream))
        joint_ids = [r["sample_id"] for r in accesses if r["purpose"] == "joint"]
        case_ids = [r["sample_id"] for r in accesses if r["purpose"] == "cases"]
        if not (development["status"] == receipt["status"] == cases["status"] == "passed"
                and evaluation["status"] == "predictions_verified"
                and lock_sha == receipt["lock_sha256"] == evaluation["lock_sha256"] == cases["lock_sha256"]
                and joint_ids == read_json(experiment / "selection-lock.json")["r_sample_ids"]
                and case_ids == cases["selected_ids"] and len(accesses) == len(joint_ids) + len(case_ids)):
            raise ValueError("Run receipts, lock or raw-access identities differ")
        report.update(status="complete", versions=read_json(experiment / "protocol.json")["versions"],
                      feature_fits=development["budgets"]["feature"]["fit_entered"],
                      classifier_fits=development["budgets"]["classifier"]["fit_entered"],
                      development_predictions=development["prediction_counts"], lock_sha256=lock_sha,
                      main_roles=receipt["main"], reference_roles=receipt["reference"],
                      classifiers_on_R=evaluation["distinct_classifiers"], joint_raw_reads=len(joint_ids),
                      final_prediction_rows=evaluation["prediction_rows"], baseline_rows=evaluation["baseline_rows"],
                      case_only_reads=len(case_ids), read_write_recoveries=evaluation["recovery_count"])
    except BaseException as error:
        report.update(status="incomplete", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report.update(finished_utc=utc(), wall_seconds=round(time.perf_counter() - started, 3))
        write_json(output / "run-summary.json", report)
    print(f"COMPLETE: {report['feature_fits']} TF-IDF fits, {report['classifier_fits']} classifier fits, "
          f"{report['final_prediction_rows']} R predictions. See run-summary.json.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="new or empty reproduction directory")
    reproduce(parser.parse_args().output)
