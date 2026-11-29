"""Local archive IO and byte-range readers for the frozen SMS experiment."""
import csv
import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parent.parent
RAW = PROJECT / "data/raw/uci-sms-spam-collection/SMSSpamCollection"
DESIGN = PROJECT / "docs/research/formal-experiment-design.md"
DESIGN_SHA = "c0e8e623c85162c45290258913409f6f1d15806cbaedb9c16e691b2d44441b10"
RAW_SHA = "7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d"


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_json(value):
    return sha_bytes(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8"))


def sha_file(path):
    h = hashlib.sha256()
    with (OUT / path).open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads((OUT / path).read_text(encoding="utf-8-sig"))


def read_csv(path):
    with (OUT / path).open(newline="", encoding="utf-8-sig") as src:
        return list(csv.DictReader(src))


def _write(path, render):
    target = (OUT / path).resolve()
    if OUT not in target.parents:
        raise ValueError("Outside the authorized archive")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=target.parent,
                                         prefix=target.name + ".", suffix=".tmp", delete=False) as dst:
            tmp = Path(dst.name)
            render(dst)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(tmp, target)
    finally:
        if tmp and tmp.exists():
            tmp.unlink()


def write_json(path, value):
    def render(dst):
        json.dump(value, dst, ensure_ascii=False, indent=2, allow_nan=False)
        dst.write("\n")
    _write(path, render)


def write_new_json(path, value):
    """Publish a fully flushed grant exactly once, even across competing processes."""
    target=(OUT/path).resolve()
    demand(OUT in target.parents, "Outside archive")
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent,
                                     prefix=target.name+".", suffix=".tmp", delete=False) as dst:
        temporary=Path(dst.name)
        try:
            json.dump(value,dst,ensure_ascii=False,indent=2,allow_nan=False)
            dst.write("\n")
            dst.flush()
            os.fsync(dst.fileno())
        except BaseException:
            dst.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        if os.name=="nt":
            os.rename(temporary,target)  # Windows rename fails atomically if the destination exists.
        else:
            os.link(temporary,target)
    finally:
        temporary.unlink(missing_ok=True)


def write_csv(path, rows, fields=None):
    rows = list(rows)
    if fields is None:
        if not rows:
            raise ValueError("Empty table needs an explicit schema")
        fields = list(rows[0])
    def render(dst):
        writer = csv.DictWriter(dst, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    _write(path, render)


def demand(condition, description):
    if not condition:
        raise ValueError(description)


def text_identities(text):
    normal = " ".join(text.lower().split())
    family = re.sub(r"(?:https?://|www\.)\S+", "<url>", normal)
    family = " ".join(re.sub(r"[0-9]+", "<num>", family).split())
    return tuple(sha_bytes(s.encode("utf-8")) for s in (text, normal, family))


def _load_allowed(ids, allowed_roles, on_read=None):
    """Seek only to the allowlisted representative byte ranges. Validate before decoding."""
    ids = list(ids)
    demand(len(ids) == len(set(ids)), "Duplicate requested identity")
    allowed = {r["sample_id"]: r for r in read_csv("membership.csv")
               if r["role"] in allowed_roles and r["is_representative"] == "1"}
    demand(set(ids) <= set(allowed), "Requested identity outside the active access grant")
    values = {}
    with RAW.open("rb") as src:
        for sid in ids:
            row = allowed[sid]
            src.seek(int(row["byte_offset"]))
            record = src.read(int(row["byte_length"]))
            if on_read:
                on_read(row, len(record))
            record = record.removesuffix(b"\n").removesuffix(b"\r")
            label, text = record.decode("utf-8", errors="strict").split("\t", 1)
            demand(label in {"ham", "spam"} and bool(text.strip()), "Invalid record " + sid)
            demand(not row["label"] or label == row["label"], "Label mismatch " + sid)
            demand(text_identities(text) == tuple(row[k] for k in ("text_sha256","group_id","family_id")),
                   "Text/group/family identity mismatch " + sid)
            values[sid] = (label, text)
    return values


def load_development(sample_ids):
    gate = read_json("isolation-readback.json")
    demand(gate["status"] == "passed" and
           sha_file("membership.csv") == gate["sha256"]["membership.csv"], "Isolation readback")
    return _load_allowed(sample_ids, {"T", "E"})


def load_locked_r(sample_ids, mode, on_read=None):
    log = read_json("evaluation-log.json")
    lock = read_json("selection-lock.json")
    demand(log["lock_sha256"] == sha_file("selection-lock.json"), "R lock changed")
    demand(sha_file("membership.csv") == lock["inputs"]["membership.csv"], "R membership changed")
    ids = list(sample_ids)
    if mode == "joint":
        demand(log["status"] in {"exposed", "recovering"} and ids == lock["r_sample_ids"], "R joint list/status")
    elif mode == "cases":
        permitted = [r["sample_id"] for r in read_csv("case-selection.csv") if r["sample_id"]]
        demand(log["status"] in {"predictions_verified", "complete"} and ids == permitted, "Case list/status")
    else:
        raise ValueError("Unknown R read purpose")
    return _load_allowed(ids, {"R"}, on_read)

