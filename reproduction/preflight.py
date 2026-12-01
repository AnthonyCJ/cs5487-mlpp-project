"""Verify the raw byte index and regenerate identity isolation and nested draws."""
import hashlib
from collections import Counter, defaultdict
from importlib.metadata import version
from itertools import combinations
from platform import python_version

from support import (DESIGN, OUT, PROJECT, RAW, RAW_SHA, demand, read_csv, read_json,
                     sha_bytes, sha_file, utc, write_csv, write_json)


INPUTS = PROJECT / "inputs"
MEMBER_SHA = "5b0558fe35712bb30584f263c88a043f283dfc9bd6f97656930da98413e287cf"
PROTOCOL_SHA = "693a07d66c45824c6884ff05abe3c2a7848d60f9f0edfb614c27ef8771f5f754"
PUBLIC_DESIGN_SHA = "a09120e5d373f1fc8fa812ca84100a836f8401043bf87b80b62bd1d0e4986ce1"
SCRIPTS = ("preflight.py", "development.py", "development_worker.py", "experiment.py",
           "support.py", "results.py", "case_evidence.py")
ROLE_COUNTS = {"T": (3813, 3542), "E": (660, 600), "R": (1089, 1006), "Q": (2, 2), "W": (10, 9)}


def check_membership(rows):
    digest = hashlib.sha256()
    position = 0
    groups = defaultdict(list)
    with RAW.open("rb") as source:
        for line, row in enumerate(rows, 1):
            raw_line = source.readline()
            digest.update(raw_line)
            demand(raw_line and (position, len(raw_line)) == (int(row["byte_offset"]), int(row["byte_length"])),
                   f"Byte range differs at line {line}")
            position += len(raw_line)
            demand(int(row["original_line"]) == line and row["sample_id"] == f"uci228:{RAW_SHA}:L{line:05d}",
                   f"Unexpected source identity on line {line}")
            role = row["role"]
            demand(role in ROLE_COUNTS and (row["label"] in {"ham", "spam"} if role in {"T", "E"}
                                            else row["label"] == ""), "Development label projection")
            groups[row["group_id"]].append(row)
        demand(not source.read(1) and len(rows) == 5574 and digest.hexdigest() == RAW_SHA, "Raw digest or row count")

    reps = []
    for group in groups.values():
        first = group[0]
        demand(all(row["representative_line"] == first["original_line"] and
                   row["is_representative"] == str(int(row is first)) and
                   all(row[k] == first[k] for k in ("role", "family_id", "label")) for row in group),
               "Inconsistent exact-text representative")
        reps.append(first)
    families = {row["family_id"] for row in reps}
    demand(len(reps) == 5159 and len(families) == 5137, "Group/family population")
    for role, expected in ROLE_COUNTS.items():
        demand((sum(r["role"] == role for r in rows), sum(r["role"] == role for r in reps)) == expected,
               f"Incorrect population for {role}")
    for left, right in combinations(("T", "E", "R"), 2):
        for field in ("group_id", "family_id"):
            a = {r[field] for r in reps if r["role"] == left}
            b = {r[field] for r in reps if r["role"] == right}
            demand(a.isdisjoint(b), f"{field} overlap between {left} and {right}")
    old = [r for r in rows if r["old_exclusion"] == "1"]
    old_families = {r["family_id"] for r in old}
    exposed = [r for r in reps if r["family_id"] in old_families]
    demand((len(old), len({r["group_id"] for r in old}), len(exposed)) == (229, 209, 211)
           and all(r["role"] not in {"E", "R"} for r in exposed), "Previous exposure overlaps E/R")
    flags = ("actually_used", "actually_viewed", "used_in_this_diagnostic", "viewed_in_this_diagnostic",
             "protected_from_final_test")
    demand(all(all(r[k] == "0" for k in flags) for r in rows if r["role"] == "R"), "R exposure flag")
    return reps


def sample(protocol, reps):
    records, subsets = [], {}
    for seed in protocol["seeds"]:
        def order(row):
            key = f"sms-formal-v1|{seed}|{row['label']}|{row['group_id']}"
            return sha_bytes(key.encode("utf-8")), int(row["original_line"])
        pools = {label: sorted((r for r in reps if r["role"] == "T" and r["label"] == label), key=order)
                 for label in ("ham", "spam")}
        previous = set()
        for size in protocol["sizes"]:
            counts = protocol["train_counts"][str(size)]
            selected = sorted(pools["ham"][:counts["ham"]] + pools["spam"][:counts["spam"]],
                              key=lambda r: int(r["original_line"]))
            ids = {r["sample_id"] for r in selected}
            demand(len(ids) == size and previous < ids and Counter(r["label"] for r in selected) == counts,
                   "Invalid nested training draw")
            previous = subsets[seed, size] = ids
            for pos, r in enumerate(selected, 1):
                records.append(dict(seed=seed, size=size, position=pos, sample_id=r["sample_id"],
                                    group_id=r["group_id"], label=r["label"]))
    overlaps = [dict(seed_a=a[0], size_a=a[1], seed_b=b[0], size_b=b[1], intersection=len(subsets[a] & subsets[b]))
                for a, b in combinations(subsets, 2)]
    return records, overlaps


def main():
    from development import LIMITS

    demand(not (OUT / "protocol.json").exists(), "Preflight requires fresh output")
    demand(sha_file(INPUTS / "membership.csv") == MEMBER_SHA and sha_file(INPUTS / "protocol.json") == PROTOCOL_SHA
           and sha_file(DESIGN) == PUBLIC_DESIGN_SHA, "Frozen research edition changed")
    protocol = read_json(INPUTS / "protocol.json")
    versions = {p: python_version() if p == "python" else version(p) for p in protocol["versions"]}
    demand(versions == protocol["versions"], f"Expected {protocol['versions']}, found {versions}")
    rows = read_csv(INPUTS / "membership.csv")
    reps = check_membership(rows)
    subsets, overlaps = sample(protocol, reps)
    protocol.update(start_utc=read_json(PROJECT / "run-start.json")["utc"], research_design_sha256=PUBLIC_DESIGN_SHA,
                    edition_protocol_sha256=PROTOCOL_SHA, limits=LIMITS, code_sha256={s: sha_file(s) for s in SCRIPTS})
    write_json("protocol.json", protocol)
    write_csv("membership.csv", rows)
    write_csv("subsets.csv", subsets)
    write_csv("subset-intersections.csv", overlaps)
    write_json("isolation.json", dict(status="passed", raw_sha256=RAW_SHA, rows=len(rows), exact_groups=len(reps),
               template_families=5137, role_counts_rows_groups=ROLE_COUNTS, family_overlap=0, excluded=["Q", "W"],
               old_exposure_groups=209, expanded_groups=211, old_overlap_with_e_or_r=0, raw_decoded=0))
    files = ("protocol.json", "membership.csv", "subsets.csv", "subset-intersections.csv", "isolation.json")
    demand(read_json("protocol.json") == protocol and read_csv("membership.csv") == rows and
           len(read_csv("subsets.csv")) == 8880 and read_json("isolation.json")["status"] == "passed",
           "Preflight readback failed")
    write_json("isolation-readback.json", dict(status="passed", checked_utc=utc(), metadata_only=True,
               r="sealed", sha256={name: sha_file(name) for name in files}))
    print("Raw bytes, offsets, family isolation and nine nested draws verified. R sealed.")


if __name__ == "__main__":
    main()
