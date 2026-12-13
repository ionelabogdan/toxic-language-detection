


import csv
import hashlib
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parent

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def main():
    m = ROOT / "manifests"
    prep = ROOT / "prepared_data"
    original = json.loads((m / "dataset_audit.json").read_text(encoding="utf-8"))
    for name in ("labeled_data.csv", "jigsaw-toxic-comment-train.csv"):
        check(sha(ROOT / "data" / name) == original["source_sha256"][name], "Source hash mismatch: " + name)
    evidence = json.loads((m / "provenance.json").read_text(encoding="utf-8"))["original_runs"]
    for d in ("davidson", "jigsaw", "combined"):
        expected = {r["signature"]["dataset_sha256"] for r in evidence if r["dataset"] == d}
        check(expected == {sha(prep / d / "dataset.csv")}, "Prepared dataset byte hash mismatch: " + d)
        for seed in (42,123,2026):
            name = "split_%s.csv" % seed
            p = prep / d / name
            check(rows(p) == rows(m / d / name), "Split assignments/order differ: " + d + "/" + name)
            expected = {r["signature"]["split_sha256"] for r in evidence if r["dataset"] == d and r["seed"] == seed}
            check(expected == {sha(p)}, "Split byte hash mismatch: " + d + "/" + name)
    fields = ("sample_id", "source", "label")
    actual = [{k:r[k] for k in fields} for r in rows(prep / "combined" / "dataset.csv")]
    check(actual == rows(m / "combined_sample_ids.csv"), "Combined membership/order differs")
    print("PASS: original source, prepared dataset and split hashes and Combined IDs match.")

if __name__ == "__main__":
    main()
