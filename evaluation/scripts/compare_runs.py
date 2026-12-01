"""Summarize two completed VLN runs on matched episodes. Offline, standard library only."""
import argparse
import json
import math
import statistics
from pathlib import Path

METRIC_KEYS = ("success", "spl", "oracle_success", "distance_to_goal", "path_length",
               "forward_ratio", "turn_ratio", "left_ratio", "right_ratio",
               "action_flip_rate", "action_entropy", "dominant_action_ratio")

def safe_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Nonfinite metric")
    return number

def read_run(directory):
    records = {}
    for path in sorted(directory.rglob("stats_*.json")):
        row = json.loads(path.read_text(encoding="utf-8-sig"))
        key = str(row.get("id", path.stem[6:]))
        if key in records:
            raise ValueError(f"Duplicate episode {key}: select one run and split")
        if row.get("success") not in (0, 1):
            raise ValueError(f"Missing or nonbinary success in {path.name}")
        records[key] = row
    if not records:
        raise ValueError("No stats_*.json records found")
    return records

def calculate_metrics_from_records(records, selected_ids=None, bad_files=0, summary=None):
    ids = sorted(records.keys()) if selected_ids is None else sorted(selected_ids)
    metrics = {k: [] for k in METRIC_KEYS}

    for eid in ids:
        d = records[eid]
        for key in METRIC_KEYS:
            if key in d:
                val = safe_float(d[key])
                if val is not None:
                    metrics[key].append(val)

    res = {"episodes": len(ids), "bad_files": bad_files}
    for key, values in metrics.items():
        res[key] = statistics.mean(values) if values else None
        res[key + "_count"] = len(values)

    if summary:
        res.update(summary)
    return res



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("--intersection", action="store_true")
    a = p.parse_args()
    first, second = read_run(a.first), read_run(a.second)
    ids = first.keys() & second.keys()
    if not ids or (not a.intersection and first.keys() != second.keys()):
        p.error(f"Episode ID mismatch or empty overlap ({len(first)}, {len(second)}, {len(ids)} shared)")
    print(json.dumps({"first_total": len(first), "second_total": len(second),
          "matched": len(ids), "first": calculate_metrics_from_records(first, sorted(ids)),
          "second": calculate_metrics_from_records(second, sorted(ids))}, indent=2, allow_nan=False))

if __name__ == "__main__":
    main()
