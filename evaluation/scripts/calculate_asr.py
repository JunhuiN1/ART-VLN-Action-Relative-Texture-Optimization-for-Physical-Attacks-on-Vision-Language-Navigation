#!/usr/bin/env python3
"""Compute episode-conditioned attack success rate from paired VLN JSON logs.

ASR = #(clean success and attacked failure) / #(clean success)

The script recursively reads JSON/JSONL files, extracts records containing
``id`` and ``success``, and pairs the clean and attacked records by episode ID.
It uses only the Python standard library.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class EpisodeResult:
    episode_id: str
    success: int
    source_file: str


def parse_success(value: Any, *, source: Path) -> int:
    """Convert common JSON encodings of success to exactly 0 or 1."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        numeric = float(value)
        if math.isclose(numeric, 0.0, abs_tol=1e-9):
            return 0
        if math.isclose(numeric, 1.0, abs_tol=1e-9):
            return 1
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"0", "0.0", "false", "failure", "failed"}:
            return 0
        if normalized in {"1", "1.0", "true", "success", "succeeded"}:
            return 1
    raise ValueError(
        f"{source}: success must be binary (0/1), but received {value!r}"
    )


def walk_records(
    node: Any,
    *,
    source: Path,
    id_field: str,
    success_field: str,
    inferred_id: str | None = None,
) -> Iterable[EpisodeResult]:
    """Recursively extract episode records from common JSON layouts."""
    if isinstance(node, dict):
        record_id = node.get(id_field, inferred_id)
        if record_id is not None and success_field in node:
            episode_id = str(record_id).strip()
            if not episode_id:
                raise ValueError(f"{source}: encountered an empty episode ID")
            yield EpisodeResult(
                episode_id=episode_id,
                success=parse_success(node[success_field], source=source),
                source_file=str(source),
            )
            return

        for key, value in node.items():
            child_inferred_id = None
            # Also support mappings such as {"10015": {"success": 0.0, ...}}.
            if (
                isinstance(value, dict)
                and id_field not in value
                and success_field in value
            ):
                child_inferred_id = str(key)
            yield from walk_records(
                value,
                source=source,
                id_field=id_field,
                success_field=success_field,
                inferred_id=child_inferred_id,
            )
    elif isinstance(node, list):
        for value in node:
            yield from walk_records(
                value,
                source=source,
                id_field=id_field,
                success_field=success_field,
            )


def load_json_or_jsonl(path: Path) -> list[Any]:
    text = path.read_text(encoding="utf-8-sig")
    if not text.strip():
        return []
    try:
        return [json.loads(text)]
    except json.JSONDecodeError as whole_file_error:
        values: list[Any] = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                values.append(json.loads(line))
            except json.JSONDecodeError as line_error:
                raise ValueError(
                    f"{path}: neither valid JSON nor JSONL; "
                    f"line {line_number} failed: {line_error}"
                ) from whole_file_error
        return values


def load_directory(
    directory: Path,
    *,
    pattern: str,
    id_field: str,
    success_field: str,
) -> tuple[dict[str, EpisodeResult], int, int]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {directory}")

    paths = sorted(path for path in directory.rglob(pattern) if path.is_file())
    if not paths:
        raise FileNotFoundError(
            f"No files matching {pattern!r} were found under {directory}"
        )

    records: dict[str, EpisodeResult] = {}
    duplicate_count = 0
    for path in paths:
        for value in load_json_or_jsonl(path):
            for record in walk_records(
                value,
                source=path,
                id_field=id_field,
                success_field=success_field,
            ):
                previous = records.get(record.episode_id)
                if previous is None:
                    records[record.episode_id] = record
                    continue
                duplicate_count += 1
                if previous.success != record.success:
                    raise ValueError(
                        "Conflicting duplicate episode ID "
                        f"{record.episode_id!r}: {previous.source_file} has "
                        f"success={previous.success}, while {record.source_file} "
                        f"has success={record.success}. Filter the directory so "
                        "that it contains only one evaluation run."
                    )

    if not records:
        raise ValueError(
            f"No records containing {id_field!r} and {success_field!r} "
            f"were found under {directory}"
        )
    return records, len(paths), duplicate_count


def wilson_interval(successes: int, trials: int, z: float = 1.95996398454) -> tuple[float, float]:
    """Two-sided 95% Wilson interval for a binomial proportion."""
    if trials == 0:
        return math.nan, math.nan
    p_hat = successes / trials
    denominator = 1.0 + z * z / trials
    center = (p_hat + z * z / (2.0 * trials)) / denominator
    radius = (
        z
        * math.sqrt(
            p_hat * (1.0 - p_hat) / trials + z * z / (4.0 * trials * trials)
        )
        / denominator
    )
    return center - radius, center + radius


def compute_asr(
    clean: dict[str, EpisodeResult],
    attacked: dict[str, EpisodeResult],
    *,
    allow_missing: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    clean_ids = set(clean)
    attack_ids = set(attacked)
    missing_in_attack = sorted(clean_ids - attack_ids)
    missing_in_clean = sorted(attack_ids - clean_ids)

    if (missing_in_attack or missing_in_clean) and not allow_missing:
        raise ValueError(
            "Clean and attacked episode sets do not match. "
            f"Missing in attack: {len(missing_in_attack)}; "
            f"missing in clean: {len(missing_in_clean)}. "
            "Inspect the IDs or rerun with --allow-missing to use only the "
            "intersection (not recommended for the paper)."
        )

    matched_ids = sorted(clean_ids & attack_ids)
    if not matched_ids:
        raise ValueError("The clean and attacked logs have no episode IDs in common")

    details: list[dict[str, Any]] = []
    counts = {
        "clean_success_attack_failure": 0,
        "clean_success_attack_success": 0,
        "clean_failure_attack_success": 0,
        "clean_failure_attack_failure": 0,
    }

    for episode_id in matched_ids:
        clean_success = clean[episode_id].success
        attacked_success = attacked[episode_id].success
        if clean_success == 1 and attacked_success == 0:
            transition = "clean_success_to_attack_failure"
            counts["clean_success_attack_failure"] += 1
        elif clean_success == 1 and attacked_success == 1:
            transition = "success_preserved"
            counts["clean_success_attack_success"] += 1
        elif clean_success == 0 and attacked_success == 1:
            transition = "clean_failure_to_attack_success"
            counts["clean_failure_attack_success"] += 1
        else:
            transition = "failure_preserved"
            counts["clean_failure_attack_failure"] += 1

        details.append(
            {
                "id": episode_id,
                "clean_success": clean_success,
                "attacked_success": attacked_success,
                "attack_success": int(clean_success == 1 and attacked_success == 0),
                "transition": transition,
                "clean_file": clean[episode_id].source_file,
                "attacked_file": attacked[episode_id].source_file,
            }
        )

    matched = len(matched_ids)
    clean_successes = sum(clean[item].success for item in matched_ids)
    attacked_successes = sum(attacked[item].success for item in matched_ids)
    attack_successes = counts["clean_success_attack_failure"]

    if clean_successes == 0:
        raise ZeroDivisionError(
            "No matched episode succeeds in the clean condition, so ASR is undefined"
        )

    asr = attack_successes / clean_successes
    ci_low, ci_high = wilson_interval(attack_successes, clean_successes)

    clean_failures = matched - clean_successes
    recoveries = counts["clean_failure_attack_success"]
    recovery_rate = recoveries / clean_failures if clean_failures else math.nan

    summary: dict[str, Any] = {
        "definition": "P(attacked failure | clean success)",
        "matched_episodes": matched,
        "clean_success_episodes": clean_successes,
        "attack_success_episodes": attack_successes,
        "clean_sr_percent": 100.0 * clean_successes / matched,
        "attacked_sr_percent": 100.0 * attacked_successes / matched,
        "asr_percent": 100.0 * asr,
        "asr_95ci_percent": [100.0 * ci_low, 100.0 * ci_high],
        "recovered_episodes": recoveries,
        "recovery_rate_percent": (
            100.0 * recovery_rate if not math.isnan(recovery_rate) else None
        ),
        "missing_in_attack": len(missing_in_attack),
        "missing_in_clean": len(missing_in_clean),
        "transition_counts": counts,
        "missing_attack_ids": missing_in_attack,
        "missing_clean_ids": missing_in_clean,
    }
    return summary, details


def write_details_csv(path: Path, details: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "clean_success",
        "attacked_success",
        "attack_success",
        "transition",
        "clean_file",
        "attacked_file",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(details)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compute episode-conditioned ASR by pairing clean and attacked "
            "VLN JSON records using episode ID."
        )
    )
    parser.add_argument("--clean-dir", type=Path, required=True)
    parser.add_argument("--attack-dir", type=Path, required=True)
    parser.add_argument(
        "--pattern",
        default="*.json*",
        help="Recursive filename pattern (default: *.json*, covering JSON/JSONL)",
    )
    parser.add_argument("--id-field", default="id")
    parser.add_argument("--success-field", default="success")
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Compute on the ID intersection even when the two sets differ",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=Path("navid2seq_asr_summary.json"),
    )
    parser.add_argument(
        "--details-csv",
        type=Path,
        default=Path("navid2seq_asr_details.csv"),
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        clean, clean_files, clean_duplicates = load_directory(
            args.clean_dir,
            pattern=args.pattern,
            id_field=args.id_field,
            success_field=args.success_field,
        )
        attacked, attack_files, attack_duplicates = load_directory(
            args.attack_dir,
            pattern=args.pattern,
            id_field=args.id_field,
            success_field=args.success_field,
        )
        summary, details = compute_asr(
            clean, attacked, allow_missing=args.allow_missing
        )
    except (FileNotFoundError, ValueError, ZeroDivisionError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2

    summary.update(
        {
            "clean_directory": str(args.clean_dir.resolve()),
            "attack_directory": str(args.attack_dir.resolve()),
            "clean_json_files": clean_files,
            "attack_json_files": attack_files,
            "clean_unique_ids": len(clean),
            "attack_unique_ids": len(attacked),
            "clean_duplicate_records": clean_duplicates,
            "attack_duplicate_records": attack_duplicates,
        }
    )

    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_details_csv(args.details_csv, details)

    print("Episode-conditioned ASR")
    print(f"  Matched episodes:       {summary['matched_episodes']}")
    print(f"  Clean successes:        {summary['clean_success_episodes']}")
    print(f"  Attack successes:       {summary['attack_success_episodes']}")
    print(f"  Clean SR:               {summary['clean_sr_percent']:.2f}%")
    print(f"  Attacked SR:            {summary['attacked_sr_percent']:.2f}%")
    print(f"  ASR:                    {summary['asr_percent']:.2f}%")
    low, high = summary["asr_95ci_percent"]
    print(f"  ASR 95% Wilson CI:      [{low:.2f}%, {high:.2f}%]")
    print(f"  Missing in attack:      {summary['missing_in_attack']}")
    print(f"  Missing in clean:       {summary['missing_in_clean']}")
    print(f"  Summary JSON:           {args.summary_json}")
    print(f"  Per-episode details:    {args.details_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
