# ART-VLN | Offline evaluation utilities

This is the results-analysis portion of the ART-VLN project. It does not train a model, generate textures, control hardware, or reproduce the entire paper. Python 3.10+; no external packages required.

## Quick start

Run from the repository root:

```sh
python scripts/compare_runs.py examples/clean examples/comparison
python scripts/calculate_asr.py --clean-dir examples/clean --attack-dir examples/comparison --pattern "stats_*.json" --summary-json outputs/summary.json --details-csv outputs/episodes.csv
```

The two synthetic episodes yield 50% paired ASR, 100% clean SR and 50% comparison SR. They are not paper data.

## Applying this to completed runs

Use one model, condition and split per input directory. Each stats file represents one episode. The server scripts use id, success, spl, oracle_success, distance_to_goal and path_length. The comparison utility also summarizes optional episode-level action statistics, reporting the observation count for each metric. Missing fields are not imputed. Rates in its JSON are fractions; multiply by 100 for percentage displays. Distances retain the units of the logs. An episode-level mean is not a globally step-weighted statistic.

For same-model and transfer experiments, ASR is the fraction of matched **clean-success** episodes that fail in the comparison run. Do not derive it by subtracting SR values. Both tools require matching ID sets by default. For an explicitly intersection-based audit, compare_runs accepts --intersection and calculate_asr accepts --allow-missing. Report coverage alongside the result. Equal IDs alone do not verify seeds or checkpoints.

For ablations, compare full and ablated runs with the same policy, episode set and observation condition. The output labels first and second follow the argument order; the script does not infer which run is full. Physical demonstrations are qualitative and are not pooled into the digital metrics.

## Provenance and limits

- scripts/calculate_asr.py: existing manuscript-project utility from vln_texture_paper/tools. Its per-episode CSV and summary can contain local paths. Do not publish generated outputs without reviewing them.
- scripts/compare_runs.py: portable adaptation of the server's calculate_metrics.py aggregation routine. The loader, explicit CLI and validation are release changes. The action field names were checked against calc_cma_lact_pair_v2_metrics.py. Not the original experiment runner.
- archive/asr_counts.json: selected aggregate fields from five pre-existing server summaries for transfers to NaVid (including same-model). Labels are preserved. These are historical checks, not the final 16-pair matrix. Raw episode logs, IDs, weights and datasets are not redistributed here.
- An older chart script uses hard-coded numbers and the previous method name. It is excluded pending reconciliation with the final manuscript.
- No repository-wide license is inferred from upstream code. Confirm authorship and permissions for redistributed utilities and choose the appropriate license before publication.
