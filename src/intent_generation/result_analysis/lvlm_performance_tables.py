#!/usr/bin/env python3
"""Write one CSV per metric comparing LVLMs across prompting strategies.

Rows are LVLMs, sorted ascending by the Hierarchical Pose value of that
metric (rows without a pose value go last, in the order they were given).
Columns are Single, Hierarchical RGB and Hierarchical Pose, using the
supervised (fine-tuned) runs only. Zero-shot baselines are not included.

Epoch selection and metric reading are imported from
performance_comparison.py, so every value matches the bars in that script's
main figure for the same run dir and --epoch-selection-criteria:
  * metrics come from run_dir/metrics.jsonl, val.<metric>_best for pairwise
    metrics and val.intent_bleu / val.reasoning_bleu (corpus BLEU) as logged;
  * one epoch per run is chosen by --epoch-selection-criteria (default
    lowest_response_loss), with the same tie-breaking rules;
  * single runs are read without requiring gesture fields, RGB/pose runs with
    require_gesture=True, as in the figure.
Nothing is recomputed. A run that was not given, or whose metrics.jsonl does
not exist yet, is left blank. BLEURT CSVs are written only when at least one
selected epoch has a saved BLEURT value; other cells stay blank.

With no arguments, runs are read from the default layout under --source-dir
(default /data/quantization/zaima/aphasiabank/ckpts/runs):
  single_<m>, hierarchical_rgb_<m>, hierarchical_pose_<m>
for m in qwen2.5 (Qwen2.5-VL-7B), qwen3 (Qwen3-VL-8B), gemma (Gemma-4-12B-it)
and blip (InstructBLIP-Vicuna-7B). Missing folders leave blank cells.

To override, give runs per model and variant (single | rgb | pose), either with
repeated --run flags or a JSON file (these replace the defaults entirely):

  python result_analysis/lvlm_performance_tables.py \\
      --run Qwen2.5-VL-7B single runs/single \\
      --run Qwen2.5-VL-7B rgb runs/hierarchical_rgb_v2 \\
      --run Qwen2.5-VL-7B pose runs/hierarchical_pose \\
      --run Gemma-4-12B-it single runs/gemma_single

  python result_analysis/lvlm_performance_tables.py --runs-json lvlm_runs.json

where lvlm_runs.json looks like
  {"Qwen2.5-VL-7B": {"single": "runs/single", "rgb": "runs/hierarchical_rgb_v2",
                      "pose": "runs/hierarchical_pose"},
   "Gemma-4-12B-it": {"single": "runs/gemma_single"}}

Relative run paths resolve the same way as in performance_comparison.py.
Also writes selected_epochs.csv recording which epoch and log fed each cell.

gesture_outputs.csv: one file with four rows per LVLM: Output (gesture
meaning, gesture description) x Prompt setting (Hierarchical RGB, Hierarchical
Pose), and one column per metric (BERTScore, ROUGE-1/2/L, METEOR, BLEURT when
saved, BLEU). Values are the val.gesture_meaning_* / val.gesture_description_*
fields of the same selected epoch used for the per-metric CSVs. Rows keep the
model order, not a sort.
Note that performance_comparison.py's gesture-description figure uses a shared
last epoch instead; this table uses --epoch-selection-criteria for both rows.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from performance_comparison import (  # noqa: E402
    DEFAULT_EPOCH_SELECTION_CRITERIA,
    DEFAULT_SELECTION_METRIC,
    EPOCH_SELECTION_CRITERIA,
    GESTURE_LABELS,
    LABELS,
    LOSS_SELECTION_FIELDS,
    BLEURT_KEYS,
    EpochSummary,
    best_metrics_from_log,
    epoch_selection_note,
    metrics_log_file,
    resolve_from_project,
    resolve_selection_metric,
    select_supervised_epoch,
)

OUTPUT_DIR = Path(__file__).resolve().parent / 'lvlm_performance_tables'

# variant key -> (CSV column, require_gesture as used by performance_comparison)
VARIANTS = {
    'single': ('Single', False),
    'rgb': ('Hierarchical RGB', True),
    'pose': ('Hierarchical Pose', True),
}
VARIANT_ALIASES = {
    'single': 'single', 'single_prompt': 'single',
    'rgb': 'rgb', 'hierarchical_rgb': 'rgb', 'hierarchical-rgb': 'rgb',
    'pose': 'pose', 'hierarchical_pose': 'pose', 'hierarchical-pose': 'pose',
    'motion': 'pose',
}
DEFAULT_MODEL_ORDER = (
    'Qwen2.5-VL-7B', 'Qwen3-VL-8B', 'Gemma-4-12B-it', 'InstructBLIP-Vicuna-7B',
)
SORT_COLUMN = 'pose'
GESTURE_FIELDS = (
    ('gesture_meaning', 'gesture meaning'),
    ('gesture_description', 'gesture description'),
)
GESTURE_VARIANTS = ('rgb', 'pose')
GESTURE_METRICS = ('bertscore_f1', 'rouge1_f1', 'rouge2_f1', 'rougeL_f1', 'meteor', 'bleurt', 'bleu')

# Default run layout, used when neither --run nor --runs-json is given.
SOURCE_DIR = Path('/data/quantization/zaima/aphasiabank/ckpts/runs')
DEFAULT_RUN_SUFFIXES = {
    'Qwen2.5-VL-7B': 'qwen2.5',
    'Qwen3-VL-8B': 'qwen3',
    'Gemma-4-12B-it': 'gemma',
    'InstructBLIP-Vicuna-7B': 'blip',
}
DEFAULT_RUN_PREFIXES = {
    'single': 'single_',
    'rgb': 'hierarchical_rgb_',
    'pose': 'hierarchical_pose_',
}


def default_runs(source_dir: Path) -> dict[str, dict[str, Path]]:
    """{model: {variant: source_dir/<prefix><suffix>}} for the standard layout."""
    return {
        model: {variant: source_dir / f'{prefix}{suffix}'
                for variant, prefix in DEFAULT_RUN_PREFIXES.items()}
        for model, suffix in DEFAULT_RUN_SUFFIXES.items()
    }


def normalize_variant(name: str) -> str:
    key = name.strip().lower()
    if key not in VARIANT_ALIASES:
        raise ValueError(f'Unknown variant {name!r}; use single, rgb or pose')
    return VARIANT_ALIASES[key]


def collect_runs(args: argparse.Namespace) -> dict[str, dict[str, Path]]:
    """Return {model: {variant: run_dir}} preserving first-seen model order."""
    runs: dict[str, dict[str, Path]] = {}

    def add(model: str, variant: str, run_dir: str) -> None:
        model = model.strip()
        if not model:
            raise ValueError('Model name must not be empty')
        variant = normalize_variant(variant)
        slot = runs.setdefault(model, {})
        if variant in slot:
            raise ValueError(f'{model}: {variant} run given twice')
        slot[variant] = Path(run_dir)

    if args.runs_json is not None:
        data = json.loads(Path(args.runs_json).expanduser().read_text(encoding='utf-8'))
        if not isinstance(data, dict):
            raise ValueError(f'{args.runs_json}: expected {{model: {{variant: run_dir}}}}')
        for model, variants in data.items():
            if not isinstance(variants, dict):
                raise ValueError(f'{args.runs_json}: {model!r} must map variants to run dirs')
            for variant, run_dir in variants.items():
                if run_dir in (None, ''):
                    continue
                add(model, variant, run_dir)
    for model, variant, run_dir in args.run or ():
        add(model, variant, run_dir)
    if not runs:
        print(f'No --run/--runs-json given; using default layout under {args.source_dir}', flush=True)
        runs = default_runs(args.source_dir.expanduser())
    # Known models first in the project's usual order, then any others.
    known = [m for m in DEFAULT_MODEL_ORDER if m in runs]
    others = [m for m in runs if m not in DEFAULT_MODEL_ORDER]
    return {m: runs[m] for m in known + others}


def load_selected_epoch(run_dir: Path, *, require_gesture: bool, criteria: str,
                        selection_metric: str, allow_cohort_differences: bool
                        ) -> tuple[Path, EpochSummary] | None:
    """Select one supervised epoch exactly as performance_comparison.main() does."""
    resolved = resolve_from_project(run_dir)
    try:
        log_path = metrics_log_file(resolved)
    except FileNotFoundError as exc:
        print(f'  WARNING: {exc}; leaving this cell blank.', flush=True)
        return None
    _, epochs = best_metrics_from_log(
        log_path, selection_metric=selection_metric,
        allow_cohort_differences=allow_cohort_differences,
        require_gesture=require_gesture)
    chosen = select_supervised_epoch(
        epochs, criteria=criteria, selection_metric=selection_metric)
    return log_path, chosen


def sort_models(models: list[str], values: dict[str, dict[str, float | None]]) -> list[str]:
    """Ascending by pose value; models without one go last in given order."""
    with_pose = [m for m in models if values[m].get(SORT_COLUMN) is not None]
    without = [m for m in models if values[m].get(SORT_COLUMN) is None]
    with_pose.sort(key=lambda m: values[m][SORT_COLUMN])  # stable for ties
    return with_pose + without


def format_value(value: float | None, decimals: int | None) -> str:
    if value is None:
        return ''
    return repr(value) if decimals is None else f'{value:.{decimals}f}'


def write_gesture_table(out_dir: Path, models: list[str],
                        selected: dict[str, dict[str, tuple[Path, EpochSummary] | None]],
                        decimals: int | None) -> Path:
    """Per LVLM: each Output (meaning, description) x each hierarchical setting."""
    def item_metrics(model: str, variant: str) -> dict[str, float | None]:
        item = selected[model][variant]
        return item[1].metrics if item is not None else {}

    metrics = [m for m in GESTURE_METRICS
               if m != 'bleurt' or any(
                   item_metrics(model, variant).get(f'{field}_bleurt') is not None
                   for model in models for variant in GESTURE_VARIANTS
                   for field, _ in GESTURE_FIELDS)]
    headers = [GESTURE_LABELS[f'gesture_meaning_{m}'].removeprefix('Gesture meaning ')
               for m in metrics]
    path = out_dir / 'gesture_outputs.csv'
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['LVLM', 'Output', 'Prompt setting', *headers])
        for model in models:
            for field, label in GESTURE_FIELDS:
                for variant in GESTURE_VARIANTS:
                    values = item_metrics(model, variant)
                    writer.writerow([model, label, VARIANTS[variant][0],
                                     *(format_value(values.get(f'{field}_{m}'), decimals)
                                       for m in metrics)])
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', nargs=3, action='append', metavar=('MODEL', 'VARIANT', 'RUN_DIR'),
                        help='Supervised run dir for one model/variant (variant: single, rgb, pose). Repeatable.')
    parser.add_argument('--runs-json', type=Path,
                        help='JSON file {model: {single|rgb|pose: run_dir}}; combined with --run')
    parser.add_argument('--source-dir', type=Path, default=SOURCE_DIR,
                        help='Root of the default run layout (single_<m>, hierarchical_rgb_<m>, '
                             f'hierarchical_pose_<m>), used when no --run/--runs-json is given '
                             f'(default: {SOURCE_DIR})')
    parser.add_argument('--epoch-selection-criteria', choices=EPOCH_SELECTION_CRITERIA,
                        default=DEFAULT_EPOCH_SELECTION_CRITERIA,
                        help='Same meaning as in performance_comparison.py (default: lowest_response_loss)')
    parser.add_argument('--selection-metric',
                        choices=(*LOSS_SELECTION_FIELDS, 'sum', 'scaled_mean', *LABELS),
                        default=DEFAULT_SELECTION_METRIC,
                        help='Advanced override used only with --epoch-selection-criteria last, '
                             'as in performance_comparison.py')
    parser.add_argument('--allow-cohort-differences', action='store_true',
                        help='Permit different validation input counts (same as performance_comparison.py)')
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--decimals', type=int, default=4,
                        help='Decimal places in the CSVs (default 4; negative = full saved precision)')
    args = parser.parse_args()
    decimals = None if args.decimals < 0 else args.decimals

    criteria = args.epoch_selection_criteria
    selection_metric = resolve_selection_metric(criteria, args.selection_metric)
    runs = collect_runs(args)
    print('Reading saved metric values only (no recomputation).', flush=True)
    print(f'Epoch selection: {criteria} ({epoch_selection_note(criteria, selection_metric)})', flush=True)

    selected: dict[str, dict[str, tuple[Path, EpochSummary] | None]] = {}
    for model, variants in runs.items():
        selected[model] = {}
        for variant, (column, require_gesture) in VARIANTS.items():
            if variant not in variants:
                selected[model][variant] = None
                continue
            print(f'\n{model} / {column}: {variants[variant]}', flush=True)
            result = load_selected_epoch(
                variants[variant], require_gesture=require_gesture, criteria=criteria,
                selection_metric=selection_metric,
                allow_cohort_differences=args.allow_cohort_differences)
            selected[model][variant] = result
            if result is not None:
                print(f'  selected epoch={result[1].epoch:04d}', flush=True)
        counts = {item[1].sample_count for item in selected[model].values()
                  if item is not None and item[1].sample_count is not None}
        if len(counts) > 1 and not args.allow_cohort_differences:
            raise ValueError(f'{model}: selected runs have different validation input counts {sorted(counts)}. '
                             'Use matched data, or --allow-cohort-differences.')

    out_dir = args.output_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    models = list(runs)
    columns = [VARIANTS[v][0] for v in VARIANTS]
    written = []
    for key in LABELS:
        values = {
            model: {variant: (item[1].metrics.get(key) if item is not None else None)
                    for variant, item in selected[model].items()}
            for model in models
        }
        if key in BLEURT_KEYS and all(v is None for row in values.values() for v in row.values()):
            print(f'Skipping {key}.csv: no saved BLEURT values in any selected epoch.', flush=True)
            continue
        path = out_dir / f'{key}.csv'
        with path.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(['LVLM', *columns])
            for model in sort_models(models, values):
                writer.writerow([model, *(format_value(values[model][v], decimals) for v in VARIANTS)])
        written.append(path)

    written.append(write_gesture_table(out_dir, models, selected, decimals))

    epochs_path = out_dir / 'selected_epochs.csv'
    with epochs_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['LVLM', 'Variant', 'Epoch', 'Selection score', 'Validation inputs', 'Metrics log'])
        for model in models:
            for variant, (column, _) in VARIANTS.items():
                item = selected[model][variant]
                if item is None:
                    writer.writerow([model, column, '', '', '', ''])
                    continue
                log_path, summary = item
                writer.writerow([
                    model, column, summary.epoch,
                    '' if summary.selection_score is None else repr(summary.selection_score),
                    '' if summary.sample_count is None else summary.sample_count,
                    str(log_path),
                ])
    written.append(epochs_path)
    print('\nBLEU columns are the logged corpus BLEU (0-100) for trained runs, as in the figure.')
    for path in written:
        print(f'Saved {path}')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(f'Table export failed: {exc}') from exc
