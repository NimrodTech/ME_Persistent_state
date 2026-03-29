#!/usr/bin/env python
"""Generate and compare paper-style stacked variants against baseline and paper.

This is a wrapper/orchestration script. It does not implement the GLM fitting
or retrieval model itself. Instead it triggers the core code paths below:

- beta generation:
  `regenerate_paper_realtime_betas.regenerate_variant_stacked(...)`
- image-bank setup:
  `stacked_delay_sweep_utils.build_session_bank(...)`
  which calls `run_mindeye_full_bank_retrieval.build_or_load_image_bank(...)`
- retrieval evaluation:
  `stacked_delay_sweep_utils.evaluate_paper_style_from_arrays(...)`
  which uses the model/metric helpers from `run_mindeye_offline_retrieval.py`

By default this uses the targeted held-out workflow:
- generate stacked betas only for the ses-03 first-presentation special515 queries
- merge those stacked overrides into the existing baseline beta stream
- preserve cumulative z-scoring on the full ordered session stream during evaluation

Example usage, targeted persistent-state comparison:
    python run_paper_stacked_variant_comparison.py ^
      --checkpoint last.pth ^
      --baseline-beta-dir outputs/paper_realtime_betas_fallback ^
      --variants fast slow end_of_run ^
      --stack-mode persistent_state ^
      --stacked-output-dir outputs/paper_realtime_betas_persistent_state ^
      --comparison-output-dir outputs/mindeye_paper_realtime_eval_persistent_state ^
      --plot-path outputs/mindeye_plots/paper_persistent_state_variant_comparison.png

Example usage, full-session persistent-state comparison:
    python run_paper_stacked_variant_comparison.py ^
      --checkpoint last.pth ^
      --baseline-beta-dir outputs/paper_realtime_betas_fallback ^
      --variants fast slow end_of_run ^
      --target-mode full_session ^
      --stack-mode persistent_state
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

import regenerate_paper_realtime_betas as regen
import run_mindeye_paper_realtime_eval as paper_eval
from stacked_delay_sweep_utils import (
    build_session_bank,
    evaluate_paper_style_from_arrays,
    prepare_generation_context,
)


VARIANT_ORDER = ["fast", "slow", "end_of_run"]
ALL_VARIANTS = sorted(regen.VARIANT_DELAYS.keys())


def format_variant_label(variant: str) -> str:
    """Convert internal variant ids into shorter plot/table labels."""
    if variant == "end_of_run":
        return "End of Run"
    if variant == "end_of_session":
        return "End of Session"
    if variant.startswith("end_of_") and variant.endswith("s"):
        return f"End {variant[len('end_of_'):]}"
    return variant.replace("_", " ").title()


def parse_args() -> argparse.Namespace:
    """Parse CLI options for the stacked-vs-baseline comparison workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("3t/data/model/sub-005_ses-01_task-C_bs24_MST_rishab_repeats_3split_0_avgrepeats_finalmask.pth"),
    )
    parser.add_argument("--data-root", type=Path, default=Path("3t/data"))
    parser.add_argument("--test-session", default="ses-03")
    parser.add_argument(
        "--baseline-beta-dir",
        type=Path,
        default=Path("outputs/paper_realtime_betas"),
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=VARIANT_ORDER,
        choices=ALL_VARIANTS,
    )
    parser.add_argument(
        "--target-mode",
        choices=("special515_first_only", "full_session"),
        default="special515_first_only",
        help="special515_first_only is the fast targeted path; full_session regenerates all trials.",
    )
    parser.add_argument(
        "--stack-mode",
        choices=("persistent_state",),
        default="persistent_state",
        help="persistent_state keeps the continuous-session GLM but clamps any overshooting trigger to the source run end.",
    )
    # Legacy comparison modes intentionally hidden from the current CLI:
    # ("boundary_only", "full_session")
    parser.add_argument(
        "--query-zscore-mode",
        choices=("cumulative", "session", "none"),
        default="cumulative",
    )
    parser.add_argument("--brain-batch-size", type=int, default=8)
    parser.add_argument("--image-batch-size", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--open-clip-cache", type=Path, default=Path("rt_all_data/open_clip_cache"))
    parser.add_argument("--image-bank-cache-dir", type=Path, default=Path("outputs/mindeye_full_bank_retrieval"))
    parser.add_argument("--refresh-image-bank", action="store_true")
    parser.add_argument(
        "--stacked-output-dir",
        type=Path,
        default=Path("outputs/paper_realtime_betas_stacked_variants"),
    )
    parser.add_argument(
        "--comparison-output-dir",
        type=Path,
        default=Path("outputs/mindeye_paper_realtime_eval_stacked_variants"),
    )
    parser.add_argument(
        "--plot-path",
        type=Path,
        default=Path("outputs/mindeye_plots/paper_stacked_variant_comparison.png"),
    )
    return parser.parse_args()


def load_baseline_variant(beta_dir: Path, session: str, variant: str) -> Tuple[np.ndarray, object]:
    """Load one baseline beta matrix and metadata table from disk."""
    betas, metadata = paper_eval.load_variant_outputs(beta_dir, session, variant)
    return betas, metadata


def generate_stacked_variant(
    context,
    variant: str,
    target_mode: str,
    output_dir: Path,
    n_jobs: int,
    stack_mode: str,
) -> Tuple[np.ndarray, object, Dict[str, object]]:
    """Generate one stacked variant and persist its betas, metadata, and summary."""
    target_indices = (
        context.target_special515_first_indices if target_mode == "special515_first_only" else None
    )
    delay_seconds = regen.VARIANT_DELAYS[variant]
    target_note = "target-only" if target_mode == "special515_first_only" else "full-session"
    print(f"[{variant}] Generating stacked {target_note} betas with stack_mode={stack_mode}...")
    started = time.perf_counter()
    betas, metadata, summary = regen.regenerate_variant_stacked(
        session_paths=context.session_paths,
        data_root=context.data_root,
        selected_mask_img=context.selected_mask_img,
        session=context.session,
        variant=variant,
        delay_seconds=delay_seconds,
        n_jobs=n_jobs,
        target_session_indices=target_indices,
        stack_mode=stack_mode,
    )
    summary = regen.write_generated_outputs(
        output_dir=output_dir,
        session=context.session,
        label=variant,
        betas=betas,
        metadata=metadata,
        summary=summary,
    )
    elapsed = time.perf_counter() - started
    print(
        f"[{variant}] Generated {summary['generated_beta_count']} stacked betas in {elapsed / 60.0:.1f} min "
        f"(mode={summary.get('stack_mode', 'full_session')}, clipped={summary['clipped_nonblank_trials']}, "
        f"cross-run={summary.get('cross_run_trigger_count', 0)})"
    )
    return betas, metadata, summary


def evaluate_variant_pair(
    args: argparse.Namespace,
    bank_names,
    bank_tokens,
    device: torch.device,
    variant: str,
    baseline_betas: np.ndarray,
    baseline_metadata,
    stacked_betas: np.ndarray,
    stacked_metadata,
    stacked_summary: Dict[str, object],
) -> Dict[str, object]:
    """Evaluate baseline and stacked outputs under the same paper-style retrieval setup."""
    print(f"[{variant}] Evaluating baseline paper-style retrieval...")
    baseline_eval = evaluate_paper_style_from_arrays(
        checkpoint=args.checkpoint,
        data_root=args.data_root,
        test_session=args.test_session,
        betas=baseline_betas,
        metadata=baseline_metadata,
        bank_names=bank_names,
        bank_tokens=bank_tokens,
        query_zscore_mode=args.query_zscore_mode,
        brain_batch_size=args.brain_batch_size,
        device=device,
    )

    if args.target_mode == "special515_first_only":
        print(f"[{variant}] Merging stacked target-only overrides into baseline stream before cumulative z-scoring...")
        merged_betas, merged_metadata = paper_eval.merge_variant_outputs(
            baseline_betas,
            baseline_metadata,
            stacked_betas,
            stacked_metadata,
        )
        eval_betas = merged_betas
        eval_metadata = merged_metadata
    else:
        print(f"[{variant}] Using full stacked session betas directly for evaluation...")
        eval_betas = stacked_betas
        eval_metadata = stacked_metadata

    print(f"[{variant}] Evaluating stacked paper-style retrieval...")
    stacked_eval = evaluate_paper_style_from_arrays(
        checkpoint=args.checkpoint,
        data_root=args.data_root,
        test_session=args.test_session,
        betas=eval_betas,
        metadata=eval_metadata,
        bank_names=bank_names,
        bank_tokens=bank_tokens,
        query_zscore_mode=args.query_zscore_mode,
        brain_batch_size=args.brain_batch_size,
        device=device,
    )

    paper_reference = paper_eval.PAPER_TOP1_REFERENCE.get(variant)
    result = {
        "variant": variant,
        "target_mode": args.target_mode,
        "query_zscore_mode": args.query_zscore_mode,
        "paper_reference_top1": paper_reference,
        "baseline": {
            "available_query_count": baseline_eval["available_query_count"],
            "missing_query_count": baseline_eval["missing_query_count"],
            "image_top1": baseline_eval["image_retrieval"]["top1"],
            "brain_top1": baseline_eval["brain_retrieval"]["top1"],
        },
        "stacked": {
            "available_query_count": stacked_eval["available_query_count"],
            "missing_query_count": stacked_eval["missing_query_count"],
            "image_top1": stacked_eval["image_retrieval"]["top1"],
            "brain_top1": stacked_eval["brain_retrieval"]["top1"],
        },
        "stacked_generation": {
            "generated_beta_count": stacked_summary["generated_beta_count"],
            "clipped_nonblank_trials": stacked_summary["clipped_nonblank_trials"],
            "cross_run_trigger_count": stacked_summary.get("cross_run_trigger_count", 0),
            "stack_across_runs": stacked_summary.get("stack_across_runs", True),
            "stack_mode": stacked_summary.get("stack_mode", "full_session"),
            "target_special515_first_only": stacked_summary.get("target_special515_first_only", False),
            "beta_path": stacked_summary["beta_path"],
            "metadata_path": stacked_summary["metadata_path"],
        },
        "stacked_minus_baseline_top1": {
            "image_top1": stacked_eval["image_retrieval"]["top1"] - baseline_eval["image_retrieval"]["top1"],
            "brain_top1": stacked_eval["brain_retrieval"]["top1"] - baseline_eval["brain_retrieval"]["top1"],
        },
        "stacked_minus_paper_top1": None
        if paper_reference is None
        else {
            "image_top1": stacked_eval["image_retrieval"]["top1"] - paper_reference["image_top1"],
            "brain_top1": stacked_eval["brain_retrieval"]["top1"] - paper_reference["brain_top1"],
        },
    }
    print(
        f"[{variant}] Image top-1 baseline -> stacked: "
        f"{100.0 * result['baseline']['image_top1']:.1f}% -> {100.0 * result['stacked']['image_top1']:.1f}%"
    )
    print(
        f"[{variant}] Brain top-1 baseline -> stacked: "
        f"{100.0 * result['baseline']['brain_top1']:.1f}% -> {100.0 * result['stacked']['brain_top1']:.1f}%"
    )
    return result


def write_csv(path: Path, results: List[Dict[str, object]]) -> None:
    """Write the comparison summary in a flat CSV form for downstream analysis."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "variant",
        "target_mode",
        "paper_image_top1",
        "paper_brain_top1",
        "baseline_available_query_count",
        "baseline_missing_query_count",
        "baseline_image_top1",
        "baseline_brain_top1",
        "stacked_available_query_count",
        "stacked_missing_query_count",
        "stacked_image_top1",
        "stacked_brain_top1",
        "stacked_generated_beta_count",
        "stacked_clipped_nonblank_trials",
        "stacked_cross_run_trigger_count",
        "stacked_minus_baseline_image_top1",
        "stacked_minus_baseline_brain_top1",
        "stacked_minus_paper_image_top1",
        "stacked_minus_paper_brain_top1",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "variant": result["variant"],
                    "target_mode": result["target_mode"],
                    "paper_image_top1": ""
                    if result["paper_reference_top1"] is None
                    else result["paper_reference_top1"]["image_top1"],
                    "paper_brain_top1": ""
                    if result["paper_reference_top1"] is None
                    else result["paper_reference_top1"]["brain_top1"],
                    "baseline_available_query_count": result["baseline"]["available_query_count"],
                    "baseline_missing_query_count": result["baseline"]["missing_query_count"],
                    "baseline_image_top1": result["baseline"]["image_top1"],
                    "baseline_brain_top1": result["baseline"]["brain_top1"],
                    "stacked_available_query_count": result["stacked"]["available_query_count"],
                    "stacked_missing_query_count": result["stacked"]["missing_query_count"],
                    "stacked_image_top1": result["stacked"]["image_top1"],
                    "stacked_brain_top1": result["stacked"]["brain_top1"],
                    "stacked_generated_beta_count": result["stacked_generation"]["generated_beta_count"],
                    "stacked_clipped_nonblank_trials": result["stacked_generation"]["clipped_nonblank_trials"],
                    "stacked_cross_run_trigger_count": result["stacked_generation"]["cross_run_trigger_count"],
                    "stacked_minus_baseline_image_top1": result["stacked_minus_baseline_top1"]["image_top1"],
                    "stacked_minus_baseline_brain_top1": result["stacked_minus_baseline_top1"]["brain_top1"],
                    "stacked_minus_paper_image_top1": ""
                    if result["stacked_minus_paper_top1"] is None
                    else result["stacked_minus_paper_top1"]["image_top1"],
                    "stacked_minus_paper_brain_top1": ""
                    if result["stacked_minus_paper_top1"] is None
                    else result["stacked_minus_paper_top1"]["brain_top1"],
                }
            )


def plot_results(results: List[Dict[str, object]], output_path: Path) -> None:
    """Render the summary figure used for paper/baseline/stacked comparisons."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.5))
    variants = [result["variant"] for result in results]
    labels = [format_variant_label(v) for v in variants]
    x = np.arange(len(variants))
    width = 0.24

    paper_image = [
        float("nan") if result["paper_reference_top1"] is None else 100.0 * result["paper_reference_top1"]["image_top1"]
        for result in results
    ]
    baseline_image = [100.0 * result["baseline"]["image_top1"] for result in results]
    stacked_image = [100.0 * result["stacked"]["image_top1"] for result in results]
    paper_brain = [
        float("nan") if result["paper_reference_top1"] is None else 100.0 * result["paper_reference_top1"]["brain_top1"]
        for result in results
    ]
    baseline_brain = [100.0 * result["baseline"]["brain_top1"] for result in results]
    stacked_brain = [100.0 * result["stacked"]["brain_top1"] for result in results]
    baseline_queries = [float(result["baseline"]["available_query_count"]) for result in results]
    stacked_queries = [float(result["stacked"]["available_query_count"]) for result in results]

    panels = [
        ("Image Top-1 (%)", paper_image, baseline_image, stacked_image, (0, 75)),
        ("Brain Top-1 (%)", paper_brain, baseline_brain, stacked_brain, (0, 75)),
    ]
    for ax, (ylabel, paper_vals, baseline_vals, stacked_vals, ylim) in zip(axes[:2], panels):
        ax.bar(x - width, paper_vals, width=width, color="#274c77", label="Paper")
        ax.bar(x, baseline_vals, width=width, color="#6096ba", label="Baseline")
        ax.bar(x + width, stacked_vals, width=width, color="#d97d54", label="Stacked")
        for xpos, value in zip(x - width, paper_vals):
            if not np.isnan(value):
                ax.text(xpos, value + 1.0, f"{value:.0f}", ha="center", va="bottom", fontsize=9)
        for xpos, value in zip(x, baseline_vals):
            ax.text(xpos, value + 1.0, f"{value:.0f}", ha="center", va="bottom", fontsize=9)
        for xpos, value in zip(x + width, stacked_vals):
            ax.text(xpos, value + 1.0, f"{value:.0f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", alpha=0.25)

    axes[2].plot(x, baseline_queries, marker="o", linewidth=2.5, markersize=7, color="#6096ba", label="Baseline")
    axes[2].plot(x, stacked_queries, marker="o", linewidth=2.5, markersize=7, color="#d97d54", label="Stacked")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels)
    axes[2].set_ylabel("Available Queries")
    axes[2].set_ylim(0, max(max(baseline_queries), max(stacked_queries), 50) + 5)
    axes[2].grid(axis="y", alpha=0.25)
    for xpos, value in zip(x, baseline_queries):
        axes[2].text(xpos, value + 0.6, f"{int(value)}", ha="center", va="bottom", fontsize=9, color="#6096ba")
    for xpos, value in zip(x, stacked_queries):
        axes[2].text(xpos, value - 1.8, f"{int(value)}", ha="center", va="bottom", fontsize=9, color="#d97d54")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("Paper-Style Stacked Variant Comparison", fontsize=18, fontweight="bold", y=1.08)
    fig.text(
        0.5,
        1.01,
        "Paper vs baseline vs stacked for the requested variants. "
        "Target-only mode merges stacked overrides into the baseline stream before cumulative z-scoring.",
        ha="center",
        va="top",
        fontsize=10.5,
        color="#4f5d75",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Run the full stacked comparison workflow and write JSON/CSV/plot outputs."""
    args = parse_args()
    if args.device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device {args.device}, but CUDA is not available")
    device = torch.device(args.device)
    root = Path(__file__).resolve().parent
    context = prepare_generation_context(root=root, data_root=args.data_root, session=args.test_session)

    print("[Setup] Building/loading the shared image bank once...")
    bank_names, bank_tokens = build_session_bank(
        data_root=args.data_root,
        test_session=args.test_session,
        open_clip_cache=args.open_clip_cache,
        image_bank_cache_dir=args.image_bank_cache_dir,
        image_batch_size=args.image_batch_size,
        refresh=args.refresh_image_bank,
    )

    results: List[Dict[str, object]] = []
    started_at = time.perf_counter()
    args.stacked_output_dir.mkdir(parents=True, exist_ok=True)
    args.comparison_output_dir.mkdir(parents=True, exist_ok=True)

    for index, variant in enumerate(args.variants, start=1):
        print(f"\n=== Variant {index}/{len(args.variants)}: {variant} ===")
        baseline_betas, baseline_metadata = load_baseline_variant(
            args.baseline_beta_dir,
            args.test_session,
            variant,
        )
        print(
            f"[{variant}] Loaded baseline betas from {args.baseline_beta_dir} "
            f"({baseline_betas.shape[0]} trials, {baseline_betas.shape[1]} voxels)"
        )

        stacked_betas, stacked_metadata, stacked_summary = generate_stacked_variant(
            context=context,
            variant=variant,
            target_mode=args.target_mode,
            output_dir=args.stacked_output_dir,
            n_jobs=args.n_jobs,
            stack_mode=args.stack_mode,
        )

        result = evaluate_variant_pair(
            args=args,
            bank_names=bank_names,
            bank_tokens=bank_tokens,
            device=device,
            variant=variant,
            baseline_betas=baseline_betas,
            baseline_metadata=baseline_metadata,
            stacked_betas=stacked_betas,
            stacked_metadata=stacked_metadata,
            stacked_summary=stacked_summary,
        )
        results.append(result)

        elapsed = time.perf_counter() - started_at
        completed = index
        remaining = len(args.variants) - completed
        eta_seconds = (elapsed / completed) * remaining if completed else 0.0
        print(
            f"[{variant}] Finished. Elapsed: {elapsed / 60.0:.1f} min. "
            f"Approx. remaining time: {eta_seconds / 60.0:.1f} min."
        )

    summary = {
        "workflow": "paper_stacked_variant_comparison",
        "target_mode": args.target_mode,
        "stack_mode": args.stack_mode,
        "checkpoint": str(args.checkpoint),
        "data_root": str(args.data_root),
        "baseline_beta_dir": str(args.baseline_beta_dir),
        "stacked_output_dir": str(args.stacked_output_dir),
        "comparison_output_dir": str(args.comparison_output_dir),
        "query_zscore_mode": args.query_zscore_mode,
        "test_session": args.test_session,
        "variants": args.variants,
        "results": results,
    }
    summary_path = args.comparison_output_dir / (
        f"{args.checkpoint.stem}_{args.test_session}_paper_stacked_variant_comparison.json"
    )
    csv_path = args.comparison_output_dir / (
        f"{args.checkpoint.stem}_{args.test_session}_paper_stacked_variant_comparison.csv"
    )
    summary_path.write_text(json.dumps(summary, indent=2))
    write_csv(csv_path, results)
    plot_results(results, args.plot_path)

    print(f"\nWrote summary JSON to {summary_path}")
    print(f"Wrote summary CSV to {csv_path}")
    print(f"Wrote plot to {args.plot_path}")


if __name__ == "__main__":
    main()
