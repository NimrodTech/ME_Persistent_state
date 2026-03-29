#!/usr/bin/env python
"""Evaluate regenerated paper-style real-time betas against the paper's retrieval setup.

Example usage, paper-style betas:
    python run_mindeye_paper_realtime_eval.py ^
      --checkpoint last.pth ^
      --data-root 3t/data ^
      --test-session ses-03 ^
      --beta-dir outputs/paper_realtime_betas_fallback ^
      --variants fast slow end_of_run ^
      --query-zscore-mode cumulative ^
      --brain-batch-size 8 ^
      --image-batch-size 2 ^
      --device cpu ^
      --open-clip-cache rt_all_data/open_clip_cache ^
      --image-bank-cache-dir outputs/mindeye_full_bank_retrieval ^
      --output-dir outputs/mindeye_paper_realtime_eval_lastpth_fallback

Example usage, persistent-state betas:
    python run_mindeye_paper_realtime_eval.py ^
      --checkpoint last.pth ^
      --data-root 3t/data ^
      --test-session ses-03 ^
      --beta-dir outputs/paper_realtime_betas_persistent_state ^
      --variants fast slow end_of_run ^
      --query-zscore-mode cumulative ^
      --brain-batch-size 8 ^
      --image-batch-size 2 ^
      --device cpu ^
      --open-clip-cache rt_all_data/open_clip_cache ^
      --image-bank-cache-dir outputs/mindeye_full_bank_retrieval ^
      --output-dir outputs/mindeye_paper_realtime_eval_persistent_state_manual
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import run_mindeye_full_bank_retrieval as full_bank
import run_mindeye_offline_retrieval as offline


PAPER_TOP1_REFERENCE = {
    "fast": {"image_top1": 0.36, "brain_top1": 0.40},
    "slow": {"image_top1": 0.58, "brain_top1": 0.58},
    "end_of_run": {"image_top1": 0.66, "brain_top1": 0.62},
}


def parse_args() -> argparse.Namespace:
    """Parse CLI options for the paper-style retrieval evaluator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("3t/data/model/sub-005_ses-01_task-C_bs24_MST_rishab_repeats_3split_0_avgrepeats_finalmask.pth"),
    )
    parser.add_argument("--data-root", type=Path, default=Path("3t/data"))
    parser.add_argument("--test-session", default="ses-03")
    parser.add_argument(
        "--beta-dir",
        type=Path,
        default=Path("outputs/paper_realtime_betas"),
    )
    parser.add_argument(
        "--override-beta-dir",
        type=Path,
        default=None,
        help="Optional directory with replacement betas/metadata keyed by session_nonblank_index.",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["fast", "slow", "end_of_run"],
        choices=sorted(
            set(PAPER_TOP1_REFERENCE.keys())
            | {"end_of_60s", "end_of_120s", "end_of_180s", "end_of_240s"}
        ),
    )
    # Legacy non-current variants intentionally hidden from the current CLI:
    # "end_of_session", "end_of_300s"
    parser.add_argument(
        "--query-zscore-mode",
        choices=("cumulative", "session", "none"),
        default="cumulative",
    )
    parser.add_argument("--brain-batch-size", type=int, default=8)
    parser.add_argument("--image-batch-size", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--open-clip-cache", type=Path, default=Path("rt_all_data/open_clip_cache"))
    parser.add_argument(
        "--image-bank-cache-dir",
        type=Path,
        default=Path("outputs/mindeye_full_bank_retrieval"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/mindeye_paper_realtime_eval"),
    )
    return parser.parse_args()


def load_nonblank_names(events_dir: Path, session: str, run_count: int = 11) -> List[str]:
    """Return the full session-ordered nonblank image stream for one session."""
    names: List[str] = []
    for run in range(1, run_count + 1):
        path = events_dir / f"sub-005_{session}_task-C_run-{run:02d}_events.tsv"
        with path.open("r", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                image_name = (row.get("image_name") or "").strip()
                if not image_name or image_name == "blank.jpg":
                    continue
                names.append(image_name)
    return names


def select_special515_first_presentations(trial_names: Sequence[str]) -> Tuple[List[int], List[str]]:
    """Select the first presentation of each held-out special515 image in session order."""
    first_indices: List[int] = []
    first_names: List[str] = []
    seen: set[str] = set()
    for idx, name in enumerate(trial_names):
        if "special515/" not in name:
            continue
        if name in seen:
            continue
        seen.add(name)
        first_indices.append(idx)
        first_names.append(name)
    return first_indices, first_names


def load_variant_outputs(beta_dir: Path, session: str, variant: str) -> Tuple[np.ndarray, pd.DataFrame]:
    """Load one generated beta matrix and its metadata table from disk."""
    betas = np.load(beta_dir / f"{session}_{variant}_betas.npy").astype(np.float32, copy=False)
    metadata = pd.read_csv(beta_dir / f"{session}_{variant}_metadata.csv")
    return betas, metadata


def merge_variant_outputs(
    base_betas: np.ndarray,
    base_metadata: pd.DataFrame,
    override_betas: np.ndarray,
    override_metadata: pd.DataFrame,
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Replace baseline rows with override rows keyed by session_nonblank_index."""
    merged: Dict[int, Tuple[np.ndarray, Dict[str, object]]] = {}

    base_metadata = base_metadata.reset_index(drop=True).copy()
    override_metadata = override_metadata.reset_index(drop=True).copy()

    for idx, row in base_metadata.iterrows():
        merged[int(row["session_nonblank_index"])] = (base_betas[idx], row.to_dict())

    for idx, row in override_metadata.iterrows():
        merged[int(row["session_nonblank_index"])] = (override_betas[idx], row.to_dict())

    ordered_indices = sorted(merged.keys())
    merged_betas = np.stack([merged[idx][0] for idx in ordered_indices], axis=0).astype(np.float32, copy=False)
    merged_metadata = pd.DataFrame([merged[idx][1] for idx in ordered_indices]).reset_index(drop=True)
    return merged_betas, merged_metadata


def cumulative_zscore(betas: np.ndarray) -> np.ndarray:
    """Apply causal cumulative z-scoring so each row only sees prior rows and itself."""
    cumsum = np.cumsum(betas, axis=0, dtype=np.float64)
    cumsum_sq = np.cumsum(np.square(betas, dtype=np.float64), axis=0, dtype=np.float64)
    counts = np.arange(1, betas.shape[0] + 1, dtype=np.float64)[:, None]
    means = cumsum / counts
    variances = np.maximum(cumsum_sq / counts - np.square(means), 0.0)
    stds = np.sqrt(variances) + 1e-6
    return ((betas - means) / stds).astype(np.float32, copy=False)


def zscore_queries(betas: np.ndarray, mode: str) -> np.ndarray:
    """Dispatch between causal, sessionwise, or no z-scoring for query betas."""
    if mode == "none":
        return betas
    if mode == "session":
        mean = betas.mean(axis=0, dtype=np.float64)
        std = betas.std(axis=0, dtype=np.float64)
        return ((betas - mean) / (std + 1e-6)).astype(np.float32, copy=False)
    return cumulative_zscore(betas)


def subset_bank(bank_names: Sequence[str], bank_tokens: torch.Tensor, target_names: Sequence[str]) -> torch.Tensor:
    """Extract a bank subset in a requested name order."""
    name_to_index = {name: idx for idx, name in enumerate(bank_names)}
    indices = torch.tensor([name_to_index[name] for name in target_names], dtype=torch.long)
    return bank_tokens[indices]


def infer_queries(
    model: offline.MindEyeRetrieval,
    betas: torch.Tensor,
    batch_size: int,
    device: torch.device,
    progress_label: str | None = None,
) -> torch.Tensor:
    """Encode brain betas into the retrieval embedding space in batches."""
    outputs: List[torch.Tensor] = []
    total = betas.shape[0]
    with torch.no_grad():
        for start in range(0, betas.shape[0], batch_size):
            stop = min(start + batch_size, betas.shape[0])
            batch = betas[start:stop].to(device=device, dtype=torch.float32).unsqueeze(1)
            outputs.append(model(batch).cpu())
            if progress_label is not None:
                pct = 100.0 * stop / max(total, 1)
                print(f"[{progress_label}] encoded {stop}/{total} queries ({pct:.1f}%)")
    return torch.cat(outputs, dim=0)


def normalize_flat(x: torch.Tensor) -> torch.Tensor:
    """Flatten token embeddings then L2-normalize for cosine retrieval."""
    return nn.functional.normalize(x.flatten(1), dim=-1)


def build_metrics(similarity: torch.Tensor, labels: torch.Tensor) -> Dict[str, float]:
    """Compute top-k and rank-based retrieval metrics from a similarity matrix."""
    metrics = {
        "top1": offline.labeled_topk(similarity, labels, 1),
        "top5": offline.labeled_topk(similarity, labels, 5),
        "top10": offline.labeled_topk(similarity, labels, 10),
    }
    metrics.update(offline.labeled_rank_metrics(similarity, labels))
    return metrics


def evaluate_variant(
    args: argparse.Namespace,
    variant: str,
    bank_names: Sequence[str],
    bank_tokens: torch.Tensor,
    device: torch.device,
) -> Dict[str, object]:
    """Evaluate one beta variant against the 50 held-out first-presentation special515 images."""
    all_trial_names = load_nonblank_names(args.data_root / "events", args.test_session)
    first_indices, first_names = select_special515_first_presentations(all_trial_names)
    if len(first_names) != 50:
        raise ValueError(f"Expected 50 first-presentation special515 images, found {len(first_names)}")

    betas, metadata = load_variant_outputs(args.beta_dir, args.test_session, variant)
    if args.override_beta_dir is not None:
        override_betas, override_metadata = load_variant_outputs(args.override_beta_dir, args.test_session, variant)
        betas, metadata = merge_variant_outputs(betas, metadata, override_betas, override_metadata)
    z_betas = zscore_queries(betas, args.query_zscore_mode)
    metadata = metadata.reset_index(drop=True)
    metadata["beta_index"] = np.arange(len(metadata))

    available = metadata[metadata["session_nonblank_index"].isin(first_indices)].copy()
    target_order = {session_idx: pos for pos, session_idx in enumerate(first_indices)}
    available["target_position"] = available["session_nonblank_index"].map(target_order)
    available = available.sort_values("target_position").reset_index(drop=True)

    available_session_indices = set(int(value) for value in available["session_nonblank_index"])
    missing_session_indices = [idx for idx in first_indices if idx not in available_session_indices]
    missing_names = [all_trial_names[idx] for idx in missing_session_indices]

    if available.empty:
        raise RuntimeError(f"No held-out special515 first presentations survived in variant {variant}")

    available_names = [first_names[pos] for pos in available["target_position"].tolist()]
    query_betas = torch.from_numpy(z_betas[available["beta_index"].to_numpy(dtype=int)])
    model = offline.build_model(args.checkpoint, num_voxels=query_betas.shape[1], device=device)
    brain_queries = infer_queries(
        model,
        query_betas,
        batch_size=args.brain_batch_size,
        device=device,
        progress_label=f"{variant} evaluation",
    )

    full_image_bank = subset_bank(bank_names, bank_tokens.to(torch.float32), first_names)
    available_image_bank = subset_bank(bank_names, bank_tokens.to(torch.float32), available_names)
    brain_flat = normalize_flat(brain_queries)
    image_flat = normalize_flat(full_image_bank)
    available_image_flat = normalize_flat(available_image_bank)

    label_positions = torch.tensor(available["target_position"].to_numpy(dtype=np.int64), dtype=torch.long)
    image_similarity = brain_flat @ image_flat.T
    brain_similarity = available_image_flat @ brain_flat.T
    brain_labels = torch.arange(len(available_names), dtype=torch.long)

    image_metrics = build_metrics(image_similarity, label_positions)
    brain_metrics = build_metrics(brain_similarity, brain_labels)

    reference = PAPER_TOP1_REFERENCE.get(variant)
    result = {
        "variant": variant,
        "query_zscore_mode": args.query_zscore_mode,
        "candidate_bank_size": len(first_names),
        "brain_candidate_bank_size": len(available_names),
        "available_query_count": int(len(available)),
        "missing_query_count": int(len(missing_names)),
        "missing_query_names": missing_names,
        "image_retrieval": image_metrics,
        "brain_retrieval": brain_metrics,
        "paper_reference_top1": reference,
        "paper_delta_top1": None
        if reference is None
        else {
            "image_top1": image_metrics["top1"] - reference["image_top1"],
            "brain_top1": brain_metrics["top1"] - reference["brain_top1"],
        },
        "available_query_names": available_names,
    }
    return result


def main() -> None:
    """Load the image bank, evaluate each requested variant, and write a summary JSON."""
    args = parse_args()
    if args.device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device {args.device}, but CUDA is not available")
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    bank_names, bank_tokens = full_bank.build_or_load_image_bank(
        data_root=args.data_root,
        session=args.test_session,
        cache_dir=args.open_clip_cache,
        output_dir=args.image_bank_cache_dir,
        batch_size=args.image_batch_size,
        refresh=False,
    )

    results = []
    for variant in args.variants:
        result = evaluate_variant(args, variant, bank_names, bank_tokens, device)
        results.append(result)
        print(
            json.dumps(
                {
                    "variant": variant,
                    "image_top1": result["image_retrieval"]["top1"],
                    "brain_top1": result["brain_retrieval"]["top1"],
                    "available_queries": result["available_query_count"],
                    "missing_queries": result["missing_query_count"],
                }
            )
        )

    summary = {
        "checkpoint": str(args.checkpoint),
        "beta_dir": str(args.beta_dir),
        "override_beta_dir": None if args.override_beta_dir is None else str(args.override_beta_dir),
        "test_session": args.test_session,
        "query_zscore_mode": args.query_zscore_mode,
        "paper_reference_top1": PAPER_TOP1_REFERENCE,
        "results": results,
    }
    summary_path = args.output_dir / f"{args.checkpoint.stem}_{args.test_session}_paper_realtime_eval.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote summary to {summary_path}")


if __name__ == "__main__":
    main()
