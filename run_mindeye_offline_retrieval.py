#!/usr/bin/env python
"""Run retrieval-only MindEye inference on saved session betas.

This script avoids the real-time stack and diffusion decoder. It loads the
ridge/backbone weights from an existing MindEye checkpoint, applies them to
saved beta matrices, and evaluates cross-session matching on images shared
between session 1 and session 3.

Requires:
- a MindEye retrieval checkpoint, usually `last.pth`
- saved historical real-time beta matrices in `3t/data/real_time_betas`
- event files in `3t/data/events`

When imported by the paper-style and persistent-state evaluator, the main
reused pieces are the retrieval model classes, `build_model(...)`, and the
retrieval metric helpers. The standalone CLI path in this file is the older
historical saved-beta workflow.

Writes:
- standalone offline-retrieval summaries under
  `outputs/mindeye_offline_retrieval` by default
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
import torch.nn as nn


HIDDEN_DIM = 1024
N_BLOCKS = 4
SEQ_LEN = 1
CLIP_SEQ_DIM = 256
CLIP_EMB_DIM = 1664


class RidgeRegression(nn.Module):
    """Subject-specific linear projection from voxel space into the backbone hidden size."""
    def __init__(self, input_sizes: List[int], out_features: int, seq_len: int) -> None:
        super().__init__()
        self.linears = nn.ModuleList([nn.Linear(input_size, out_features) for input_size in input_sizes])
        self.seq_len = seq_len

    def forward(self, x: torch.Tensor, subj_idx: int) -> torch.Tensor:
        """Apply the subject-specific ridge layer independently across sequence positions."""
        return torch.cat(
            [self.linears[subj_idx](x[:, seq]).unsqueeze(1) for seq in range(self.seq_len)],
            dim=1,
        )


class BrainNetwork(nn.Module):
    """Minimal MindEye retrieval backbone that maps ridge features into CLIP token space."""
    def __init__(
        self,
        h: int = 4096,
        out_dim: int = 768,
        seq_len: int = 2,
        n_blocks: int = N_BLOCKS,
        drop: float = 0.15,
        clip_size: int = 768,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.clip_size = clip_size

        self.mixer_blocks1 = nn.ModuleList([self._mixer_block1(h, drop) for _ in range(n_blocks)])
        self.mixer_blocks2 = nn.ModuleList([self._mixer_block2(seq_len, drop) for _ in range(n_blocks)])
        self.backbone_linear = nn.Linear(h * seq_len, out_dim, bias=True)
        self.clip_proj = self._projector(clip_size, clip_size, h=clip_size)

    @staticmethod
    def _projector(in_dim: int, out_dim: int, h: int = 2048) -> nn.Sequential:
        """Build the MLP head used to project backbone outputs into CLIP space."""
        return nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.GELU(),
            nn.Linear(in_dim, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Linear(h, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Linear(h, out_dim),
        )

    @staticmethod
    def _mlp(in_dim: int, out_dim: int, drop: float) -> nn.Sequential:
        """Small feed-forward block reused inside the mixer-style backbone."""
        return nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(out_dim, out_dim),
        )

    def _mixer_block1(self, h: int, drop: float) -> nn.Sequential:
        """Token-wise mixer block applied before the sequence permutation."""
        return nn.Sequential(nn.LayerNorm(h), self._mlp(h, h, drop))

    def _mixer_block2(self, seq_len: int, drop: float) -> nn.Sequential:
        """Sequence-wise mixer block applied after permuting token and feature axes."""
        return nn.Sequential(nn.LayerNorm(seq_len), self._mlp(seq_len, seq_len, drop))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the retrieval backbone and return the CLIP-token prediction branch."""
        clip_tokens = torch.tensor([0.0], device=x.device, dtype=x.dtype)
        blurry_tokens = torch.tensor([[0.0], [0.0]], device=x.device, dtype=x.dtype)
        aux_tokens = torch.tensor([0.0], device=x.device, dtype=x.dtype)

        residual1 = x
        residual2 = x.permute(0, 2, 1)
        for block1, block2 in zip(self.mixer_blocks1, self.mixer_blocks2):
            x = block1(x) + residual1
            residual1 = x
            x = x.permute(0, 2, 1)

            x = block2(x) + residual2
            residual2 = x
            x = x.permute(0, 2, 1)

        x = x.reshape(x.size(0), -1)
        backbone = self.backbone_linear(x).reshape(len(x), -1, self.clip_size)
        clip_tokens = self.clip_proj(backbone)
        return backbone, clip_tokens, blurry_tokens + aux_tokens * 0


class MindEyeRetrieval(nn.Module):
    """Thin retrieval-only wrapper that mirrors the checkpoint structure used in MindEye."""
    def __init__(self, num_voxels: int) -> None:
        super().__init__()
        self.ridge = RidgeRegression([num_voxels], out_features=HIDDEN_DIM, seq_len=SEQ_LEN)
        self.backbone = BrainNetwork(
            h=HIDDEN_DIM,
            out_dim=CLIP_EMB_DIM * CLIP_SEQ_DIM,
            seq_len=SEQ_LEN,
            clip_size=CLIP_EMB_DIM,
        )

    def forward(self, betas: torch.Tensor) -> torch.Tensor:
        """Map input betas directly into CLIP-token predictions."""
        voxel_ridge = self.ridge(betas, 0)
        _, clip_voxels, _ = self.backbone(voxel_ridge)
        return clip_voxels


def parse_args() -> argparse.Namespace:
    """Parse CLI options for standalone offline retrieval evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("last.pth"))
    parser.add_argument("--data-root", type=Path, default=Path("3t/data"))
    parser.add_argument("--train-session", default="ses-01")
    parser.add_argument("--test-session", default="ses-03")
    parser.add_argument("--delay", type=int, default=0)
    parser.add_argument(
        "--zscore-mode",
        choices=("session", "train", "none"),
        default="session",
        help="How to standardize betas before inference.",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--save-shared-embeddings",
        action="store_true",
        help="Save averaged shared-image embeddings for both sessions.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/mindeye_offline_retrieval"),
    )
    return parser.parse_args()


def load_nonblank_image_names(events_dir: Path, session: str, run_count: int = 11) -> List[str]:
    """Return the session-ordered stream of all nonblank image names."""
    image_names: List[str] = []
    for run in range(1, run_count + 1):
        events_path = events_dir / f"sub-005_{session}_task-C_run-{run:02d}_events.tsv"
        with events_path.open("r", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                image_name = (row.get("image_name") or "").strip()
                if not image_name or "blank" in image_name.lower():
                    continue
                image_names.append(image_name)
    return image_names


def load_session_betas(data_root: Path, session: str, delay: int) -> np.ndarray:
    """Load one saved delay-specific beta matrix from the historical real-time outputs."""
    beta_path = data_root / "real_time_betas" / f"all_betas_{session}_all_runs_delay{delay}.npy"
    if not beta_path.exists():
        raise FileNotFoundError(f"Missing beta file: {beta_path}")
    betas = np.load(beta_path)
    if betas.ndim != 2:
        raise ValueError(f"Expected 2D beta array, got {betas.shape} from {beta_path}")
    return betas.astype(np.float32, copy=False)


def zscore_betas(
    train_betas: np.ndarray,
    test_betas: np.ndarray,
    mode: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Standardize train/test betas according to the requested normalization regime."""
    if mode == "none":
        mean = np.zeros(train_betas.shape[1], dtype=np.float32)
        std = np.ones(train_betas.shape[1], dtype=np.float32)
        return train_betas, test_betas, mean, std

    train_mean = train_betas.mean(axis=0, dtype=np.float64).astype(np.float32)
    train_std = train_betas.std(axis=0, dtype=np.float64).astype(np.float32)

    if mode == "train":
        return (
            (train_betas - train_mean) / (train_std + 1e-6),
            (test_betas - train_mean) / (train_std + 1e-6),
            train_mean,
            train_std,
        )

    test_mean = test_betas.mean(axis=0, dtype=np.float64).astype(np.float32)
    test_std = test_betas.std(axis=0, dtype=np.float64).astype(np.float32)
    return (
        (train_betas - train_mean) / (train_std + 1e-6),
        (test_betas - test_mean) / (test_std + 1e-6),
        train_mean,
        train_std,
    )


def build_model(checkpoint_path: Path, num_voxels: int, device: torch.device) -> MindEyeRetrieval:
    """Instantiate the retrieval model and load the compatible checkpoint weights."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["model_state_dict"]
    model = MindEyeRetrieval(num_voxels=num_voxels)
    model_state = model.state_dict()
    filtered_state = {key: value for key, value in state_dict.items() if key in model_state}
    missing, unexpected = model.load_state_dict(filtered_state, strict=False)
    if missing:
        raise RuntimeError(f"Missing model weights: {missing}")
    if unexpected:
        raise RuntimeError(f"Unexpected model weights: {unexpected}")
    del checkpoint
    model.to(device)
    model.eval()
    return model


def compute_shared_image_set(train_names: Iterable[str], test_names: Iterable[str]) -> List[str]:
    """Find the images that appear in both sessions for cross-session evaluation."""
    return sorted(set(train_names) & set(test_names))


def update_running_averages(
    accumulators: Dict[str, np.ndarray],
    counts: Dict[str, int],
    names: List[str],
    embeddings: torch.Tensor,
    allowed_images: set[str],
) -> None:
    """Accumulate predicted embeddings per image so repeats can be averaged at the end."""
    embeddings_np = embeddings.detach().cpu().numpy().astype(np.float32, copy=False)
    for name, embedding in zip(names, embeddings_np):
        if name not in allowed_images:
            continue
        if name not in accumulators:
            accumulators[name] = np.zeros_like(embedding, dtype=np.float32)
        accumulators[name] += embedding
        counts[name] += 1


def infer_averaged_embeddings(
    model: MindEyeRetrieval,
    betas: np.ndarray,
    image_names: List[str],
    target_images: List[str],
    batch_size: int,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Run batched inference and average repeated-image embeddings within a session."""
    allowed_images = set(target_images)
    accumulators: Dict[str, np.ndarray] = {}
    counts: Dict[str, int] = defaultdict(int)

    with torch.no_grad():
        for start in range(0, len(image_names), batch_size):
            stop = min(start + batch_size, len(image_names))
            batch_names = image_names[start:stop]
            batch_betas = torch.from_numpy(betas[start:stop]).to(device=device, dtype=torch.float32)
            batch_betas = batch_betas.unsqueeze(1)
            clip_voxels = model(batch_betas)
            update_running_averages(accumulators, counts, batch_names, clip_voxels, allowed_images)

    averaged: Dict[str, np.ndarray] = {}
    for image_name in target_images:
        if counts[image_name] == 0:
            raise ValueError(f"No embeddings collected for shared image {image_name}")
        averaged[image_name] = accumulators[image_name] / counts[image_name]
    return averaged


def stack_embeddings(embeddings_by_name: Dict[str, np.ndarray], ordered_names: List[str]) -> torch.Tensor:
    """Stack averaged embeddings into a tensor following a fixed image-name order."""
    stacked = np.stack([embeddings_by_name[name] for name in ordered_names], axis=0)
    return torch.from_numpy(stacked.astype(np.float32, copy=False))


def cosine_similarity_matrix(query: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
    """Compute a cosine-similarity matrix after flattening token embeddings."""
    query_flat = nn.functional.normalize(query.flatten(1), dim=-1)
    bank_flat = nn.functional.normalize(bank.flatten(1), dim=-1)
    return query_flat @ bank_flat.T


def labeled_topk(similarity: torch.Tensor, labels: torch.Tensor, k: int) -> float:
    """Compute labeled top-k accuracy from a similarity matrix and target indices."""
    k = min(k, similarity.shape[1])
    top_indices = torch.argsort(similarity, dim=1, descending=True)[:, :k]
    hits = (top_indices == labels.unsqueeze(1)).any(dim=1)
    return float(hits.float().mean().item())


def labeled_rank_metrics(similarity: torch.Tensor, labels: torch.Tensor) -> Dict[str, float]:
    """Compute mean rank, median rank, and reciprocal-rank metrics."""
    order = torch.argsort(similarity, dim=1, descending=True)
    ranks = (order == labels.unsqueeze(1)).nonzero(as_tuple=False)[:, 1].to(torch.float32)
    reciprocal = 1.0 / (ranks + 1.0)
    diag = similarity[torch.arange(len(labels)), labels]
    return {
        "mean_rank": float((ranks + 1.0).mean().item()),
        "median_rank": float((ranks + 1.0).median().item()),
        "mrr": float(reciprocal.mean().item()),
        "mean_target_cosine": float(diag.mean().item()),
    }


def build_summary(
    args: argparse.Namespace,
    train_names: List[str],
    test_names: List[str],
    shared_names: List[str],
    similarity: torch.Tensor,
) -> Dict[str, object]:
    """Assemble the JSON-friendly result dictionary for standalone offline retrieval."""
    labels = torch.arange(len(shared_names), dtype=torch.long)
    metrics = {
        "top1": labeled_topk(similarity, labels, 1),
        "top5": labeled_topk(similarity, labels, 5),
        "top10": labeled_topk(similarity, labels, 10),
    }
    metrics.update(labeled_rank_metrics(similarity, labels))
    return {
        "checkpoint": str(args.checkpoint),
        "data_root": str(args.data_root),
        "train_session": args.train_session,
        "test_session": args.test_session,
        "delay": args.delay,
        "zscore_mode": args.zscore_mode,
        "train_trial_count": len(train_names),
        "test_trial_count": len(test_names),
        "train_unique_images": len(set(train_names)),
        "test_unique_images": len(set(test_names)),
        "shared_image_count": len(shared_names),
        "metrics_shared_mean_embeddings": metrics,
    }


def main() -> None:
    """Run standalone shared-image retrieval using saved beta matrices and one checkpoint."""
    args = parse_args()
    device_name = args.device
    if device_name != "cpu" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device {device_name}, but CUDA is not available")
    device = torch.device(device_name)

    train_betas = load_session_betas(args.data_root, args.train_session, args.delay)
    test_betas = load_session_betas(args.data_root, args.test_session, args.delay)

    events_dir = args.data_root / "events"
    train_names = load_nonblank_image_names(events_dir, args.train_session)
    test_names = load_nonblank_image_names(events_dir, args.test_session)

    if train_betas.shape[0] != len(train_names):
        raise ValueError(f"Train betas/events mismatch: {train_betas.shape[0]} vs {len(train_names)}")
    if test_betas.shape[0] != len(test_names):
        raise ValueError(f"Test betas/events mismatch: {test_betas.shape[0]} vs {len(test_names)}")

    shared_names = compute_shared_image_set(train_names, test_names)
    if not shared_names:
        raise ValueError("No shared images found between the selected sessions")

    train_betas_z, test_betas_z, _, _ = zscore_betas(train_betas, test_betas, args.zscore_mode)
    num_voxels = train_betas_z.shape[1]
    model = build_model(args.checkpoint, num_voxels=num_voxels, device=device)

    train_embeddings = infer_averaged_embeddings(
        model=model,
        betas=train_betas_z,
        image_names=train_names,
        target_images=shared_names,
        batch_size=args.batch_size,
        device=device,
    )
    test_embeddings = infer_averaged_embeddings(
        model=model,
        betas=test_betas_z,
        image_names=test_names,
        target_images=shared_names,
        batch_size=args.batch_size,
        device=device,
    )

    train_bank = stack_embeddings(train_embeddings, shared_names)
    test_bank = stack_embeddings(test_embeddings, shared_names)
    similarity = cosine_similarity_matrix(test_bank, train_bank)
    summary = build_summary(args, train_names, test_names, shared_names, similarity)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.checkpoint.stem}_{args.train_session}_to_{args.test_session}_delay{args.delay}_{args.zscore_mode}"

    summary_path = args.output_dir / f"{stem}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    if args.save_shared_embeddings:
        np.savez_compressed(
            args.output_dir / f"{stem}_shared_embeddings.npz",
            shared_image_names=np.array(shared_names, dtype=object),
            train_embeddings=np.stack([train_embeddings[name].astype(np.float16) for name in shared_names], axis=0),
            test_embeddings=np.stack([test_embeddings[name].astype(np.float16) for name in shared_names], axis=0),
        )

    print(json.dumps(summary, indent=2))
    print(f"\nWrote summary to {summary_path}")


if __name__ == "__main__":
    main()
