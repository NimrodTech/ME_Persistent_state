#!/usr/bin/env python
"""Evaluate MindEye retrieval against the full image bank for a test session.

This script uses the saved real-time beta matrices as queries and actual image
embeddings from the session's unique stimulus images as the candidate bank.
It avoids the diffusion decoder and caches the expensive image-bank embeddings.

Requires:
- a MindEye retrieval checkpoint, usually `last.pth`
- saved historical real-time beta matrices in `3t/data/real_time_betas`
- event files in `3t/data/events`
- the underlying stimulus image files referenced by those events under `3t/data`
- an OpenCLIP cache directory, typically `rt_all_data/open_clip_cache`

Writes:
- cached image-bank names/tokens and summary outputs under
  `outputs/mindeye_full_bank_retrieval` by default
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import open_clip
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

import run_mindeye_offline_retrieval as offline


def parse_args() -> argparse.Namespace:
    """Parse CLI options for the full-image-bank retrieval script."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("last.pth"))
    parser.add_argument("--data-root", type=Path, default=Path("3t/data"))
    parser.add_argument("--train-session", default="ses-01")
    parser.add_argument("--test-session", default="ses-03")
    parser.add_argument("--delays", type=int, nargs="+", default=[0, 1, 3, 5, 10, 15, 20, 63])
    parser.add_argument(
        "--zscore-mode",
        choices=("session", "train", "none"),
        default="session",
    )
    parser.add_argument("--brain-batch-size", type=int, default=8)
    parser.add_argument("--image-batch-size", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--open-clip-cache", type=Path, default=Path("rt_all_data/open_clip_cache"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/mindeye_full_bank_retrieval"))
    parser.add_argument(
        "--refresh-image-bank",
        action="store_true",
        help="Recompute image-bank embeddings even if a cache file already exists.",
    )
    return parser.parse_args()


def load_unique_image_names(data_root: Path, session: str) -> List[str]:
    """Return the unique nonblank stimulus names shown in a session."""
    image_names = offline.load_nonblank_image_names(data_root / "events", session)
    return sorted(set(image_names))


def preprocess_image_tensor(image_tensor: torch.Tensor) -> torch.Tensor:
    """Apply the CLIP resize and normalization expected by the image encoder."""
    image_tensor = transforms.Resize((224, 224), antialias=True)(image_tensor.unsqueeze(0)).squeeze(0)
    image_tensor = (image_tensor + 1.0) / 2.0
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], dtype=torch.float32).view(3, 1, 1)
    return (image_tensor - mean) / std


def load_image_batch(image_paths: Sequence[Path]) -> torch.Tensor:
    """Load a list of image files and preprocess them into one tensor batch."""
    tensors: List[torch.Tensor] = []
    to_tensor = transforms.ToTensor()
    for path in image_paths:
        image = Image.open(path).convert("RGB")
        tensor = to_tensor(image)
        tensors.append(preprocess_image_tensor(tensor))
    return torch.stack(tensors, dim=0)


def build_image_encoder(cache_dir: Path) -> torch.nn.Module:
    """Construct the OpenCLIP image encoder used to embed the candidate bank."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-bigG-14",
        pretrained="laion2b_s39b_b160k",
        device="cpu",
        cache_dir=str(cache_dir),
    )
    model.visual.output_tokens = True
    model.eval()
    return model


def cache_paths(output_dir: Path, session: str) -> tuple[Path, Path]:
    """Return the cache filenames for a session's image-bank names and token matrix."""
    return (
        output_dir / f"{session}_image_bank_names.json",
        output_dir / f"{session}_image_bank_tokens_fp16.npy",
    )


def build_or_load_image_bank(
    data_root: Path,
    session: str,
    cache_dir: Path,
    output_dir: Path,
    batch_size: int,
    refresh: bool,
) -> tuple[List[str], torch.Tensor]:
    """Load cached image-bank embeddings or build them from the stimulus image files."""
    names_path, tokens_path = cache_paths(output_dir, session)
    if not refresh and names_path.exists() and tokens_path.exists():
        image_names = json.loads(names_path.read_text())
        image_tokens = np.load(tokens_path).astype(np.float32, copy=False)
        return image_names, torch.from_numpy(image_tokens)

    image_names = load_unique_image_names(data_root, session)
    image_paths = [data_root / image_name for image_name in image_names]

    model = build_image_encoder(cache_dir)
    all_tokens: List[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(image_paths), batch_size):
            stop = min(start + batch_size, len(image_paths))
            batch = load_image_batch(image_paths[start:stop])
            _, tokens = model.visual(batch)
            all_tokens.append(tokens.cpu().to(torch.float16))

    tokens = torch.cat(all_tokens, dim=0)
    names_path.write_text(json.dumps(image_names, indent=2))
    np.save(tokens_path, tokens.numpy())

    del model
    del all_tokens
    gc.collect()

    return image_names, tokens.to(torch.float32)


def build_label_indices(trial_names: Sequence[str], bank_names: Sequence[str]) -> torch.Tensor:
    """Map each trial image name to its index inside the unique-image bank."""
    name_to_index = {name: idx for idx, name in enumerate(bank_names)}
    return torch.tensor([name_to_index[name] for name in trial_names], dtype=torch.long)


def normalize_bank(bank_tokens: torch.Tensor) -> torch.Tensor:
    """Flatten and L2-normalize bank tokens for cosine similarity search."""
    return nn.functional.normalize(bank_tokens.flatten(1), dim=-1)


def evaluate_delay(
    checkpoint: Path,
    data_root: Path,
    train_session: str,
    test_session: str,
    delay: int,
    zscore_mode: str,
    brain_batch_size: int,
    device: torch.device,
    bank_flat: torch.Tensor,
    bank_names: Sequence[str],
) -> Dict[str, float]:
    """Evaluate one saved real-time delay against the full unique-image bank."""
    train_betas = offline.load_session_betas(data_root, train_session, delay)
    test_betas = offline.load_session_betas(data_root, test_session, delay)
    train_names = offline.load_nonblank_image_names(data_root / "events", train_session)
    test_names = offline.load_nonblank_image_names(data_root / "events", test_session)
    test_labels = build_label_indices(test_names, bank_names)

    _, test_betas_z, _, _ = offline.zscore_betas(train_betas, test_betas, zscore_mode)
    model = offline.build_model(checkpoint, num_voxels=test_betas_z.shape[1], device=device)

    total = len(test_names)
    hits1 = 0
    hits5 = 0
    hits10 = 0
    rank_sum = 0.0
    reciprocal_rank_sum = 0.0
    target_cos_sum = 0.0

    with torch.no_grad():
        for start in range(0, total, brain_batch_size):
            stop = min(start + brain_batch_size, total)
            batch_betas = torch.from_numpy(test_betas_z[start:stop]).to(device=device, dtype=torch.float32)
            batch_betas = batch_betas.unsqueeze(1)
            queries = model(batch_betas).cpu()
            query_flat = nn.functional.normalize(queries.flatten(1), dim=-1)
            similarity = query_flat @ bank_flat.T
            labels = test_labels[start:stop]

            order = torch.argsort(similarity, dim=1, descending=True)
            label_positions = (order == labels.unsqueeze(1)).nonzero(as_tuple=False)[:, 1].to(torch.float32)
            target_cos = similarity[torch.arange(stop - start), labels]

            hits1 += int((order[:, :1] == labels.unsqueeze(1)).any(dim=1).sum().item())
            hits5 += int((order[:, : min(5, order.shape[1])] == labels.unsqueeze(1)).any(dim=1).sum().item())
            hits10 += int((order[:, : min(10, order.shape[1])] == labels.unsqueeze(1)).any(dim=1).sum().item())
            rank_sum += float((label_positions + 1.0).sum().item())
            reciprocal_rank_sum += float((1.0 / (label_positions + 1.0)).sum().item())
            target_cos_sum += float(target_cos.sum().item())

    del model
    gc.collect()

    return {
        "delay": delay,
        "candidate_bank_size": len(bank_names),
        "trial_count": total,
        "top1": hits1 / total,
        "top5": hits5 / total,
        "top10": hits10 / total,
        "mean_rank": rank_sum / total,
        "mrr": reciprocal_rank_sum / total,
        "mean_target_cosine": target_cos_sum / total,
    }


def main() -> None:
    """Build the image bank once, evaluate each delay, and write a summary JSON."""
    args = parse_args()
    if args.device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device {args.device}, but CUDA is not available")
    device = torch.device(args.device)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    bank_names, bank_tokens = build_or_load_image_bank(
        data_root=args.data_root,
        session=args.test_session,
        cache_dir=args.open_clip_cache,
        output_dir=args.output_dir,
        batch_size=args.image_batch_size,
        refresh=args.refresh_image_bank,
    )
    bank_flat = normalize_bank(bank_tokens)

    results: List[Dict[str, float]] = []
    for delay in args.delays:
        result = evaluate_delay(
            checkpoint=args.checkpoint,
            data_root=args.data_root,
            train_session=args.train_session,
            test_session=args.test_session,
            delay=delay,
            zscore_mode=args.zscore_mode,
            brain_batch_size=args.brain_batch_size,
            device=device,
            bank_flat=bank_flat,
            bank_names=bank_names,
        )
        results.append(result)
        print(json.dumps(result))

    summary = {
        "checkpoint": str(args.checkpoint),
        "data_root": str(args.data_root),
        "train_session": args.train_session,
        "test_session": args.test_session,
        "zscore_mode": args.zscore_mode,
        "candidate_bank_size": len(bank_names),
        "delays": args.delays,
        "results": results,
    }

    summary_path = args.output_dir / f"{args.checkpoint.stem}_{args.test_session}_full_bank_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote summary to {summary_path}")


if __name__ == "__main__":
    main()
