#!/usr/bin/env python
"""Run no-stacking moving-window variants with run-end fallback and live progress.

This is a wrapper script. For each window variant (`end_of_60s`, `120s`,
`180s`, `240s`) it launches two subprocesses:

1. `regenerate_paper_realtime_betas.py`
   with run-local paper-style generation and `--fallback-to-run-end`
2. `run_mindeye_paper_realtime_eval.py`
   to score the generated betas under the paper-style retrieval setup

Use this when you want the paper-style moving-window results without persistent
state and do not want to run each generation/eval command manually.

Example usage:
    python run_moving_window_variants_nostack_with_progress.py ^
      --checkpoint last.pth ^
      --data-root 3t/data ^
      --session ses-03 ^
      --output-root outputs/window_paper_style_prefix_lastpth
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path


WINDOW_VARIANTS = ("end_of_60s", "end_of_120s", "end_of_180s", "end_of_240s")


def parse_args() -> argparse.Namespace:
    """Parse CLI options for the no-stacking moving-window batch runner."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("last.pth"))
    parser.add_argument("--data-root", type=Path, default=Path("3t/data"))
    parser.add_argument("--session", default="ses-03")
    parser.add_argument("--query-zscore-mode", choices=("cumulative", "session", "none"), default="cumulative")
    parser.add_argument("--brain-batch-size", type=int, default=8)
    parser.add_argument("--image-batch-size", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--open-clip-cache", type=Path, default=Path("rt_all_data/open_clip_cache"))
    parser.add_argument("--image-bank-cache-dir", type=Path, default=Path("outputs/mindeye_full_bank_retrieval"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    return parser.parse_args()


def stream_step(command: list[str], label: str, workdir: Path) -> None:
    """Run one subprocess and stream its combined stdout/stderr with a label."""
    print(f"\n[{label}] Starting")
    print(f"[{label}] Command: {' '.join(command)}")
    started = time.perf_counter()
    process = subprocess.Popen(
        command,
        cwd=workdir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(f"[{label}] {line.rstrip()}")
    return_code = process.wait()
    elapsed = time.perf_counter() - started
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, command)
    print(f"[{label}] Completed in {elapsed / 60.0:.1f} min")


def main() -> None:
    """Batch the paper-style window variants through generation then evaluation."""
    args = parse_args()
    root = Path(__file__).resolve().parent

    for variant in WINDOW_VARIANTS:
        beta_output_dir = args.output_root / f"paper_realtime_betas_{variant}_nostack"
        eval_output_dir = args.output_root / f"mindeye_paper_realtime_eval_{variant}_nostack"
        beta_output_dir.mkdir(parents=True, exist_ok=True)
        eval_output_dir.mkdir(parents=True, exist_ok=True)

        generate_cmd = [
            sys.executable,
            "-u",
            "regenerate_paper_realtime_betas.py",
            "--data-root",
            str(args.data_root),
            "--session",
            args.session,
            "--variants",
            variant,
            "--output-dir",
            str(beta_output_dir),
            "--n-jobs",
            str(args.n_jobs),
            "--fallback-to-run-end",
        ]
        eval_cmd = [
            sys.executable,
            "-u",
            "run_mindeye_paper_realtime_eval.py",
            "--checkpoint",
            str(args.checkpoint),
            "--data-root",
            str(args.data_root),
            "--test-session",
            args.session,
            "--beta-dir",
            str(beta_output_dir),
            "--variants",
            variant,
            "--query-zscore-mode",
            args.query_zscore_mode,
            "--brain-batch-size",
            str(args.brain_batch_size),
            "--image-batch-size",
            str(args.image_batch_size),
            "--device",
            args.device,
            "--open-clip-cache",
            str(args.open_clip_cache),
            "--image-bank-cache-dir",
            str(args.image_bank_cache_dir),
            "--output-dir",
            str(eval_output_dir),
        ]

        stream_step(generate_cmd, f"Generate {variant} nostack", root)
        stream_step(eval_cmd, f"Evaluate {variant} nostack", root)

    print("\n[Done] No-stacking moving-window variants completed")


if __name__ == "__main__":
    main()
