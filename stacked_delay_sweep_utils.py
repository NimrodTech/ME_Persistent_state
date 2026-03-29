#!/usr/bin/env python
"""Shared utilities for stacked vs run-local delay sweeps."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import regenerate_paper_realtime_betas as regen
import run_mindeye_full_bank_retrieval as full_bank
import run_mindeye_offline_retrieval as offline
import run_mindeye_paper_realtime_eval as paper_eval


DEFAULT_DELAYS = [0, 1, 3, 5, 10, 15, 20, 63]


@dataclass(frozen=True)
class GenerationContext:
    """Bundle the session assets reused across stacked generation and evaluation runs."""
    root: Path
    data_root: Path
    session: str
    session_paths: regen.SessionPaths
    selected_mask_img: nib.Nifti1Image
    target_special515_first_indices: set[int]


def delay_label(delay_seconds: float) -> str:
    """Create a filesystem-safe label for arbitrary delay sweep values."""
    if float(delay_seconds).is_integer():
        return f"delay{int(delay_seconds)}"
    return f"delay{str(delay_seconds).replace('.', 'p')}"


def prepare_generation_context(root: Path, data_root: Path, session: str) -> GenerationContext:
    """Load the mask and session metadata shared by many stacked sweep helpers."""
    session_paths = regen.resolve_session_paths(root, session)
    mask_img = nib.load(str(data_root / "sub-005_final_mask.nii.gz"))
    voxel_mask = np.load(data_root / "sub-005_ses-01_task-C_relmask.npy")
    selected_mask_img = regen.build_selected_mask(mask_img, voxel_mask)
    target_indices = regen.compute_target_special515_first_indices(session_paths.events_dir, session)
    return GenerationContext(
        root=root,
        data_root=data_root,
        session=session,
        session_paths=session_paths,
        selected_mask_img=selected_mask_img,
        target_special515_first_indices=target_indices,
    )


def generate_delay_outputs(
    context: GenerationContext,
    delay_seconds: float,
    output_dir: Path,
    stack_across_runs: bool,
    target_special515_first_only: bool,
    n_jobs: int,
    stack_mode: str = "boundary_only",
) -> Tuple[np.ndarray, pd.DataFrame, Dict[str, object]]:
    """Generate one custom delay output, either run-local or stacked, and save it."""
    label = delay_label(delay_seconds)
    target_indices = context.target_special515_first_indices if target_special515_first_only else None

    if stack_across_runs:
        betas, metadata, summary = _generate_custom_stacked(
            context=context,
            label=label,
            delay_seconds=delay_seconds,
            n_jobs=n_jobs,
            target_session_indices=target_indices,
            stack_mode=stack_mode,
        )
    else:
        betas, metadata, summary = _generate_custom_run_local(
            context=context,
            label=label,
            delay_seconds=delay_seconds,
            n_jobs=n_jobs,
            target_session_indices=target_indices,
        )

    summary = regen.write_generated_outputs(
        output_dir=output_dir,
        session=context.session,
        label=label,
        betas=betas,
        metadata=metadata,
        summary=summary,
    )
    return betas, metadata, summary


def _compute_sweep_trigger_tr(onset_seconds: float, delay_seconds: float, total_trs: int) -> Optional[int]:
    """Map a sweep delay to the first TR whose start includes the delayed event time."""
    # For arbitrary delay sweeps, wait until the first TR whose start is at or after
    # the delayed event time so the probe event is present in the fitted prefix.
    trigger_tr = int(np.ceil((onset_seconds + delay_seconds) / regen.TR_LENGTH - 1e-9))
    trigger_tr = max(1, trigger_tr)
    if not (0 <= trigger_tr < total_trs):
        return None
    return trigger_tr


def _generate_custom_run_local(
    context: GenerationContext,
    label: str,
    delay_seconds: float,
    n_jobs: int,
    target_session_indices: Optional[set[int]],
) -> Tuple[np.ndarray, pd.DataFrame, Dict[str, object]]:
    """Generate arbitrary-delay run-local betas using the same fitting rules as the paper path."""
    all_betas: list[np.ndarray] = []
    metadata_rows: list[Dict[str, object]] = []
    session_nonblank_index = 0
    clipped_count = 0
    generated_count = 0
    target_total = len(target_session_indices) if target_session_indices is not None else None

    for run in range(1, regen.RUN_COUNT + 1):
        print(f"[{context.session}][{label}] loading run {run:02d}")
        run_img = regen.load_run_image(context.session_paths.resampled_dir, context.session, run)
        run_confounds = regen.load_run_confounds(context.session_paths.confounds_dir, context.session, run)
        run_events = regen.load_run_events(context.session_paths.events_dir, context.session, run)
        nonblank_events = run_events.loc[run_events["image_name"] != "blank.jpg"].copy().reset_index(drop=True)

        run_generated = 0
        run_clipped = 0
        for run_nonblank_index, row in enumerate(nonblank_events.itertuples(index=False)):
            if target_session_indices is not None and session_nonblank_index not in target_session_indices:
                session_nonblank_index += 1
                continue

            trigger_tr = _compute_sweep_trigger_tr(
                onset_seconds=float(row.onset_rel),
                delay_seconds=delay_seconds,
                total_trs=regen.PROCESSED_TRS_PER_RUN,
            )
            if trigger_tr is None:
                run_clipped += 1
                clipped_count += 1
                session_nonblank_index += 1
                continue

            beta = regen.fit_trial_beta(
                run_img=run_img,
                selected_mask_img=context.selected_mask_img,
                nonblank_events=nonblank_events,
                confounds=run_confounds,
                current_trial_number=int(row.trial_number),
                trigger_tr=trigger_tr,
                n_jobs=n_jobs,
            )
            all_betas.append(beta)
            metadata_rows.append(
                {
                    "session": context.session,
                    "variant": label,
                    "stack_across_runs": False,
                    "run": run,
                    "run_nonblank_index": run_nonblank_index,
                    "session_nonblank_index": session_nonblank_index,
                    "trial_number": int(row.trial_number),
                    "image_name": row.image_name,
                    "onset_rel": float(row.onset_rel),
                    "duration": float(row.duration),
                    "trigger_tr": trigger_tr,
                    "trigger_time_seconds": trigger_tr * regen.TR_LENGTH,
                    "trigger_run": run,
                    "trigger_tr_within_run": trigger_tr,
                    "cross_run_trigger": False,
                }
            )
            run_generated += 1
            generated_count += 1
            session_nonblank_index += 1

        print(
            f"[{context.session}][{label}] run {run:02d}: generated {run_generated} betas, clipped {run_clipped}"
        )
        if target_total is not None:
            print(
                f"[{context.session}][{label}] overall progress: {generated_count}/{target_total} target betas written"
            )

    if not all_betas:
        raise RuntimeError(f"No betas generated for {context.session} {label}")

    betas = np.stack(all_betas, axis=0).astype(np.float32, copy=False)
    metadata = pd.DataFrame(metadata_rows)
    summary = {
        "session": context.session,
        "variant": label,
        "delay_seconds": delay_seconds,
        "stack_across_runs": False,
        "target_special515_first_only": target_session_indices is not None,
        "processed_trs_per_run": regen.PROCESSED_TRS_PER_RUN,
        "generated_beta_count": int(betas.shape[0]),
        "beta_shape": list(betas.shape),
        "clipped_nonblank_trials": int(clipped_count),
    }
    return betas, metadata, summary


def _generate_custom_stacked(
    context: GenerationContext,
    label: str,
    delay_seconds: float,
    n_jobs: int,
    target_session_indices: Optional[set[int]],
    stack_mode: str,
) -> Tuple[np.ndarray, pd.DataFrame, Dict[str, object]]:
    """Dispatch arbitrary-delay stacked generation to the requested stack strategy."""
    if stack_mode == "boundary_only":
        return _generate_custom_stacked_boundary_only(
            context=context,
            label=label,
            delay_seconds=delay_seconds,
            n_jobs=n_jobs,
            target_session_indices=target_session_indices,
        )
    return _generate_custom_stacked_full_session(
        context=context,
        label=label,
        delay_seconds=delay_seconds,
        n_jobs=n_jobs,
        target_session_indices=target_session_indices,
    )


def _generate_custom_stacked_full_session(
    context: GenerationContext,
    label: str,
    delay_seconds: float,
    n_jobs: int,
    target_session_indices: Optional[set[int]],
) -> Tuple[np.ndarray, pd.DataFrame, Dict[str, object]]:
    """Regenerate arbitrary-delay betas from a growing session prefix for every target trial."""
    session_img, session_confounds, session_nonblank_events = regen.build_stacked_session_inputs(
        context.session_paths,
        context.session,
    )

    all_betas: list[np.ndarray] = []
    metadata_rows: list[Dict[str, object]] = []
    clipped_count = 0
    cross_run_count = 0
    total_trs = regen.RUN_COUNT * regen.PROCESSED_TRS_PER_RUN
    target_total = len(target_session_indices) if target_session_indices is not None else len(session_nonblank_events)
    generated_count = 0
    report_every = 10 if target_total <= 100 else 50

    for row in session_nonblank_events.itertuples(index=False):
        if target_session_indices is not None and int(row.session_nonblank_index) not in target_session_indices:
            continue

        trigger_tr = _compute_sweep_trigger_tr(
            onset_seconds=float(row.session_onset),
            delay_seconds=delay_seconds,
            total_trs=total_trs,
        )
        if trigger_tr is None:
            clipped_count += 1
            continue

        trigger_run = trigger_tr // regen.PROCESSED_TRS_PER_RUN + 1
        trigger_tr_within_run = trigger_tr % regen.PROCESSED_TRS_PER_RUN
        cross_run_trigger = trigger_run != int(row.run)
        if cross_run_trigger:
            cross_run_count += 1

        beta = regen.fit_trial_beta(
            run_img=session_img,
            selected_mask_img=context.selected_mask_img,
            nonblank_events=session_nonblank_events,
            confounds=session_confounds,
            current_trial_number=int(row.session_trial_number),
            trigger_tr=trigger_tr,
            n_jobs=n_jobs,
            onset_column="session_onset",
            trial_number_column="session_trial_number",
        )
        all_betas.append(beta)
        metadata_rows.append(
            {
                "session": context.session,
                "variant": label,
                "stack_across_runs": True,
                "run": int(row.run),
                "run_nonblank_index": int(row.run_nonblank_index),
                "session_nonblank_index": int(row.session_nonblank_index),
                "trial_number": int(row.trial_number),
                "session_trial_number": int(row.session_trial_number),
                "image_name": row.image_name,
                "onset_rel": float(row.onset_rel),
                "session_onset": float(row.session_onset),
                "duration": float(row.duration),
                "trigger_tr": trigger_tr,
                "trigger_time_seconds": trigger_tr * regen.TR_LENGTH,
                "trigger_run": int(trigger_run),
                "trigger_tr_within_run": int(trigger_tr_within_run),
                "cross_run_trigger": bool(cross_run_trigger),
            }
        )
        generated_count += 1
        if generated_count % report_every == 0 or generated_count == target_total:
            print(f"[{context.session}][{label}][stacked] generated {generated_count}/{target_total} betas")

    if not all_betas:
        raise RuntimeError(f"No betas generated for {context.session} {label} (stacked)")

    betas = np.stack(all_betas, axis=0).astype(np.float32, copy=False)
    metadata = pd.DataFrame(metadata_rows)
    summary = {
        "session": context.session,
        "variant": label,
        "delay_seconds": delay_seconds,
        "stack_across_runs": True,
        "stack_mode": "full_session",
        "target_special515_first_only": target_session_indices is not None,
        "processed_trs_per_run": regen.PROCESSED_TRS_PER_RUN,
        "total_processed_trs": total_trs,
        "generated_beta_count": int(betas.shape[0]),
        "beta_shape": list(betas.shape),
        "clipped_nonblank_trials": int(clipped_count),
        "cross_run_trigger_count": int(cross_run_count),
    }
    return betas, metadata, summary


def _generate_custom_stacked_boundary_only(
    context: GenerationContext,
    label: str,
    delay_seconds: float,
    n_jobs: int,
    target_session_indices: Optional[set[int]],
) -> Tuple[np.ndarray, pd.DataFrame, Dict[str, object]]:
    """Only stitch the subset of arbitrary-delay trials whose cutoff spills past a run boundary."""
    session_nonblank_events = regen.build_session_nonblank_events(context.session_paths, context.session)
    run_asset_cache: dict[int, tuple[nib.Nifti1Image, np.ndarray, pd.DataFrame]] = {}

    all_betas: list[np.ndarray] = []
    metadata_rows: list[Dict[str, object]] = []
    clipped_count = 0
    cross_run_count = 0
    same_run_local_count = 0
    total_trs = regen.RUN_COUNT * regen.PROCESSED_TRS_PER_RUN
    target_total = len(target_session_indices) if target_session_indices is not None else len(session_nonblank_events)
    generated_count = 0
    report_every = 10 if target_total <= 100 else 50

    for row in session_nonblank_events.itertuples(index=False):
        if target_session_indices is not None and int(row.session_nonblank_index) not in target_session_indices:
            continue

        trigger_tr = _compute_sweep_trigger_tr(
            onset_seconds=float(row.session_onset),
            delay_seconds=delay_seconds,
            total_trs=total_trs,
        )
        if trigger_tr is None:
            clipped_count += 1
            continue

        trigger_run = trigger_tr // regen.PROCESSED_TRS_PER_RUN + 1
        trigger_tr_within_run = trigger_tr % regen.PROCESSED_TRS_PER_RUN
        cross_run_trigger = trigger_run != int(row.run)

        if cross_run_trigger:
            cross_run_count += 1
            segment_img, segment_confounds = regen.build_cross_run_segment(
                session_paths=context.session_paths,
                session=context.session,
                run_asset_cache=run_asset_cache,
                start_run=int(row.run),
                end_run=int(trigger_run),
                end_tr_within_run=int(trigger_tr_within_run),
            )
            current_run_offset = (int(row.run) - 1) * regen.PROCESSED_TRS_PER_RUN * regen.TR_LENGTH
            current_time = trigger_tr * regen.TR_LENGTH
            segment_events = session_nonblank_events.loc[
                (session_nonblank_events["run"] >= int(row.run))
                & (session_nonblank_events["run"] <= int(trigger_run))
                & (session_nonblank_events["session_onset"] <= current_time)
            ].copy()
            segment_events["segment_onset"] = segment_events["session_onset"] - current_run_offset
            beta = regen.fit_trial_beta(
                run_img=segment_img,
                selected_mask_img=context.selected_mask_img,
                nonblank_events=segment_events,
                confounds=segment_confounds,
                current_trial_number=int(row.session_trial_number),
                trigger_tr=int(segment_confounds.shape[0] - 1),
                n_jobs=n_jobs,
                onset_column="segment_onset",
                trial_number_column="session_trial_number",
            )
        else:
            same_run_local_count += 1
            run_img, run_confounds, run_nonblank_events = regen.load_cached_run_assets(
                session_paths=context.session_paths,
                session=context.session,
                run=int(row.run),
                cache=run_asset_cache,
            )
            beta = regen.fit_trial_beta(
                run_img=run_img,
                selected_mask_img=context.selected_mask_img,
                nonblank_events=run_nonblank_events,
                confounds=run_confounds,
                current_trial_number=int(row.trial_number),
                trigger_tr=int(trigger_tr_within_run),
                n_jobs=n_jobs,
            )

        all_betas.append(beta)
        metadata_rows.append(
            {
                "session": context.session,
                "variant": label,
                "stack_across_runs": True,
                "stack_mode": "boundary_only",
                "run": int(row.run),
                "run_nonblank_index": int(row.run_nonblank_index),
                "session_nonblank_index": int(row.session_nonblank_index),
                "trial_number": int(row.trial_number),
                "session_trial_number": int(row.session_trial_number),
                "image_name": row.image_name,
                "onset_rel": float(row.onset_rel),
                "session_onset": float(row.session_onset),
                "duration": float(row.duration),
                "trigger_tr": trigger_tr,
                "trigger_time_seconds": trigger_tr * regen.TR_LENGTH,
                "trigger_run": int(trigger_run),
                "trigger_tr_within_run": int(trigger_tr_within_run),
                "cross_run_trigger": bool(cross_run_trigger),
            }
        )
        generated_count += 1
        if generated_count % report_every == 0 or generated_count == target_total:
            print(
                f"[{context.session}][{label}][boundary_only] generated {generated_count}/{target_total} betas "
                f"(same-run={same_run_local_count}, cross-run={cross_run_count})"
            )

    if not all_betas:
        raise RuntimeError(f"No betas generated for {context.session} {label} (boundary_only)")

    betas = np.stack(all_betas, axis=0).astype(np.float32, copy=False)
    metadata = pd.DataFrame(metadata_rows)
    summary = {
        "session": context.session,
        "variant": label,
        "delay_seconds": delay_seconds,
        "stack_across_runs": True,
        "stack_mode": "boundary_only",
        "target_special515_first_only": target_session_indices is not None,
        "processed_trs_per_run": regen.PROCESSED_TRS_PER_RUN,
        "total_processed_trs": total_trs,
        "generated_beta_count": int(betas.shape[0]),
        "beta_shape": list(betas.shape),
        "clipped_nonblank_trials": int(clipped_count),
        "cross_run_trigger_count": int(cross_run_count),
        "same_run_local_count": int(same_run_local_count),
        "stitched_cross_run_count": int(cross_run_count),
    }
    return betas, metadata, summary


def sort_betas_by_session_index(betas: np.ndarray, metadata: pd.DataFrame) -> Tuple[np.ndarray, pd.DataFrame]:
    """Sort beta rows into session order using the metadata session_nonblank_index field."""
    metadata = metadata.reset_index(drop=True).copy()
    order = np.argsort(metadata["session_nonblank_index"].to_numpy(dtype=int))
    return betas[order], metadata.iloc[order].reset_index(drop=True)


def build_session_bank(
    data_root: Path,
    test_session: str,
    open_clip_cache: Path,
    image_bank_cache_dir: Path,
    image_batch_size: int,
    refresh: bool,
) -> Tuple[Sequence[str], torch.Tensor]:
    """Build or load the shared OpenCLIP image bank for a test session."""
    return full_bank.build_or_load_image_bank(
        data_root=data_root,
        session=test_session,
        cache_dir=open_clip_cache,
        output_dir=image_bank_cache_dir,
        batch_size=image_batch_size,
        refresh=refresh,
    )


def evaluate_paper_style_from_arrays(
    checkpoint: Path,
    data_root: Path,
    test_session: str,
    betas: np.ndarray,
    metadata: pd.DataFrame,
    bank_names: Sequence[str],
    bank_tokens: torch.Tensor,
    query_zscore_mode: str,
    brain_batch_size: int,
    device: torch.device,
) -> Dict[str, object]:
    """Run paper-style retrieval from in-memory betas and metadata instead of disk inputs."""
    betas, metadata = sort_betas_by_session_index(betas, metadata)
    all_trial_names = paper_eval.load_nonblank_names(data_root / "events", test_session)
    first_indices, first_names = paper_eval.select_special515_first_presentations(all_trial_names)

    z_betas = paper_eval.zscore_queries(betas, query_zscore_mode)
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
        raise RuntimeError("No held-out special515 first presentations survived")

    available_names = [first_names[pos] for pos in available["target_position"].tolist()]
    query_betas = torch.from_numpy(z_betas[available["beta_index"].to_numpy(dtype=int)])
    model = offline.build_model(checkpoint, num_voxels=query_betas.shape[1], device=device)
    brain_queries = paper_eval.infer_queries(model, query_betas, batch_size=brain_batch_size, device=device)

    full_image_bank = paper_eval.subset_bank(bank_names, bank_tokens.to(torch.float32), first_names)
    available_image_bank = paper_eval.subset_bank(bank_names, bank_tokens.to(torch.float32), available_names)
    brain_flat = paper_eval.normalize_flat(brain_queries)
    image_flat = paper_eval.normalize_flat(full_image_bank)
    available_image_flat = paper_eval.normalize_flat(available_image_bank)

    label_positions = torch.tensor(available["target_position"].to_numpy(dtype=np.int64), dtype=torch.long)
    image_similarity = brain_flat @ image_flat.T
    brain_similarity = available_image_flat @ brain_flat.T
    brain_labels = torch.arange(len(available_names), dtype=torch.long)

    return {
        "candidate_bank_size": len(first_names),
        "available_query_count": int(len(available)),
        "missing_query_count": int(len(missing_names)),
        "missing_query_names": missing_names,
        "image_retrieval": paper_eval.build_metrics(image_similarity, label_positions),
        "brain_retrieval": paper_eval.build_metrics(brain_similarity, brain_labels),
    }


def evaluate_full_bank_from_arrays(
    checkpoint: Path,
    data_root: Path,
    test_session: str,
    betas: np.ndarray,
    metadata: pd.DataFrame,
    bank_names: Sequence[str],
    bank_tokens: torch.Tensor,
    query_zscore_mode: str,
    brain_batch_size: int,
    device: torch.device,
) -> Dict[str, object]:
    """Evaluate arbitrary in-memory betas against the full unique-image bank for a session."""
    betas, metadata = sort_betas_by_session_index(betas, metadata)
    z_betas = paper_eval.zscore_queries(betas, query_zscore_mode)
    query_betas = torch.from_numpy(z_betas)

    ordered_names = metadata["image_name"].astype(str).tolist()
    label_indices = full_bank.build_label_indices(ordered_names, bank_names)
    model = offline.build_model(checkpoint, num_voxels=query_betas.shape[1], device=device)
    brain_queries = paper_eval.infer_queries(model, query_betas, batch_size=brain_batch_size, device=device)

    brain_flat = paper_eval.normalize_flat(brain_queries)
    image_flat = nn.functional.normalize(bank_tokens.to(torch.float32).flatten(1), dim=-1)
    similarity = brain_flat @ image_flat.T

    total_nonblank = len(offline.load_nonblank_image_names(data_root / "events", test_session))
    metrics = paper_eval.build_metrics(similarity, label_indices)
    metrics.update(
        {
            "candidate_bank_size": len(bank_names),
            "available_query_count": int(len(metadata)),
            "missing_query_count": int(total_nonblank - len(metadata)),
        }
    )
    return metrics
