#!/usr/bin/env python
"""Regenerate paper-style real-time betas from local resampled fMRI volumes.

This reproduces the published real-time beta-generation logic more closely than
the saved delay sweep:

- volumes are read from the local resampled run data in final-mask space
- a nilearn `FirstLevelModel` is fit when a delayed trial becomes due
- only data acquired up to that trigger TR are used
- variants match the paper's real-time settings:
  - fast: ~7.9 s post-onset
  - slow: ~29.0 s post-onset
  - end_of_run: use all data until the end of the run
  - optional moving windows: end_of_60s / 120s / 180s / 240s

Outputs are raw single-trial betas in checkpoint-compatible 2792-voxel space,
plus metadata needed for downstream evaluation.

Run-end fallback means that if a requested delay or window endpoint would land
past the end of the source run, the beta is estimated using all data available
up to that run's final processed TR instead of dropping the trial.

Example usage:

Paper-style betas with run-end fallback:
    python regenerate_paper_realtime_betas.py ^
        --session ses-03 ^
        --variants fast slow end_of_run ^
        --fallback-to-run-end ^
        --output-dir outputs/paper_realtime_betas_fallback

Persistent-state betas:
    python regenerate_paper_realtime_betas.py ^
        --session ses-03 ^
        --variants fast slow end_of_run ^
        --stack-across-runs ^
        --stack-mode persistent_state ^
        --output-dir outputs/paper_realtime_betas_persistent_state

Windowed paper-style betas:
    python regenerate_paper_realtime_betas.py ^
        --session ses-03 ^
        --variants end_of_60s end_of_120s end_of_180s end_of_240s ^
        --fallback-to-run-end ^
        --output-dir outputs/window_paper_style_prefix_lastpth/paper_realtime_betas

Windowed persistent-state betas:
    python regenerate_paper_realtime_betas.py ^
        --session ses-03 ^
        --variants end_of_60s end_of_120s end_of_180s end_of_240s ^
        --stack-across-runs ^
        --stack-mode persistent_state ^
        --output-dir outputs/window_persistent_state_prefix_lastpth/paper_realtime_betas
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.glm.first_level import FirstLevelModel
from nilearn.image import concat_imgs, index_img
from nilearn.masking import apply_mask


TR_LENGTH = 1.5
N_TRS = 192
PROCESSED_TRS_PER_RUN = N_TRS - 1
RUN_COUNT = 11
VARIANT_DELAYS = {
    "fast": 7.9,
    "slow": 29.0,
    "end_of_run": None,
    "end_of_60s": 60.0,
    "end_of_120s": 120.0,
    "end_of_180s": 180.0,
    "end_of_240s": 240.0,
    # Legacy variants kept commented out so the old implementation remains easy
    # to recover if we need to revisit those experiments.
    # "end_of_session": None,
    # "end_of_300s": 300.0,
}


@dataclass(frozen=True)
class SessionPaths:
    """Filesystem locations for the resampled volumes, events, and motion files of a session."""
    resampled_dir: Path
    events_dir: Path
    confounds_dir: Path


def parse_args() -> argparse.Namespace:
    """Parse CLI options for paper-style beta regeneration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("3t/data"))
    parser.add_argument("--session", default="ses-03")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["fast", "slow", "end_of_run"],
        choices=sorted(VARIANT_DELAYS.keys()),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/paper_realtime_betas"),
    )
    parser.add_argument(
        "--stack-across-runs",
        action="store_true",
        help="Treat runs as one continuous acquired timeseries when generating betas.",
    )
    parser.add_argument(
        "--stack-mode",
        choices=("persistent_state",),
        default="persistent_state",
        help="persistent_state keeps the continuous-session GLM but clamps any overshooting trigger to the source run end.",
    )
    # Legacy stack modes intentionally hidden from the current CLI surface:
    # ("full_session", "boundary_only", "with_gaps", "with_end")
    parser.add_argument(
        "--target-special515-first-only",
        action="store_true",
        help="Generate betas only for the first presentation of each ses-03/ses-01 special515 image.",
    )
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument(
        "--fallback-to-run-end",
        action="store_true",
        help="If a fixed-delay trigger would overshoot the current run, use the final processed TR of that run instead of dropping the trial.",
    )
    return parser.parse_args()


def resolve_session_paths(root: Path, session: str) -> SessionPaths:
    """Map a supported session id to the local resampled-volume and confound directories."""
    if session == "ses-01":
        resampled_dir = root / "realtimemindeye2" / "local_derivatives_ses_1" / "local_derivatives_ses_1" / "motion_corrected_resampled"
        confounds_dir = root / "realtimemindeye2" / "local_derivatives_ses_1" / "local_derivatives_ses_1" / "motion_corrected"
    elif session == "ses-03":
        resampled_dir = root / "realtimemindeye2" / "local_derivatives_ses_3" / "local_derivatives_ses_3" / "motion_corrected_resampled"
        confounds_dir = root / "realtimemindeye2" / "local_derivatives_ses_3" / "local_derivatives_ses_3" / "motion_corrected"
    else:
        raise ValueError(f"Unsupported session: {session}")
    return SessionPaths(
        resampled_dir=resampled_dir,
        events_dir=root / "3t" / "data" / "events",
        confounds_dir=confounds_dir,
    )


def build_selected_mask(mask_img: nib.Nifti1Image, voxel_mask: np.ndarray) -> nib.Nifti1Image:
    """Convert the checkpoint's relmask vector into a NIfTI mask in final-mask space."""
    mask_data = mask_img.get_fdata().astype(bool)
    true_voxel_indices = np.where(mask_data.ravel())[0]
    if voxel_mask.shape != (true_voxel_indices.size,):
        raise ValueError(
            f"Voxel mask length {voxel_mask.shape} does not match final-mask voxel count {true_voxel_indices.size}"
        )
    selected_voxel_indices = true_voxel_indices[voxel_mask]
    selected_flat = np.zeros(mask_data.size, dtype=bool)
    selected_flat[selected_voxel_indices] = True
    selected_data = selected_flat.reshape(mask_data.shape).astype(np.uint8)
    return nib.Nifti1Image(selected_data, affine=mask_img.affine)


def load_run_events(events_dir: Path, session: str, run: int) -> pd.DataFrame:
    """Load one run's events TSV and add onset times relative to that run's first event."""
    path = events_dir / f"sub-005_{session}_task-C_run-{run:02d}_events.tsv"
    events = pd.read_csv(path, sep="\t")
    events["onset"] = events["onset"].astype(float)
    events["duration"] = events["duration"].astype(float)
    first_onset = float(events["onset"].min())
    events["onset_rel"] = events["onset"] - first_onset
    return events


def load_run_image(volume_dir: Path, session: str, run: int) -> nib.Nifti1Image:
    """Concatenate the processed resampled volumes for one run into a 4D image."""
    paths = sorted(volume_dir.glob(f"{session}_run-{run:02d}_*_mc_boldres.nii.gz"))
    if len(paths) < PROCESSED_TRS_PER_RUN:
        raise FileNotFoundError(
            f"Expected at least {PROCESSED_TRS_PER_RUN} resampled volumes for {session} run {run}, found {len(paths)}"
        )
    return concat_imgs([str(path) for path in paths[:PROCESSED_TRS_PER_RUN]])


def load_run_confounds(confounds_dir: Path, session: str, run: int) -> np.ndarray:
    """Load the per-TR motion regressors for one run."""
    paths = sorted(confounds_dir.glob(f"sub-005_{session}_task-C_run-{run:02d}_bold_*_mc.par"))
    if len(paths) < PROCESSED_TRS_PER_RUN:
        raise FileNotFoundError(
            f"Expected at least {PROCESSED_TRS_PER_RUN} motion files for {session} run {run}, found {len(paths)}"
        )
    rows = [np.loadtxt(path, dtype=np.float32) for path in paths[:PROCESSED_TRS_PER_RUN]]
    confounds = np.stack(rows, axis=0)
    if confounds.ndim != 2:
        raise ValueError(f"Expected 2D confounds for {session} run {run}, got {confounds.shape}")
    return confounds


def build_session_nonblank_events(session_paths: SessionPaths, session: str) -> pd.DataFrame:
    """Build the session-wide nonblank event table with default contiguous run offsets."""
    return build_session_nonblank_events_with_offsets(session_paths.events_dir, session, None)


def build_session_nonblank_events_with_offsets(
    events_dir: Path,
    session: str,
    run_offsets_seconds: Optional[List[float]],
) -> pd.DataFrame:
    """Build a session-wide nonblank event table using explicit per-run time offsets."""
    session_nonblank_frames: List[pd.DataFrame] = []
    session_nonblank_index = 0
    session_trial_number = 0

    for run in range(1, RUN_COUNT + 1):
        run_events = load_run_events(events_dir, session, run)
        nonblank_events = run_events.loc[run_events["image_name"] != "blank.jpg"].copy().reset_index(drop=True)
        run_offset_seconds = (
            (run - 1) * PROCESSED_TRS_PER_RUN * TR_LENGTH
            if run_offsets_seconds is None
            else float(run_offsets_seconds[run - 1])
        )
        nonblank_events["run"] = run
        nonblank_events["run_nonblank_index"] = np.arange(len(nonblank_events), dtype=int)
        nonblank_events["session_nonblank_index"] = np.arange(
            session_nonblank_index,
            session_nonblank_index + len(nonblank_events),
            dtype=int,
        )
        nonblank_events["session_trial_number"] = np.arange(
            session_trial_number,
            session_trial_number + len(nonblank_events),
            dtype=int,
        )
        nonblank_events["session_onset"] = run_offset_seconds + nonblank_events["onset_rel"]
        session_nonblank_index += len(nonblank_events)
        session_trial_number += len(nonblank_events)
        session_nonblank_frames.append(nonblank_events)

    return pd.concat(session_nonblank_frames, ignore_index=True)


def compute_target_special515_first_indices(events_dir: Path, session: str) -> set[int]:
    """Return the session_nonblank_index values for the 50 held-out first special515 presentations."""
    indices: set[int] = set()
    seen: set[str] = set()
    session_nonblank_index = 0
    for run in range(1, RUN_COUNT + 1):
        run_events = load_run_events(events_dir, session, run)
        nonblank_names = run_events.loc[run_events["image_name"] != "blank.jpg", "image_name"].tolist()
        for image_name in nonblank_names:
            if "special515/" in image_name and image_name not in seen:
                seen.add(image_name)
                indices.add(session_nonblank_index)
            session_nonblank_index += 1
    return indices


def compute_trigger_tr(
    onset_rel: float,
    delay_seconds: Optional[float],
    fallback_to_run_end: bool = False,
) -> Optional[int]:
    """Compute the run-local trigger TR for fixed-delay variants, optionally with run-end fallback."""
    if delay_seconds is None:
        return PROCESSED_TRS_PER_RUN - 1
    trigger_tr = int(np.floor((onset_rel + delay_seconds) / TR_LENGTH))
    if not (0 <= trigger_tr < PROCESSED_TRS_PER_RUN):
        if fallback_to_run_end and trigger_tr >= PROCESSED_TRS_PER_RUN:
            return PROCESSED_TRS_PER_RUN - 1
        return None
    return trigger_tr


def compute_session_trigger_tr(
    session_onset: float,
    delay_seconds: Optional[float],
    run: int,
    total_trs: Optional[int] = None,
) -> Optional[int]:
    """Compute the trigger TR in session time for a session-continuous stacked fit."""
    run_offset_tr = (run - 1) * PROCESSED_TRS_PER_RUN
    if delay_seconds is None:
        return run_offset_tr + PROCESSED_TRS_PER_RUN - 1
    trigger_tr = int(np.floor((session_onset + delay_seconds) / TR_LENGTH))
    if total_trs is None:
        total_trs = RUN_COUNT * PROCESSED_TRS_PER_RUN
    if not (0 <= trigger_tr < total_trs):
        return None
    return trigger_tr


def compute_end_of_session_trigger_tr(total_trs: Optional[int] = None) -> int:
    """Return the final valid TR index of the processed stacked session stream."""
    if total_trs is None:
        total_trs = RUN_COUNT * PROCESSED_TRS_PER_RUN
    return total_trs - 1


def compute_run_end_trigger_tr(run: int, total_trs: Optional[int] = None) -> int:
    """Return the final valid run-local TR index for a given run."""
    run_end_tr = run * PROCESSED_TRS_PER_RUN - 1
    if total_trs is None:
        return run_end_tr
    return min(run_end_tr, total_trs - 1)


def compute_window_end_trigger_tr(session_onset: float, window_seconds: float, total_trs: Optional[int] = None) -> int:
    """Return the session TR at the end of a fixed-duration forward window."""
    if total_trs is None:
        total_trs = RUN_COUNT * PROCESSED_TRS_PER_RUN
    trigger_tr = int(np.floor((session_onset + window_seconds) / TR_LENGTH))
    return max(0, min(trigger_tr, total_trs - 1))


def fit_trial_beta(
    run_img: nib.Nifti1Image,
    selected_mask_img: nib.Nifti1Image,
    nonblank_events: pd.DataFrame,
    confounds: np.ndarray,
    current_trial_number: int,
    trigger_tr: int,
    n_jobs: int,
    onset_column: str = "onset_rel",
    trial_number_column: str = "trial_number",
) -> np.ndarray:
    """Fit a nilearn GLM on the acquired prefix and extract one trial's masked beta."""
    current_time = trigger_tr * TR_LENGTH
    cropped_events = nonblank_events.loc[nonblank_events[onset_column] <= current_time].copy()
    cropped_events["trial_type"] = np.where(
        cropped_events[trial_number_column] == current_trial_number,
        "probe",
        "reference",
    )
    glm_events = cropped_events[[onset_column, "duration", "trial_type"]].rename(columns={onset_column: "onset"})
    if glm_events["trial_type"].eq("probe").sum() != 1:
        raise ValueError(
            f"Expected exactly one probe event for {trial_number_column}={current_trial_number}"
        )

    prefix_img = index_img(run_img, slice(0, trigger_tr + 1))
    model = FirstLevelModel(
        t_r=TR_LENGTH,
        slice_time_ref=0,
        hrf_model="glover",
        drift_model="cosine",
        drift_order=1,
        high_pass=0.01,
        mask_img=selected_mask_img,
        signal_scaling=False,
        smoothing_fwhm=None,
        noise_model="ar1",
        n_jobs=n_jobs,
        verbose=0,
        memory_level=1,
        minimize_memory=True,
    )
    model.fit(
        run_imgs=prefix_img,
        events=glm_events,
        confounds=pd.DataFrame(confounds[: trigger_tr + 1]),
    )
    beta_img = model.compute_contrast("probe", output_type="effect_size")
    beta = apply_mask(beta_img, selected_mask_img).astype(np.float32, copy=False)
    if beta.ndim != 1:
        raise ValueError(f"Expected 1D masked beta, got shape {beta.shape}")
    return beta


def build_stacked_session_inputs(session_paths: SessionPaths, session: str) -> Tuple[nib.Nifti1Image, np.ndarray, pd.DataFrame]:
    """Concatenate run images/confounds into one continuous session-level representation."""
    run_imgs: List[nib.Nifti1Image] = []
    run_confounds: List[np.ndarray] = []
    session_nonblank_events = build_session_nonblank_events(session_paths, session)

    for run in range(1, RUN_COUNT + 1):
        print(f"[{session}][stacked] loading run {run:02d}")
        run_img = load_run_image(session_paths.resampled_dir, session, run)
        run_confounds_array = load_run_confounds(session_paths.confounds_dir, session, run)
        run_imgs.append(run_img)
        run_confounds.append(run_confounds_array)

    session_img = concat_imgs(run_imgs)
    session_confounds = np.concatenate(run_confounds, axis=0)
    return session_img, session_confounds, session_nonblank_events


def parse_dicom_time(value: str) -> datetime:
    """Parse the DICOM-style acquisition time strings used in the metadata sidecars."""
    value = value.strip()
    fmt = "%H:%M:%S.%f" if ":" in value else "%H%M%S.%f"
    return datetime.strptime(value, fmt)


def find_nested_acquisition_time_lists(obj: object, out: List[List[str]]) -> None:
    """Recursively collect nested string lists that look like acquisition-time arrays."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key == "AcquisitionTime" and isinstance(value, list):
                out.append(value)
            find_nested_acquisition_time_lists(value, out)
    elif isinstance(obj, list):
        for value in obj:
            find_nested_acquisition_time_lists(value, out)


def extract_processed_inter_run_gap_seconds(data_root: Path, session: str) -> Tuple[List[float], List[float]]:
    """Estimate the inserted inter-run gaps used by the historical processed stream."""
    func_dir = data_root / "raw_bids" / "sub-005" / session / "func"
    json_paths = sorted(func_dir.glob(f"sub-005_{session}_task-C_run-*_bold.json"))
    if len(json_paths) != RUN_COUNT:
        raise FileNotFoundError(f"Expected {RUN_COUNT} raw BIDS bold json files in {func_dir}, found {len(json_paths)}")

    actual_inter_run_deltas: List[float] = []
    inserted_gap_seconds: List[float] = []
    prev_processed_last: Optional[datetime] = None

    for path in json_paths:
        payload = json.loads(path.read_text())
        acquisition_lists: List[List[str]] = []
        find_nested_acquisition_time_lists(payload, acquisition_lists)
        if not acquisition_lists:
            raise ValueError(f"No nested AcquisitionTime lists found in {path}")
        acquisition_times = max(acquisition_lists, key=len)
        if len(acquisition_times) < PROCESSED_TRS_PER_RUN:
            raise ValueError(
                f"{path} only has {len(acquisition_times)} acquisition times, expected at least {PROCESSED_TRS_PER_RUN}"
            )

        run_first = parse_dicom_time(acquisition_times[0])
        run_processed_last = parse_dicom_time(acquisition_times[PROCESSED_TRS_PER_RUN - 1])
        if prev_processed_last is not None:
            delta_seconds = (run_first - prev_processed_last).total_seconds()
            if delta_seconds < 0:
                delta_seconds += timedelta(days=1).total_seconds()
            actual_inter_run_deltas.append(float(delta_seconds))
            inserted_gap_seconds.append(float(max(delta_seconds - TR_LENGTH, 0.0)))
        prev_processed_last = run_processed_last

    if len(inserted_gap_seconds) != RUN_COUNT - 1:
        raise ValueError("Failed to derive the expected number of inter-run gaps")
    return actual_inter_run_deltas, inserted_gap_seconds


def compute_run_offsets_with_gaps(inserted_gap_seconds: List[float]) -> List[float]:
    """Convert per-boundary gap durations into cumulative run start offsets."""
    offsets = [0.0]
    current_offset = 0.0
    for gap_seconds in inserted_gap_seconds:
        current_offset += PROCESSED_TRS_PER_RUN * TR_LENGTH + float(gap_seconds)
        offsets.append(current_offset)
    return offsets


def make_zero_gap_img(reference_img: nib.Nifti1Image, n_vols: int) -> nib.Nifti1Image:
    """Create synthetic zero-valued gap volumes that preserve the reference image geometry."""
    shape_3d = reference_img.shape[:3]
    data = np.zeros(shape_3d + (n_vols,), dtype=np.int16)
    header = reference_img.header.copy()
    header.set_data_dtype(np.int16)
    return nib.Nifti1Image(data, affine=reference_img.affine, header=header)


def build_stacked_session_inputs_with_gaps(
    session_paths: SessionPaths,
    data_root: Path,
    session: str,
) -> Tuple[nib.Nifti1Image, np.ndarray, pd.DataFrame, Dict[str, object]]:
    """Build a stacked session stream that explicitly inserts estimated inter-run gaps."""
    actual_inter_run_deltas, inserted_gap_seconds = extract_processed_inter_run_gap_seconds(data_root, session)
    inserted_gap_trs = [int(round(seconds / TR_LENGTH)) for seconds in inserted_gap_seconds]
    modeled_gap_seconds = [gap_trs * TR_LENGTH for gap_trs in inserted_gap_trs]
    run_offsets_seconds = compute_run_offsets_with_gaps(modeled_gap_seconds)
    session_nonblank_events = build_session_nonblank_events_with_offsets(
        session_paths.events_dir,
        session,
        run_offsets_seconds,
    )

    run_imgs: List[nib.Nifti1Image] = []
    run_confounds: List[np.ndarray] = []

    for run in range(1, RUN_COUNT + 1):
        print(f"[{session}][stack_with_gaps] loading run {run:02d}")
        run_img = load_run_image(session_paths.resampled_dir, session, run)
        run_confounds_array = load_run_confounds(session_paths.confounds_dir, session, run)
        run_imgs.append(run_img)
        run_confounds.append(run_confounds_array)

        if run < RUN_COUNT:
            gap_trs = inserted_gap_trs[run - 1]
            if gap_trs > 0:
                run_imgs.append(make_zero_gap_img(run_img, gap_trs))
                run_confounds.append(np.zeros((gap_trs, run_confounds_array.shape[1]), dtype=run_confounds_array.dtype))

    session_img = concat_imgs(run_imgs)
    session_confounds = np.concatenate(run_confounds, axis=0)
    gap_summary = {
        "actual_inter_run_deltas_seconds": actual_inter_run_deltas,
        "inserted_gap_seconds": modeled_gap_seconds,
        "inserted_gap_trs": inserted_gap_trs,
        "run_offsets_seconds": run_offsets_seconds,
    }
    return session_img, session_confounds, session_nonblank_events, gap_summary


def load_cached_run_assets(
    session_paths: SessionPaths,
    session: str,
    run: int,
    cache: Dict[int, Tuple[nib.Nifti1Image, np.ndarray, pd.DataFrame]],
) -> Tuple[nib.Nifti1Image, np.ndarray, pd.DataFrame]:
    """Load and cache per-run images/confounds/events for repeated boundary-only access."""
    cached = cache.get(run)
    if cached is not None:
        return cached

    print(f"[{session}] loading cached run assets for run {run:02d}")
    run_img = load_run_image(session_paths.resampled_dir, session, run)
    run_confounds = load_run_confounds(session_paths.confounds_dir, session, run)
    run_events = load_run_events(session_paths.events_dir, session, run)
    nonblank_events = run_events.loc[run_events["image_name"] != "blank.jpg"].copy().reset_index(drop=True)
    cache[run] = (run_img, run_confounds, nonblank_events)
    return cache[run]


def build_cross_run_segment(
    session_paths: SessionPaths,
    session: str,
    run_asset_cache: Dict[int, Tuple[nib.Nifti1Image, np.ndarray, pd.DataFrame]],
    start_run: int,
    end_run: int,
    end_tr_within_run: int,
) -> Tuple[nib.Nifti1Image, np.ndarray]:
    """Build the stitched multi-run segment needed when a trigger spills past a run boundary."""
    run_imgs: List[nib.Nifti1Image] = []
    run_confounds: List[np.ndarray] = []
    for run in range(start_run, end_run + 1):
        run_img, run_confounds_array, _ = load_cached_run_assets(session_paths, session, run, run_asset_cache)
        if run < end_run:
            run_imgs.append(run_img)
            run_confounds.append(run_confounds_array)
        else:
            run_imgs.append(index_img(run_img, slice(0, end_tr_within_run + 1)))
            run_confounds.append(run_confounds_array[: end_tr_within_run + 1])
    if len(run_imgs) == 1:
        return run_imgs[0], run_confounds[0]
    return concat_imgs(run_imgs), np.concatenate(run_confounds, axis=0)


def regenerate_variant_run_local(
    session_paths: SessionPaths,
    selected_mask_img: nib.Nifti1Image,
    session: str,
    variant: str,
    delay_seconds: Optional[float],
    n_jobs: int,
    target_session_indices: Optional[set[int]],
    fallback_to_run_end: bool,
) -> Tuple[np.ndarray, pd.DataFrame, Dict[str, object]]:
    """Generate raw single-trial betas independently within each run."""
    all_betas: List[np.ndarray] = []
    metadata_rows: List[Dict[str, object]] = []
    session_nonblank_index = 0
    clipped_count = 0
    generated_count = 0
    target_total = len(target_session_indices) if target_session_indices is not None else None

    for run in range(1, RUN_COUNT + 1):
        print(f"[{session}][{variant}] loading run {run:02d}")
        run_img = load_run_image(session_paths.resampled_dir, session, run)
        run_confounds = load_run_confounds(session_paths.confounds_dir, session, run)
        run_events = load_run_events(session_paths.events_dir, session, run)
        nonblank_events = run_events.loc[run_events["image_name"] != "blank.jpg"].copy().reset_index(drop=True)

        run_generated = 0
        run_clipped = 0
        for run_nonblank_index, row in enumerate(nonblank_events.itertuples(index=False)):
            if target_session_indices is not None and session_nonblank_index not in target_session_indices:
                session_nonblank_index += 1
                continue
            trigger_tr = compute_trigger_tr(
                float(row.onset_rel),
                delay_seconds,
                fallback_to_run_end=fallback_to_run_end,
            )
            if trigger_tr is None:
                run_clipped += 1
                clipped_count += 1
                session_nonblank_index += 1
                continue

            beta = fit_trial_beta(
                run_img=run_img,
                selected_mask_img=selected_mask_img,
                nonblank_events=nonblank_events,
                confounds=run_confounds,
                current_trial_number=int(row.trial_number),
                trigger_tr=trigger_tr,
                n_jobs=n_jobs,
            )
            all_betas.append(beta)
            metadata_rows.append(
                {
                    "session": session,
                    "variant": variant,
                    "stack_across_runs": False,
                    "run": run,
                    "run_nonblank_index": run_nonblank_index,
                    "session_nonblank_index": session_nonblank_index,
                    "trial_number": int(row.trial_number),
                    "image_name": row.image_name,
                    "onset_rel": float(row.onset_rel),
                    "duration": float(row.duration),
                    "trigger_tr": trigger_tr,
                    "trigger_time_seconds": trigger_tr * TR_LENGTH,
                    "trigger_run": run,
                    "trigger_tr_within_run": trigger_tr,
                    "cross_run_trigger": False,
                }
            )
            run_generated += 1
            generated_count += 1
            session_nonblank_index += 1

        print(
            f"[{session}][{variant}] run {run:02d}: generated {run_generated} betas, clipped {run_clipped}"
        )
        if target_total is not None:
            print(
                f"[{session}][{variant}] overall progress: {generated_count}/{target_total} target betas written"
            )

    if not all_betas:
        raise RuntimeError(f"No betas generated for {session} {variant}")

    betas = np.stack(all_betas, axis=0).astype(np.float32, copy=False)
    metadata = pd.DataFrame(metadata_rows)
    summary = {
        "session": session,
        "variant": variant,
        "delay_seconds": delay_seconds,
        "stack_across_runs": False,
        "fallback_to_run_end": bool(fallback_to_run_end),
        "target_special515_first_only": target_session_indices is not None,
        "processed_trs_per_run": PROCESSED_TRS_PER_RUN,
        "generated_beta_count": int(betas.shape[0]),
        "beta_shape": list(betas.shape),
        "clipped_nonblank_trials": int(clipped_count),
    }
    return betas, metadata, summary


def regenerate_variant_stacked_full_session(
    session_paths: SessionPaths,
    selected_mask_img: nib.Nifti1Image,
    session: str,
    variant: str,
    delay_seconds: Optional[float],
    n_jobs: int,
    target_session_indices: Optional[set[int]],
) -> Tuple[np.ndarray, pd.DataFrame, Dict[str, object]]:
    """Generate betas from a session-continuous GLM built from stacked run inputs."""
    session_img, session_confounds, session_nonblank_events = build_stacked_session_inputs(session_paths, session)
    return regenerate_variant_stacked_full_session_from_session_inputs(
        selected_mask_img=selected_mask_img,
        session=session,
        variant=variant,
        delay_seconds=delay_seconds,
        n_jobs=n_jobs,
        target_session_indices=target_session_indices,
        session_img=session_img,
        session_confounds=session_confounds,
        session_nonblank_events=session_nonblank_events,
        stack_mode="full_session",
        extra_summary=None,
    )


def regenerate_variant_stacked_full_session_from_session_inputs(
    selected_mask_img: nib.Nifti1Image,
    session: str,
    variant: str,
    delay_seconds: Optional[float],
    n_jobs: int,
    target_session_indices: Optional[set[int]],
    session_img: nib.Nifti1Image,
    session_confounds: np.ndarray,
    session_nonblank_events: pd.DataFrame,
    stack_mode: str,
    extra_summary: Optional[Dict[str, object]],
    clip_trigger_to_run_end: bool = False,
) -> Tuple[np.ndarray, pd.DataFrame, Dict[str, object]]:
    """Generate stacked betas from prebuilt session inputs to avoid repeated concatenation work."""

    all_betas: List[np.ndarray] = []
    metadata_rows: List[Dict[str, object]] = []
    clipped_count = 0
    cross_run_count = 0
    total_trs = int(session_confounds.shape[0])
    target_total = len(target_session_indices) if target_session_indices is not None else len(session_nonblank_events)
    generated_count = 0
    report_every = 10 if target_total <= 100 else 50

    for row in session_nonblank_events.itertuples(index=False):
        if target_session_indices is not None and int(row.session_nonblank_index) not in target_session_indices:
            continue
        if variant == "end_of_session":
            trigger_tr = compute_end_of_session_trigger_tr()
        elif variant.startswith("end_of_") and delay_seconds is not None:
            trigger_tr = compute_window_end_trigger_tr(
                session_onset=float(row.session_onset),
                window_seconds=float(delay_seconds),
                total_trs=total_trs,
            )
        else:
            trigger_tr = compute_session_trigger_tr(
                session_onset=float(row.session_onset),
                delay_seconds=delay_seconds,
                run=int(row.run),
                total_trs=total_trs,
            )
        if trigger_tr is None:
            clipped_count += 1
            continue
        if clip_trigger_to_run_end:
            trigger_tr = min(trigger_tr, compute_run_end_trigger_tr(int(row.run), total_trs=total_trs))

        trigger_run = trigger_tr // PROCESSED_TRS_PER_RUN + 1
        trigger_tr_within_run = trigger_tr % PROCESSED_TRS_PER_RUN
        cross_run_trigger = trigger_run != int(row.run)
        if cross_run_trigger:
            cross_run_count += 1

        beta = fit_trial_beta(
            run_img=session_img,
            selected_mask_img=selected_mask_img,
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
                "session": session,
                "variant": variant,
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
                "trigger_time_seconds": trigger_tr * TR_LENGTH,
                "trigger_run": int(trigger_run),
                "trigger_tr_within_run": int(trigger_tr_within_run),
                "cross_run_trigger": bool(cross_run_trigger),
            }
        )
        generated_count += 1
        if generated_count % report_every == 0 or generated_count == target_total:
            pct = 100.0 * generated_count / max(target_total, 1)
            print(
                f"[{session}][{variant}][stacked] generated {generated_count}/{target_total} betas "
                f"({pct:.1f}%)"
            )

    if not all_betas:
        raise RuntimeError(f"No betas generated for {session} {variant} (stacked)")

    betas = np.stack(all_betas, axis=0).astype(np.float32, copy=False)
    metadata = pd.DataFrame(metadata_rows)
    summary = {
        "session": session,
        "variant": variant,
        "delay_seconds": delay_seconds,
        "stack_across_runs": True,
        "stack_mode": stack_mode,
        "target_special515_first_only": target_session_indices is not None,
        "processed_trs_per_run": PROCESSED_TRS_PER_RUN,
        "total_processed_trs": total_trs,
        "generated_beta_count": int(betas.shape[0]),
        "beta_shape": list(betas.shape),
        "clipped_nonblank_trials": int(clipped_count),
        "cross_run_trigger_count": int(cross_run_count),
    }
    if extra_summary is not None:
        summary.update(extra_summary)
    return betas, metadata, summary


def regenerate_variant_stacked_boundary_only(
    session_paths: SessionPaths,
    selected_mask_img: nib.Nifti1Image,
    session: str,
    variant: str,
    delay_seconds: Optional[float],
    n_jobs: int,
    target_session_indices: Optional[set[int]],
) -> Tuple[np.ndarray, pd.DataFrame, Dict[str, object]]:
    """Keep same-run trials run-local and only stitch the trials that overflow a run end."""
    session_nonblank_events = build_session_nonblank_events(session_paths, session)
    run_asset_cache: Dict[int, Tuple[nib.Nifti1Image, np.ndarray, pd.DataFrame]] = {}

    all_betas: List[np.ndarray] = []
    metadata_rows: List[Dict[str, object]] = []
    clipped_count = 0
    cross_run_count = 0
    same_run_local_count = 0
    total_trs = RUN_COUNT * PROCESSED_TRS_PER_RUN
    target_total = len(target_session_indices) if target_session_indices is not None else len(session_nonblank_events)
    generated_count = 0
    report_every = 10 if target_total <= 100 else 50

    for row in session_nonblank_events.itertuples(index=False):
        if target_session_indices is not None and int(row.session_nonblank_index) not in target_session_indices:
            continue
        if variant == "end_of_session":
            trigger_tr = compute_end_of_session_trigger_tr()
        elif variant.startswith("end_of_") and delay_seconds is not None:
            trigger_tr = compute_window_end_trigger_tr(
                session_onset=float(row.session_onset),
                window_seconds=float(delay_seconds),
                total_trs=total_trs,
            )
        else:
            trigger_tr = compute_session_trigger_tr(
                session_onset=float(row.session_onset),
                delay_seconds=delay_seconds,
                run=int(row.run),
                total_trs=total_trs,
            )
        if trigger_tr is None:
            clipped_count += 1
            continue

        trigger_run = trigger_tr // PROCESSED_TRS_PER_RUN + 1
        trigger_tr_within_run = trigger_tr % PROCESSED_TRS_PER_RUN
        cross_run_trigger = trigger_run != int(row.run)

        if cross_run_trigger:
            cross_run_count += 1
            segment_img, segment_confounds = build_cross_run_segment(
                session_paths=session_paths,
                session=session,
                run_asset_cache=run_asset_cache,
                start_run=int(row.run),
                end_run=int(trigger_run),
                end_tr_within_run=int(trigger_tr_within_run),
            )
            current_run_offset = (int(row.run) - 1) * PROCESSED_TRS_PER_RUN * TR_LENGTH
            current_time = trigger_tr * TR_LENGTH
            segment_events = session_nonblank_events.loc[
                (session_nonblank_events["run"] >= int(row.run))
                & (session_nonblank_events["run"] <= int(trigger_run))
                & (session_nonblank_events["session_onset"] <= current_time)
            ].copy()
            segment_events["segment_onset"] = segment_events["session_onset"] - current_run_offset
            beta = fit_trial_beta(
                run_img=segment_img,
                selected_mask_img=selected_mask_img,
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
            run_img, run_confounds, run_nonblank_events = load_cached_run_assets(
                session_paths=session_paths,
                session=session,
                run=int(row.run),
                cache=run_asset_cache,
            )
            beta = fit_trial_beta(
                run_img=run_img,
                selected_mask_img=selected_mask_img,
                nonblank_events=run_nonblank_events,
                confounds=run_confounds,
                current_trial_number=int(row.trial_number),
                trigger_tr=int(trigger_tr_within_run),
                n_jobs=n_jobs,
            )

        all_betas.append(beta)
        metadata_rows.append(
            {
                "session": session,
                "variant": variant,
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
                "trigger_time_seconds": trigger_tr * TR_LENGTH,
                "trigger_run": int(trigger_run),
                "trigger_tr_within_run": int(trigger_tr_within_run),
                "cross_run_trigger": bool(cross_run_trigger),
            }
        )
        generated_count += 1
        if generated_count % report_every == 0 or generated_count == target_total:
            pct = 100.0 * generated_count / max(target_total, 1)
            print(
                f"[{session}][{variant}][boundary_only] generated {generated_count}/{target_total} betas "
                f"({pct:.1f}%, same-run={same_run_local_count}, cross-run={cross_run_count})"
            )

    if not all_betas:
        raise RuntimeError(f"No betas generated for {session} {variant} (boundary_only)")

    betas = np.stack(all_betas, axis=0).astype(np.float32, copy=False)
    metadata = pd.DataFrame(metadata_rows)
    summary = {
        "session": session,
        "variant": variant,
        "delay_seconds": delay_seconds,
        "stack_across_runs": True,
        "stack_mode": "boundary_only",
        "target_special515_first_only": target_session_indices is not None,
        "processed_trs_per_run": PROCESSED_TRS_PER_RUN,
        "total_processed_trs": total_trs,
        "generated_beta_count": int(betas.shape[0]),
        "beta_shape": list(betas.shape),
        "clipped_nonblank_trials": int(clipped_count),
        "cross_run_trigger_count": int(cross_run_count),
        "same_run_local_count": int(same_run_local_count),
        "stitched_cross_run_count": int(cross_run_count),
    }
    return betas, metadata, summary


def build_session_window_segment(
    session_img: nib.Nifti1Image,
    session_confounds: np.ndarray,
    session_nonblank_events: pd.DataFrame,
    start_tr: int,
    end_tr: int,
) -> Tuple[nib.Nifti1Image, np.ndarray, pd.DataFrame]:
    """Build the session segment spanning one forward window used by moving-window variants."""
    start_time = start_tr * TR_LENGTH
    end_time = end_tr * TR_LENGTH
    segment_img = index_img(session_img, slice(start_tr, end_tr + 1))
    segment_confounds = session_confounds[start_tr : end_tr + 1]
    segment_events = session_nonblank_events.loc[
        (session_nonblank_events["session_onset"] >= start_time)
        & (session_nonblank_events["session_onset"] <= end_time)
    ].copy()
    segment_events["segment_onset"] = segment_events["session_onset"] - start_time
    return segment_img, segment_confounds, segment_events


def regenerate_variant_stacked_windowed(
    session_paths: SessionPaths,
    selected_mask_img: nib.Nifti1Image,
    session: str,
    variant: str,
    window_seconds: float,
    n_jobs: int,
    target_session_indices: Optional[set[int]],
) -> Tuple[np.ndarray, pd.DataFrame, Dict[str, object]]:
    """Generate moving-window stacked betas using freshly built session inputs."""
    session_img, session_confounds, session_nonblank_events = build_stacked_session_inputs(session_paths, session)
    return regenerate_variant_stacked_windowed_from_session_inputs(
        selected_mask_img=selected_mask_img,
        session=session,
        variant=variant,
        window_seconds=window_seconds,
        n_jobs=n_jobs,
        target_session_indices=target_session_indices,
        session_img=session_img,
        session_confounds=session_confounds,
        session_nonblank_events=session_nonblank_events,
        gap_summary=None,
    )


def regenerate_variant_stacked_windowed_from_session_inputs(
    selected_mask_img: nib.Nifti1Image,
    session: str,
    variant: str,
    window_seconds: float,
    n_jobs: int,
    target_session_indices: Optional[set[int]],
    session_img: nib.Nifti1Image,
    session_confounds: np.ndarray,
    session_nonblank_events: pd.DataFrame,
    gap_summary: Optional[Dict[str, object]],
    clip_trigger_to_run_end: bool = False,
) -> Tuple[np.ndarray, pd.DataFrame, Dict[str, object]]:
    """Generate moving-window stacked betas from prebuilt session inputs."""

    all_betas: List[np.ndarray] = []
    metadata_rows: List[Dict[str, object]] = []
    total_trs = int(session_confounds.shape[0])
    target_total = len(target_session_indices) if target_session_indices is not None else len(session_nonblank_events)
    generated_count = 0
    report_every = 10 if target_total <= 100 else 50

    for row in session_nonblank_events.itertuples(index=False):
        if target_session_indices is not None and int(row.session_nonblank_index) not in target_session_indices:
            continue

        start_tr = int(np.floor(float(row.session_onset) / TR_LENGTH))
        end_tr = compute_window_end_trigger_tr(
            float(row.session_onset),
            float(window_seconds),
            total_trs=total_trs,
        )
        if clip_trigger_to_run_end:
            end_tr = min(end_tr, compute_run_end_trigger_tr(int(row.run), total_trs=total_trs))
        segment_img, segment_confounds, segment_events = build_session_window_segment(
            session_img=session_img,
            session_confounds=session_confounds,
            session_nonblank_events=session_nonblank_events,
            start_tr=start_tr,
            end_tr=end_tr,
        )

        beta = fit_trial_beta(
            run_img=segment_img,
            selected_mask_img=selected_mask_img,
            nonblank_events=segment_events,
            confounds=segment_confounds,
            current_trial_number=int(row.session_trial_number),
            trigger_tr=int(segment_confounds.shape[0] - 1),
            n_jobs=n_jobs,
            onset_column="segment_onset",
            trial_number_column="session_trial_number",
        )
        all_betas.append(beta)
        metadata_rows.append(
            {
                "session": session,
                "variant": variant,
                "stack_across_runs": True,
                "stack_mode": "windowed",
                "window_seconds": float(window_seconds),
                "run": int(row.run),
                "run_nonblank_index": int(row.run_nonblank_index),
                "session_nonblank_index": int(row.session_nonblank_index),
                "trial_number": int(row.trial_number),
                "session_trial_number": int(row.session_trial_number),
                "image_name": row.image_name,
                "onset_rel": float(row.onset_rel),
                "session_onset": float(row.session_onset),
                "duration": float(row.duration),
                "window_start_tr": int(start_tr),
                "window_end_tr": int(end_tr),
                "window_duration_seconds": float((end_tr - start_tr + 1) * TR_LENGTH),
                "trigger_tr": int(end_tr),
                "trigger_time_seconds": float(end_tr * TR_LENGTH),
                "trigger_run": int(end_tr // PROCESSED_TRS_PER_RUN + 1),
                "trigger_tr_within_run": int(end_tr % PROCESSED_TRS_PER_RUN),
                "cross_run_trigger": bool((end_tr // PROCESSED_TRS_PER_RUN + 1) != int(row.run)),
            }
        )
        generated_count += 1
        if generated_count % report_every == 0 or generated_count == target_total:
            pct = 100.0 * generated_count / max(target_total, 1)
            print(
                f"[{session}][{variant}][windowed] generated {generated_count}/{target_total} betas "
                f"({pct:.1f}%)"
            )

    if not all_betas:
        raise RuntimeError(f"No betas generated for {session} {variant} (windowed)")

    betas = np.stack(all_betas, axis=0).astype(np.float32, copy=False)
    metadata = pd.DataFrame(metadata_rows)
    summary = {
        "session": session,
        "variant": variant,
        "delay_seconds": float(window_seconds),
        "window_seconds": float(window_seconds),
        "stack_across_runs": True,
        "stack_mode": "with_gaps" if gap_summary is not None else "windowed",
        "target_special515_first_only": target_session_indices is not None,
        "processed_trs_per_run": PROCESSED_TRS_PER_RUN,
        "total_processed_trs": total_trs,
        "generated_beta_count": int(betas.shape[0]),
        "beta_shape": list(betas.shape),
        "clipped_nonblank_trials": 0,
    }
    if gap_summary is not None:
        summary.update(gap_summary)
    return betas, metadata, summary


def regenerate_variant_stacked(
    session_paths: SessionPaths,
    data_root: Path,
    selected_mask_img: nib.Nifti1Image,
    session: str,
    variant: str,
    delay_seconds: Optional[float],
    n_jobs: int,
    target_session_indices: Optional[set[int]],
    stack_mode: str = "full_session",
) -> Tuple[np.ndarray, pd.DataFrame, Dict[str, object]]:
    """Dispatch stacked generation to the requested stack mode and variant family."""
    # Persistent-state path:
    # build one continuous session-level image/confound/event representation,
    # then fit each trial against that growing session prefix while clipping any
    # overshooting trigger back to the source run end.
    if stack_mode == "persistent_state":
        session_img, session_confounds, session_nonblank_events = build_stacked_session_inputs(
            session_paths,
            session,
        )
        if variant in {"end_of_60s", "end_of_120s", "end_of_180s", "end_of_240s"}:
            return regenerate_variant_stacked_full_session_from_session_inputs(
                selected_mask_img=selected_mask_img,
                session=session,
                variant=variant,
                delay_seconds=delay_seconds,
                n_jobs=n_jobs,
                target_session_indices=target_session_indices,
                session_img=session_img,
                session_confounds=session_confounds,
                session_nonblank_events=session_nonblank_events,
                stack_mode="persistent_state",
                extra_summary={"window_seconds": float(delay_seconds)},
                clip_trigger_to_run_end=True,
            )
        return regenerate_variant_stacked_full_session_from_session_inputs(
            selected_mask_img=selected_mask_img,
            session=session,
            variant=variant,
            delay_seconds=delay_seconds,
            n_jobs=n_jobs,
            target_session_indices=target_session_indices,
            session_img=session_img,
            session_confounds=session_confounds,
            session_nonblank_events=session_nonblank_events,
            stack_mode="persistent_state",
            extra_summary=None,
            clip_trigger_to_run_end=True,
        )
    # Legacy stacked modes kept here as commented reference instead of deleted:
    #
    # if stack_mode in {"with_end", "persistent_state"}:
    #     ...
    # if stack_mode == "with_gaps":
    #     ...
    #
    # Older non-current variants also remain documented in the historical branch:
    # "end_of_session", "end_of_300s"
    if variant in {"end_of_60s", "end_of_120s", "end_of_180s", "end_of_240s"}:
        if delay_seconds is None:
            raise ValueError(f"{variant} requires a numeric window")
        return regenerate_variant_stacked_windowed(
            session_paths=session_paths,
            selected_mask_img=selected_mask_img,
            session=session,
            variant=variant,
            window_seconds=float(delay_seconds),
            n_jobs=n_jobs,
            target_session_indices=target_session_indices,
        )
    raise ValueError(f"Unsupported stack_mode for current workflow: {stack_mode}")


def regenerate_variant(
    root: Path,
    data_root: Path,
    session: str,
    variant: str,
    output_dir: Path,
    n_jobs: int,
    stack_across_runs: bool,
    target_special515_first_only: bool,
    stack_mode: str,
    fallback_to_run_end: bool,
) -> Dict[str, object]:
    """Top-level entrypoint for generating one variant and writing its artifacts to disk."""
    session_paths = resolve_session_paths(root, session)
    delay_seconds = VARIANT_DELAYS[variant]
    mask_img = nib.load(str(data_root / "sub-005_final_mask.nii.gz"))
    voxel_mask = np.load(data_root / "sub-005_ses-01_task-C_relmask.npy")
    selected_mask_img = build_selected_mask(mask_img, voxel_mask)
    target_session_indices = None
    if target_special515_first_only:
        target_session_indices = compute_target_special515_first_indices(session_paths.events_dir, session)
    if stack_across_runs:
        betas, metadata, summary = regenerate_variant_stacked(
            session_paths=session_paths,
            data_root=data_root,
            selected_mask_img=selected_mask_img,
            session=session,
            variant=variant,
            delay_seconds=delay_seconds,
            n_jobs=n_jobs,
            target_session_indices=target_session_indices,
            stack_mode=stack_mode,
        )
    else:
        betas, metadata, summary = regenerate_variant_run_local(
            session_paths=session_paths,
            selected_mask_img=selected_mask_img,
            session=session,
            variant=variant,
            delay_seconds=delay_seconds,
            n_jobs=n_jobs,
            target_session_indices=target_session_indices,
            fallback_to_run_end=fallback_to_run_end,
        )
    summary = write_generated_outputs(
        output_dir=output_dir,
        session=session,
        label=variant,
        betas=betas,
        metadata=metadata,
        summary=summary,
    )
    print(f"[{session}][{variant}] wrote {summary['beta_path']}")
    return summary


def write_generated_outputs(
    output_dir: Path,
    session: str,
    label: str,
    betas: np.ndarray,
    metadata: pd.DataFrame,
    summary: Dict[str, object],
) -> Dict[str, object]:
    """Persist generated betas, metadata, and summary JSON under a consistent naming scheme."""
    output_dir.mkdir(parents=True, exist_ok=True)
    beta_path = output_dir / f"{session}_{label}_betas.npy"
    metadata_path = output_dir / f"{session}_{label}_metadata.csv"
    summary_path = output_dir / f"{session}_{label}_summary.json"

    np.save(beta_path, betas)
    metadata.to_csv(metadata_path, index=False)
    summary = dict(summary)
    summary.update(
        {
            "metadata_path": str(metadata_path),
            "beta_path": str(beta_path),
        }
    )
    summary_path.write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    """Generate all requested variants and write a bundle summary for the batch."""
    args = parse_args()
    root = Path(__file__).resolve().parent
    summaries = []
    for variant in args.variants:
        summaries.append(
            regenerate_variant(
                root=root,
                data_root=args.data_root,
                session=args.session,
                variant=variant,
                output_dir=args.output_dir,
                n_jobs=args.n_jobs,
                stack_across_runs=args.stack_across_runs,
                target_special515_first_only=args.target_special515_first_only,
                stack_mode=args.stack_mode,
                fallback_to_run_end=args.fallback_to_run_end,
            )
        )
    bundle_path = args.output_dir / f"{args.session}_bundle_summary.json"
    bundle_path.write_text(json.dumps({"session": args.session, "variants": summaries}, indent=2))
    print(f"\nWrote bundle summary to {bundle_path}")


if __name__ == "__main__":
    main()
