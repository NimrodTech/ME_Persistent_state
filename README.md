# Paper-Style and Persistent-State Pipeline

This document explains the core code used in this workspace to reproduce the
paper-style real-time retrieval results and the persistent-state variant.

It focuses on the current core scripts:

- `regenerate_paper_realtime_betas.py`
- `run_mindeye_paper_realtime_eval.py`
- `run_mindeye_full_bank_retrieval.py`
- `run_mindeye_offline_retrieval.py`

It also documents the optional wrapper scripts that automate common batches:

- `run_paper_stacked_variant_comparison.py`
- `run_moving_window_variants_nostack_with_progress.py`
- `run_moving_window_variants_with_progress.py`

## Files Needed Relative To The Code Directory

The commands in this section assume you run them from the directory containing
the scripts, and that the required inputs exist in the following relative
locations:

- retrieval checkpoint:
  - `last.pth`
- final-mask image:
  - `3t/data/sub-005_final_mask.nii.gz`
- relmask voxel selector:
  - `3t/data/sub-005_ses-01_task-C_relmask.npy`
- event files:
  - `3t/data/events/sub-005_<session>_task-C_run-XX_events.tsv`
- resampled fMRI volumes:
  - `3t/data/realtimemindeye2/local_derivatives_ses_3/local_derivatives_ses_3/motion_corrected_resampled/...`
- motion/confound files:
  - `3t/data/realtimemindeye2/local_derivatives_ses_3/local_derivatives_ses_3/motion_corrected/...`
- stimulus image files referenced by the event tables:
  - stored under `3t/data/...`
  - for example, event rows that reference `all_stimuli/special515/...` expect
    those files to exist under `3t/data/all_stimuli/special515/...`
- OpenCLIP cache directory:
  - `rt_all_data/open_clip_cache`
  - if it does not already contain the needed model files, the OpenCLIP code
    may need to populate it the first time

The commands also assume these writable output locations exist or can be
created relative to the same script directory:

- `outputs/paper_realtime_betas_fallback`
- `outputs/mindeye_paper_realtime_eval_lastpth_fallback`
- `outputs/paper_realtime_betas_persistent_state`
- `outputs/mindeye_paper_realtime_eval_persistent_state`
- `outputs/mindeye_full_bank_retrieval`

In other words, the intended layout is:

```text
<code directory>/
  last.pth
  regenerate_paper_realtime_betas.py
  run_mindeye_paper_realtime_eval.py
  run_mindeye_full_bank_retrieval.py
  run_mindeye_offline_retrieval.py
  3t/
    data/
      sub-005_final_mask.nii.gz
      sub-005_ses-01_task-C_relmask.npy
      events/
      model/
      realtimemindeye2/
      all_stimuli/
  rt_all_data/
    open_clip_cache/
  outputs/
```

## Quick Run

If you want the essential end-to-end workflow using only the core scripts, run
the commands below from the workspace root in this order.

These commands generate and evaluate:

- paper-style betas and retrieval results
- persistent-state betas and retrieval results
- all current variants:
  - `fast`
  - `slow`
  - `end_of_run`
  - `end_of_60s`
  - `end_of_120s`
  - `end_of_180s`
  - `end_of_240s`

Final outputs from these commands:

- paper-style betas:
  - `outputs/paper_realtime_betas_fallback`
- paper-style evaluation summary:
  - `outputs/mindeye_paper_realtime_eval_lastpth_fallback`
- persistent-state betas:
  - `outputs/paper_realtime_betas_persistent_state`
- persistent-state evaluation summary:
  - `outputs/mindeye_paper_realtime_eval_persistent_state`

### PowerShell

1. Generate paper-style betas:

```powershell
python regenerate_paper_realtime_betas.py `
  --session ses-03 `
  --variants fast slow end_of_run end_of_60s end_of_120s end_of_180s end_of_240s `
  --fallback-to-run-end `
  --output-dir outputs/paper_realtime_betas_fallback
```

2. Evaluate paper-style betas:

```powershell
python run_mindeye_paper_realtime_eval.py `
  --checkpoint last.pth `
  --data-root 3t/data `
  --test-session ses-03 `
  --beta-dir outputs/paper_realtime_betas_fallback `
  --variants fast slow end_of_run end_of_60s end_of_120s end_of_180s end_of_240s `
  --query-zscore-mode cumulative `
  --brain-batch-size 8 `
  --image-batch-size 2 `
  --device cpu `
  --open-clip-cache rt_all_data/open_clip_cache `
  --image-bank-cache-dir outputs/mindeye_full_bank_retrieval `
  --output-dir outputs/mindeye_paper_realtime_eval_lastpth_fallback
```

3. Generate persistent-state betas:

```powershell
python regenerate_paper_realtime_betas.py `
  --session ses-03 `
  --variants fast slow end_of_run end_of_60s end_of_120s end_of_180s end_of_240s `
  --stack-across-runs `
  --stack-mode persistent_state `
  --output-dir outputs/paper_realtime_betas_persistent_state
```

4. Evaluate persistent-state betas:

```powershell
python run_mindeye_paper_realtime_eval.py `
  --checkpoint last.pth `
  --data-root 3t/data `
  --test-session ses-03 `
  --beta-dir outputs/paper_realtime_betas_persistent_state `
  --variants fast slow end_of_run end_of_60s end_of_120s end_of_180s end_of_240s `
  --query-zscore-mode cumulative `
  --brain-batch-size 8 `
  --image-batch-size 2 `
  --device cpu `
  --open-clip-cache rt_all_data/open_clip_cache `
  --image-bank-cache-dir outputs/mindeye_full_bank_retrieval `
  --output-dir outputs/mindeye_paper_realtime_eval_persistent_state
```

### macOS/Linux (bash or zsh)

1. Generate paper-style betas:

```bash
python regenerate_paper_realtime_betas.py \
  --session ses-03 \
  --variants fast slow end_of_run end_of_60s end_of_120s end_of_180s end_of_240s \
  --fallback-to-run-end \
  --output-dir outputs/paper_realtime_betas_fallback
```

2. Evaluate paper-style betas:

```bash
python run_mindeye_paper_realtime_eval.py \
  --checkpoint last.pth \
  --data-root 3t/data \
  --test-session ses-03 \
  --beta-dir outputs/paper_realtime_betas_fallback \
  --variants fast slow end_of_run end_of_60s end_of_120s end_of_180s end_of_240s \
  --query-zscore-mode cumulative \
  --brain-batch-size 8 \
  --image-batch-size 2 \
  --device cpu \
  --open-clip-cache rt_all_data/open_clip_cache \
  --image-bank-cache-dir outputs/mindeye_full_bank_retrieval \
  --output-dir outputs/mindeye_paper_realtime_eval_lastpth_fallback
```

3. Generate persistent-state betas:

```bash
python regenerate_paper_realtime_betas.py \
  --session ses-03 \
  --variants fast slow end_of_run end_of_60s end_of_120s end_of_180s end_of_240s \
  --stack-across-runs \
  --stack-mode persistent_state \
  --output-dir outputs/paper_realtime_betas_persistent_state
```

4. Evaluate persistent-state betas:

```bash
python run_mindeye_paper_realtime_eval.py \
  --checkpoint last.pth \
  --data-root 3t/data \
  --test-session ses-03 \
  --beta-dir outputs/paper_realtime_betas_persistent_state \
  --variants fast slow end_of_run end_of_60s end_of_120s end_of_180s end_of_240s \
  --query-zscore-mode cumulative \
  --brain-batch-size 8 \
  --image-batch-size 2 \
  --device cpu \
  --open-clip-cache rt_all_data/open_clip_cache \
  --image-bank-cache-dir outputs/mindeye_full_bank_retrieval \
  --output-dir outputs/mindeye_paper_realtime_eval_persistent_state
```

## What The Pipeline Does

At a high level, the pipeline works in two stages:

1. Generate single-trial fMRI beta vectors in the 2792-voxel space expected by
   the MindEye retrieval checkpoint.
2. Evaluate those beta vectors by mapping them into CLIP-like embedding space
   and retrieving the correct held-out images.

The difference between the two main conditions is in beta generation:

- `paper-style`
  Each run is fit independently. The GLM resets at each run boundary. With
  run-end fallback enabled, if a requested delay or window endpoint would go
  past the end of the source run, the beta is estimated using all data
  available up to that run's final processed TR instead of dropping the trial.
- `persistent_state`
  The GLM fitting context is continuous across runs. When a trial is evaluated,
  all prior session data remain in the fit, but the trial's requested endpoint
  is still clipped to the end of its originating run if it would overshoot.

## Core Files

### 1. `regenerate_paper_realtime_betas.py`

Purpose:

- reads resampled fMRI volumes, event files, and motion/confound regressors
- fits a nilearn `FirstLevelModel` for each requested trial at the requested
  delay/window
- writes raw single-trial betas in the retrieval checkpoint's 2792-voxel space

Required inputs:

- final-mask image:
  - `3t/data/sub-005_final_mask.nii.gz`
- relmask voxel selector:
  - `3t/data/sub-005_ses-01_task-C_relmask.npy`
- event files:
  - `3t/data/events/sub-005_<session>_task-C_run-XX_events.tsv`
- resampled fMRI volumes:
  - `3t/data/realtimemindeye2/local_derivatives_ses_*/.../motion_corrected_resampled`
- motion/confound files:
  - `3t/data/realtimemindeye2/local_derivatives_ses_*/.../motion_corrected`

What it writes:

- one beta array per variant:
  - example: `outputs/paper_realtime_betas_fallback/ses-03_slow_betas.npy`
- one metadata table per variant:
  - example: `outputs/paper_realtime_betas_fallback/ses-03_slow_metadata.csv`
- one summary JSON per variant:
  - example: `outputs/paper_realtime_betas_fallback/ses-03_slow_summary.json`

What those outputs are:

- `*_betas.npy`
  a 2D `float32` array of shape `[n_generated_trials, 2792]`
- `*_metadata.csv`
  one row per beta, including the run, image name, session ordering, trigger
  timing, and whether the trial crossed a run boundary
- `*_summary.json`
  a summary of the generation mode, beta shape, counts, and output paths

Example usage, paper-style:

PowerShell:

```powershell
python regenerate_paper_realtime_betas.py `
  --session ses-03 `
  --variants fast slow end_of_run `
  --fallback-to-run-end `
  --output-dir outputs/paper_realtime_betas_fallback
```

macOS/Linux (bash or zsh):

```bash
python regenerate_paper_realtime_betas.py \
  --session ses-03 \
  --variants fast slow end_of_run \
  --fallback-to-run-end \
  --output-dir outputs/paper_realtime_betas_fallback
```

Example usage, persistent-state:

PowerShell:

```powershell
python regenerate_paper_realtime_betas.py `
  --session ses-03 `
  --variants fast slow end_of_run `
  --stack-across-runs `
  --stack-mode persistent_state `
  --output-dir outputs/paper_realtime_betas_persistent_state
```

macOS/Linux (bash or zsh):

```bash
python regenerate_paper_realtime_betas.py \
  --session ses-03 \
  --variants fast slow end_of_run \
  --stack-across-runs \
  --stack-mode persistent_state \
  --output-dir outputs/paper_realtime_betas_persistent_state
```

Example usage, paper-style moving windows:

PowerShell:

```powershell
python regenerate_paper_realtime_betas.py `
  --session ses-03 `
  --variants end_of_60s end_of_120s end_of_180s end_of_240s `
  --fallback-to-run-end `
  --output-dir outputs/window_paper_style_prefix_lastpth/paper_realtime_betas
```

macOS/Linux (bash or zsh):

```bash
python regenerate_paper_realtime_betas.py \
  --session ses-03 \
  --variants end_of_60s end_of_120s end_of_180s end_of_240s \
  --fallback-to-run-end \
  --output-dir outputs/window_paper_style_prefix_lastpth/paper_realtime_betas
```

### 2. `run_mindeye_paper_realtime_eval.py`

Purpose:

- loads the generated beta vectors and their metadata
- applies the chosen z-scoring mode
- encodes the beta vectors with the MindEye retrieval model
- retrieves against the held-out first-presentation `special515` image bank
- computes image-retrieval and brain-retrieval metrics

Required inputs:

- a beta directory containing the generated trial betas you want to evaluate
  - this can be the output of `regenerate_paper_realtime_betas.py`
  - or it can be an already-existing beta directory if you are starting at the
    evaluation step
  - example:
    `outputs/paper_realtime_betas_fallback`
  - this directory must contain files like:
    - `ses-03_fast_betas.npy`
    - `ses-03_fast_metadata.csv`
- a retrieval checkpoint:
  - usually `last.pth`
  - or the exact HF checkpoint under `3t/data/model/...`
- event files:
  - `3t/data/events`
- either a prebuilt image-bank cache in:
  - `outputs/mindeye_full_bank_retrieval`
  - specifically files like:
    - `ses-03_image_bank_names.json`
    - `ses-03_image_bank_tokens_fp16.npy`
- or, if that image-bank cache does not already exist, the files needed to
  build it on demand:
  - stimulus images under `3t/data`
  - event files in `3t/data/events`
  - OpenCLIP cache, usually `rt_all_data/open_clip_cache`

How it depends on the previous step:

- if you are running the full pipeline from scratch, this script consumes the
  single-trial beta vectors produced by `regenerate_paper_realtime_betas.py`
- more specifically, it reads the `*_betas.npy` arrays and `*_metadata.csv`
  tables for each requested variant
- if you already have those beta arrays and metadata tables, you can start here
  without rerunning beta generation

What it writes:

- a summary JSON containing retrieval metrics for each variant
  - example:
    `outputs/mindeye_paper_realtime_eval_lastpth_fallback/last_ses-03_paper_realtime_eval.json`

Example usage, paper-style:

PowerShell:

```powershell
python run_mindeye_paper_realtime_eval.py `
  --checkpoint last.pth `
  --data-root 3t/data `
  --test-session ses-03 `
  --beta-dir outputs/paper_realtime_betas_fallback `
  --variants fast slow end_of_run `
  --query-zscore-mode cumulative `
  --brain-batch-size 8 `
  --image-batch-size 2 `
  --device cpu `
  --open-clip-cache rt_all_data/open_clip_cache `
  --image-bank-cache-dir outputs/mindeye_full_bank_retrieval `
  --output-dir outputs/mindeye_paper_realtime_eval_lastpth_fallback
```

macOS/Linux (bash or zsh):

```bash
python run_mindeye_paper_realtime_eval.py \
  --checkpoint last.pth \
  --data-root 3t/data \
  --test-session ses-03 \
  --beta-dir outputs/paper_realtime_betas_fallback \
  --variants fast slow end_of_run \
  --query-zscore-mode cumulative \
  --brain-batch-size 8 \
  --image-batch-size 2 \
  --device cpu \
  --open-clip-cache rt_all_data/open_clip_cache \
  --image-bank-cache-dir outputs/mindeye_full_bank_retrieval \
  --output-dir outputs/mindeye_paper_realtime_eval_lastpth_fallback
```

Example usage, persistent-state:

PowerShell:

```powershell
python run_mindeye_paper_realtime_eval.py `
  --checkpoint last.pth `
  --data-root 3t/data `
  --test-session ses-03 `
  --beta-dir outputs/paper_realtime_betas_persistent_state `
  --variants fast slow end_of_run `
  --query-zscore-mode cumulative `
  --brain-batch-size 8 `
  --image-batch-size 2 `
  --device cpu `
  --open-clip-cache rt_all_data/open_clip_cache `
  --image-bank-cache-dir outputs/mindeye_full_bank_retrieval `
  --output-dir outputs/mindeye_paper_realtime_eval_persistent_state
```

macOS/Linux (bash or zsh):

```bash
python run_mindeye_paper_realtime_eval.py \
  --checkpoint last.pth \
  --data-root 3t/data \
  --test-session ses-03 \
  --beta-dir outputs/paper_realtime_betas_persistent_state \
  --variants fast slow end_of_run \
  --query-zscore-mode cumulative \
  --brain-batch-size 8 \
  --image-batch-size 2 \
  --device cpu \
  --open-clip-cache rt_all_data/open_clip_cache \
  --image-bank-cache-dir outputs/mindeye_full_bank_retrieval \
  --output-dir outputs/mindeye_paper_realtime_eval_persistent_state
```

### 3. `run_mindeye_full_bank_retrieval.py`

Purpose:

- builds or loads the image candidate bank used for retrieval
- reads the actual stimulus image files for the test session
- embeds those images with OpenCLIP bigG
- caches the image names and token embeddings on disk

What part of the current pipeline uses it:

- `run_mindeye_paper_realtime_eval.py` uses this file as a support module
- the current paper-style and persistent-state evaluation path mainly relies on
  `build_or_load_image_bank(...)`
- the standalone CLI inside this file is an older full-bank evaluation path,
  not the main paper-style evaluator

When you do and do not need to run it:

- if you already have the cached image-bank files for the session, you do not
  need to run this step explicitly
- if the image-bank cache is missing, the evaluator can build it on demand
- you would run this script manually only if you want to prebuild or refresh
  the image bank yourself, or if you want its older standalone full-bank
  evaluation mode

Required inputs:

- for image-bank building only:
  - stimulus images under `3t/data`
  - event files in `3t/data/events`
  - OpenCLIP cache directory, usually `rt_all_data/open_clip_cache`
- for the older standalone full-bank evaluation mode:
  - the same image-bank-building inputs above
  - plus a retrieval checkpoint, usually `last.pth`
  - plus historical saved real-time betas in `3t/data/real_time_betas`

What it writes:

- cached image-bank names:
  - example:
    `outputs/mindeye_full_bank_retrieval/ses-03_image_bank_names.json`
- cached image-bank tokens:
  - example:
    `outputs/mindeye_full_bank_retrieval/ses-03_image_bank_tokens_fp16.npy`

What those outputs are:

- `*_image_bank_names.json`
  the ordered list of unique nonblank stimulus image paths for the session
- `*_image_bank_tokens_fp16.npy`
  the OpenCLIP token embeddings for those images, in the same order as the
  names JSON

Example standalone usage:

PowerShell:

```powershell
python run_mindeye_full_bank_retrieval.py `
  --checkpoint last.pth `
  --data-root 3t/data `
  --train-session ses-01 `
  --test-session ses-03 `
  --delays 0 1 3 5 10 15 20 63 `
  --open-clip-cache rt_all_data/open_clip_cache `
  --output-dir outputs/mindeye_full_bank_retrieval
```

macOS/Linux (bash or zsh):

```bash
python run_mindeye_full_bank_retrieval.py \
  --checkpoint last.pth \
  --data-root 3t/data \
  --train-session ses-01 \
  --test-session ses-03 \
  --delays 0 1 3 5 10 15 20 63 \
  --open-clip-cache rt_all_data/open_clip_cache \
  --output-dir outputs/mindeye_full_bank_retrieval
```

For the paper-style/persistent-state pipeline, you usually do not run this
script manually. The evaluator calls its image-bank builder for you.

### 4. `run_mindeye_offline_retrieval.py`

Purpose:

- defines the retrieval-only MindEye model used to map betas into CLIP-like
  token space
- loads the retrieval checkpoint
- provides the retrieval metric helpers used by the evaluator

What part of the current pipeline uses it:

- `run_mindeye_paper_realtime_eval.py` imports this file and uses:
  - the `MindEyeRetrieval` model classes
  - `build_model(...)`
  - metric helpers such as labeled top-k and rank metrics

When you do and do not need to run it:

- for the paper-style and persistent-state pipeline, you usually do not run
  this script directly
- instead, `run_mindeye_paper_realtime_eval.py` imports it and uses its model
  loader and metric functions internally
- you would run this script directly only if you want its older standalone
  saved-beta retrieval workflow

Required inputs when imported by the paper-style evaluator:

- a retrieval checkpoint:
  - usually `last.pth`

Required inputs when run standalone:

- a retrieval checkpoint:
  - usually `last.pth`
- historical saved real-time beta matrices:
  - `3t/data/real_time_betas`
- event files:
  - `3t/data/events`

What it writes when run standalone:

- offline retrieval summary JSONs in:
  - `outputs/mindeye_offline_retrieval`

Important note:

- the current paper-style and persistent-state workflows do not use the
  standalone CLI path in this file
- they import the model-building and metric functions from it

Example standalone usage:

PowerShell:

```powershell
python run_mindeye_offline_retrieval.py `
  --checkpoint last.pth `
  --data-root 3t/data `
  --train-session ses-01 `
  --test-session ses-03 `
  --delay 0 `
  --zscore-mode session `
  --batch-size 4 `
  --device cpu `
  --output-dir outputs/mindeye_offline_retrieval
```

macOS/Linux (bash or zsh):

```bash
python run_mindeye_offline_retrieval.py \
  --checkpoint last.pth \
  --data-root 3t/data \
  --train-session ses-01 \
  --test-session ses-03 \
  --delay 0 \
  --zscore-mode session \
  --batch-size 4 \
  --device cpu \
  --output-dir outputs/mindeye_offline_retrieval
```

## Dependency Chain

### What You Actually Run

In the normal paper-style or persistent-state workflow, you usually run either
one or two terminal commands:

1. Run `regenerate_paper_realtime_betas.py` if you need to create new betas.
2. Run `run_mindeye_paper_realtime_eval.py` to score those betas.

If you already have the generated beta files you want to evaluate, you skip the
first command and start directly at the evaluator.

You need to generate new betas whenever the beta-generation condition changes.
Common examples include:

- changing the variant, such as switching from `fast` to `slow` or from
  `end_of_run` to `end_of_120s`
- adding windowed variants such as `end_of_60s`, `end_of_180s`, or `end_of_240s`
- switching between paper-style and `persistent_state`
- changing the target set, such as using
  `--target-special515-first-only` versus generating the full session stream
- changing output semantics that affect the generated betas, such as enabling
  run-end fallback in the non-stacked paper-style path

You do not need to regenerate betas if the beta files already match the exact
condition you want to evaluate. In that case you can point
`run_mindeye_paper_realtime_eval.py` directly at the existing beta directory.

### What Happens Inside Those Runs

If you run `regenerate_paper_realtime_betas.py`, it:

1. reads events, resampled fMRI volumes, confounds, and mask files
2. fits the GLM at the requested delay/window
3. writes:
   - single-trial beta vectors in `*_betas.npy`
   - matching row metadata in `*_metadata.csv`
   - a generation summary in `*_summary.json`

If you run `run_mindeye_paper_realtime_eval.py`, it:

1. reads the beta vectors and metadata you want to score
2. builds or loads the held-out image bank by calling
   `run_mindeye_full_bank_retrieval.build_or_load_image_bank(...)`
3. loads the retrieval checkpoint by calling
   `run_mindeye_offline_retrieval.build_model(...)`
4. maps the beta vectors into embedding space
5. computes image-retrieval and brain-retrieval metrics
6. writes the evaluation summary JSON

### Practical Entry Points

- if you need to generate new betas from fMRI inputs, start at
  `regenerate_paper_realtime_betas.py`
- if you already have the `*_betas.npy` and `*_metadata.csv` files you want to
  score, start directly at `run_mindeye_paper_realtime_eval.py`
- if you already have the session image-bank cache files, the evaluator reuses
  them automatically

## Optional Wrapper Scripts

These are convenience drivers around the core code above.

### `run_paper_stacked_variant_comparison.py`

Purpose:

- generates stacked or persistent-state betas for selected variants
- evaluates baseline versus stacked outputs
- writes JSON/CSV comparison tables and a plot

What it triggers internally:

- `regenerate_paper_realtime_betas.regenerate_variant_stacked(...)`
- `stacked_delay_sweep_utils.build_session_bank(...)`
- `stacked_delay_sweep_utils.evaluate_paper_style_from_arrays(...)`

Example usage:

PowerShell:

```powershell
python run_paper_stacked_variant_comparison.py `
  --checkpoint last.pth `
  --baseline-beta-dir outputs/paper_realtime_betas_fallback `
  --variants fast slow end_of_run `
  --stack-mode persistent_state `
  --stacked-output-dir outputs/paper_realtime_betas_persistent_state `
  --comparison-output-dir outputs/mindeye_paper_realtime_eval_persistent_state `
  --plot-path outputs/mindeye_plots/paper_persistent_state_variant_comparison.png
```

macOS/Linux (bash or zsh):

```bash
python run_paper_stacked_variant_comparison.py \
  --checkpoint last.pth \
  --baseline-beta-dir outputs/paper_realtime_betas_fallback \
  --variants fast slow end_of_run \
  --stack-mode persistent_state \
  --stacked-output-dir outputs/paper_realtime_betas_persistent_state \
  --comparison-output-dir outputs/mindeye_paper_realtime_eval_persistent_state \
  --plot-path outputs/mindeye_plots/paper_persistent_state_variant_comparison.png
```

### `run_moving_window_variants_nostack_with_progress.py`

Purpose:

- loops over `end_of_60s`, `120s`, `180s`, `240s`
- runs paper-style generation with run-end fallback for each window
- then evaluates each window with the paper-style retrieval evaluator

Example usage:

PowerShell:

```powershell
python run_moving_window_variants_nostack_with_progress.py `
  --checkpoint last.pth `
  --data-root 3t/data `
  --session ses-03 `
  --output-root outputs/window_paper_style_prefix_lastpth
```

macOS/Linux (bash or zsh):

```bash
python run_moving_window_variants_nostack_with_progress.py \
  --checkpoint last.pth \
  --data-root 3t/data \
  --session ses-03 \
  --output-root outputs/window_paper_style_prefix_lastpth
```

### `run_moving_window_variants_with_progress.py`

Purpose:

- loops over `end_of_60s`, `120s`, `180s`, `240s`
- runs persistent-state generation for each window
- then evaluates each window with the same paper-style retrieval evaluator

Example usage:

PowerShell:

```powershell
python run_moving_window_variants_with_progress.py `
  --checkpoint last.pth `
  --data-root 3t/data `
  --session ses-03 `
  --stack-mode persistent_state `
  --output-root outputs/window_persistent_state_prefix_lastpth
```

macOS/Linux (bash or zsh):

```bash
python run_moving_window_variants_with_progress.py \
  --checkpoint last.pth \
  --data-root 3t/data \
  --session ses-03 \
  --stack-mode persistent_state \
  --output-root outputs/window_persistent_state_prefix_lastpth
```

## Recommended Minimal Reproduction Set

If you want the smallest code set needed to reproduce the current paper-style
and persistent-state results, keep:

- `regenerate_paper_realtime_betas.py`
- `run_mindeye_paper_realtime_eval.py`
- `run_mindeye_full_bank_retrieval.py`
- `run_mindeye_offline_retrieval.py`

If you also want the convenience automation that was used for some of the
tables and plots, keep:

- `run_paper_stacked_variant_comparison.py`
- `run_moving_window_variants_nostack_with_progress.py`
- `run_moving_window_variants_with_progress.py`

## Current Supported Variants And Modes

Paper-style and persistent-state currently use the same variant set:

- `fast`
- `slow`
- `end_of_run`
- `end_of_60s`
- `end_of_120s`
- `end_of_180s`
- `end_of_240s`

Current stacked mode:

- `persistent_state`

So the distinction is:

- `variant` chooses the readout timing
- `persistent_state` chooses the stacked GLM behavior

In other words, both paper-style and persistent-state can be run with the same
variant names above; the difference is the GLM context, not the variant list.

Example, paper-style generation:

PowerShell:

```powershell
python regenerate_paper_realtime_betas.py `
  --session ses-03 `
  --variants fast slow end_of_run end_of_60s end_of_120s end_of_180s end_of_240s `
  --fallback-to-run-end `
  --output-dir outputs/paper_realtime_betas_fallback
```

macOS/Linux (bash or zsh):

```bash
python regenerate_paper_realtime_betas.py \
  --session ses-03 \
  --variants fast slow end_of_run end_of_60s end_of_120s end_of_180s end_of_240s \
  --fallback-to-run-end \
  --output-dir outputs/paper_realtime_betas_fallback
```

Example, persistent-state generation:

PowerShell:

```powershell
python regenerate_paper_realtime_betas.py `
  --session ses-03 `
  --variants fast slow end_of_run end_of_60s end_of_120s end_of_180s end_of_240s `
  --stack-across-runs `
  --stack-mode persistent_state `
  --output-dir outputs/paper_realtime_betas_persistent_state
```

macOS/Linux (bash or zsh):

```bash
python regenerate_paper_realtime_betas.py \
  --session ses-03 \
  --variants fast slow end_of_run end_of_60s end_of_120s end_of_180s end_of_240s \
  --stack-across-runs \
  --stack-mode persistent_state \
  --output-dir outputs/paper_realtime_betas_persistent_state
```

Legacy experimental modes and variants were intentionally commented out in the
current CLI surface so the active code matches the present write-up more
closely.
