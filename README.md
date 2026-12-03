# lsfm_data_processing

Utilities and pipelines for LSFM preprocessing, chunk generation, atlas alignment support, and dataset management.

## Cell quantification workflow

The shared contract for point-cloud extraction, deduplication, colocalization,
raw hemisphere-aware quantification, and exact-grid count maps is defined in
`docs/cell_quantification_workflow_contract.md`. The reusable layer lives in
`lsfm_data_processing.cell_quantification.project_workflow`; its first pilot is
Glia Mapping. Project adapters supply selected subjects and validated detector
inputs. The shared workflow resolves canonical work-item paths, applies output
policies, classifies pending and complete subjects, formats read-only plans, and
executes point-cloud extraction and deduplication with post-write validation.

Version v0.8.0 uses SpatialSignal v0.3.0
APIs to create new dataset IDs and compare optional direct-input references.
Its cell-quantification extra pins that matching release. Old no-lineage
datasets remain reusable without migration; external registration and
segmentation producer IDs are deferred. See section 8 of the workflow contract.
The [identity release handoff](docs/cell_quantification_identity_v0.8.0.md)
records validation, publication order, and safe deployment.

**Workflow 03 in v0.7.0** provides:
`resolve_quantification_work_item`, `build_quantification_plan`,
`summarize_quantification_plan`, and `apply_quantification_plan`. It consumes
completed object pairs and selected registration outputs, supports both
hemisphere modes, and independently publishes atomic regional results,
assignment diagnostics, and exact-grid individual count maps. It reuses the
existing artifact policies and recoverable archive/publication machinery.
The v0.7.1 cell-quantification extra pins SpatialSignal v0.2.3, including the
empty-mask centroid-table fix, explicit target-grid overflow handling, and
reference-map accounting. Shared workflow code is unchanged from v0.7.0.
Compatible existing outputs
remain reusable without migration or regeneration. See
[`docs/cell_quantification_workflow03_v0.7.0.md`](docs/cell_quantification_workflow03_v0.7.0.md)
for the API, completed Glia operator validation, and release deployment order.

Workflow 01 in **v0.6.0** includes staged publication, interruption recovery,
an explicit downstream error/archive policy, and stronger shallow/deep
validation. See
[`docs/cell_quantification_hardening_v0.6.0.md`](docs/cell_quantification_hardening_v0.6.0.md)
for API cleanup, validation results, and deployment instructions.

For reproducible cell-quantification use, install the tagged package with its
SpatialSignal-backed extra:

```powershell
python -m pip install "lsfm-data-processing[cell-quantification] @ git+https://github.com/ingvildeb/lsfm_data_processing.git@v0.8.0"
```

## Registration setup

Registration and transform workflows are built on
[`atlasspace`](https://github.com/ingvildeb/atlasspace). Use a dedicated environment:

```powershell
conda create --name lsfm_registration python=3.11
conda activate lsfm_registration
```

For reproducible registration use, install the tagged package with its registration extra:

```powershell
python -m pip install --upgrade pip
python -m pip install "lsfm-data-processing[registration] @ git+https://github.com/ingvildeb/lsfm_data_processing.git@v0.8.0"
```

For development from a local checkout, use an editable install instead:

```powershell
git clone https://github.com/ingvildeb/lsfm_data_processing.git
cd lsfm_data_processing
python -m pip install -e ".[registration,cell-quantification]"
```

Verify the exact installed registration runtime:

```powershell
python -m lsfm_data_processing.registration_and_transforms.runtime_contract
```

For registration config setup, see `docs/registration_config_setup.md`. For HPC launch instructions, see
`docs/registration_hpc_setup.md`. For custom ANTs/ANTsPy parameter presets, see `docs/registration_presets.md`.
The shared project-workflow behavior and its acceptance-test matrix are defined in
`docs/registration_workflow_contract.md`. Temporary migration compatibility is
tracked in `docs/registration_workflow_migration.md`; implemented behavior and
future follow-ups are tracked in `docs/registration_workflow_followups.md`. The
finite audit for retiring historical compatibility is defined in
`docs/registration_compatibility_retirement.md`.

Reusable project orchestration models, evaluation-workbook adapters,
mask-assisted rescue handling, and resumable registration distribution live in
`lsfm_data_processing.registration_and_transforms.project_workflow`. The canonical
workbook keeps run-level decisions in `Run evaluations` and supports multiple,
independently synchronized requests per subject in `Rescue requests`. Existing
workbooks with a run-level `Proposed rescue` column are migrated during the first
plan/apply synchronization while unrelated workbook sheets are preserved.
Distribution installs the selected run canonically, archives all alternatives,
strictly validates existing files, and marks a batch subject `_transferred` only
after copies and project-specific finalization have completed. Projects that
require hemisphere maps can use the shared composite distribution plan: it
enriches only the selected staging run, rebuilds the byte-copy plan, and then
performs the same restart-safe distribution. Rejected alternatives are archived
without newly transforming hemisphere maps.

## Repository layout

- `preprocess_for_cellpose/`: pre-process data for segmentation and build Cellpose training datasets from stitched TIFF images
- `preprocess_for_ants/`: build and apply NIfTI brain masks (ANTs-oriented prep)
- `data_eval_and_management/`: one-off scripts for normalization tuning and batch visual QC
- `utils/`: shared helpers used by multiple scripts
- `archived_and_test/`: older/testing utilities

# Get started
1. Create a conda environment with: conda create --name lsfm_data_processing python=3.11
2. Pip install the following packages: pip install numpy tifffile imagecodecs pillow opencv-python nibabel scipy matplotlib
3. For any script you want to use, make a copy of the corresponding config file (`*_template.toml`) and rename it to `*_local.toml`
4. Edit `*_local.toml` with paths/parameters for your dataset.
5. Run the corresponding script using your preferred software (e.g. VSCode) or in the terminal with Python from repo root, e.g.:

```powershell
python preprocess_for_cellpose/1_preprocess_data.py
python preprocess_for_cellpose/2_select_representative_sections.py
```

## Important note about file naming
Many of the scripts expect specific filename token positions (underscore-delimited naming), for example to extract z levels, subject id, etcetera. Indexing settings in template configs are according to Kim lab naming conventions, but can always be modified in the config files to match your patterns as long as you use an underscore-separated file naming convention. Feel free to open an issue if you have any questions about making these scripts work for your own data!

# Overview of script functionalities

## Cellpose data pipeline (`preprocess_for_cellpose`)

Recommended sequence:
1. `1_preprocess_data.py`
2. `2_select_representative_sections.py`
3. Optional: `2a_get_selected_atlas_sections.py`
4. `3_chunk_data.py`
5. `4_filter_black_chunks.py`
6. Either `5a_select_random_chunks.py` or `5b_select_representative_chunks.py`
7. Optional utility: `6_recreate_chunk_selection.py`

### `1_preprocess_data.py`
- Inputs: one or more sample folders with stitched channel images
- Main functions:
  - creates MIPs at a target thickness (`create_MIPs=true`)
  - optionally normalizes images by percentile clipping
  - optional conversion to 8-bit output
- Handles both old/new folder naming conventions and custom folder formats.
- Config template: `preprocess_for_cellpose/configs/1_preprocess_data_config_template.toml`

### `2_select_representative_sections.py`
- Inputs: one or more folders of TIFF images (commonly MIP outputs)
- Main functions:
  - selects evenly spaced sections with deterministic per-sample shuffling
  - removes first/last sampled slices to avoid edge artifacts
  - can copy selected sections or generate small z-stacks around each section
- Config template: `preprocess_for_cellpose/configs/2_select_representative_sections_template.toml`

### `2a_get_selected_atlas_sections.py`
- Inputs:
  - sample folders containing `_01_registration/ANTs_TransformedImage.nii.gz`
  - folder of selected images from step 2
- Main functions:
  - maps each selected image to a corresponding atlas slice from registered volume
  - resizes/rotates atlas slice to image dimensions
  - optionally shows preview overlay for visual validation
  - saves `*_atlas_slice.tif` alongside selected images
- Config template: `preprocess_for_cellpose/configs/2a_get_selected_atlas_sections_template.toml`

### `3_chunk_data.py`
- Inputs: folder containing TIFF images (2D images or 3D z-stacks)
- Main functions:
  - cuts each image/stack into spatial chunks of fixed size
  - writes outputs under `chunked_images_<size>by<size>/<source_image_stem>/`
- Config template: `preprocess_for_cellpose/configs/3_chunk_data_template.toml`

### `4_filter_black_chunks.py`
- Inputs: parent folder of chunked image folders
- Main functions:
  - computes per-chunk average intensity
  - copies only chunks above a threshold into `filtered_image_chunks/`
  - optional atlas-paired mode: also copies matching atlas chunks into `filtered_atlas_chunks/`
- Config template: `preprocess_for_cellpose/configs/4_filter_black_chunks_template.toml`

### `5a_select_random_chunks.py`
- Use when you only have image chunks (no atlas pairing).
- Inputs: `filtered_image_chunks/`
- Main functions:
  - selects approximately evenly spaced chunks across the dataset
  - shuffles selected set and copies to `out_dir` with prefixed names
- Config template: `preprocess_for_cellpose/configs/5a_select_random_chunks_template.toml`

### `5b_select_representative_chunks.py`
- Use when atlas chunk pairs are available.
- Inputs:
  - filtered image chunks
  - filtered atlas chunks
- Main functions:
  - greedily selects chunk pairs to maximize atlas region coverage
  - fills remaining quota randomly if needed
  - writes paired outputs to `selected_image_chunks/` and `selected_atlas_chunks/`
- Config template: `preprocess_for_cellpose/configs/5b_select_representative_chunks_template.toml`

### `6_recreate_chunk_selection.py`
- Utility script to recreate an old chunk selection from newly preprocessed source images.
- Inputs:
  - existing selected chunk folder
  - mapping from subject IDs to new source image folders
- Main functions:
  - parses old chunk filenames to recover chunk coordinates
  - finds matching new source image
  - re-extracts same chunk window
  - optional copy of matching `*_seg.npy` annotation files
- Config template: `preprocess_for_cellpose/configs/6_recreate_chunk_selection_template.toml`

## ANTs/masking pipeline (`preprocess_for_ants`)

Recommended sequence:
1. `1_nii_to_2D_files.py`
2. Manual/ilastik segmentation outside this repo
3. `2_2D_to_nii_mask.py`
4. `3_dilate_and_fill_mask.py`
5. `4_apply_mask.py`

### `1_nii_to_2D_files.py`
- Converts a 3D NIfTI volume into 2D coronal TIFF slices for annotation.
- Config template: `preprocess_for_ants/configs/1_nii_to_2D_files_template.toml`

### `2_2D_to_nii_mask.py`
- Rebuilds a 3D binary NIfTI mask from segmented 2D images (for example ilastik outputs).
- Uses `foreground_label` to binarize segmentations.
- Config template: `preprocess_for_ants/configs/2_2D_to_nii_mask_template.toml`

### `3_dilate_and_fill_mask.py`
- Post-processes binary mask with dilation, hole filling, Gaussian smoothing, and thresholding.
- Config template: `preprocess_for_ants/configs/3_dilate_and_fill_mask_template.toml`

### `4_apply_mask.py`
- Applies mask volume to raw volume and optionally clips by slice index range.
- Saves masked NIfTI volume for downstream registration/preprocessing.
- Config template: `preprocess_for_ants/configs/4_apply_mask_template.toml`

## Data evaluation and management scripts

These are currently one-off scripts with parameters set directly in the file (not TOML-driven):

### `data_eval_and_management/determine_norm_params.py`
- Applies several normalization percentile settings to a set of test images.
- Intended for quickly comparing clipping ranges.

### `data_eval_and_management/lfsm_batch_eval.py`
- Builds a collage from middle sections across multiple LSFM samples.
- Useful for batch-level QC snapshots.

## Shared utilities

### `utils/io_helpers.py`
- Path normalization and strict path validation helpers
- Standardized config loading with local/template fallback

### `utils/utils.py`
- Image normalization helpers
- MIP creation
- 2D and 3D chunking
- atlas-slice extraction and preview relabeling
- z-stack assembly helpers
