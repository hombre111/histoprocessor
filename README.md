# Unified Histology Pipeline

This folder contains the new unified pipeline for histology processing.

It can run three stages:
- `clahe`
- `stain`
- `nuclei`

By default, `--all` runs all three.

`stain` and `nuclei` run in one of two modes:
- **exact** (default): every tissue tile is processed at full resolution. Output is identical to the
  original implementation, but faster (104.7 s -> 68.4 s on a 13k-tile test slide, 8 workers).
- **approximation** (`--approximate`): 1000 tiles are processed exactly, the rest are predicted from
  cheap 10x features, with an error estimate and 95% CI on slide totals (~13-16 s per slide). See
  [Approximation Mode](#approximation-mode).

| Slide (tissue tiles) | Original | Exact now | Approximation |
|---|---|---|---|
| Slide 1 (13,107) | 104.7 s | 68.4 s | 13.1 s |
| Slide 2 (28,517) | - | 141.3 s | 16.3 s |

Approximation accuracy on these two slides vs the exact output: nuclei per tile r = 0.97 / 0.95, stain per
tile r = 0.99, slide totals within about 1-3%.

## Files

- [run_slide.py](run_slide.py): run the pipeline for one slide
- [run_folder.py](run_folder.py): run the pipeline for a whole folder of slides
- [run_slide_job.sh](run_slide_job.sh): submit one slide to SLURM with `sbatch`
- [pipeline.py](pipeline.py): main implementation

## Output Layout

For one slide, output looks like:

```text
<OUTPUT>/<SLIDE_NAME>/
  meta.json
  clahe/
  stain/
  nuclei/
```

Raw extracted arrays stay in their original tile-grid resolution:
- `stain/*_map.npy`
- `nuclei/nuclei_density_map.npy`

Only the preview TIFFs are transformed to a fixed `1024 x 1024` canvas.

## Pipeline Schematic

```mermaid
flowchart TD
    A[Input WSI slide<br/>.svs .tif .ndpi .mrxs ...] --> B{Selected stages}
    B -->|clahe| C[OpenSlide thumbnail branch]
    B -->|stain and/or nuclei| D[large_image tile iterator<br/>magnification + tile_size]

    C --> C1[Load associated thumbnail]
    C1 --> C2[Convert RGB to grayscale]
    C2 --> C3[Tissue mask with histomicstk]
    C3 --> C4[Fit while preserving aspect ratio]
    C4 --> C5[Center-pad to 1024x1024]
    C5 --> C6[Gamma correction]
    C6 --> C7[CLAHE enhancement]
    C7 --> C8[Threshold cleanup]
    C8 --> C9[Write clahe/<stem>_0000.tif]

    D --> E[Tile as NumPy array]
    E --> F[Shared tile metadata<br/>coordinates level overlap]
    F --> G{Per-tile branches}

    G -->|stain| H[Positive pixel count]
    H --> H1[Compute stain metrics per tile]
    H1 --> H2[Collect tile metric table]
    H2 --> H3[Build tile maps]
    H3 --> H4[Resize preview to thumbnail space]
    H4 --> H5[Fit and pad preview to 1024x1024]
    H5 --> H6[Write stain/*_map.npy and stain/<stem>_0002.tif]

    G -->|nuclei| I[Preprocess tile]
    I --> I1[Drop alpha if present]
    I1 --> I2[Check tile overlap with global tissue mask]
    I2 --> I3[Reinhard normalization<br/>using reference tile]
    I3 --> I4[Color deconvolution]
    I4 --> I5[Take hematoxylin channel]
    I5 --> I6[Threshold foreground]
    I6 --> I7[Fill holes + remove small objects/holes]
    I7 --> I8[Connected components]
    I8 --> I9[Count nuclei per tile]
    I9 --> I10[Build nuclei density map]
    I10 --> I11[Resize preview to thumbnail space]
    I11 --> I12[Fit and pad preview to 1024x1024]
    I10 --> I13[Write nuclei_density_map.npy]
    I12 --> I14[Write nuclei/<stem>_0001.tif]
    C9 --> I15[Write <sample>/meta.json with reversible transforms]
    H6 --> I15
    I14 --> I15
```

## Step-By-Step

### 1. Input

Input to the pipeline is one WSI file, for example:

```text
../../images/00-1006-A-IBA1.svs
```

The pipeline can run one or more stages:
- `clahe`
- `stain`
- `nuclei`

### 2. CLAHE Branch

This is a thumbnail-based branch, not a full-tile branch.

Input:
- whole-slide thumbnail from `OpenSlide`

What happens:
- load `associated_images["thumbnail"]`
- convert RGB thumbnail to grayscale
- detect tissue mask with `histomicstk.saliency.tissue_detection.get_tissue_mask`
- keep only tissue pixels
- fit to the `1024 x 1024` canvas while preserving aspect ratio
- center-pad to `1024 x 1024`
- apply gamma correction
- apply CLAHE
- zero out very small values

Output:
- `clahe/<stem>_0000.tif`
- transform metadata in `<sample>/meta.json`

### 3. Shared Tile Iterator

This is the main full-slide branch for `stain` and `nuclei`.

Input:
- same WSI file
- analysis magnification
- tile size

What happens:
- the tile grid is planned once from the thumbnail tissue mask, in analysis-magnification coordinates
  (this fixes an earlier mismatch when the analysis magnification differed from the scan)
- only tiles with tissue are sent to the workers; each worker reads its own tiles
- `--reader fast` (default): OpenSlide `read_region` + the slide's ICC profile applied through a cached
  lookup table. Pixel-identical to `large_image`, which also applies the ICC profile by default.
- `--reader large_image`: the original `large_image` `getRegion` path
- tile metadata is preserved:
  - tile coordinates
  - global coordinates
  - scale info
  - overlap info
  - iterator position info

This shared iterator is the core optimization:
- the slide is traversed once
- stain and nuclei are both computed from the same tile buffer
- tile inclusion is decided from one shared precomputed tile grid derived from a global thumbnail tissue mask

### 4. Stain Branch

Input:
- tile NumPy array
- tile metadata
- positive pixel count parameters

What is calculated:
- `histomicstk.segmentation.positive_pixel_count.count_image(...)` results, looked up from a precomputed
  table of all 2^24 RGB colours (built once per parameter set, cached in `~/.cache/histoprocessor`,
  override with `HISTOPROCESSOR_CACHE`). Identical output, no per-pixel HSI maths.
- note: `NumberPositive` / `PercentagePositive` are histomicstk's middle ("positive") band only;
  weak and strong pixels are counted separately by histomicstk and are not included
- per-tile staining metrics including values like:
  - `IntensitySumPositive`
  - `NumberPositive`
  - `NumberTotalPixels`
  - derived `PercentagePositive`

What happens after all tiles:
- tile-level results are collected into a DataFrame
- metric grids are built by tile position
- raw stain maps stay at tile-grid resolution
- stain preview TIFF is resized into thumbnail space, then fit+pad to `1024 x 1024`

Output:
- `stain/IntensitySumPositive_map.npy`
- `stain/NumberPositive_map.npy`
- `stain/PercentagePositive_map.npy`
- `stain/<stem>_0002.tif`
- transform metadata in `<sample>/meta.json`

The stain TIFF preview is currently generated from `PercentagePositive` only, using a fixed display scale:
- min = `0.0`
- max = `0.02` (2%)

That fixed range is also stored in `<sample>/meta.json`.

### 5. Nuclei Branch

Input:
- tile NumPy array
- tile metadata
- reference tile `.npy` for normalization

What is calculated per tile:
- remove alpha channel if present
- check one shared tile keep-mask derived from the thumbnail tissue mask
- skip only tiles with zero tissue-mask support in that precomputed grid
- apply Reinhard color normalization (`--nuclei-normalization`)
  - `tile` (default, original behaviour): statistics of each tile are matched to the reference tile.
    Note: on tiles that are mostly glass this amplifies noise and can create a few false nuclei.
  - `slide`: statistics measured once per slide (64 random tissue tiles); faster, not identical
  - `none`: no normalization
- perform color deconvolution
  - separate stain channels using a stain matrix
- extract hematoxylin channel
  - this acts as the nuclei-focused channel
- threshold foreground
- fill holes, remove small objects (area <= 100 px), remove small holes (area <= 50 px), count
  8-connected objects. Implemented with OpenCV connected components; matches scikit-image 0.26 exactly
  (0 of 600 test tiles differ). Older scikit-image versions use "< size" instead of "<= size", so counts
  can differ slightly between environments.

What happens after all tiles:
- nuclei counts are written into a 2D tile-grid density map
- raw nuclei map stays at tile-grid resolution
- nuclei preview TIFF is resized to thumbnail size
- nuclei preview TIFF is then fit+pad to `1024 x 1024`
- metadata is saved

Output:
- `nuclei/nuclei_density_map.npy`
- `<sample>/meta.json`
- `nuclei/<stem>_0001.tif`

`meta.json` includes reversible transform metadata for each preview TIFF:
- the embedded image size inside the `1024 x 1024` canvas
- padding offsets
- crop coordinates for extracting predictions back out of the padded image
- the raw target map size to resize predictions onto `stain_map.npy` or `nuclei_density_map.npy`

### 6. Parallelism

The tile branch uses:
- `ProcessPoolExecutor`, one process per worker (`--workers`)
- workers started with `fork` by default (`--start-method`; `spawn` re-imports everything and is slower)
- each worker opens the slide once and reads its own tiles
- OpenCV's own thread pool is switched off (`cv2.setNumThreads(0)`), as it crashes in forked workers

### 7. Logging and Performance Signals

The pipeline logs:
- stage start/finish
- tile count
- periodic progress
- ETA
- tile wall time
- child CPU time
- parallelism efficiency

These help answer:
- is the pipeline CPU-bound?
- is it mostly waiting on slide I/O?
- are multiple workers actually being used effectively?
- how many tiles were skipped by the tissue mask

## Approximation Mode

`--approximate [N_OR_FRACTION]` (default 1000 when given without a value; a value below 1 is a fraction).

1. Read every tissue tile at 10x (level 1) in strips and compute 22 cheap features: stain-class fractions,
   haematoxylin foreground and histogram, blob count, tissue fraction, colour means and spreads.
2. Tiles with no tissue and no stain at 10x are set to 0 (blank glass).
3. Pick N tiles by stratified systematic sampling over the features and run the exact pipeline on them.
4. Fit models on those tiles: nuclei with gradient-boosted trees; stain with a linear model on the 10x
   stain fractions plus a boosted residual using neighbour-tile means.
5. Predict the other tiles, write the usual maps, and write `approximation.json` with 3-fold
   cross-validated error on the exact tiles and model-assisted slide totals with a 95% CI.

Extra outputs: `approximation.json`, `approximation_exact_tiles.npy`, `approximation_tiles.npz`
(tile positions, which tiles are exact, blank-at-10x, features). Switches can be changed with
`--approx-options '{"...": ...}'`.

## Environment

From inside this `unified_pipeline/` folder, use:

```bash
../../python-venvs/histomics-env/bin/python
```

## Run One Slide

Run everything:

```bash
../../python-venvs/histomics-env/bin/python \
  ./run_slide.py \
  ../../images/00-1006-A-IBA1.svs \
  ../../histoprocessor_outputs/unified_test/00-1006-A-IBA1 \
  --all
```

Run only `stain` and `nuclei`:

```bash
../../python-venvs/histomics-env/bin/python \
  ./run_slide.py \
  ../../images/00-1006-A-IBA1.svs \
  ../../histoprocessor_outputs/unified_test/00-1006-A-IBA1 \
  --stain --nuclei
```

Run only `clahe`:

```bash
../../python-venvs/histomics-env/bin/python \
  ./run_slide.py \
  ../../images/00-1006-A-IBA1.svs \
  ../../histoprocessor_outputs/unified_test/00-1006-A-IBA1 \
  --clahe
```

## Run One Slide Through SLURM

Run everything:

```bash
sbatch ./run_slide_job.sh \
  ../../images/00-1006-A-IBA1.svs \
  ../../histoprocessor_outputs/unified_test/00-1006-A-IBA1 \
  all
```

Run only `stain+nuclei`:

```bash
sbatch ./run_slide_job.sh \
  ../../images/00-1006-A-IBA1.svs \
  ../../histoprocessor_outputs/unified_test/00-1006-A-IBA1 \
  stain+nuclei
```

Available modes for `run_slide_job.sh`:
- `all`
- `clahe`
- `stain`
- `nuclei`
- `stain+nuclei`

## Run Whole Folder

Run the whole `images/` folder:

```bash
../../python-venvs/histomics-env/bin/python \
  ./run_folder.py \
  ../../images \
  ../../histoprocessor_outputs/unified_batch \
  --all
```

Approximation mode for a whole folder:

```bash
python ./run_folder.py ../../images ../../histoprocessor_outputs/approx_batch \
  --stain --nuclei --workers 8 --approximate
```

Example with explicit parameters:

```bash
../../python-venvs/histomics-env/bin/python \
  ./run_folder.py \
  ../../images \
  ../../histoprocessor_outputs/unified_batch \
  --stain --nuclei \
  --workers 16 \
  --tile-size 512 \
  --magnification 40
```

## Important Behavior

- `run_slide.py` overwrites output files in the target output folder
- `run_folder.py` skips a slide if its output folder already exists
- `run_folder.py --force` reruns slides even if output already exists

## Useful Options

- `--all`
- `--clahe`
- `--stain`
- `--nuclei`
- `--workers`
- `--tile-size`
- `--magnification`
- `--reference-image`
- `--nuclei-normalization {tile,slide,none}` (default `tile`)
- `--approximate [N_OR_FRACTION]` and `--approx-options JSON`
- `--reader {fast,large_image}` (default `fast`)
- `--start-method {spawn,fork,forkserver}` (default `fork`)
- `--force` for `run_folder.py`

## Logging

SLURM and pipeline logs now include:
- timestamps
- `[histoprocessor]` prefix
- CLAHE start/finish
- tile-pass start
- tile count
- progress updates with ETA
- tile wall time
- child CPU time
- parallelism efficiency

This helps tell whether the pipeline is CPU-bound or I/O-bound.

## Typical Commands

Run one slide locally:

```bash
../../python-venvs/histomics-env/bin/python \
  ./run_slide.py \
  ../../images/00-1006-A-IBA1.svs \
  ../../histoprocessor_outputs/unified_test/00-1006-A-IBA1 \
  --all
```

Run one slide with SLURM:

```bash
sbatch ./run_slide_job.sh \
  ../../images/00-1006-A-IBA1.svs \
  ../../histoprocessor_outputs/unified_test/00-1006-A-IBA1 \
  all
```

Run whole folder:

```bash
../../python-venvs/histomics-env/bin/python \
  ./run_folder.py \
  ../../images \
  ../../histoprocessor_outputs/unified_batch \
  --all
```

Run whole folder through SLURM:

```bash
sbatch --wrap="../../python-venvs/histomics-env/bin/python ./run_folder.py ../../images ../../histoprocessor_outputs/unified_batch --all"
```
