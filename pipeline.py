#!/usr/bin/env python3
"""Unified slide processing for clahe, stain, and nuclei outputs."""

from __future__ import annotations

import concurrent.futures as cf
import json
import os
import resource
import time
from datetime import datetime
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import histomicstk as htk
import histomicstk.segmentation.positive_pixel_count as ppc
import large_image
import numpy as np
import openslide
import pandas as pd
from histomicstk.saliency.tissue_detection import get_tissue_mask
from skimage import measure, morphology
import scipy as sp

try:
    from .ome_reader import open_slide
except ImportError:  # run as a script (run_slide.py puts this folder on sys.path)
    from ome_reader import open_slide


# OpenCV's internal thread pool does not survive fork() (segfault in workers on macOS),
# and parallelism comes from the worker processes anyway.
cv2.setNumThreads(0)

WSI_EXTS = {".svs", ".tif", ".tiff", ".ndpi", ".vms", ".vmu", ".scn", ".mrxs", ".czi"}
DEFAULT_REFERENCE_IMAGE = (
    "/well/parkkinen/users/nfw313/nucleidensityapprox/ref_image_reinhard/"
    "ref_tile_00-1027-A-IBA1.npy"
)
_worker_ppc_params: ppc.Parameters | None = None
_worker_mean_ref: np.ndarray | None = None
_worker_std_ref: np.ndarray | None = None
_worker_stain_matrix: np.ndarray | None = None
_worker_tile_source: Any = None
_worker_magnification: float | None = None
_worker_fast_slide: openslide.OpenSlide | None = None  # fast 40x reader (OpenSlide + ICC lookup)
_worker_icc_lut: np.ndarray | None = None
_worker_pixel_lut: np.ndarray | None = None
_worker_nuclei_normalization: str = "tile"

NUCLEI_NORMALIZATION_MODES = ("tile", "slide", "none")
NUCLEI_FOREGROUND_THRESHOLD = 140
# Pixel lookup table layout (one uint8 per 24-bit RGB colour):
#   bits 0-1: positive pixel count class (0 negative, 1 weak, 2 plain, 3 strong)
#   bit 2:    nuclei foreground (hematoxylin intensity < NUCLEI_FOREGROUND_THRESHOLD)
LUT_CLASS_MASK = 0b011
LUT_NUCLEI_BIT = 0b100
LUT_DARK_BIT = 0b1000  # feature LUT only: mean RGB < 220 (counts as tissue)
NORMALIZATION_SAMPLE_TILES = 64

# Hematoxylin / DAB / null stain vectors (columns), used by nuclei and approximation.
DEFAULT_STAIN_MATRIX = np.array([[0.65, 0.70, 0.29], [0.27, 0.57, 0.78], [0.0, 0.0, 0.0]]).T

# ---- approximation mode: exact on a random sample, predict the rest from ~10x features
APPROX_FEATURE_MAGNIFICATION = 10.0
APPROX_SEED = 0
APPROX_FEATURE_BATCH = 64
APPROX_BOOSTING_ROUNDS = 100
APPROX_LEARNING_RATE = 0.15
APPROX_H_BINS = np.array([0, 60, 90, 110, 125, 140, 160, 190, 220, 256])
APPROX_FEATURE_NAMES = (
    ["frac_weak", "frac_plain", "frac_strong", "frac_hema_fg", "blobs10x", "tissue_frac", "pix_frac"]
    + [f"mean_{c}" for c in "rgb"]
    + [f"std_{c}" for c in "rgb"]
    + [f"hema_hist_{i}" for i in range(len(APPROX_H_BINS) - 1)]
)
APPROX_LINEAR_STAIN_FEATURES = ("frac_weak", "frac_plain", "frac_strong", "frac_hema_fg", "blobs10x", "pix_frac")
_worker_feature_slide: openslide.OpenSlide | None = None
_worker_feature_level: int = 0
_worker_feature_downsample: float = 1.0
_worker_feature_lut: np.ndarray | None = None
_worker_feature_full_pixels: int = 1
_worker_feature_hema_lut: np.ndarray | None = None
_worker_feature_blob_min_size: int = 6

TILE_BATCH_SIZE = 16


def log(message: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"{timestamp} [histoprocessor] {message}", flush=True)


def _worker_init(
    slide_path: str,
    magnification: float,
    ppc_params_dict: dict[str, Any] | None,
    mean_ref: np.ndarray | None,
    std_ref: np.ndarray | None,
    stain_matrix: np.ndarray | None,
    pixel_lut: np.ndarray | None = None,
    nuclei_normalization: str = "tile",
    feature_config: dict[str, Any] | None = None,
    reader_config: dict[str, Any] | None = None,
) -> None:
    global _worker_fast_slide, _worker_icc_lut
    if reader_config is not None and reader_config.get("fast"):
        _worker_fast_slide = open_slide(slide_path)
        _worker_icc_lut = reader_config.get("icc_lut")
    global _worker_ppc_params, _worker_mean_ref, _worker_std_ref, _worker_stain_matrix
    global _worker_tile_source, _worker_magnification, _worker_pixel_lut, _worker_nuclei_normalization
    _worker_pixel_lut = pixel_lut
    _worker_nuclei_normalization = nuclei_normalization
    if feature_config is not None:
        global _worker_feature_slide, _worker_feature_level, _worker_feature_downsample
        global _worker_feature_lut, _worker_feature_full_pixels, _worker_feature_hema_lut
        _worker_feature_hema_lut = feature_config.get("hema_lut")
        _worker_feature_slide = open_slide(slide_path)
        _worker_feature_level = int(feature_config["level"])
        _worker_feature_downsample = float(_worker_feature_slide.level_downsamples[_worker_feature_level])
        _worker_feature_lut = feature_config["lut"]
        _worker_feature_full_pixels = int(feature_config["full_pixels"])
        global _worker_feature_blob_min_size
        _worker_feature_blob_min_size = int(feature_config.get("blob_min_size", 6))
    _worker_ppc_params = ppc.Parameters(**ppc_params_dict) if ppc_params_dict else None
    _worker_mean_ref = mean_ref
    _worker_std_ref = std_ref
    _worker_stain_matrix = stain_matrix
    # Each worker keeps its own tile source and decodes its own tiles, so JPEG
    # decoding runs on every core and only tile coordinates cross processes.
    # large_image applies the slide's ICC profile (-> sRGB, perceptual) by default;
    # the fast reader reproduces that with a lookup table (pixel-identical).
    # Only the large_image reader needs it (opening an OME-TIFF this way is slow; the fast reader never uses it).
    _worker_tile_source = None if _worker_fast_slide is not None else large_image.getTileSource(slide_path, noCache=True)
    _worker_magnification = magnification


def plan_tile_grid(
    slide_size: tuple[int, int],
    scale: float,
    tile_size: int,
    magnification: float,
) -> tuple[list[list[dict[str, Any]]], tuple[int, int]]:
    """Lay out the analysis tile grid.

    `scale` is analysis pixels per level-0 pixel (requested / native magnification).
    Tile x/y/width/height are in analysis pixels; gx/gy/gwidth/gheight are level-0
    pixels, matching large_image's tile_info keys.
    Returns grid[ty][tx] of tile specs and the analysis-space slide size.
    """
    slide_w, slide_h = slide_size
    out_w = max(1, int(round(slide_w * scale)))
    out_h = max(1, int(round(slide_h * scale)))
    tiles_x = int(np.ceil(out_w / tile_size))
    tiles_y = int(np.ceil(out_h / tile_size))
    grid: list[list[dict[str, Any]]] = []
    for ty in range(tiles_y):
        row = []
        oy = ty * tile_size
        oh = min(tile_size, out_h - oy)
        gy = int(round(oy / scale))
        gh = max(1, min(slide_h - gy, int(round(oh / scale))))
        for tx in range(tiles_x):
            ox = tx * tile_size
            ow = min(tile_size, out_w - ox)
            gx = int(round(ox / scale))
            gw = max(1, min(slide_w - gx, int(round(ow / scale))))
            row.append(
                {
                    "x": ox,
                    "y": oy,
                    "width": ow,
                    "height": oh,
                    "gx": gx,
                    "gy": gy,
                    "gwidth": gw,
                    "gheight": gh,
                    "magnification": magnification,
                    "tile_position": {"level_x": tx, "level_y": ty, "position": ty * tiles_x + tx},
                }
            )
        grid.append(row)
    return grid, (out_w, out_h)


def build_icc_lut(slide: openslide.OpenSlide) -> np.ndarray | None:
    """Slide ICC profile -> sRGB (perceptual) for all 2**24 colours, as large_image applies it.

    Returns None when the slide has no ICC profile (large_image then returns raw pixels).
    """
    import PIL.Image
    import PIL.ImageCms

    icc = slide.color_profile
    if icc is None:
        return None
    srgb = PIL.ImageCms.createProfile("sRGB")
    transform = PIL.ImageCms.buildTransformFromOpenProfiles(
        icc, srgb, "RGBA", "RGBA", renderingIntent=PIL.ImageCms.Intent.PERCEPTUAL
    )
    idx = np.arange(1 << 24, dtype=np.uint32)
    rgba = np.stack(
        [(idx >> 16) & 255, (idx >> 8) & 255, idx & 255, np.full_like(idx, 255)], axis=-1
    ).astype(np.uint8)
    img = PIL.Image.fromarray(rgba.reshape(4096, 4096, 4), "RGBA")
    PIL.ImageCms.applyTransform(img, transform, inPlace=True)
    return np.asarray(img)[..., :3].reshape(-1, 3).copy()


def read_tile(spec: dict[str, Any]) -> np.ndarray:
    """Read one tile; pixel-identical to large_image's tileIterator output (RGB bands)."""
    if _worker_fast_slide is not None:
        # One OpenSlide read at level 0 + the ICC lookup: same pixels as large_image,
        # about half the time (results/09_feature_and_exact_tile_speed/reader_check.txt).
        rgb = np.asarray(
            _worker_fast_slide.read_region((spec["gx"], spec["gy"]), 0, (spec["gwidth"], spec["gheight"]))
        )[..., :3]
        if _worker_icc_lut is None:
            return np.ascontiguousarray(rgb)
        idx = (rgb[..., 0].astype(np.uint32) << 16) | (rgb[..., 1].astype(np.uint32) << 8) | rgb[..., 2]
        return _worker_icc_lut[idx]
    assert _worker_tile_source is not None
    region, _ = _worker_tile_source.getRegion(
        region=dict(
            left=spec["gx"],
            top=spec["gy"],
            width=spec["gwidth"],
            height=spec["gheight"],
            units="base_pixels",
        ),
        scale=dict(magnification=_worker_magnification),
        format=large_image.tilesource.TILE_FORMAT_NUMPY,
    )
    return np.asarray(region)


DEFAULT_APPROX_OPTIONS: dict[str, Any] = {
    # Each switch is recorded in approximation.json. Defaults = best measured setting
    # (results/05_approximation_improvements, config v7_stratified_safeskip).
    "fast_features": True,  # LUT hematoxylin histogram, float32 stats, 2x2 block reads
    "skip_empty": True,  # blank glass at 10x -> 0, never sampled
    "sampling": "stratified",  # "random" | "stratified" (sorted by 10x proxies, systematic sample)
    "nuclei_loss": "squared_error",  # "squared_error" | "poisson" (tested: no better)
    "stain_model": "D",  # "D" (linear + boosted residual) | "poisson" (tested: worse)
    "fit_threads": 1,  # threads for model fitting (tested: no faster)
    "exact_count": None,  # fixed number of exact tiles (overrides the fraction when set)
    "feature_magnification": 10.0,  # magnification of the low-resolution feature read (2.5x tested: worse)
    "feature_reads": "strips",  # "blocks" (2x2 tiles per read) | "strips" (2 tile rows per read)
    "exact_batch": TILE_BATCH_SIZE,  # tiles per exact-pipeline task
}


def _lut_cache_dir() -> Path:
    path = Path(os.environ.get("HISTOPROCESSOR_CACHE", Path.home() / ".cache" / "histoprocessor"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def cached_lut(key: dict[str, Any], build) -> np.ndarray:
    """Build a 2**24 lookup table once and reuse it from disk (depends only on parameters)."""
    import hashlib

    digest = hashlib.sha1(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:16]
    path = _lut_cache_dir() / f"lut_{digest}.npy"
    if path.exists():
        return np.load(path)
    lut = build()
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp.npy")
    np.save(tmp, lut)
    os.replace(tmp, path)
    return lut


def build_hema_lut(stain_matrix: np.ndarray) -> np.ndarray:
    """Hematoxylin channel intensity (uint8, as color_deconvolution's Stains[..., 0]) for every colour."""
    lut = np.zeros(1 << 24, dtype=np.uint8)
    for start, colors in _all_rgb_colors():
        lut[start : start + colors.shape[0]] = (
            htk.preprocessing.color_deconvolution.color_deconvolution(colors, stain_matrix).Stains[:, 0, 0]
        )
    return lut


def compute_tile_features(tile_rgb: np.ndarray, lut: np.ndarray, full_pixels: int) -> np.ndarray:
    """Cheap low-resolution features for one tile (see APPROX_FEATURE_NAMES)."""
    codes = pixel_codes(tile_rgb, lut)
    cls = codes & LUT_CLASS_MASK
    n = cls.size
    fg = (codes & LUT_NUCLEI_BIT) > 0
    fgf = sp.ndimage.binary_fill_holes(fg)
    fgf = morphology.remove_small_objects(fgf, min_size=6)
    blobs = int(measure.label(fgf).max())
    hema = htk.preprocessing.color_deconvolution.color_deconvolution(tile_rgb, DEFAULT_STAIN_MATRIX).Stains[:, :, 0]
    hist = np.histogram(hema, bins=APPROX_H_BINS)[0] / n
    flat = tile_rgb.reshape(-1, 3)
    return np.concatenate(
        [
            [(cls == 1).mean(), (cls == 2).mean(), (cls == 3).mean(), fg.mean(), blobs,
             (tile_rgb.mean(axis=2) < 220).mean(), n / full_pixels],
            flat.mean(0),
            flat.std(0),
            hist,
        ]
    )


def compute_tile_features_fast(
    tile_rgb: np.ndarray, lut: np.ndarray, hema_lut: np.ndarray, full_pixels: int, blob_min_size: int = 6
) -> np.ndarray:
    """Same features as compute_tile_features, from lookups and histograms (no deconvolution)."""
    rgb = tile_rgb[..., :3]
    idx = (rgb[..., 0].astype(np.uint32) << 16) | (rgb[..., 1].astype(np.uint32) << 8) | rgb[..., 2]
    codes = lut[idx]
    n = codes.size
    code_counts = np.bincount(codes.ravel(), minlength=16)
    cls_counts = np.array([code_counts[[c, c | 4, c | 8, c | 12]].sum() for c in range(4)])
    fg = (codes & LUT_NUCLEI_BIT) > 0
    blobs = count_objects_fast(fg, blob_min_size, None)
    cum = np.concatenate([[0], np.cumsum(np.bincount(hema_lut[idx].ravel(), minlength=256))])
    hist = (cum[APPROX_H_BINS[1:]] - cum[APPROX_H_BINS[:-1]]) / n
    values = np.arange(256, dtype=np.float64)
    means, stds = np.empty(3), np.empty(3)
    for c in range(3):
        counts = np.bincount(rgb[..., c].ravel(), minlength=256)
        means[c] = counts @ values / n
        stds[c] = np.sqrt(max(0.0, counts @ (values * values) / n - means[c] ** 2))
    dark = code_counts[8:16].sum() / n  # needs a feature LUT built with dark_bit=True
    return np.concatenate(
        [
            [cls_counts[1] / n, cls_counts[2] / n, cls_counts[3] / n, fg.mean(), blobs, dark, n / full_pixels],
            means,
            stds,
            hist,
        ]
    )


def _features_for(tile: np.ndarray) -> np.ndarray:
    if _worker_feature_hema_lut is not None:
        return compute_tile_features_fast(
            tile, _worker_feature_lut, _worker_feature_hema_lut, _worker_feature_full_pixels, _worker_feature_blob_min_size
        )
    return compute_tile_features(tile, _worker_feature_lut, _worker_feature_full_pixels)


def _feature_batch(groups: list[list[tuple[int, dict[str, Any]]]]) -> list[tuple[int, np.ndarray | None]]:
    """Features for groups of tiles; a multi-tile group is read as one block (one JPEG decode)."""
    assert _worker_feature_slide is not None and _worker_feature_lut is not None
    ds = _worker_feature_downsample
    out = []
    for group in groups:
        try:
            if len(group) == 1:
                index, spec = group[0]
                w = max(1, int(np.ceil(spec["gwidth"] / ds)))
                h = max(1, int(np.ceil(spec["gheight"] / ds)))
                tile = np.asarray(
                    _worker_feature_slide.read_region((spec["gx"], spec["gy"]), _worker_feature_level, (w, h))
                )[..., :3]
                out.append((index, _features_for(tile)))
                continue
            gx0 = min(s["gx"] for _, s in group)
            gy0 = min(s["gy"] for _, s in group)
            gx1 = max(s["gx"] + s["gwidth"] for _, s in group)
            gy1 = max(s["gy"] + s["gheight"] for _, s in group)
            block = np.asarray(
                _worker_feature_slide.read_region(
                    (gx0, gy0),
                    _worker_feature_level,
                    (max(1, int(np.ceil((gx1 - gx0) / ds))), max(1, int(np.ceil((gy1 - gy0) / ds)))),
                )
            )[..., :3]
            for index, spec in group:
                ox = int(round((spec["gx"] - gx0) / ds))
                oy = int(round((spec["gy"] - gy0) / ds))
                w = max(1, int(np.ceil(spec["gwidth"] / ds)))
                h = max(1, int(np.ceil(spec["gheight"] / ds)))
                out.append((index, _features_for(block[oy : oy + h, ox : ox + w])))
        except Exception:
            out.extend((index, None) for index, _ in group)
    return out


def group_feature_items(
    kept_specs: list[dict[str, Any]], blocks: bool, factor: int = 2
) -> list[list[tuple[int, dict[str, Any]]]]:
    """Single tiles, or factor x factor tile blocks (one stored JPEG tile at the feature level)."""
    if blocks == "strips":
        rows: dict[int, list[tuple[int, dict[str, Any]]]] = {}
        for i, s in enumerate(kept_specs):
            rows.setdefault(s["tile_position"]["level_y"] // max(1, factor), []).append((i, s))
        return [sorted(rows[k], key=lambda t: t[1]["gx"]) for k in sorted(rows)]
    if not blocks or factor <= 1:
        return [[(i, s)] for i, s in enumerate(kept_specs)]
    groups: dict[tuple[int, int], list[tuple[int, dict[str, Any]]]] = {}
    for i, s in enumerate(kept_specs):
        key = (s["tile_position"]["level_y"] // factor, s["tile_position"]["level_x"] // factor)
        groups.setdefault(key, []).append((i, s))
    return [groups[k] for k in sorted(groups)]


def neighbour_mean(features: np.ndarray, positions: np.ndarray, grid_shape: tuple[int, int]) -> np.ndarray:
    """Mean of each feature over the (up to 8) neighbouring tiles that have features."""
    g = np.zeros(grid_shape + (features.shape[1],))
    c = np.zeros(grid_shape)
    g[positions[:, 0], positions[:, 1]] = features
    c[positions[:, 0], positions[:, 1]] = 1.0
    pg, pc = np.pad(g, ((1, 1), (1, 1), (0, 0))), np.pad(c, 1)
    hh, ww = grid_shape
    offsets = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)]
    sg = sum(pg[1 + dy : 1 + dy + hh, 1 + dx : 1 + dx + ww] for dy, dx in offsets)
    sc = sum(pc[1 + dy : 1 + dy + hh, 1 + dx : 1 + dx + ww] for dy, dx in offsets)
    return (sg / np.maximum(sc, 1)[..., None])[positions[:, 0], positions[:, 1]]


def empty_at_low_res(features: np.ndarray) -> np.ndarray:
    """Blank glass at 10x: no pixel darker than 220 (mean RGB) and no positive-stain pixel.

    A hematoxylin-threshold rule was tried first and dropped real nuclei. Tiles
    blank at 10x still get 1-4 "nuclei" from the exact pipeline, but those come from
    per-tile Reinhard normalization amplifying glass noise (see results/05_...).
    """
    f = {name: j for j, name in enumerate(APPROX_FEATURE_NAMES)}
    stained = features[:, f["frac_weak"]] + features[:, f["frac_plain"]] + features[:, f["frac_strong"]]
    return (stained == 0) & (features[:, f["tissue_frac"]] == 0)


def stratified_systematic_sample(features: np.ndarray, candidates: np.ndarray, n: int, rng) -> np.ndarray:
    """Equal-probability sample spread over the range of the 10x nuclei and stain proxies.

    Candidates are binned into deciles of the nuclei proxy, sorted within each bin by
    the stain proxy (alternating direction), and sampled systematically from a random
    start, so every part of the joint distribution is represented.
    """
    f = {name: j for j, name in enumerate(APPROX_FEATURE_NAMES)}
    nuc = features[candidates, f["frac_hema_fg"]]
    stain = features[candidates, f["frac_weak"]] + features[candidates, f["frac_plain"]] + features[candidates, f["frac_strong"]]
    tie = rng.random(len(candidates))
    nuc_bin = np.minimum((np.argsort(np.argsort(nuc + 1e-12 * tie)) * 10) // max(1, len(candidates)), 9)
    stain_key = np.where(nuc_bin % 2 == 0, stain, -stain)
    order = np.lexsort((tie, stain_key, nuc_bin))
    step = len(candidates) / n
    picks = (rng.uniform(0, step) + step * np.arange(n)).astype(int)
    return np.sort(candidates[order[np.minimum(picks, len(candidates) - 1)]])


def _hgb(loss: str = "squared_error"):
    from sklearn.ensemble import HistGradientBoostingRegressor

    # 100 rounds at rate 0.15: ~3x faster than 300 at 0.05 with ~0.1-0.2 pt higher tile error
    # (results/07_fit_speed).
    return HistGradientBoostingRegressor(
        loss=loss, max_iter=APPROX_BOOSTING_ROUNDS, learning_rate=APPROX_LEARNING_RATE, random_state=APPROX_SEED
    )


def _fit_model_a(x: np.ndarray, y: np.ndarray, loss: str = "squared_error"):
    """Option A: gradient-boosted trees on the 10x features."""
    model = _hgb(loss).fit(x, y)
    return lambda xx, xx_nb=None: model.predict(xx)


def _fit_model_d(x: np.ndarray, x_nb: np.ndarray, y: np.ndarray):
    """Option D: linear fit on 10x stain/nuclei fractions + boosted trees on the residual."""
    from sklearn.linear_model import LinearRegression

    cols = [APPROX_FEATURE_NAMES.index(k) for k in APPROX_LINEAR_STAIN_FEATURES]
    lin = LinearRegression().fit(x[:, cols], y)
    resid = _hgb().fit(x_nb, y - lin.predict(x[:, cols]))
    return lambda xx, xx_nb: lin.predict(xx[:, cols]) + resid.predict(xx_nb)


def _fit_model_poisson_nb(x: np.ndarray, x_nb: np.ndarray, y: np.ndarray):
    """Boosted trees with Poisson loss on features + neighbour features (non-negative targets)."""
    model = _hgb("poisson").fit(x_nb, y)
    return lambda xx, xx_nb: model.predict(xx_nb)


def approximation_cv(fit, x, x_nb, y, folds: int = 3) -> tuple[dict[str, float], np.ndarray]:
    """K-fold check on the exact sample: estimated error and out-of-fold predictions."""
    from sklearn.model_selection import KFold

    pred = np.zeros_like(y, dtype=float)
    for tr, te in KFold(folds, shuffle=True, random_state=APPROX_SEED).split(x):
        f = fit(x[tr], x_nb[tr], y[tr])
        pred[te] = f(x[te], x_nb[te])
    pred = np.clip(pred, 0, None)
    err = pred - y
    denom = y.mean() if y.mean() else 1.0
    r = float(np.corrcoef(y, pred)[0, 1]) if y.std() > 0 and pred.std() > 0 else float("nan")
    return {
        "r": r,
        "mae": float(np.abs(err).mean()),
        "mae_rel_mean": float(np.abs(err).mean() / denom),
        "sum_err_pct": float(100 * err.sum() / (y.sum() or 1.0)),
    }, pred


def _process_tile_batch(specs: list[dict[str, Any]], run_stain: bool, run_nuclei: bool) -> list[dict[str, Any]]:
    results = []
    for spec in specs:
        try:
            tile_info = dict(spec, tile=read_tile(spec))
        except Exception as exc:
            coord = add_tile_metadata({}, spec)
            errors = {}
            if run_stain:
                errors["stain"] = f"read failed: {exc}"
            if run_nuclei:
                errors["nuclei"] = f"read failed: {exc}"
            results.append({"coord": coord, "stain": None, "nuclei": None, "errors": errors, "bands": 4})
            continue
        results.append(_process_tile_worker(tile_info, run_stain, run_nuclei))
    return results


def pad_center_2d(arr: np.ndarray, target_hw=(1024, 1024), pad_value=0) -> np.ndarray:
    h, w = arr.shape[:2]
    th, tw = target_hw
    ph = max(0, th - h)
    pw = max(0, tw - w)
    top = ph // 2
    bottom = ph - top
    left = pw // 2
    right = pw - left
    return np.pad(arr, ((top, bottom), (left, right)), mode="constant", constant_values=pad_value)


def fit_and_pad_2d(
    arr: np.ndarray,
    target_hw: tuple[int, int] = (1024, 1024),
    *,
    interpolation: int = cv2.INTER_NEAREST,
    pad_value: int | float = 0,
) -> tuple[np.ndarray, dict[str, Any]]:
    h, w = arr.shape[:2]
    th, tw = target_hw
    if h <= 0 or w <= 0:
        raise ValueError("Cannot fit-and-pad an empty array")

    scale = min(1.0, th / float(h), tw / float(w))
    if scale < 1.0:
        resized_w = max(1, int(round(w * scale)))
        resized_h = max(1, int(round(h * scale)))
        resized = cv2.resize(arr, (resized_w, resized_h), interpolation=interpolation)
    else:
        resized = arr
        resized_h, resized_w = h, w

    ph = max(0, th - resized_h)
    pw = max(0, tw - resized_w)
    top = ph // 2
    bottom = ph - top
    left = pw // 2
    right = pw - left
    padded = np.pad(resized, ((top, bottom), (left, right)), mode="constant", constant_values=pad_value)
    meta = {
        "target_height": int(th),
        "target_width": int(tw),
        "source_height": int(h),
        "source_width": int(w),
        "embedded_height": int(resized_h),
        "embedded_width": int(resized_w),
        "pad_top": int(top),
        "pad_bottom": int(bottom),
        "pad_left": int(left),
        "pad_right": int(right),
        "crop_y0": int(top),
        "crop_y1": int(top + resized_h),
        "crop_x0": int(left),
        "crop_x1": int(left + resized_w),
        "scale": float(scale),
    }
    return padded, meta


def apply_gamma(image_u8: np.ndarray, gamma=1.0) -> np.ndarray:
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(256)], dtype=np.uint8)
    return cv2.LUT(image_u8, table)


def maybe_strip_alpha(tile_np: np.ndarray) -> np.ndarray:
    if tile_np.ndim == 3 and tile_np.shape[-1] == 4:
        return tile_np[..., :3]
    return tile_np


def build_thumbnail_tissue_mask(
    slide_path: Path,
    *,
    gamma: float = 0.5,
    clahe_clip: float = 12.0,
    clahe_grid: int = 4,
    dilate_kernel: int = 31,
    close_kernel: int = 9,
) -> tuple[np.ndarray, tuple[int, int]]:
    slide = open_slide(str(slide_path))
    thumb = np.array(slide.associated_images["thumbnail"])
    img_gray = cv2.cvtColor(thumb, cv2.COLOR_RGB2GRAY)
    raw_labeled, _ = get_tissue_mask(255 - img_gray)
    raw_mask = raw_labeled > 0
    gamma_corrected = apply_gamma(img_gray, gamma=gamma)
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(clahe_grid, clahe_grid))
    enhanced = clahe.apply(gamma_corrected)
    enhanced_labeled, _ = get_tissue_mask(255 - enhanced)
    enhanced_mask = enhanced_labeled > 0
    mask_u8 = np.logical_or(raw_mask, enhanced_mask).astype(np.uint8)
    if close_kernel > 1:
        kernel = np.ones((close_kernel, close_kernel), dtype=np.uint8)
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel, iterations=1)
    if dilate_kernel > 1:
        kernel = np.ones((dilate_kernel, dilate_kernel), dtype=np.uint8)
        mask_u8 = cv2.dilate(mask_u8, kernel, iterations=1)
    return mask_u8.astype(bool), (thumb.shape[1], thumb.shape[0])


def build_tile_keep_grid(
    tissue_mask: np.ndarray,
    thumb_size: tuple[int, int],
    slide_size: tuple[int, int],
    tile_size: int,
    overlap_threshold: float = 0.0,
    dilate_tiles: int = 1,
) -> np.ndarray:
    thumb_w, thumb_h = thumb_size
    slide_w, slide_h = slide_size
    tiles_x = int(np.ceil(slide_w / max(1, tile_size)))
    tiles_y = int(np.ceil(slide_h / max(1, tile_size)))
    keep = np.zeros((tiles_y, tiles_x), dtype=bool)

    for ty in range(tiles_y):
        gy = ty * tile_size
        gh = min(tile_size, max(0, slide_h - gy))
        for tx in range(tiles_x):
            gx = tx * tile_size
            gw = min(tile_size, max(0, slide_w - gx))

            x0 = max(0, min(thumb_w - 1, int(np.floor(gx * thumb_w / max(1, slide_w)))))
            y0 = max(0, min(thumb_h - 1, int(np.floor(gy * thumb_h / max(1, slide_h)))))
            x1 = max(x0 + 1, min(thumb_w, int(np.ceil((gx + gw) * thumb_w / max(1, slide_w)))))
            y1 = max(y0 + 1, min(thumb_h, int(np.ceil((gy + gh) * thumb_h / max(1, slide_h)))))

            region = tissue_mask[y0:y1, x0:x1]
            overlap = float(region.mean()) if region.size else 0.0
            keep[ty, tx] = overlap > overlap_threshold

    if dilate_tiles > 0:
        kernel_size = 2 * int(dilate_tiles) + 1
        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        keep = cv2.dilate(keep.astype(np.uint8), kernel, iterations=1).astype(bool)

    return keep


def should_keep_tile(tile_info: dict[str, Any], keep_grid: np.ndarray, tile_size: int) -> bool:
    tile_position = tile_info.get("tile_position", {})
    tx = tile_position.get("level_x")
    ty = tile_position.get("level_y")
    if tx is None or ty is None:
        gx = int(tile_info.get("gx", 0) or 0)
        gy = int(tile_info.get("gy", 0) or 0)
        tx = gx // max(1, tile_size)
        ty = gy // max(1, tile_size)
    tx = int(tx)
    ty = int(ty)
    if ty < 0 or tx < 0 or ty >= keep_grid.shape[0] or tx >= keep_grid.shape[1]:
        return False
    return bool(keep_grid[ty, tx])


def make_skipped_stain_record(tile_info: dict[str, Any]) -> dict[str, Any]:
    result = {
        "IntensitySumPositive": 0.0,
        "NumberPositive": 0,
        "NumberTotalPixels": int((tile_info.get("width") or 0) * (tile_info.get("height") or 0)),
    }
    return add_tile_metadata(result, tile_info)


def add_tile_metadata(result: dict[str, Any], tile_info: dict[str, Any]) -> dict[str, Any]:
    result["tile_x"] = tile_info.get("x")
    result["tile_y"] = tile_info.get("y")
    result["tile_width"] = tile_info.get("width")
    result["tile_height"] = tile_info.get("height")
    result["tile_level"] = tile_info.get("level")
    result["tile_level_x"] = tile_info.get("level_x")
    result["tile_level_y"] = tile_info.get("level_y")
    result["tile_magnification"] = tile_info.get("magnification")
    result["tile_mm_x"] = tile_info.get("mm_x")
    result["tile_mm_y"] = tile_info.get("mm_y")

    result["tile_gx"] = tile_info.get("gx")
    result["tile_gy"] = tile_info.get("gy")
    result["tile_gwidth"] = tile_info.get("gwidth")
    result["tile_gheight"] = tile_info.get("gheight")

    result["tile_scaled"] = tile_info.get("scaled")
    result["tile_tile_x"] = tile_info.get("tile_x")
    result["tile_tile_y"] = tile_info.get("tile_y")
    result["tile_tile_width"] = tile_info.get("tile_width")
    result["tile_tile_height"] = tile_info.get("tile_height")
    result["tile_tile_magnification"] = tile_info.get("tile_magnification")
    result["tile_tile_mm_x"] = tile_info.get("tile_mm_x")
    result["tile_tile_mm_y"] = tile_info.get("tile_mm_y")

    tile_position = tile_info.get("tile_position", {})
    result["tile_position_level_x"] = tile_position.get("level_x")
    result["tile_position_level_y"] = tile_position.get("level_y")
    result["tile_position_region_x"] = tile_position.get("region_x")
    result["tile_position_region_y"] = tile_position.get("region_y")
    result["tile_position_position"] = tile_position.get("position")

    iterator_range = tile_info.get("iterator_range", {})
    result["iterator_level_x_min"] = iterator_range.get("level_x_min")
    result["iterator_level_y_min"] = iterator_range.get("level_y_min")
    result["iterator_level_x_max"] = iterator_range.get("level_x_max")
    result["iterator_level_y_max"] = iterator_range.get("level_y_max")
    result["iterator_region_x_max"] = iterator_range.get("region_x_max")
    result["iterator_region_y_max"] = iterator_range.get("region_y_max")
    result["iterator_position"] = iterator_range.get("position")

    tile_overlap = tile_info.get("tile_overlap", {})
    result["tile_overlap_left"] = tile_overlap.get("left")
    result["tile_overlap_top"] = tile_overlap.get("top")
    result["tile_overlap_right"] = tile_overlap.get("right")
    result["tile_overlap_bottom"] = tile_overlap.get("bottom")
    return result


def extract_stain(tile_np: np.ndarray, tile_info: dict[str, Any], ppc_params: ppc.Parameters) -> dict[str, Any]:
    stats, _ = ppc.count_image(tile_np, ppc_params)
    return add_tile_metadata(stats._asdict(), tile_info)


def extract_nuclei(
    tile_np: np.ndarray,
    tile_info: dict[str, Any],
    mean_ref: np.ndarray,
    std_ref: np.ndarray,
    stain_matrix: np.ndarray,
) -> dict[str, Any]:
    tile_rgb = maybe_strip_alpha(tile_np)
    im_nmzd = htk.preprocessing.color_normalization.reinhard(tile_rgb, mean_ref, std_ref)
    im_stains = htk.preprocessing.color_deconvolution.color_deconvolution(
        im_nmzd,
        stain_matrix,
    ).Stains
    im_nuclei_stain = im_stains[:, :, 0]
    nuclei_count = count_nuclei_in_foreground(im_nuclei_stain < NUCLEI_FOREGROUND_THRESHOLD)
    return add_tile_metadata({"nuclei_count": nuclei_count}, tile_info)


def count_objects_fast(foreground: np.ndarray, min_size: int, hole_area: int | None) -> int:
    """OpenCV version of fill holes -> remove small objects -> [remove small holes] -> count (8-conn).

    Gives counts identical to the scikit-image chain below with scikit-image 0.26, where the
    deprecated min_size / area_threshold arguments remove sizes <= the value (checked on 600
    real tiles, results/09_feature_and_exact_tile_speed/morphology_check.txt).
    """
    fg = foreground.astype(np.uint8)
    n, lab = cv2.connectedComponents(1 - fg, connectivity=4)
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    is_hole = np.ones(n, bool)
    is_hole[border] = False
    is_hole[0] = False
    filled = fg | is_hole[lab].astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(filled, connectivity=4)
    keep = stats[:, cv2.CC_STAT_AREA] > min_size
    keep[0] = False
    mask = keep[lab].astype(np.uint8)
    if hole_area is not None:
        n, lab, stats, _ = cv2.connectedComponentsWithStats(1 - mask, connectivity=4)
        small = stats[:, cv2.CC_STAT_AREA] <= hole_area
        small[0] = False
        mask = mask | small[lab].astype(np.uint8)
    return int(cv2.connectedComponents(mask, connectivity=8)[0] - 1)


def count_nuclei_in_foreground(foreground: np.ndarray) -> int:
    return count_objects_fast(foreground, min_size=100, hole_area=50)


def count_nuclei_in_foreground_skimage(foreground: np.ndarray) -> int:
    """Original scikit-image implementation, kept for reference/testing."""
    im_fgnd_mask = sp.ndimage.binary_fill_holes(foreground)
    nuclei_mask = morphology.remove_small_objects(im_fgnd_mask, min_size=100)
    nuclei_mask = morphology.remove_small_holes(nuclei_mask, area_threshold=50)
    labeled = measure.label(nuclei_mask)
    return int(labeled.max())


def _all_rgb_colors(chunk_bits: int = 20):
    """Yield (start_index, colours) over all 2**24 RGB colours as (N, 1, 3) uint8 images."""
    step = 1 << chunk_bits
    for start in range(0, 1 << 24, step):
        idx = np.arange(start, start + step, dtype=np.uint32)
        rgb = np.stack([(idx >> 16) & 255, (idx >> 8) & 255, idx & 255], axis=-1).astype(np.uint8)
        yield start, rgb[:, None, :]


def build_pixel_lut(
    ppc_params: ppc.Parameters | None,
    stain_matrix: np.ndarray | None,
    normalization_stats: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    dark_bit: bool = False,
) -> np.ndarray:
    """Precompute every per-pixel decision for all 2**24 colours.

    The positive pixel count is purely per-pixel, so its LUT entries are exact.
    Nuclei foreground is per-pixel only when normalization is fixed for the
    whole slide (or absent): pass normalization_stats=(src_mu, src_sigma,
    target_mu, target_sigma) for slide-level Reinhard, or None for none.
    """
    lut = np.zeros(1 << 24, dtype=np.uint8)
    for start, colors in _all_rgb_colors():
        codes = np.zeros(colors.shape[0], dtype=np.uint8)
        if ppc_params is not None:
            _, labels = ppc.count_image(colors, ppc_params)
            codes |= labels[:, 0].astype(np.uint8)
        if stain_matrix is not None:
            rgb = colors
            if normalization_stats is not None:
                src_mu, src_sigma, target_mu, target_sigma = normalization_stats
                rgb = htk.preprocessing.color_normalization.reinhard(
                    colors, target_mu, target_sigma, src_mu=src_mu, src_sigma=src_sigma
                )
            hema = htk.preprocessing.color_deconvolution.color_deconvolution(rgb, stain_matrix).Stains[:, 0, 0]
            codes |= np.where(hema < NUCLEI_FOREGROUND_THRESHOLD, LUT_NUCLEI_BIT, 0).astype(np.uint8)
        if dark_bit:
            codes |= np.where(colors[:, 0, :].sum(axis=1, dtype=np.uint16) < 660, LUT_DARK_BIT, 0).astype(np.uint8)
        lut[start : start + colors.shape[0]] = codes
    return lut


def pixel_codes(tile_np: np.ndarray, lut: np.ndarray) -> np.ndarray:
    rgb = tile_np[..., :3]
    idx = (rgb[..., 0].astype(np.uint32) << 16) | (rgb[..., 1].astype(np.uint32) << 8) | rgb[..., 2]
    return lut[idx]


def extract_stain_from_codes(tile_np: np.ndarray, codes: np.ndarray, tile_info: dict[str, Any]) -> dict[str, Any]:
    """Same statistics as ppc.count_image, using precomputed pixel classes."""
    classes = codes & LUT_CLASS_MASK
    positive = classes > 0
    # Intensity exactly as histomicstk's rgb_to_hsi computes it, for positive pixels only.
    intensity = (tile_np[..., :3][positive] / 255).mean(axis=1)
    positive_classes = classes[positive]
    counts, sums = [], []
    for label in (ppc.Labels.WEAK, ppc.Labels.PLAIN, ppc.Labels.STRONG):
        sel = positive_classes == label
        counts.append(int(np.count_nonzero(sel)))
        sums.append(float(np.sum(intensity[sel])))
    totals = ppc.OutputTotals(
        NumberWeakPositive=counts[0],
        NumberPositive=counts[1],
        NumberStrongPositive=counts[2],
        NumberTotalPixels=int(tile_np.shape[0] * tile_np.shape[1]),
        IntensitySumWeakPositive=sums[0],
        IntensitySumPositive=sums[1],
        IntensitySumStrongPositive=sums[2],
    )
    stats = ppc._totals_to_stats(totals)
    return add_tile_metadata(stats._asdict(), tile_info)


def _process_tile_worker(tile_info: dict[str, Any], run_stain: bool, run_nuclei: bool) -> dict[str, Any]:
    tile_np = tile_info["tile"]
    result: dict[str, Any] = {
        "coord": add_tile_metadata({}, tile_info),
        "stain": None,
        "nuclei": None,
        "errors": {},
        "bands": int(tile_np.shape[2]) if tile_np.ndim == 3 else 1,
    }

    codes = None
    if _worker_pixel_lut is not None:
        try:
            codes = pixel_codes(tile_np, _worker_pixel_lut)
        except Exception as exc:
            result["errors"]["lut"] = str(exc)

    if run_stain:
        try:
            if codes is not None:
                result["stain"] = extract_stain_from_codes(tile_np, codes, tile_info)
            else:
                assert _worker_ppc_params is not None
                result["stain"] = extract_stain(tile_np, tile_info, _worker_ppc_params)
        except Exception as exc:
            result["errors"]["stain"] = str(exc)

    if run_nuclei and _worker_nuclei_normalization != "tile":
        try:
            assert codes is not None
            count = count_nuclei_in_foreground((codes & LUT_NUCLEI_BIT) > 0)
            result["nuclei"] = add_tile_metadata({"nuclei_count": count}, tile_info)
        except Exception as exc:
            result["errors"]["nuclei"] = str(exc)
    elif run_nuclei:
        try:
            assert _worker_mean_ref is not None
            assert _worker_std_ref is not None
            assert _worker_stain_matrix is not None
            result["nuclei"] = extract_nuclei(
                tile_np,
                tile_info,
                _worker_mean_ref,
                _worker_std_ref,
                _worker_stain_matrix,
            )
        except Exception as exc:
            result["errors"]["nuclei"] = str(exc)

    return result


def build_grid_index(records: list[dict[str, Any]]) -> tuple[list[int], list[int], dict[int, int], dict[int, int]]:
    gx_vals = sorted({int(r["tile_gx"]) for r in records if r.get("tile_gx") is not None})
    gy_vals = sorted({int(r["tile_gy"]) for r in records if r.get("tile_gy") is not None})
    return gx_vals, gy_vals, {gx: i for i, gx in enumerate(gx_vals)}, {gy: i for i, gy in enumerate(gy_vals)}


def build_metric_arrays(tiled_info: pd.DataFrame, metrics: list[str]) -> dict[str, np.ndarray]:
    required = {"tile_gx", "tile_gy"}
    if not required.issubset(tiled_info.columns):
        return {}

    gx_vals = sorted({int(v) for v in tiled_info["tile_gx"].dropna().astype(int)})
    gy_vals = sorted({int(v) for v in tiled_info["tile_gy"].dropna().astype(int)})
    if not gx_vals or not gy_vals:
        return {}

    x_index = {gx: i for i, gx in enumerate(gx_vals)}
    y_index = {gy: i for i, gy in enumerate(gy_vals)}
    arrays: dict[str, np.ndarray] = {}
    for metric in metrics:
        if metric not in tiled_info.columns:
            continue
        grid = np.full((len(gy_vals), len(gx_vals)), np.nan, dtype=float)
        for _, row in tiled_info.iterrows():
            gx = row.get("tile_gx")
            gy = row.get("tile_gy")
            if pd.isna(gx) or pd.isna(gy):
                continue
            ix = x_index.get(int(gx))
            iy = y_index.get(int(gy))
            if ix is None or iy is None:
                continue
            val = row.get(metric)
            try:
                grid[iy, ix] = float(val) if np.isfinite(val) else np.nan
            except Exception:
                grid[iy, ix] = np.nan
        arrays[metric] = grid
    return arrays


def save_metric_arrays(arrays: dict[str, np.ndarray], output_dir: Path) -> None:
    for metric, arr in arrays.items():
        np.save(output_dir / f"{metric}_map.npy", arr)


def save_stain_preview(
    slide_path: Path,
    arrays: dict[str, np.ndarray],
    output_dir: Path,
    *,
    metric_preference: tuple[str, ...] = ("PercentagePositive",),
) -> dict[str, Any] | None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metric_name = next((name for name in metric_preference if name in arrays), None)
    if metric_name is None:
        return None

    arr = np.nan_to_num(arrays[metric_name].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    slide = open_slide(str(slide_path))
    thumbnail = np.array(slide.associated_images["thumbnail"])
    th_h, th_w = thumbnail.shape[:2]

    resized = cv2.resize(arr, (th_w, th_h), interpolation=cv2.INTER_NEAREST)
    padded, transform = fit_and_pad_2d(resized.astype(np.float32), (1024, 1024), interpolation=cv2.INTER_NEAREST)
    padded = padded.astype(np.float32)
    lo = 0.0
    hi = 0.02
    norm = (padded - lo) / (hi - lo)
    scaling = {"mode": "fixed", "min": lo, "max": hi, "units": "fraction_positive"}
    norm = np.clip(norm, 0.0, 1.0)
    preview_u8 = (norm * 255.0).astype(np.uint8)
    preview_path = output_dir / f"{slide_path.stem}_0002.tif"
    cv2.imwrite(str(preview_path), preview_u8)
    return {
        "kind": "stain",
        "metric_name": metric_name,
        "map_height": int(arr.shape[0]),
        "map_width": int(arr.shape[1]),
        "thumbnail_height": int(th_h),
        "thumbnail_width": int(th_w),
        "preview_tif": str(preview_path),
        "transform": transform,
        "scaling": scaling,
        "reverse_mapping": {
            "prediction_crop": {
                "y0": transform["crop_y0"],
                "y1": transform["crop_y1"],
                "x0": transform["crop_x0"],
                "x1": transform["crop_x1"],
            },
            "resize_prediction_to_map": {
                "width": int(arr.shape[1]),
                "height": int(arr.shape[0]),
                "interpolation": "nearest",
            },
        },
    }


def build_nuclei_density_map(records: list[dict[str, Any]]) -> tuple[np.ndarray, int, int]:
    gx_vals, gy_vals, x_index, y_index = build_grid_index(records)
    density_map = np.zeros((len(gy_vals), len(gx_vals)), dtype=np.float32)
    for record in records:
        gx = record.get("tile_gx")
        gy = record.get("tile_gy")
        if gx is None or gy is None:
            continue
        density_map[y_index[int(gy)], x_index[int(gx)]] = float(record.get("nuclei_count", 0.0))
    return density_map, len(gx_vals), len(gy_vals)


def save_nuclei_outputs(
    slide_path: Path,
    density_map: np.ndarray,
    output_dir: Path,
    reference_image: str,
    bands: int,
    tile_size: int,
    normalization: str = "reinhard-tile",
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = slide_path.stem
    np.save(output_dir / "nuclei_density_map.npy", density_map)

    slide = open_slide(str(slide_path))
    thumbnail = np.array(slide.associated_images["thumbnail"])
    th_h, th_w = thumbnail.shape[:2]

    resized_counts = cv2.resize(density_map, (th_w, th_h), interpolation=cv2.INTER_NEAREST)
    padded, transform = fit_and_pad_2d(resized_counts.astype(np.float32), (1024, 1024), interpolation=cv2.INTER_NEAREST)
    to_save = np.clip(padded, 0, 255).astype(np.uint8)
    preview_path = output_dir / f"{stem}_0001.tif"
    cv2.imwrite(str(preview_path), to_save)
    return {
        "kind": "nuclei",
        "map_height": int(density_map.shape[0]),
        "map_width": int(density_map.shape[1]),
        "thumbnail_height": int(th_h),
        "thumbnail_width": int(th_w),
        "preview_tif": str(preview_path),
        "transform": transform,
        "reference_image": reference_image,
        "normalization": normalization,
        "bands": int(bands),
        "tile_size": int(tile_size),
        "reverse_mapping": {
            "prediction_crop": {
                "y0": transform["crop_y0"],
                "y1": transform["crop_y1"],
                "x0": transform["crop_x0"],
                "x1": transform["crop_x1"],
            },
            "resize_prediction_to_map": {
                "width": int(density_map.shape[1]),
                "height": int(density_map.shape[0]),
                "interpolation": "nearest",
            },
        },
    }


def write_sample_metadata(
    sample_output_dir: Path,
    slide_path: Path,
    tile_size: int,
    bands: int,
    clahe_meta: dict[str, Any] | None,
    stain_meta: dict[str, Any] | None,
    nuclei_meta: dict[str, Any] | None,
) -> None:
    sample_output_dir.mkdir(parents=True, exist_ok=True)
    slide = open_slide(str(slide_path))
    thumbnail = np.array(slide.associated_images["thumbnail"])
    th_h, th_w = thumbnail.shape[:2]
    metadata = {
        "slide_path": str(slide_path.resolve()),
        "tile_size": int(tile_size),
        "slide_width": int(slide.dimensions[0]),
        "slide_height": int(slide.dimensions[1]),
        "bands": int(bands),
        "thumbnail_width": int(th_w),
        "thumbnail_height": int(th_h),
        "transforms": {},
        "maps": {},
    }
    if clahe_meta is not None:
        metadata["transforms"]["clahe"] = clahe_meta
    if stain_meta is not None:
        metadata["transforms"]["stain"] = stain_meta
        metadata["maps"]["stain"] = {
            "metric_name": stain_meta["metric_name"],
            "map_width": stain_meta["map_width"],
            "map_height": stain_meta["map_height"],
        }
    if nuclei_meta is not None:
        metadata["transforms"]["nuclei"] = nuclei_meta
        metadata["maps"]["nuclei"] = {
            "map_width": nuclei_meta["map_width"],
            "map_height": nuclei_meta["map_height"],
            "reference_image": nuclei_meta["reference_image"],
            "normalization": nuclei_meta["normalization"],
        }
    with open(sample_output_dir / "meta.json", "w") as f:
        json.dump(metadata, f, indent=2)


def save_clahe_output(
    slide_path: Path,
    output_dir: Path,
    pad: int = 1024,
    gamma: float = 0.5,
    clahe_clip: float = 12.0,
    clahe_grid: int = 4,
    thresh: int = 13,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    slide = open_slide(str(slide_path))
    thumb = np.array(slide.associated_images["thumbnail"])
    img_gray = cv2.cvtColor(thumb, cv2.COLOR_RGB2GRAY)
    labeled, _ = get_tissue_mask(255 - img_gray)
    mask = labeled > 0
    tissue_only = np.where(mask, img_gray, 0).astype(np.uint8)
    padded, transform = fit_and_pad_2d(tissue_only, (pad, pad), interpolation=cv2.INTER_NEAREST, pad_value=0)
    padded = padded.astype(np.uint8)
    gamma_corrected = apply_gamma(padded, gamma=gamma)
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(clahe_grid, clahe_grid))
    enhanced = clahe.apply(gamma_corrected)
    enhanced[enhanced <= thresh] = 0
    preview_path = output_dir / f"{slide_path.stem}_0000.tif"
    cv2.imwrite(str(preview_path), enhanced)
    return {
        "kind": "clahe",
        "thumbnail_height": int(thumb.shape[0]),
        "thumbnail_width": int(thumb.shape[1]),
        "preview_tif": str(preview_path),
        "transform": transform,
        "gamma": float(gamma),
        "clahe_clip": float(clahe_clip),
        "clahe_grid": int(clahe_grid),
        "threshold": int(thresh),
    }


@dataclass
class SlideStatus:
    enabled: list[str]
    success: dict[str, bool] = field(default_factory=dict)
    errors: dict[str, list[str]] = field(default_factory=dict)
    tile_failures: dict[str, int] = field(default_factory=dict)


class UnifiedSlideProcessor:
    def __init__(
        self,
        slide_path: str | Path,
        output_root: str | Path,
        *,
        run_clahe: bool = True,
        run_stain: bool = True,
        run_nuclei: bool = True,
        magnification: int = 40,
        tile_size: int = 512,
        workers: int | None = None,
        reference_image: str = DEFAULT_REFERENCE_IMAGE,
        nuclei_normalization: str = "tile",
        approximate_fraction: float | None = None,
        approx_options: dict[str, Any] | None = None,
        start_method: str = "fork",
        reader: str = "fast",
    ) -> None:
        if reader not in ("fast", "large_image"):
            raise ValueError("reader must be fast or large_image")
        self.reader = reader
        if start_method not in ("spawn", "fork", "forkserver"):
            raise ValueError("start_method must be spawn, fork or forkserver")
        self.start_method = start_method
        # approximate_fraction < 1: share of tissue tiles computed exactly;
        # >= 1: number of exact tiles (all candidates if a slide has fewer).
        if approximate_fraction is not None and approximate_fraction <= 0:
            raise ValueError("approximate_fraction must be > 0 (fraction < 1, or a tile count >= 1)")
        self.approximate_fraction = approximate_fraction
        unknown = set(approx_options or {}) - set(DEFAULT_APPROX_OPTIONS)
        if unknown:
            raise ValueError(f"Unknown approximation options: {sorted(unknown)}")
        self.approx_options = {**DEFAULT_APPROX_OPTIONS, **(approx_options or {})}
        self.approximation_report: dict[str, Any] | None = None
        if nuclei_normalization not in NUCLEI_NORMALIZATION_MODES:
            raise ValueError(f"nuclei_normalization must be one of {NUCLEI_NORMALIZATION_MODES}")
        self.nuclei_normalization = nuclei_normalization
        self.slide_path = Path(slide_path).resolve()
        self.output_root = Path(output_root).resolve()
        self.run_clahe_stage = run_clahe
        self.run_stain_stage = run_stain
        self.run_nuclei_stage = run_nuclei
        self.magnification = magnification
        self.tile_size = tile_size
        self.workers = workers or max(1, min(os.cpu_count() or 1, 8))
        self.reference_image = reference_image
        self.template_params = {
            "magnification": self.magnification,
            "tile_size": {"width": self.tile_size, "height": self.tile_size},
            "tile_overlap": {"x": 0, "y": 0},
            "positive_pixel_count": {
                "hue_value": 0.05,
                "hue_width": 0.15,
                "saturation_minimum": 0.05,
                "intensity_upper_limit": 0.95,
                "intensity_weak_threshold": 0.65,
                "intensity_strong_threshold": 0.35,
                "intensity_lower_limit": 0.05,
            },
        }

    @property
    def enabled_stages(self) -> list[str]:
        stages = []
        if self.run_clahe_stage:
            stages.append("clahe")
        if self.run_stain_stage:
            stages.append("stain")
        if self.run_nuclei_stage:
            stages.append("nuclei")
        return stages

    def _load_nuclei_reference(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ref_path = Path(self.reference_image)
        if not ref_path.exists():
            raise FileNotFoundError(f"Reference image not found: {ref_path}")
        im_reference = np.load(ref_path)
        mean_ref, std_ref = htk.preprocessing.color_conversion.lab_mean_std(im_reference)
        stain_color_map = {
            "hematoxylin": [0.65, 0.70, 0.29],
            "dab": [0.27, 0.57, 0.78],
            "null": [0.0, 0.0, 0.0],
        }
        stain_matrix = np.array(
            [
                stain_color_map["hematoxylin"],
                stain_color_map["dab"],
                stain_color_map["null"],
            ]
        ).T
        return mean_ref, std_ref, stain_matrix

    def _slide_lab_stats(self, kept_specs: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        """LAB mean/std over a fixed random sample of full-size tissue tiles."""
        full = [s for s in kept_specs if s["width"] == self.tile_size and s["height"] == self.tile_size]
        if not full:
            raise ValueError("No full-size tissue tiles available for slide-level normalization")
        rng = np.random.default_rng(0)
        picks = rng.choice(len(full), size=min(NORMALIZATION_SAMPLE_TILES, len(full)), replace=False)
        source = large_image.getTileSource(str(self.slide_path), noCache=True)
        tiles = []
        for i in sorted(picks):
            spec = full[i]
            region, _ = source.getRegion(
                region=dict(left=spec["gx"], top=spec["gy"], width=spec["gwidth"], height=spec["gheight"], units="base_pixels"),
                scale=dict(magnification=self.magnification),
                format=large_image.tilesource.TILE_FORMAT_NUMPY,
            )
            tiles.append(np.asarray(region)[..., :3])
        src_mu, src_sigma = htk.preprocessing.color_conversion.lab_mean_std(np.concatenate(tiles, axis=0))
        log(f"Slide-level Reinhard stats from {len(tiles)} tissue tiles: mu={np.round(src_mu, 3)} sigma={np.round(src_sigma, 3)}")
        return np.asarray(src_mu), np.asarray(src_sigma)

    def _n_exact(self, n_candidates: int) -> int:
        """Number of exact tiles: exact_count option, else a count (>= 1) or a fraction (< 1)."""
        if self.approx_options.get("exact_count"):
            n = int(self.approx_options["exact_count"])
        elif self.approximate_fraction >= 1:
            n = int(self.approximate_fraction)
        else:
            n = int(round(self.approximate_fraction * n_candidates))
        return max(1, min(n_candidates, n))

    def _approximate_remaining(
        self,
        status: SlideStatus,
        kept_specs: list[dict[str, Any]],
        exact_index: np.ndarray,
        features: np.ndarray,
        empty: np.ndarray,
        stain_records: list[dict[str, Any]],
        nuclei_records: list[dict[str, Any]],
    ) -> None:
        """Fit per-slide models on the exact tiles and append predicted records for the rest."""
        from threadpoolctl import threadpool_limits

        opts = self.approx_options
        fit_started = time.monotonic()
        positions = np.array([[s["tile_position"]["level_y"], s["tile_position"]["level_x"]] for s in kept_specs])
        grid_shape = (int(positions[:, 0].max()) + 1, int(positions[:, 1].max()) + 1)
        bad_features = ~np.isfinite(features).all(axis=1)
        features = np.nan_to_num(features)
        features_nb = np.hstack([features, neighbour_mean(features, positions, grid_shape)])
        totals_px = np.array([s["width"] * s["height"] for s in kept_specs], dtype=float)

        # Exact targets, keyed by tile position (records arrive in completion order).
        pos_of = {s["tile_position"]["position"]: i for i, s in enumerate(kept_specs)}
        y = {k: np.full(len(kept_specs), np.nan) for k in ("nuclei_count", "NumberPositive", "IntensitySumPositive")}
        for rec in nuclei_records:
            i = pos_of.get(rec.get("tile_position_position"))
            if i is not None and rec.get("nuclei_count") is not None:
                y["nuclei_count"][i] = rec["nuclei_count"]
        for rec in stain_records:
            i = pos_of.get(rec.get("tile_position_position"))
            if i is not None and rec.get("NumberTotalPixels"):
                y["NumberPositive"][i] = rec.get("NumberPositive", np.nan)
                y["IntensitySumPositive"][i] = rec.get("IntensitySumPositive", np.nan)

        is_exact = np.zeros(len(kept_specs), bool)
        is_exact[exact_index] = True
        train = is_exact & ~bad_features & np.all([np.isfinite(v) for v in y.values()], axis=0)
        predict = ~is_exact & ~empty
        zero = ~is_exact & empty
        x, xn = features, features_nb

        nuclei_loss = opts["nuclei_loss"]
        fits = {"nuclei_count": lambda a, b, t: _fit_model_a(a, t, loss=nuclei_loss)}
        if opts["stain_model"] == "poisson":
            fits["NumberPositive"] = _fit_model_poisson_nb
            fits["IntensitySumPositive"] = _fit_model_poisson_nb
            to_target = {"NumberPositive": lambda v, tot: v, "IntensitySumPositive": lambda v, tot: v}
        else:  # D, trained on the fraction positive as validated
            fits["NumberPositive"] = _fit_model_d
            fits["IntensitySumPositive"] = _fit_model_d
            to_target = {"NumberPositive": lambda v, tot: v / tot, "IntensitySumPositive": lambda v, tot: v}
        to_target["nuclei_count"] = lambda v, tot: v
        from_target = {
            "nuclei_count": lambda v, tot: v,
            "NumberPositive": (lambda v, tot: v * tot) if opts["stain_model"] == "D" else (lambda v, tot: v),
            "IntensitySumPositive": lambda v, tot: v,
        }

        log("[timing] targets assembled, fitting models")
        cv, preds, totals = {}, {}, {}
        n_train, n_pred = int(train.sum()), int(predict.sum())
        with threadpool_limits(limits=int(opts["fit_threads"])):
            for name, fit in fits.items():
                target = to_target[name](y[name][train], totals_px[train])
                cv[name], oof = approximation_cv(fit, x[train], xn[train], target)
                model = fit(x[train], xn[train], target)
                raw = np.clip(model(x[predict], xn[predict]), 0, None)
                if name == "NumberPositive" and opts["stain_model"] == "D":
                    raw = np.clip(raw, 0, 1)
                preds[name] = from_target[name](raw, totals_px[predict])
                # Model-assisted (difference) estimator of the slide total, with a 95% interval.
                resid = y[name][train] - from_target[name](oof, totals_px[train])
                map_total = float(np.nansum(y[name][is_exact]) + preds[name].sum())
                correction = n_pred * float(resid.mean()) if n_train else 0.0
                fpc = max(0.0, 1.0 - n_train / max(1, n_train + n_pred))
                se = n_pred * float(resid.std(ddof=1)) / np.sqrt(max(1, n_train)) * np.sqrt(fpc) if n_train > 1 else float("nan")
                totals[name] = {
                    "map_total": map_total,
                    "model_assisted_total": map_total + correction,
                    "ci95_low": map_total + correction - 1.96 * se,
                    "ci95_high": map_total + correction + 1.96 * se,
                }

        pred_rows = np.flatnonzero(predict)
        for j, i in enumerate(pred_rows):
            spec = kept_specs[i]
            if bad_features[i]:
                status.tile_failures["approximation"] = status.tile_failures.get("approximation", 0) + 1
            nuclei_records.append(
                add_tile_metadata({"nuclei_count": float(preds["nuclei_count"][j]), "approximated": True}, spec)
            )
            stain_records.append(
                add_tile_metadata(
                    {
                        "IntensitySumPositive": float(preds["IntensitySumPositive"][j]),
                        "NumberPositive": float(preds["NumberPositive"][j]),
                        "NumberTotalPixels": int(totals_px[i]),
                        "approximated": True,
                    },
                    spec,
                )
            )
        for i in np.flatnonzero(zero):
            spec = kept_specs[i]
            nuclei_records.append(add_tile_metadata({"nuclei_count": 0.0, "approximated": "empty"}, spec))
            stain_records.append(dict(make_skipped_stain_record(spec), approximated="empty"))

        exact_grid = np.zeros(grid_shape, bool)
        exact_grid[positions[is_exact, 0], positions[is_exact, 1]] = True
        self._approximation_exact_grid = exact_grid
        self._approximation_tiles = {
            "positions": positions,
            "is_exact": is_exact,
            "empty_at_10x": empty,
            "features": features,
            "feature_names": np.array(APPROX_FEATURE_NAMES),
        }
        self.approximation_report = {
            "fraction": self.approximate_fraction,
            "options": opts,
            "seed": APPROX_SEED,
            "exact_tiles": int(is_exact.sum()),
            "predicted_tiles": n_pred,
            "empty_tiles_set_to_zero": int(zero.sum()),
            "training_tiles": n_train,
            "tiles_with_failed_features": int(bad_features.sum()),
            "feature_magnification": opts["feature_magnification"],
            "cross_validated_error_on_exact_tiles": cv,
            "slide_totals": totals,
            "fit_seconds": round(time.monotonic() - fit_started, 2),
        }
        log(f"Approximation models fitted in {self.approximation_report['fit_seconds']}s")
        for name, m in cv.items():
            t = totals[name]
            log(
                f"  estimated error {name}: r={m['r']:.3f} MAE={100*m['mae_rel_mean']:.0f}% of mean; "
                f"slide total {t['model_assisted_total']:.4g} (95% CI {t['ci95_low']:.4g}-{t['ci95_high']:.4g})"
            )

    def _run_tile_pipeline(self, status: SlideStatus) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
        slide = open_slide(str(self.slide_path))
        slide_size = (int(slide.dimensions[0]), int(slide.dimensions[1]))
        native_mag_raw = slide.properties.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER)
        if native_mag_raw:
            native_mag = float(native_mag_raw)
        else:
            native_mag = float(self.magnification)
            log("WARNING: slide has no objective power; assuming native magnification equals requested")
        scale = float(self.magnification) / native_mag
        slide.close()

        ppc_params_dict = self.template_params["positive_pixel_count"]
        mean_ref = std_ref = stain_matrix = None
        if self.run_nuclei_stage:
            mean_ref, std_ref, stain_matrix = self._load_nuclei_reference()

        stain_records: list[dict[str, Any]] = []
        nuclei_records: list[dict[str, Any]] = []
        started_at = time.monotonic()
        tissue_overlap_threshold = 0.0
        tissue_mask, thumb_size = build_thumbnail_tissue_mask(self.slide_path)
        grid, analysis_size = plan_tile_grid(slide_size, scale, self.tile_size, self.magnification)
        # The keep grid is built in analysis-pixel space so it lines up with the
        # tile grid at any magnification.
        keep_grid = build_tile_keep_grid(
            tissue_mask,
            thumb_size,
            analysis_size,
            self.tile_size,
            overlap_threshold=tissue_overlap_threshold,
            dilate_tiles=1,
        )
        tissue_coverage = float(tissue_mask.mean()) if tissue_mask.size else 0.0
        total_grid_tiles = int(keep_grid.size)

        # Only tissue tiles become work; the rest get zero records without being read.
        kept_specs: list[dict[str, Any]] = []
        for ty, row in enumerate(grid):
            for tx, spec in enumerate(row):
                if keep_grid[ty, tx]:
                    kept_specs.append(spec)
                    continue
                if self.run_stain_stage:
                    stain_records.append(make_skipped_stain_record(spec))
                if self.run_nuclei_stage:
                    nuclei_records.append(dict(add_tile_metadata({}, spec), nuclei_count=0))
        kept_tiles = len(kept_specs)
        skipped = total_grid_tiles - kept_tiles

        log(
            f"Starting tile pass for {self.slide_path.name}: "
            f"stages={','.join(self.enabled_stages)} "
            f"magnification={self.magnification} (native {native_mag:g}) "
            f"tile_size={self.tile_size} workers={self.workers}"
        )
        log(
            f"Thumbnail tissue mask ready: size={thumb_size[0]}x{thumb_size[1]} "
            f"coverage={tissue_coverage*100:.2f}% overlap_threshold={tissue_overlap_threshold:.4f}"
        )
        log(f"Tile keep grid ready: kept={kept_tiles}/{total_grid_tiles} tiles (skipped {skipped} without reading)")

        lut_started = time.monotonic()
        normalization_stats = None
        if self.run_nuclei_stage and self.nuclei_normalization == "slide":
            normalization_stats = (*self._slide_lab_stats(kept_specs), mean_ref, std_ref)
        pixel_lut = build_pixel_lut(
            ppc.Parameters(**ppc_params_dict) if self.run_stain_stage else None,
            stain_matrix if self.run_nuclei_stage and self.nuclei_normalization != "tile" else None,
            normalization_stats,
        )
        log(
            f"Pixel lookup table built in {time.monotonic() - lut_started:.1f}s "
            f"(nuclei normalization: {self.nuclei_normalization})"
        )

        approx = self.approximate_fraction is not None and kept_tiles > 0
        opts = self.approx_options
        # Stratified sampling needs all features before choosing exact tiles. With random
        # sampling the exact tiles run alongside the features (blank tiles found afterwards).
        two_phase = approx and opts["sampling"] == "stratified"
        exact_specs = kept_specs
        feature_config = None
        exact_index = np.arange(kept_tiles)
        empty = np.zeros(kept_tiles, bool)
        rng = np.random.default_rng(APPROX_SEED)
        if approx:
            if not (self.run_stain_stage and self.run_nuclei_stage):
                raise ValueError("Approximation mode needs both the stain and nuclei stages")
            approx_started = time.monotonic()
            # Feature LUT: stain classes + raw hematoxylin foreground (no normalization)
            # + dark-pixel bit (fast features).
            params = ppc.Parameters(**ppc_params_dict)
            if opts["fast_features"]:
                feature_lut = cached_lut(
                    {"kind": "pixel", "ppc": ppc_params_dict, "stain": DEFAULT_STAIN_MATRIX.tolist(),
                     "threshold": NUCLEI_FOREGROUND_THRESHOLD, "dark_bit": True},
                    lambda: build_pixel_lut(params, DEFAULT_STAIN_MATRIX, None, dark_bit=True),
                )
            elif self.nuclei_normalization == "none":
                feature_lut = pixel_lut
            else:
                feature_lut = build_pixel_lut(params, DEFAULT_STAIN_MATRIX, None)
            if self.nuclei_normalization == "tile":
                pixel_lut = feature_lut  # superset of the stain-only table; extra bits unused in tile mode
            hema_lut = None
            if opts["fast_features"]:
                hema_lut = cached_lut(
                    {"kind": "hema", "stain": DEFAULT_STAIN_MATRIX.tolist()},
                    lambda: build_hema_lut(DEFAULT_STAIN_MATRIX),
                )
            fslide = open_slide(str(self.slide_path))
            target_ds = native_mag / float(opts["feature_magnification"])
            feature_level = fslide.get_best_level_for_downsample(target_ds * 1.01)
            feature_ds = float(fslide.level_downsamples[feature_level])
            jpeg_tile = int(fslide.properties.get(f"openslide.level[{feature_level}].tile-width", 256))
            fslide.close()
            # Our tiles per stored JPEG tile along one axis at the feature level.
            block_factor = max(1, int(round(jpeg_tile * feature_ds / (self.tile_size / scale))))
            # Nuclei min size 100 px at analysis scale, scaled to the feature level.
            blob_min_size = max(1, int(round(100 * (scale * feature_ds) ** -2)))
            side = int(np.ceil(self.tile_size / scale / feature_ds))
            feature_config = {
                "level": feature_level,
                "lut": feature_lut,
                "hema_lut": hema_lut,
                "full_pixels": side * side,
                "blob_min_size": blob_min_size,
            }
            if not two_phase:
                n_exact = self._n_exact(kept_tiles)
                exact_index = np.sort(rng.choice(kept_tiles, size=n_exact, replace=False))
                exact_specs = [kept_specs[i] for i in exact_index]
            log(
                f"Approximation mode (exact: {self.approximate_fraction:g}"
                f"{' tiles' if self.approximate_fraction >= 1 else ' of tissue tiles'}): options={opts} "
                f"features at level {feature_level} (downsample {feature_ds:.2f}); "
                f"setup {time.monotonic() - approx_started:.1f}s"
            )

        reader_config = None
        if self.reader == "fast" and abs(scale - 1.0) < 1e-9:
            icc_started = time.monotonic()
            rslide = open_slide(str(self.slide_path))
            profile = rslide.properties.get("openslide.icc-size")
            icc_lut = None
            if rslide.color_profile is not None:
                import hashlib

                icc_bytes = rslide.color_profile.tobytes()
                icc_lut = cached_lut(
                    {"kind": "icc", "profile_sha1": hashlib.sha1(icc_bytes).hexdigest(), "intent": "perceptual"},
                    lambda: build_icc_lut(rslide),
                )
            rslide.close()
            reader_config = {"fast": True, "icc_lut": icc_lut}
            log(
                f"Fast reader: OpenSlide + ICC lookup (profile {'present, ' + str(profile) + ' bytes' if icc_lut is not None else 'absent'}) "
                f"ready in {time.monotonic() - icc_started:.1f}s"
            )
        elif self.reader == "fast":
            log("Fast reader needs native magnification; using large_image reader")

        usage_before = resource.getrusage(resource.RUSAGE_CHILDREN)
        processed = 0
        first_bands: int | None = None
        phase_times: dict[str, float] = {}

        import multiprocessing

        mp_context = multiprocessing.get_context(self.start_method)
        if self.start_method == "forkserver":
            # Import the heavy modules once in the server; workers fork from it.
            mp_context.set_forkserver_preload([__name__])
        with cf.ProcessPoolExecutor(
            max_workers=self.workers,
            mp_context=mp_context,
            initializer=_worker_init,
            initargs=(
                str(self.slide_path),
                float(self.magnification),
                ppc_params_dict if self.run_stain_stage else None,
                mean_ref,
                std_ref,
                stain_matrix,
                pixel_lut,
                self.nuclei_normalization,
                feature_config,
                reader_config,
            ),
        ) as executor:
            features = None
            feature_futures = []
            log("[timing] pool created")
            if approx:
                factor = block_factor if opts["fast_features"] else 1
                if opts["fast_features"] and opts["feature_reads"] == "strips":
                    groups = group_feature_items(kept_specs, blocks="strips", factor=factor)
                    per_batch = 1  # one strip per task
                else:
                    groups = group_feature_items(kept_specs, blocks=opts["fast_features"], factor=factor)
                    per_batch = max(1, APPROX_FEATURE_BATCH // (factor * factor))
                feature_futures = [
                    executor.submit(_feature_batch, groups[i : i + per_batch])
                    for i in range(0, len(groups), per_batch)
                ]
                log(f"[timing] {len(feature_futures)} feature batches submitted (workers started)")

            def collect_features() -> np.ndarray:
                feats = np.full((len(kept_specs), len(APPROX_FEATURE_NAMES)), np.nan)
                for future in feature_futures:
                    for index, vec in future.result():
                        if vec is not None:
                            feats[index] = vec
                return feats

            if two_phase:
                phase_started = time.monotonic()
                features = collect_features()
                log("[timing] features collected")
                phase_times["features_s"] = round(time.monotonic() - phase_started, 2)
                finite = np.isfinite(features).all(axis=1)
                if opts["skip_empty"]:
                    empty = finite & empty_at_low_res(np.nan_to_num(features))
                candidates = np.flatnonzero(~empty)
                n_exact = self._n_exact(len(candidates))
                if opts["sampling"] == "stratified":
                    exact_index = stratified_systematic_sample(np.nan_to_num(features), candidates, n_exact, rng)
                else:
                    exact_index = np.sort(rng.choice(candidates, size=n_exact, replace=False))
                exact_specs = [kept_specs[i] for i in exact_index]
                log(
                    f"Sampled {len(exact_specs)} exact tiles from {len(candidates)} candidates "
                    f"({int(empty.sum())} tiles empty at 10x set to zero)"
                )

            phase_started = time.monotonic()
            eb = max(1, int(opts["exact_batch"])) if approx else TILE_BATCH_SIZE
            batches = [exact_specs[i : i + eb] for i in range(0, len(exact_specs), eb)]
            n_work = len(exact_specs)
            progress_every = max(100, n_work // 20)
            next_progress = progress_every
            futures = [
                executor.submit(_process_tile_batch, batch, self.run_stain_stage, self.run_nuclei_stage)
                for batch in batches
            ]
            for future in cf.as_completed(futures):
                for tile_result in future.result():
                    processed += 1
                    coord = tile_result["coord"]
                    if first_bands is None:
                        first_bands = tile_result["bands"]
                    for stage_name, err in tile_result["errors"].items():
                        status.tile_failures[stage_name] = status.tile_failures.get(stage_name, 0) + 1
                        status.errors.setdefault(stage_name, []).append(err)
                    if self.run_stain_stage:
                        stain_records.append(tile_result["stain"] or dict(coord))
                    if self.run_nuclei_stage:
                        nuclei_records.append(tile_result["nuclei"] or dict(coord, nuclei_count=0))

                if processed >= next_progress or processed == n_work:
                    next_progress += progress_every
                    elapsed = time.monotonic() - started_at
                    rate = processed / elapsed if elapsed > 0 else 0.0
                    eta_seconds = (n_work - processed) / rate if rate > 0 else 0.0
                    pct = (processed / n_work) * 100.0 if n_work else 100.0
                    log(
                        f"Progress: {processed}/{n_work} exact tissue tiles ({pct:.1f}%) "
                        f"elapsed={elapsed/60:.1f}m eta={eta_seconds/60:.1f}m"
                    )
            if approx and not two_phase:
                features = collect_features()
                if opts["skip_empty"]:
                    finite = np.isfinite(features).all(axis=1)
                    empty = finite & empty_at_low_res(np.nan_to_num(features))
                    empty[exact_index] = False  # exact tiles keep their computed values
            phase_times["exact_s"] = round(time.monotonic() - phase_started, 2)
            log("[timing] exact tiles done")

        if approx:
            self._approximate_remaining(
                status, kept_specs, exact_index, features, empty, stain_records, nuclei_records
            )
            self.approximation_report["phase_seconds"] = phase_times

        elapsed = time.monotonic() - started_at
        usage_after = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu_user = float(usage_after.ru_utime - usage_before.ru_utime)
        cpu_sys = float(usage_after.ru_stime - usage_before.ru_stime)
        cpu_total = cpu_user + cpu_sys
        denom = elapsed * max(1, self.workers)
        efficiency = (cpu_total / denom) if denom > 0 else 0.0

        log(f"Tile pass complete: processed={processed} skipped={skipped} elapsed={elapsed/60:.1f}m")
        log(f"Tile wall time: {elapsed:.1f}s")
        log(f"Tile CPU time (children user): {cpu_user:.1f}s")
        log(f"Tile CPU time (children total): {cpu_total:.1f}s")
        log(f"Parallelism efficiency: {efficiency:.2f}")

        return stain_records, nuclei_records, first_bands or 4

    def run(self) -> SlideStatus:
        status = SlideStatus(enabled=self.enabled_stages)
        if not self.slide_path.exists():
            raise FileNotFoundError(f"Slide not found: {self.slide_path}")
        if not self.enabled_stages:
            raise ValueError("At least one stage must be enabled")

        self.output_root.mkdir(parents=True, exist_ok=True)
        clahe_meta: dict[str, Any] | None = None
        stain_meta: dict[str, Any] | None = None
        nuclei_meta: dict[str, Any] | None = None
        bands_for_meta = 3

        if self.run_clahe_stage:
            try:
                log(f"Starting CLAHE for {self.slide_path.name}")
                clahe_meta = save_clahe_output(self.slide_path, self.output_root / "clahe")
                log(f"Finished CLAHE for {self.slide_path.name}")
                status.success["clahe"] = True
            except Exception as exc:
                status.success["clahe"] = False
                status.errors.setdefault("clahe", []).append(str(exc))

        if self.run_stain_stage or self.run_nuclei_stage:
            try:
                stain_records, nuclei_records, bands = self._run_tile_pipeline(status)
                bands_for_meta = int(bands)

                if self.run_stain_stage:
                    stain_df = pd.DataFrame(stain_records)
                    if (
                        len(stain_df) > 0
                        and "NumberPositive" in stain_df.columns
                        and "NumberTotalPixels" in stain_df.columns
                    ):
                        denom = stain_df["NumberTotalPixels"].replace(0, np.nan)
                        stain_df["PercentagePositive"] = stain_df["NumberPositive"] / denom
                    stain_arrays = build_metric_arrays(
                        stain_df,
                        ["IntensitySumPositive", "PercentagePositive", "NumberPositive"],
                    )
                    stain_out = self.output_root / "stain"
                    stain_out.mkdir(parents=True, exist_ok=True)
                    save_metric_arrays(stain_arrays, stain_out)
                    stain_meta = save_stain_preview(self.slide_path, stain_arrays, stain_out)
                    status.success["stain"] = True

                if self.run_nuclei_stage:
                    density_map, _, _ = build_nuclei_density_map(nuclei_records)
                    nuclei_out = self.output_root / "nuclei"
                    nuclei_meta = save_nuclei_outputs(
                        self.slide_path,
                        density_map,
                        nuclei_out,
                        self.reference_image,
                        bands,
                        self.tile_size,
                        normalization=(
                            "none" if self.nuclei_normalization == "none" else f"reinhard-{self.nuclei_normalization}"
                        ),
                    )
                    status.success["nuclei"] = True
            except Exception as exc:
                if self.run_stain_stage:
                    status.success.setdefault("stain", False)
                    status.errors.setdefault("stain", []).append(str(exc))
                if self.run_nuclei_stage:
                    status.success.setdefault("nuclei", False)
                    status.errors.setdefault("nuclei", []).append(str(exc))

        if self.approximation_report is not None:
            with open(self.output_root / "approximation.json", "w") as f:
                json.dump(self.approximation_report, f, indent=2)
            np.save(self.output_root / "approximation_exact_tiles.npy", self._approximation_exact_grid)
            np.savez_compressed(self.output_root / "approximation_tiles.npz", **self._approximation_tiles)

        if self.run_clahe_stage or self.run_stain_stage or self.run_nuclei_stage:
            try:
                write_sample_metadata(
                    self.output_root,
                    self.slide_path,
                    self.tile_size,
                    bands_for_meta,
                    clahe_meta,
                    stain_meta,
                    nuclei_meta,
                )
            except Exception as exc:
                status.errors.setdefault("meta", []).append(str(exc))

        return status


def find_wsi_files(images_dir: str | Path) -> list[Path]:
    images_path = Path(images_dir).resolve()
    matches: set[Path] = set()
    for ext in WSI_EXTS:
        matches.update(images_path.glob(f"*{ext}"))
        matches.update(images_path.glob(f"*{ext.upper()}"))
    return sorted(matches)
