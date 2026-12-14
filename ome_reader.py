"""OME-TIFF slides (e.g. Olympus VS200 exports, pyramid in SubIFDs) behind the OpenSlide interface the pipeline uses.

OpenSlide's generic-tiff driver sees only level 0 of these files. OmeSlide reads the full pyramid with tifffile
and presents level 0 resampled to TARGET_MPP (0.25 um/px, the pixel size of our 40x Aperio scans), so tiles of
512 px cover the same tissue area as on the SVS slides and the pipeline's thresholds and sizes stay valid.
Lower levels are the file's own pyramid levels (no resampling), with downsamples relative to the resampled level 0.

open_slide(path) returns an OmeSlide for *.ome.tif(f) and an openslide.OpenSlide otherwise.
"""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
import openslide
import tifffile
import zarr
from PIL import Image

TARGET_MPP = 0.25  # um per pixel of the presented level 0 (Aperio 40x)
TARGET_MAGNIFICATION = 40
THUMBNAIL_MAX = 1024  # longest side of the "thumbnail" associated image (Aperio thumbnails are ~1 k px)


def is_ome(path: str | Path) -> bool:
    name = str(path).lower()
    return name.endswith(".ome.tif") or name.endswith(".ome.tiff")


def open_slide(path: str | Path):
    return OmeSlide(path) if is_ome(path) else openslide.OpenSlide(str(path))


class OmeSlide:
    """Subset of openslide.OpenSlide used by the pipeline: dimensions, levels, properties, read_region,
    get_best_level_for_downsample, associated_images['thumbnail'], get_thumbnail, color_profile, close."""

    def __init__(self, path: str | Path, target_mpp: float = TARGET_MPP) -> None:
        self.path = str(path)
        self._tif = tifffile.TiffFile(self.path)
        series = self._tif.series[0]
        if series.axes != "YXS":
            raise ValueError(f"{self.path}: expected YXS RGB series, got {series.axes}")
        self._levels = [zarr.open(series.aszarr(level=k), mode="r") for k in range(len(series.levels))]
        h0, w0 = self._levels[0].shape[:2]
        mpp = self._native_mpp(self._tif.ome_metadata or "")
        self.native_mpp = mpp
        self.scale = target_mpp / mpp  # native level-0 pixels per presented level-0 pixel
        self._native_ds = [w0 / lv.shape[1] for lv in self._levels]
        self.dimensions = (int(round(w0 / self.scale)), int(round(h0 / self.scale)))
        self.level_downsamples = tuple([1.0] + [d / self.scale for d in self._native_ds[1:]])
        self.level_dimensions = tuple(
            [self.dimensions] + [(int(lv.shape[1]), int(lv.shape[0])) for lv in self._levels[1:]]
        )
        self.level_count = len(self._levels)
        tw = series.levels[0].pages[0].tilewidth or 512
        self.properties = {
            openslide.PROPERTY_NAME_OBJECTIVE_POWER: str(TARGET_MAGNIFICATION),
            openslide.PROPERTY_NAME_MPP_X: str(target_mpp),
            openslide.PROPERTY_NAME_MPP_Y: str(target_mpp),
            openslide.PROPERTY_NAME_VENDOR: "ome-tiff (resampled by histoprocessor.ome_reader)",
            "ome_reader.native-mpp": str(mpp),
            "ome_reader.scale": str(self.scale),
            **{f"openslide.level[{k}].tile-width": str(tw) for k in range(self.level_count)},
        }
        self.color_profile = None
        self._thumb: Image.Image | None = None

    @staticmethod
    def _native_mpp(xml: str) -> float:
        m = re.search(r'PhysicalSizeX="([0-9.eE+-]+)"', xml)
        if not m:
            raise ValueError("OME metadata has no PhysicalSizeX")
        unit = re.search(r'PhysicalSizeXUnit="([^"]+)"', xml)
        if unit and unit.group(1) not in ("µm", "um", "µm"):
            raise ValueError(f"Unexpected PhysicalSizeXUnit {unit.group(1)}")
        return float(m.group(1))

    # --- reading
    def _read_native(self, k: int, x: int, y: int, w: int, h: int) -> np.ndarray:
        """RGB block from native level k; out-of-slide pixels are white."""
        lv = self._levels[k]
        H, W = lv.shape[:2]
        out = np.full((h, w, 3), 255, np.uint8)
        x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        if x1 > x0 and y1 > y0:
            out[y0 - y : y1 - y, x0 - x : x1 - x] = lv[y0:y1, x0:x1]
        return out

    def read_region(self, location: tuple[int, int], level: int, size: tuple[int, int]) -> Image.Image:
        """Like OpenSlide: location in presented level-0 pixels, size in pixels of `level`; returns RGBA."""
        lx, ly = location
        w, h = int(size[0]), int(size[1])
        if level == 0:
            s = self.scale
            nx, ny = int(np.floor(lx * s)), int(np.floor(ly * s))
            nw = int(np.ceil((lx + w) * s)) - nx
            nh = int(np.ceil((ly + h) * s)) - ny
            rgb = cv2.resize(self._read_native(0, nx, ny, nw, nh), (w, h), interpolation=cv2.INTER_AREA)
        else:
            d = self._native_ds[level]
            rgb = self._read_native(level, int(round(lx * self.scale / d)), int(round(ly * self.scale / d)), w, h)
        rgba = np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])
        return Image.fromarray(rgba, "RGBA")

    def get_best_level_for_downsample(self, downsample: float) -> int:
        best = 0
        for k, d in enumerate(self.level_downsamples):
            if d <= downsample:
                best = k
        return best

    @property
    def associated_images(self) -> dict[str, Image.Image]:
        if self._thumb is None:
            # smallest pyramid level at least THUMBNAIL_MAX on its longest side, then shrink
            k = max([i for i, lv in enumerate(self._levels) if max(lv.shape[:2]) >= THUMBNAIL_MAX] or [0])
            im = Image.fromarray(np.asarray(self._levels[k][:]))
            im.thumbnail((THUMBNAIL_MAX, THUMBNAIL_MAX), Image.Resampling.LANCZOS)
            self._thumb = im
        return {"thumbnail": self._thumb}

    def get_thumbnail(self, size: tuple[int, int]) -> Image.Image:
        im = self.associated_images["thumbnail"].copy()
        im.thumbnail(size, Image.Resampling.LANCZOS)
        return im

    def close(self) -> None:
        self._tif.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()
