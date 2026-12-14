"""Count compact DAB objects (pTDP43 inclusions) per slide, with marker ink and pigment/blood excluded.

Separate from pipeline.py on purpose: the AT8 / 4G8 pipeline is unchanged. This reads the slide's ~10x level
at full 40x resolution (TARGET_UM_PX), skipping blocks with no dark-brown pixel early.

Per 1024 px block inside the tissue mask:
  ink      : bright, saturated red/orange areas (marker pen) >= INK_MIN_UM2, dilated; nothing is counted there
  objects  : DAB OD >= SEED_OD cores grown to DAB >= GROW_OD; kept if
             area AREA_UM2 (about 3-16 um across), contrast to local background >= CONTRAST,
             solidity >= SOLIDITY, mean saturation >= MIN_SAT (brown, not grey/black pigment)
  clusters : 256 um windows with > CLUSTER_N objects (blood, pigment, debris, or very dense pathology)
             are reported separately (n_objects_in_clusters) and left out of n_objects

Usage: python -m histoprocessor.ptdp43_objects SLIDE_OR_FOLDER OUT_DIR [--workers 4] [--gallery 40]
Writes OUT_DIR/objects_summary.csv, OUT_DIR/<slide>/objects.csv and (with --gallery) OUT_DIR/<slide>/gallery.jpg.
"""
from __future__ import annotations

import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import openslide

H = np.array([0.65, 0.70, 0.29]); D = np.array([0.27, 0.57, 0.78])   # same stain vectors as histoprocessor


def _inv():
    h, d = H / np.linalg.norm(H), D / np.linalg.norm(D)
    r = np.cross(h, d); r /= np.linalg.norm(r)
    return np.linalg.inv(np.stack([h, d, r])).astype(np.float32)


INV = _inv()
SEED_OD, GROW_OD = 0.45, 0.30
AREA_UM2 = (8.0, 200.0)
CONTRAST = 0.25
SOLIDITY = 0.6
MIN_SAT = 0.22
INK_MIN_UM2 = 2000.0
CLUSTER_UM, CLUSTER_N = 256.0, 15
BLOCK = 1024
TARGET_UM_PX = 0.25         # 40x: needed; at 10x small sparse inclusions blur away (pilot: 10x vs 40x object F1 0.63)
PROCESS_SCALE = 1.0        # 0.5 = read 40x, detect at 20x (the slides have no 20x level)
BG_UM = 10.7                # local-background median window
INK_GROW_UM = 10.7          # margin added around marker ink
SCREEN_OD = None            # e.g. 0.30: first read the ~1 um/px level and run the counter only on cells whose max DAB
SCREEN_CELL = 512           # >= SCREEN_OD (level-0 px per cell, ~134 um). Pilot (10 slides, results/18): 0.30 keeps
SCREEN_PAD = 64             # ~5% of tissue and 2325 of 2327 full-run objects. PAD = context read around each cell.
# Blood-context filter (results/20). Off by default (None). Rule F: MIN_SAT 0, BLOOD_TAN_MAX 0.02, RIM_RB_MIN 5.
#   tan_frac: fraction of 'tan' pixels (DAB OD 0.08-0.30, haematoxylin OD < 0.15) in a BLOOD_WIN_UM window around the
#             object, objects (DAB >= GROW_OD, dilated 3 px) excluded -> red cells / blood / pigment haze around it
#   rim_rb:   mean R - mean B of the object + 2 px ring, pixels with total OD 0.15-1.0 only (unsaturated: colour still
#             measurable on near-black inclusions); NaN if < 5 such pixels (then the rim test is not applied)
BLOOD_TAN_MAX = None
RIM_RB_MIN = None
BLOOD_WIN_UM = 67.0


def _odd(n):
    n = max(3, int(round(n)))
    return n if n % 2 else n + 1


OD_LUT = -np.log10((np.arange(256, dtype=np.float32) + 1.0) / 256.0)
DAB_W = INV[:, 1].astype(np.float32)          # DAB = OD_r*w0 + OD_g*w1 + OD_b*w2 (no BLAS threads)


H_W = INV[:, 0].astype(np.float32)
R_W = INV[:, 2].astype(np.float32)


def od_channel(rgb, w):
    return OD_LUT[rgb[..., 0]] * w[0] + OD_LUT[rgb[..., 1]] * w[1] + OD_LUT[rgb[..., 2]] * w[2]


def dab(rgb):
    return (OD_LUT[rgb[..., 0]] * DAB_W[0] + OD_LUT[rgb[..., 1]] * DAB_W[1] + OD_LUT[rgb[..., 2]] * DAB_W[2])


def tissue_mask(slide):
    """Thumbnail tissue mask: (mask dilated for reading, undilated mask for the tissue area, thumbnail)."""
    th = np.array(slide.associated_images.get("thumbnail") or slide.get_thumbnail((2048, 2048)).convert("RGB"))[..., :3]
    g = cv2.cvtColor(th, cv2.COLOR_RGB2GRAY)
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.dilate(m, np.ones((15, 15), np.uint8)) > 0, m > 0, th


def ink_mask(rgb, um_px):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1] / 255.0, hsv[..., 2] / 255.0
    m = ((s > 0.30) & (v > 0.75) & ((h < 20) | (h > 160))).astype(np.uint8)
    if m.sum() * um_px ** 2 < INK_MIN_UM2:     # not enough ink-coloured pixels for one ink patch
        return np.zeros(m.shape, bool)
    k = _odd(1.3 / um_px)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros(n, bool); keep[1:] = st[1:, 4] * um_px ** 2 >= INK_MIN_UM2
    m = keep[lab].astype(np.uint8)
    g = _odd(INK_GROW_UM / um_px)
    return cv2.dilate(m, np.ones((g, g), np.uint8)) > 0 if m.any() else m > 0


def objects_in_block(rgb, um_px):
    d = dab(rgb)
    if not (d >= SEED_OD).any():                # most blocks: no dark-brown pixel, nothing to do
        return []
    bg = cv2.medianBlur(np.clip(d * 100, 0, 255).astype(np.uint8), _odd(BG_UM / um_px)).astype(np.float32) / 100
    grow = (d >= GROW_OD).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(grow, 8)
    if n <= 1:
        return []
    seeds = np.zeros(n, bool); seeds[np.unique(lab[d >= SEED_OD])] = True; seeds[0] = False
    a_um = st[:, 4] * um_px ** 2
    cand = np.nonzero(seeds & (a_um >= AREA_UM2[0]) & (a_um <= AREA_UM2[1]))[0]
    if not len(cand):
        return []
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[..., 1].astype(np.float32) / 255
    # blood context: integral images of tan pixels and of valid (non-object) pixels
    hh = od_channel(rgb, H_W)
    objm = cv2.dilate(grow, np.ones((7, 7), np.uint8)).astype(bool)
    tan = ((d >= 0.08) & (d < 0.30) & (hh < 0.15) & ~objm).astype(np.float64)
    it_tan, it_val = cv2.integral(tan), cv2.integral((~objm).astype(np.float64))
    half = int(round(BLOOD_WIN_UM / 2 / um_px))
    totod = OD_LUT[rgb].sum(-1)
    H_, W_ = d.shape
    out = []
    for i in cand:
        x, y, w, h = st[i, :4]
        sub = lab[y:y + h, x:x + w] == i
        dd = d[y:y + h, x:x + w][sub]
        md = float(dd.mean()); mb = float(bg[y:y + h, x:x + w][sub].mean()); mx = float(np.percentile(dd, 90))
        if md - mb < CONTRAST:
            continue
        cnt, _ = cv2.findContours(sub.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = cv2.contourArea(cv2.convexHull(max(cnt, key=cv2.contourArea)))
        solidity = st[i, 4] / max(hull, 1.0)
        ms = float(sat[y:y + h, x:x + w][sub].mean())
        if solidity < SOLIDITY or ms < MIN_SAT:
            continue
        cx_, cy_ = int(cen[i, 0]), int(cen[i, 1])
        x0_, y0_, x1_, y1_ = max(0, cx_ - half), max(0, cy_ - half), min(W_, cx_ + half), min(H_, cy_ + half)
        nval = it_val[y1_, x1_] - it_val[y0_, x1_] - it_val[y1_, x0_] + it_val[y0_, x0_]
        tan_frac = float((it_tan[y1_, x1_] - it_tan[y0_, x1_] - it_tan[y1_, x0_] + it_tan[y0_, x0_]) / max(nval, 1.0))
        if BLOOD_TAN_MAX is not None and tan_frac >= BLOOD_TAN_MAX:
            continue
        rx0, ry0 = max(0, x - 2), max(0, y - 2); rx1, ry1 = min(W_, x + w + 2), min(H_, y + h + 2)
        ring = cv2.dilate((lab[ry0:ry1, rx0:rx1] == i).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        tt = totod[ry0:ry1, rx0:rx1]
        rp = rgb[ry0:ry1, rx0:rx1][ring & (tt > 0.15) & (tt < 1.0)].astype(np.float32)
        rim_rb = float(rp[:, 0].mean() - rp[:, 2].mean()) if len(rp) >= 5 else float("nan")
        if RIM_RB_MIN is not None and rim_rb == rim_rb and rim_rb < RIM_RB_MIN:
            continue
        (rw, rh) = cv2.minAreaRect(max(cnt, key=cv2.contourArea))[1]
        elong = float(max(rw, rh) / max(min(rw, rh), 1.0))
        hue = float(hsv[..., 0][y:y + h, x:x + w][sub].mean())        # OpenCV hue 0-180 (DAB brown ~10-20)
        dcv = float(dd.std() / max(md, 1e-6))                          # granularity: DAB variation inside the object
        px = rgb[y:y + h, x:x + w][sub]
        hod = float(od_channel(px, H_W).mean()); rod = float(od_channel(px, R_W).mean())
        out.append((float(cen[i, 0]), float(cen[i, 1]), float(a_um[i]), md, md - mb, float(solidity), ms, mx, elong, hue, dcv, hod, rod,
                    tan_frac, rim_rb))
    return out


def screen_cells(s, cell=None, tissue=None):
    """Max DAB OD per level-0 cell, read at the level nearest 1 um/px, in strips of 8 cell rows.
    With tissue (thumbnail mask), only the column runs of each strip that contain tissue are read (glass skipped)."""
    cell = cell or SCREEN_CELL
    mpp0 = float(s.properties.get("openslide.mpp-x", 0.25))
    lev = int(np.argmin([abs(np.log(mpp0 * d / 1.0)) for d in s.level_downsamples]))
    ds = s.level_downsamples[lev]; w, h = s.level_dimensions[lev]
    c = int(round(cell / ds)); ny, nx = h // c, w // c
    tis = (np.ones((ny, nx), bool) if tissue is None else
           cv2.resize(tissue.astype(np.uint8), (nx, ny), interpolation=cv2.INTER_NEAREST) > 0)
    out = np.zeros((ny, nx), np.float32)
    for r0 in range(0, ny, 8):
        r1 = min(ny, r0 + 8)
        cols = np.nonzero(tis[r0:r1].any(0))[0]
        if not len(cols):
            continue
        for run in np.split(cols, np.nonzero(np.diff(cols) > 1)[0] + 1):
            a, b = int(run[0]), int(run[-1]) + 1
            rgb = np.asarray(s.read_region((int(round(a * c * ds)), int(round(r0 * c * ds))), lev,
                                           ((b - a) * c, (r1 - r0) * c)).convert("RGB"))
            out[r0:r1, a:b] = dab(rgb).reshape(r1 - r0, c, b - a, c).max(axis=(1, 3))
    return out


def process_slide_screened(path, out_dir, gallery=0):
    """As process_slide, but only on SCREEN_OD cells; objects are kept if their centre lies in the cell core."""
    t0 = time.time(); path = Path(path); od = Path(out_dir) / path.stem; od.mkdir(parents=True, exist_ok=True)
    s = openslide.OpenSlide(str(path))
    mpp0 = float(s.properties.get("openslide.mpp-x", 0.25))
    lvl = int(np.argmin([abs(np.log(mpp0 * d / TARGET_UM_PX)) for d in s.level_downsamples]))
    assert s.level_downsamples[lvl] < 1.01, "screened mode reads level 0"
    um_px = mpp0
    tm, tm_area, _ = tissue_mask(s)
    thumb_um = mpp0 * s.level_dimensions[0][0] / tm.shape[1]
    cm = screen_cells(s, tissue=tm); t_screen = time.time() - t0
    ny, nx = cm.shape
    tis = cv2.resize(tm.astype(np.uint8), (nx, ny), interpolation=cv2.INTER_NEAREST) > 0
    keep = (cm >= SCREEN_OD) & tis
    W, Hh = s.level_dimensions[0]
    C, P = SCREEN_CELL, SCREEN_PAD
    up = um_px / PROCESS_SCALE
    objs, ink_px = [], 0
    for cy, cx in zip(*np.nonzero(keep)):
        x0, y0 = cx * C - P, cy * C - P
        rx0, ry0 = max(0, x0), max(0, y0)
        rx1, ry1 = min(W, cx * C + C + P), min(Hh, cy * C + C + P)
        rgb = np.array(s.read_region((rx0, ry0), 0, (rx1 - rx0, ry1 - ry0)).convert("RGB"))
        if PROCESS_SCALE != 1.0:
            rgb = cv2.resize(rgb, None, fx=PROCESS_SCALE, fy=PROCESS_SCALE, interpolation=cv2.INTER_AREA)
        ink = ink_mask(rgb, up)
        oxo, oyo = int((cx * C - rx0) * PROCESS_SCALE), int((cy * C - ry0) * PROCESS_SCALE)
        ink_px += int(ink[oyo:oyo + int(C * PROCESS_SCALE), oxo:oxo + int(C * PROCESS_SCALE)].sum()) / PROCESS_SCALE ** 2
        for (bx, by, *f) in objects_in_block(rgb, up):
            gx, gy = rx0 + bx / PROCESS_SCALE, ry0 + by / PROCESS_SCALE
            if not (cx * C <= gx < cx * C + C and cy * C <= gy < cy * C + C) or ink[int(by), int(bx)]:
                continue
            objs.append((gx, gy, *f))
    rows = _object_rows(objs, um_px)
    _write_objects(od, rows)
    ink_mm2 = ink_px * um_px ** 2 / 1e6
    tissue_mm2 = max(float(tm_area.sum()) * thumb_um ** 2 / 1e6 - ink_mm2, 0.0)
    n_obj = sum(1 for r in rows if not r["in_cluster"])
    summ = {"slide": path.stem, "tissue_mm2": round(tissue_mm2, 2), "ink_mm2": round(ink_mm2, 3),
            "n_objects": n_obj, "n_objects_in_clusters": len(rows) - n_obj,
            "objects_per_mm2": round(n_obj / tissue_mm2, 4) if tissue_mm2 else 0.0, **_label_counts(rows),
            "seconds": round(time.time() - t0, 1), "um_px": round(up, 3), "screen_seconds": round(t_screen, 1),
            "cells_kept_frac": round(float(keep.sum() / max(tis.sum(), 1)), 4)}
    np.savez_compressed(od / "screen.npz", dabmax=cm, tissue=tis, keep=keep)
    if gallery:
        make_gallery(s, rows, od / "gallery.jpg", gallery)
    return summ


# Object labels (all objects are counted; labels can be redrawn later from objects.csv with label_objects()).
NEURITE_ELONG = 3.5          # length/width of the min-area rectangle
GRANULAR_DAB = 0.41          # faint (pilot: lowest 20% of mean DAB) ...
GRANULAR_SOLIDITY = 0.85     # ... and irregular -> granular / pre-inclusion-like
LABELS = ("inclusion", "neurite", "granular")


def label_object(r):
    if r["elongation"] >= NEURITE_ELONG:
        return "neurite"
    if r["dab"] <= GRANULAR_DAB and r["solidity"] < GRANULAR_SOLIDITY:
        return "granular"
    return "inclusion"


def label_objects(df):
    """Relabel an objects.csv DataFrame (e.g. after changing the thresholds above)."""
    return df.apply(lambda r: label_object(r), axis=1)


def _label_counts(rows):
    return {f"n_{k}": sum(1 for r in rows if not r["in_cluster"] and r["label"] == k) for k in LABELS}


def _object_rows(objs, um_px_level0):
    from collections import Counter
    win = CLUSTER_UM / um_px_level0
    keys = [(int(o[0] // win), int(o[1] // win)) for o in objs]
    cnt = Counter(keys)
    rows = [{"x0": round(o[0]), "y0": round(o[1]), "area_um2": round(o[2], 1), "dab": round(o[3], 3), "contrast": round(o[4], 3),
             "solidity": round(o[5], 2), "saturation": round(o[6], 2), "dab_p90": round(o[7], 3), "in_cluster": int(cnt[k] > CLUSTER_N),
             "elongation": round(o[8], 2), "hue": round(o[9], 1), "dab_cv": round(o[10], 3),
             "h_od": round(o[11], 3), "resid_od": round(o[12], 3), "tan_frac": round(o[13], 4), "rim_rb": round(o[14], 1)}
            for o, k in zip(objs, keys)]
    for r in rows:
        r["label"] = label_object(r)
    return rows


def _write_objects(od, rows):
    with open(od / "objects.csv", "w", newline="") as fh:
        wtr = csv.DictWriter(fh, ["x0", "y0", "area_um2", "dab", "contrast", "solidity", "saturation", "dab_p90", "in_cluster",
                                  "elongation", "hue", "dab_cv", "h_od", "resid_od", "tan_frac", "rim_rb", "label"])
        wtr.writeheader(); wtr.writerows(rows)


def process_slide(path, out_dir, gallery=0):
    if SCREEN_OD is not None:
        return process_slide_screened(path, out_dir, gallery)
    t0 = time.time(); path = Path(path); od = Path(out_dir) / path.stem; od.mkdir(parents=True, exist_ok=True)
    s = openslide.OpenSlide(str(path))
    mpp0 = float(s.properties.get("openslide.mpp-x", 0.25))
    lvl = int(np.argmin([abs(np.log(mpp0 * d / TARGET_UM_PX)) for d in s.level_downsamples]))
    ds = s.level_downsamples[lvl]; um_px = mpp0 * ds
    W, Hh = s.level_dimensions[lvl]
    tm, tm_area, thumb = tissue_mask(s)
    thumb_um = mpp0 * s.level_dimensions[0][0] / tm.shape[1]
    sy, sx = tm.shape[0] / Hh, tm.shape[1] / W
    objs, tissue_px, ink_px = [], 0, 0
    for by in range(0, Hh, BLOCK):
        for bx in range(0, W, BLOCK):
            ty0, ty1 = int(by * sy), max(int((by + BLOCK) * sy), int(by * sy) + 1)
            tx0, tx1 = int(bx * sx), max(int((bx + BLOCK) * sx), int(bx * sx) + 1)
            if not tm[ty0:ty1, tx0:tx1].any():
                continue
            w, h = min(BLOCK, W - bx), min(BLOCK, Hh - by)
            rgb = np.array(s.read_region((int(bx * ds), int(by * ds)), lvl, (w, h)).convert("RGB"))
            if PROCESS_SCALE != 1.0:
                rgb = cv2.resize(rgb, None, fx=PROCESS_SCALE, fy=PROCESS_SCALE, interpolation=cv2.INTER_AREA)
            up = um_px / PROCESS_SCALE              # um per processed pixel
            ink = ink_mask(rgb, up)
            ink_px += int(ink.sum()) / PROCESS_SCALE ** 2
            for (cx, cy, *f) in objects_in_block(rgb, up):
                if ink[int(cy), int(cx)]:
                    continue
                objs.append(((bx + cx / PROCESS_SCALE) * ds, (by + cy / PROCESS_SCALE) * ds, *f))
    rows = _object_rows(objs, um_px / ds)   # clusters: many objects within one window -> not sparse inclusions
    _write_objects(od, rows)
    ink_mm2 = ink_px * um_px ** 2 / 1e6
    tissue_mm2 = max(float(tm_area.sum()) * thumb_um ** 2 / 1e6 - ink_mm2, 0.0)   # thumbnail tissue minus marker ink
    n_obj = sum(1 for r in rows if not r["in_cluster"])
    summ = {"slide": path.stem, "tissue_mm2": round(tissue_mm2, 2), "ink_mm2": round(ink_mm2, 3),
            "n_objects": n_obj, "n_objects_in_clusters": len(rows) - n_obj,
            "objects_per_mm2": round(n_obj / tissue_mm2, 4) if tissue_mm2 else 0.0, **_label_counts(rows),
            "seconds": round(time.time() - t0, 1)}
    summ["um_px"] = round(um_px / PROCESS_SCALE, 3)
    if gallery:
        make_gallery(s, rows, od / "gallery.jpg", gallery)
    return summ


def make_gallery(s, rows, out, n):
    from PIL import Image, ImageDraw
    good = sorted((r for r in rows if not r["in_cluster"]), key=lambda r: -r["contrast"])
    rng = np.random.default_rng(0)
    pick = good[: n // 2] + ([good[i] for i in rng.choice(len(good), min(n // 2, len(good)), replace=False)] if good else [])
    clus = [r for r in rows if r["in_cluster"]][:8]
    items = [(r, "top" if i < n // 2 else "random") for i, r in enumerate(pick)] + [(r, "cluster") for r in clus]
    cols = 8; S = 160
    sheet = Image.new("RGB", (cols * S, max(1, -(-len(items) // cols)) * S), "white"); d = ImageDraw.Draw(sheet)
    for j, (r, tag) in enumerate(items):
        t = s.read_region((r["x0"] - 80, r["y0"] - 80), 0, (160, 160)).convert("RGB")   # 42 um at 40x
        x, y = (j % cols) * S, (j // cols) * S
        sheet.paste(t, (x, y)); d.rectangle([x + 70, y + 70, x + 90, y + 90], outline=(0, 120, 255))
        d.text((x + 3, y + 3), f"{tag} {r['area_um2']:.0f}um2 c{r['contrast']:.2f}", fill="black")
    sheet.save(out, quality=88)


def _init_worker():
    cv2.setNumThreads(1)                      # several slides run in parallel: one thread each, no oversubscription


def _set_params(params):
    for k, v in (params or {}).items():
        assert k in globals(), k
        globals()[k] = tuple(v) if isinstance(v, list) else v


def _job(a):
    *args, params = a
    _set_params(params)                       # workers start fresh (spawn): apply overrides here too
    return process_slide(*args)


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    src, out = Path(a[0]), Path(a[1])
    workers = int(a[a.index("--workers") + 1]) if "--workers" in a else 4
    gallery = int(a[a.index("--gallery") + 1]) if "--gallery" in a else 0
    import json
    params = json.loads(a[a.index("--params") + 1]) if "--params" in a else {}
    _set_params(params)
    slides = sorted(src.glob("*.svs")) if src.is_dir() else [src]
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(p, out, gallery, params) for p in slides]
    if params:
        (out / "params.json").write_text(json.dumps(params, indent=1))
    rows = []
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with ProcessPoolExecutor(workers, initializer=_init_worker) as ex:
        for r in ex.map(_job, jobs):
            rows.append(r); print(r, flush=True)
    with open(out / "objects_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
