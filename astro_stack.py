#!/usr/bin/env python3
"""
Astrophotography FITS Stacking & Post-Processing Pipeline
---------------------------------------------------------
Designed for windy-night OSC (One-Shot Color) FITS datasets:
  1. Star-shape quality analysis & wind-trail / vibration rejection
     (measures per-frame star count, median elongation, and median FWHM)
  2. Geometric-triangle (asterism) star matching + RANSAC sub-pixel registration
  3. Memory-efficient disk-backed memmap + strip-wise background-normalized
     quality-weighted iterative Kappa-Sigma clipped stacking
  4. Deep-sky post-processing:
     - Automatic Background Extraction (2D polynomial gradient removal)
     - Background neutralization & star-based white balance
     - SCNR (green noise reduction)
     - Color-preserving Arcsinh + MTF non-linear stretching
     - Gentle chroma/shadow denoising, subtle local contrast, and saturation boost

Usage:
  python3 astro_stack.py                         # Process all target folders in CWD
  python3 astro_stack.py --target "M 37" "M 42"  # Process specific target(s)
  python3 astro_stack.py --reprocess-only        # Re-run post-processing on saved linear FITS
"""

import argparse
import csv
import glob
import math
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree


# =============================================================================
# 1. Pure-NumPy FITS Reader & Writer (Zero external astronomy dependencies)
# =============================================================================

def read_fits(path: str) -> Tuple[np.ndarray, Dict[str, str]]:
    """Read a standard 2D or 3D uncompressed FITS file into float32 numpy array + header dict."""
    with open(path, "rb") as f:
        hdr_chunks = []
        while True:
            block = f.read(2880)
            if not block:
                break
            hdr_chunks.append(block)
            found_end = False
            for i in range(0, len(block), 80):
                if block[i : i + 80].startswith(b"END     ") or block[i : i + 80].strip() == b"END":
                    found_end = True
                    break
            if found_end:
                break

        hdr_str = b"".join(hdr_chunks).decode("ascii", errors="ignore")
        hdr: Dict[str, str] = {}
        for i in range(0, len(hdr_str), 80):
            card = hdr_str[i : i + 80]
            if card.startswith("END"):
                break
            if "=" in card[:10]:
                k, v = card.split("=", 1)
                k = k.strip()
                # Strip inline comment (careful with quoted strings)
                v = v.strip()
                if v.startswith("'"):
                    end_q = v.find("'", 1)
                    val = v[1:end_q].strip() if end_q != -1 else v.strip("'")
                else:
                    val = v.split("/", 1)[0].strip()
                hdr[k] = val

        bitpix = int(hdr["BITPIX"])
        naxis = int(hdr["NAXIS"])
        dims = [int(hdr[f"NAXIS{i}"]) for i in range(1, naxis + 1)]
        count = int(np.prod(dims))
        bzero = float(hdr.get("BZERO", 0.0))
        bscale = float(hdr.get("BSCALE", 1.0))

        dtype_map = {
            8: ">u1",
            16: ">i2",
            32: ">i4",
            -32: ">f4",
            -64: ">f8",
        }
        if bitpix not in dtype_map:
            raise ValueError(f"Unsupported BITPIX={bitpix} in {path}")

        raw = np.fromfile(f, dtype=dtype_map[bitpix], count=count)
        # FITS stores axes in Fortran order (NAXIS1 fastest), so reshape in reverse
        shape = tuple(reversed(dims))
        arr = raw.reshape(shape).astype(np.float32)
        if bscale != 1.0 or bzero != 0.0:
            arr = arr * np.float32(bscale) + np.float32(bzero)
        return arr, hdr


def write_fits_rgb(path: str, rgb_float32: np.ndarray, meta: Optional[Dict[str, object]] = None) -> None:
    """Write an HxWx3 float32 RGB image as a standard 3D FITS (3 x H x W, BITPIX=-32)."""
    h, w, c = rgb_float32.shape
    assert c == 3, "Expected HxWx3 RGB array"
    # Convert HxWx3 -> 3xHxW big-endian float32
    cube = np.transpose(rgb_float32, (2, 0, 1)).astype(">f4")

    cards = [
        ("SIMPLE", True, "Standard FITS format"),
        ("BITPIX", -32, "32-bit IEEE floating point"),
        ("NAXIS", 3, "Number of data axes"),
        ("NAXIS1", w, "Image width"),
        ("NAXIS2", h, "Image height"),
        ("NAXIS3", 3, "RGB color channels"),
        ("EXTEND", True, "FITS dataset may contain extensions"),
        ("CREATOR", "astro_stack.py", "Stacking pipeline"),
    ]
    if meta:
        for k, v in meta.items():
            cards.append((k[:8].upper(), v, ""))

    def fmt_card(key: str, val: object, comment: str) -> bytes:
        key_s = f"{key:<8s}= "
        if isinstance(val, bool):
            val_s = f"{'T' if val else 'F':>20s}"
        elif isinstance(val, int):
            val_s = f"{val:>20d}"
        elif isinstance(val, float):
            val_s = f"{val:>20.6f}"
        else:
            s = str(val).replace("'", "''")[:60]
            val_s = f"'{s:<8s}'"
        line = f"{key_s}{val_s}"
        if comment:
            line += f" / {comment}"
        return line[:80].ljust(80).encode("ascii", errors="ignore")

    hdr_bytes = b"".join(fmt_card(k, v, cmt) for k, v, cmt in cards)
    hdr_bytes += b"END".ljust(80)
    pad = (2880 - (len(hdr_bytes) % 2880)) % 2880
    hdr_bytes += b" " * pad

    data_bytes = cube.tobytes()
    data_pad = (2880 - (len(data_bytes) % 2880)) % 2880

    with open(path, "wb") as f:
        f.write(hdr_bytes)
        f.write(data_bytes)
        if data_pad:
            f.write(b"\x00" * data_pad)


def debayer_raw(raw_float: np.ndarray, bayer_pattern: str = "RGGB") -> np.ndarray:
    """Debayer a 2D raw Bayer image (0..65535 float32) into HxWx3 float32 RGB."""
    pat = bayer_pattern.strip().upper()
    # OpenCV's Bayer naming is inverted relative to FITS top-down RGGB convention
    # Verified empirically: FITS RGGB -> cv2.COLOR_BAYER_BG2RGB gives [R, G, B]
    code_map = {
        "RGGB": cv2.COLOR_BAYER_BG2RGB,
        "BGGR": cv2.COLOR_BAYER_RG2RGB,
        "GRBG": cv2.COLOR_BAYER_GB2RGB,
        "GBRG": cv2.COLOR_BAYER_GR2RGB,
    }
    code = code_map.get(pat, cv2.COLOR_BAYER_BG2RGB)
    raw_u16 = np.clip(np.rint(raw_float), 0, 65535).astype(np.uint16)
    rgb_u16 = cv2.cvtColor(raw_u16, code)
    return rgb_u16.astype(np.float32)


# =============================================================================
# 2. Frame Quality Analysis & Wind-Trail Rejection
# =============================================================================

@dataclass
class FrameInfo:
    path: str
    filename: str
    exposure: float
    bayer: str
    n_stars: int
    med_elong: float
    med_fwhm: float
    sky_bg: float
    sky_sigma: float
    score: float
    stars_xy: np.ndarray  # (K, 3) array of [x_full, y_full, flux] for registration
    accepted: bool = False
    reject_reason: str = ""
    weight: float = 1.0


def analyze_frame(path: str) -> FrameInfo:
    """Analyze a single FITS frame for star trailing (elongation), FWHM, star count, and star positions."""
    raw, hdr = read_fits(path)
    h, w = raw.shape
    exposure = float(hdr.get("EXPOSURE", hdr.get("EXPTIME", 0.0)))
    bayer = hdr.get("BAYERPAT", "RGGB").strip().upper()

    # 2x2 Bayer-binned luminance -> eliminates Bayer grid artifacts and speeds up 4x
    h2, w2 = (h // 2) * 2, (w // 2) * 2
    lum = (
        raw[0:h2:2, 0:w2:2]
        + raw[0:h2:2, 1:w2:2]
        + raw[1:h2:2, 0:w2:2]
        + raw[1:h2:2, 1:w2:2]
    ) * 0.25

    sky_bg = float(np.median(lum))
    sky_sigma = float(1.4826 * np.median(np.abs(lum - sky_bg)))

    # Smooth background subtraction (handles nebulae like M42 gracefully)
    bg_map = cv2.GaussianBlur(lum, (0, 0), 22.0)
    sub = lum - bg_map
    sub_med = float(np.median(sub))
    sub_sigma = max(1.0, float(1.4826 * np.median(np.abs(sub - sub_med))))
    thresh = sub_med + 7.5 * sub_sigma

    mask = (sub > thresh).astype(np.uint8)
    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    elongs = []
    fwhms = []
    star_list = []

    lh, lw = lum.shape
    for i in range(1, n_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 5 or area > 450:
            continue
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        bw = stats[i, cv2.CC_STAT_WIDTH]
        bh = stats[i, cv2.CC_STAT_HEIGHT]
        if x < 10 or y < 10 or (x + bw) > (lw - 10) or (y + bh) > (lh - 10):
            continue

        # Expand box slightly by 2px for cleaner second-moment measurement
        x0 = max(0, x - 2)
        y0 = max(0, y - 2)
        x1 = min(lw, x + bw + 2)
        y1 = min(lh, y + bh + 2)

        patch = sub[y0:y1, x0:x1]
        raw_patch = lum[y0:y1, x0:x1]
        peak = float(raw_patch.max())

        w_patch = np.maximum(patch - sub_med, 0.0)
        flux = float(w_patch.sum())
        if flux <= 0:
            continue

        yy, xx = np.mgrid[0 : (y1 - y0), 0 : (x1 - x0)]
        cx = float((w_patch * xx).sum() / flux)
        cy = float((w_patch * yy).sum() / flux)

        # Store full-res star position for registration (including bright stars)
        star_list.append((2.0 * (x0 + cx) + 0.5, 2.0 * (y0 + cy) + 0.5, flux))

        # Skip heavily saturated stars when measuring elongation/FWHM
        if peak > 60000.0:
            continue

        dx = xx - cx
        dy = yy - cy
        mxx = float((w_patch * dx * dx).sum() / flux)
        myy = float((w_patch * dy * dy).sum() / flux)
        mxy = float((w_patch * dx * dy).sum() / flux)

        tr = mxx + myy
        det = mxx * myy - mxy * mxy
        disc = max(0.0, tr * tr - 4.0 * det)
        l1 = max(1e-5, 0.5 * (tr + math.sqrt(disc)))
        l2 = max(1e-5, 0.5 * (tr - math.sqrt(disc)))

        elong = math.sqrt(l1 / l2)
        fwhm = 2.355 * math.sqrt(0.5 * (l1 + l2)) * 2.0  # in full-res pixels
        elongs.append(elong)
        fwhms.append(fwhm)

    # Sort stars by descending flux, keep top 120 for registration
    star_list.sort(key=lambda t: t[2], reverse=True)
    stars_xy = np.array(star_list[:120], dtype=np.float32) if star_list else np.zeros((0, 3), dtype=np.float32)

    n_stars = len(elongs)
    if n_stars < 5:
        med_elong = 99.0
        med_fwhm = 99.0
        score = 0.0
    else:
        med_elong = float(np.median(elongs))
        med_fwhm = float(np.median(fwhms))
        score = float(n_stars) / ((med_fwhm ** 2) * (med_elong ** 2.5))

    return FrameInfo(
        path=path,
        filename=os.path.basename(path),
        exposure=exposure,
        bayer=bayer,
        n_stars=n_stars,
        med_elong=med_elong,
        med_fwhm=med_fwhm,
        sky_bg=sky_bg,
        sky_sigma=sky_sigma,
        score=score,
        stars_xy=stars_xy,
    )


def select_good_frames(
    frames: List[FrameInfo],
    max_elong: float = 1.35,
    fwhm_factor: float = 1.38,
    min_star_ratio: float = 0.45,
) -> Tuple[List[FrameInfo], FrameInfo]:
    """Filter out wind-trailed, shaken, or cloudy frames; return (accepted_frames, ref_frame)."""
    valid = [f for f in frames if f.n_stars >= 8 and f.med_elong < 50.0]
    if not valid:
        raise RuntimeError("No frames with enough detectable stars!")

    # Compute target-adaptive baselines from the sharper frames
    star_counts = np.array([f.n_stars for f in valid], dtype=np.float32)
    fwhms = np.array([f.med_fwhm for f in valid], dtype=np.float32)

    p75_stars = float(np.percentile(star_counts, 75))
    min_stars = max(8, int(p75_stars * min_star_ratio))

    # Best-seeing baseline (15th percentile of FWHM among frames with decent star count)
    decent_fwhms = [f.med_fwhm for f in valid if f.n_stars >= min_stars and f.med_elong <= max_elong + 0.15]
    if not decent_fwhms:
        decent_fwhms = list(fwhms)
    best_fwhm = float(np.percentile(decent_fwhms, 15))
    fwhm_limit = max(best_fwhm * fwhm_factor, best_fwhm + 1.2)

    accepted = []
    for f in frames:
        reasons = []
        if f.n_stars < min_stars:
            reasons.append(f"low_stars({f.n_stars}<{min_stars})")
        if f.med_elong > max_elong:
            reasons.append(f"trailed(elong={f.med_elong:.2f}>{max_elong:.2f})")
        if f.med_fwhm > fwhm_limit:
            reasons.append(f"bloated(fwhm={f.med_fwhm:.2f}>{fwhm_limit:.2f})")

        if not reasons:
            f.accepted = True
            f.reject_reason = ""
            accepted.append(f)
        else:
            f.accepted = False
            f.reject_reason = "; ".join(reasons)

    # Safety fallback if wind ruined almost everything
    if len(accepted) < 3:
        ranked = sorted(valid, key=lambda x: x.score, reverse=True)
        keep_n = min(len(ranked), max(3, int(len(frames) * 0.2)))
        accepted = ranked[:keep_n]
        for f in accepted:
            f.accepted = True
            f.reject_reason = "fallback_top_score"

    # Choose reference frame = highest quality score among accepted frames
    ref_frame = max(accepted, key=lambda x: x.score)

    # Quality weights (sharper & rounder frames get higher weight)
    raw_w = np.array([1.0 / ((f.med_fwhm ** 2) * (f.med_elong ** 2)) for f in accepted], dtype=np.float32)
    raw_w /= np.mean(raw_w)
    for f, w in zip(accepted, raw_w):
        f.weight = float(w)

    return accepted, ref_frame


# =============================================================================
# 3. Geometric Triangle-Hashing Star Registration (Sub-Pixel Alignment)
# =============================================================================

def _build_triangles(pts: np.ndarray, max_stars: int = 32, min_side: float = 35.0):
    """Build translation/rotation/scale-invariant triangle descriptors (a/c, b/c)."""
    n = min(len(pts), max_stars)
    if n < 3:
        return np.zeros((0, 2), dtype=np.float32), []
    p = pts[:n, :2]
    descs = []
    tris = []
    for i in range(n - 2):
        for j in range(i + 1, n - 1):
            d_ij = float(np.hypot(p[i, 0] - p[j, 0], p[i, 1] - p[j, 1]))
            if d_ij < min_side:
                continue
            for k in range(j + 1, n):
                d_ik = float(np.hypot(p[i, 0] - p[k, 0], p[i, 1] - p[k, 1]))
                d_jk = float(np.hypot(p[j, 0] - p[k, 0], p[j, 1] - p[k, 1]))
                if d_ik < min_side or d_jk < min_side:
                    continue
                # Sort vertices so opposite sides are ordered a <= b <= c
                # Vertex opposite side d_jk is i, opposite d_ik is j, opposite d_ij is k
                sides = [(d_jk, i), (d_ik, j), (d_ij, k)]
                sides.sort(key=lambda t: t[0])
                a, b, c = sides[0][0], sides[1][0], sides[2][0]
                # Skip nearly degenerate (collinear) or nearly equilateral triangles
                if c < min_side or (a + b - c) < 5.0:
                    continue
                descs.append((a / c, b / c))
                tris.append((sides[0][1], sides[1][1], sides[2][1]))
    if not descs:
        return np.zeros((0, 2), dtype=np.float32), []
    return np.array(descs, dtype=np.float32), tris


def _fit_similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Closed-form 2D similarity transform (2x3) mapping src -> dst."""
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    s0 = src - src_mean
    d0 = dst - dst_mean
    denom = float(np.sum(s0 * s0))
    if denom < 1e-6:
        return np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
    a = float(np.sum(s0[:, 0] * d0[:, 0] + s0[:, 1] * d0[:, 1])) / denom
    b = float(np.sum(s0[:, 0] * d0[:, 1] - s0[:, 1] * d0[:, 0])) / denom
    tx = dst_mean[0] - (a * src_mean[0] - b * src_mean[1])
    ty = dst_mean[1] - (b * src_mean[0] + a * src_mean[1])
    return np.array([[a, -b, tx], [b, a, ty]], dtype=np.float32)


def find_star_transform(
    ref_stars: np.ndarray,
    ref_tree: cKDTree,
    ref_tris: list,
    tgt_stars: np.ndarray,
    max_match_dist: float = 3.0,
) -> Tuple[Optional[np.ndarray], int, float]:
    """Find 2x3 affine matrix mapping tgt_stars -> ref_stars. Returns (M, n_inliers, rms_px)."""
    if len(tgt_stars) < 5 or len(ref_stars) < 5:
        return None, 0, 999.0

    ref_pts = ref_stars[:, :2]
    tgt_pts = tgt_stars[:, :2]
    ref_pt_tree = cKDTree(ref_pts)

    tgt_descs, tgt_tris = _build_triangles(tgt_stars, max_stars=30)
    if len(tgt_descs) == 0:
        return None, 0, 999.0

    # Query closest reference triangles in invariant descriptor space
    dists, idxs = ref_tree.query(tgt_descs, k=1, distance_upper_bound=0.012)
    valid_m = np.where(np.isfinite(dists))[0]
    if len(valid_m) == 0:
        return None, 0, 999.0

    # Sort candidate triangle matches by descriptor closeness
    order = valid_m[np.argsort(dists[valid_m])]

    best_M = None
    best_inliers = 0
    # Evaluate top candidate triangles (RANSAC-like verification against all stars)
    max_checks = min(len(order), 180)
    for idx_m in order[:max_checks]:
        t_tri = tgt_tris[idx_m]
        r_tri = ref_tris[idxs[idx_m]]
        src_3 = tgt_pts[list(t_tri)]
        dst_3 = ref_pts[list(r_tri)]
        M = _fit_similarity(src_3, dst_3)

        # Sanity check scale (should be ~1.0 for same telescope)
        scale = math.hypot(M[0, 0], M[1, 0])
        if scale < 0.96 or scale > 1.04:
            continue

        # Transform all target stars and count inliers
        warped = tgt_pts @ M[:, :2].T + M[:, 2]
        nn_dists, _ = ref_pt_tree.query(warped, k=1, distance_upper_bound=max_match_dist)
        n_in = int(np.sum(np.isfinite(nn_dists)))
        if n_in > best_inliers:
            best_inliers = n_in
            best_M = M
            if n_in >= min(len(tgt_pts), len(ref_pts)) * 0.75 and n_in >= 25:
                break

    if best_M is None or best_inliers < 5:
        return None, best_inliers, 999.0

    # Refine transform using all matched inlier star pairs
    warped = tgt_pts @ best_M[:, :2].T + best_M[:, 2]
    nn_dists, nn_idxs = ref_pt_tree.query(warped, k=1, distance_upper_bound=max_match_dist)
    good = np.isfinite(nn_dists)
    src_in = tgt_pts[good]
    dst_in = ref_pts[nn_idxs[good]]

    if len(src_in) >= 6:
        M_ref, inlier_mask = cv2.estimateAffinePartial2D(
            src_in, dst_in, method=cv2.RANSAC, ransacReprojThreshold=2.0
        )
        if M_ref is not None:
            best_M = M_ref.astype(np.float32)

    # Final RMS error on inliers
    warped_final = src_in @ best_M[:, :2].T + best_M[:, 2]
    err = np.hypot(warped_final[:, 0] - dst_in[:, 0], warped_final[:, 1] - dst_in[:, 1])
    keep = err < max_match_dist
    n_final = int(np.sum(keep))
    if n_final < 5:
        return None, n_final, 999.0
    rms = float(np.sqrt(np.mean(err[keep] ** 2)))
    return best_M, n_final, rms


# =============================================================================
# 4. Memory-Efficient Background-Normalized Kappa-Sigma Stacking
# =============================================================================

def _robust_channel_stats(rgb: np.ndarray, mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-channel median and MAD-sigma on a subsampled interior grid."""
    sub = rgb[64:-64:4, 64:-64:4, :]
    if mask is not None:
        m = mask[64:-64:4, 64:-64:4] > 0.5
        meds = np.zeros(3, dtype=np.float32)
        sigs = np.ones(3, dtype=np.float32)
        for c in range(3):
            vals = sub[:, :, c][m]
            if len(vals) > 100:
                med = float(np.median(vals))
                sig = float(1.4826 * np.median(np.abs(vals - med)))
                meds[c] = med
                sigs[c] = max(sig, 1.0)
        return meds, sigs
    else:
        meds = np.median(sub, axis=(0, 1)).astype(np.float32)
        sigs = (1.4826 * np.median(np.abs(sub - meds), axis=(0, 1))).astype(np.float32)
        sigs = np.maximum(sigs, 1.0)
        return meds, sigs


def stack_frames(
    accepted: List[FrameInfo],
    ref_frame: FrameInfo,
    kappa: float = 2.5,
    max_workers: int = 6,
) -> Tuple[np.ndarray, int, Tuple[int, int, int, int]]:
    """
    Register, background-normalize, and kappa-sigma stack accepted frames using a
    disk-backed memmap + horizontal strip processing (low peak RAM).
    Returns (stacked_rgb_float32, n_stacked, crop_box).
    """
    # Build reference star triangle KD-tree
    ref_descs, ref_tris = _build_triangles(ref_frame.stars_xy, max_stars=32)
    ref_tree = cKDTree(ref_descs)

    # Read and debayer reference frame to get shape & reference background stats
    ref_raw, _ = read_fits(ref_frame.path)
    ref_rgb = debayer_raw(ref_raw, ref_frame.bayer)
    h, w, _ = ref_rgb.shape
    ref_meds, ref_sigs = _robust_channel_stats(ref_rgb)

    # Step 1: Compute registration transforms for all accepted frames
    aligned_tasks: List[Tuple[FrameInfo, np.ndarray]] = []
    for f in accepted:
        if f.path == ref_frame.path:
            M = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
            aligned_tasks.append((f, M))
        else:
            M, n_in, rms = find_star_transform(ref_frame.stars_xy, ref_tree, ref_tris, f.stars_xy)
            if M is not None and rms < 2.2:
                aligned_tasks.append((f, M))
            else:
                f.accepted = False
                f.reject_reason = f"align_failed(inliers={n_in},rms={rms:.2f})"

    n_stack = len(aligned_tasks)
    if n_stack == 0:
        raise RuntimeError("No frames could be aligned to the reference frame!")

    print(f"  Aligned {n_stack}/{len(accepted)} accepted frames to reference {ref_frame.filename}")

    # Step 2: Debayer, warp, normalize, and write to disk-backed memmap in parallel
    weights = np.array([f.weight for f, _ in aligned_tasks], dtype=np.float32)
    coverage = np.zeros((h, w), dtype=np.float32)

    with tempfile.TemporaryDirectory(prefix="astro_stack_") as tmpdir:
        mm_path = os.path.join(tmpdir, "aligned_stack.dat")
        # Store normalized RGB in float32; invalid/border pixels marked as NaN
        stack_mm = np.memmap(mm_path, dtype=np.float32, mode="w+", shape=(n_stack, h, w, 3))

        ones_mask = np.ones((h, w), dtype=np.uint8)

        def _process_one(idx: int, finfo: FrameInfo, M: np.ndarray) -> np.ndarray:
            raw, _ = read_fits(finfo.path)
            rgb = debayer_raw(raw, finfo.bayer)

            # Warp RGB & valid mask
            if np.allclose(M, [[1, 0, 0], [0, 1, 0]]):
                warped = rgb
                valid = ones_mask
            else:
                warped = cv2.warpAffine(
                    rgb, M, (w, h),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0.0, 0.0, 0.0),
                )
                valid = cv2.warpAffine(
                    ones_mask, M, (w, h),
                    flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )

            # Linear background + scale normalization to reference frame
            meds, sigs = _robust_channel_stats(warped, valid)
            # Clamp scale ratio to prevent wild scaling on noisy frames
            scale_ratio = np.clip(ref_sigs / sigs, 0.4, 2.5)
            normed = (warped - meds) * scale_ratio + ref_meds

            # Mark invalid border pixels as NaN
            invalid = valid == 0
            if np.any(invalid):
                normed[invalid] = np.nan

            stack_mm[idx] = normed
            return valid

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(_process_one, idx, finfo, M): idx
                for idx, (finfo, M) in enumerate(aligned_tasks)
            }
            for fut in as_completed(futures):
                valid_m = fut.result()
                coverage += valid_m.astype(np.float32)

        stack_mm.flush()

        # Step 3: Strip-based iterative Kappa-Sigma clipped quality-weighted mean
        stacked = np.zeros((h, w, 3), dtype=np.float32)
        strip_h = 192
        w_view = weights[:, None, None, None]  # (N, 1, 1, 1)

        for y0 in range(0, h, strip_h):
            y1 = min(h, y0 + strip_h)
            cube = np.array(stack_mm[:, y0:y1, :, :], dtype=np.float32)  # (N, sh, w, 3)

            if n_stack >= 4:
                # Fast vectorized iterative Kappa-Sigma clipping (SIMD, no slow nanmedian)
                valid_mask = np.isfinite(cube)
                keep = valid_mask.copy()
                # Iteration 0: Winsorized/trimmed mean (drop single highest & lowest when N>=5)
                # so a bright satellite/hot pixel doesn't bias initial mean/std
                for it in range(3):
                    cnt = np.sum(keep, axis=0)
                    cnt_safe = np.maximum(cnt, 1).astype(np.float32)
                    vals = np.where(keep, cube, 0.0)
                    if it == 0 and n_stack >= 5:
                        hi = np.max(np.where(keep, cube, -1e30), axis=0)
                        lo = np.min(np.where(keep, cube, 1e30), axis=0)
                        can_trim = cnt >= 4
                        trim_sum = np.where(can_trim, np.sum(vals, axis=0) - hi - lo, np.sum(vals, axis=0))
                        trim_cnt = np.where(can_trim, cnt_safe - 2.0, cnt_safe)
                        mean = trim_sum / np.maximum(trim_cnt, 1.0)
                    else:
                        mean = np.sum(vals, axis=0) / cnt_safe
                    diff = np.where(keep, cube - mean, 0.0)
                    std = np.sqrt(np.sum(diff * diff, axis=0) / cnt_safe)
                    std = np.maximum(std, 1.0)
                    keep = valid_mask & (np.abs(cube - mean) <= (kappa * std))

                # Fallback to original finite pixels where all pixels got clipped
                empty = np.sum(keep, axis=0) == 0
                if np.any(empty):
                    keep[:, empty] = valid_mask[:, empty]
            else:
                keep = np.isfinite(cube)

            w_eff = np.where(keep, w_view, 0.0)
            w_sum = np.sum(w_eff, axis=0)
            val_sum = np.sum(np.where(keep, cube * w_view, 0.0), axis=0)
            stacked[y0:y1] = np.divide(
                val_sum,
                np.maximum(w_sum, 1e-6),
                out=np.zeros_like(val_sum),
                where=w_sum > 0,
            )

        del stack_mm

    # Compute clean overlap crop box (pixels covered by >= 60% of stacked frames)
    good_cov = coverage >= max(1.0, 0.6 * n_stack)
    ys, xs = np.where(good_cov)
    if len(ys) > 0 and len(xs) > 0:
        margin = 8
        y0 = min(h - 1, int(ys.min()) + margin)
        y1 = max(y0 + 1, int(ys.max()) - margin)
        x0 = min(w - 1, int(xs.min()) + margin)
        x1 = max(x0 + 1, int(xs.max()) - margin)
        stacked = stacked[y0:y1, x0:x1, :]
        crop_box = (x0, y0, x1, y1)
    else:
        crop_box = (0, 0, w, h)

    return stacked, n_stack, crop_box


# =============================================================================
# 5. Deep-Sky Astrophotography Post-Processing
# =============================================================================

def remove_background_gradient(rgb: np.ndarray, grid_n: int = 16, poly_deg: int = 2) -> np.ndarray:
    """
    Automatic Background Extraction (ABE):
    Samples low-percentile sky background on a grid, sigma-clips cells containing
    nebulae/galaxies, and subtracts a smooth 2D polynomial gradient per channel.
    """
    h, w, _ = rgb.shape
    out = rgb.copy()
    cell_h = max(16, h // grid_n)
    cell_w = max(16, w // grid_n)

    # Precompute normalized grid coordinates
    xs_c, ys_c = [], []
    for gy in range(grid_n):
        for gx in range(grid_n):
            y0, y1 = gy * cell_h, min(h, (gy + 1) * cell_h)
            x0, x1 = gx * cell_w, min(w, (gx + 1) * cell_w)
            xs_c.append(((x0 + x1) * 0.5) / w * 2.0 - 1.0)
            ys_c.append(((y0 + y1) * 0.5) / h * 2.0 - 1.0)
    xs_c = np.array(xs_c, dtype=np.float64)
    ys_c = np.array(ys_c, dtype=np.float64)

    def poly_terms(x: np.ndarray, y: np.ndarray, deg: int) -> np.ndarray:
        cols = [np.ones_like(x)]
        for d in range(1, deg + 1):
            for i in range(d + 1):
                cols.append((x ** (d - i)) * (y ** i))
        return np.column_stack(cols)

    # Full-res evaluation grid (evaluate at 1/8 res and upscale smoothly for speed)
    sh, sw = max(32, h // 8), max(32, w // 8)
    gx_f = np.linspace(-1.0, 1.0, sw, dtype=np.float64)
    gy_f = np.linspace(-1.0, 1.0, sh, dtype=np.float64)
    xx_f, yy_f = np.meshgrid(gx_f, gy_f)
    A_full = poly_terms(xx_f.ravel(), yy_f.ravel(), poly_deg)

    for c in range(3):
        vals = []
        for gy in range(grid_n):
            for gx in range(grid_n):
                y0, y1 = gy * cell_h, min(h, (gy + 1) * cell_h)
                x0, x1 = gx * cell_w, min(w, (gx + 1) * cell_w)
                patch = rgb[y0:y1, x0:x1, c]
                vals.append(float(np.percentile(patch, 25)))
        vals = np.array(vals, dtype=np.float64)

        # Iterative sigma-clipping to reject nebula / bright star cells
        keep = np.ones(len(vals), dtype=bool)
        for _ in range(3):
            med = np.median(vals[keep])
            mad = 1.4826 * np.median(np.abs(vals[keep] - med))
            if mad < 1e-6:
                break
            # Reject cells significantly brighter than sky median (nebulae!)
            keep = (vals - med) < (2.0 * mad)
            if np.sum(keep) < 12:
                keep = np.ones(len(vals), dtype=bool)
                break

        A_sub = poly_terms(xs_c[keep], ys_c[keep], poly_deg)
        coeffs, _, _, _ = np.linalg.lstsq(A_sub, vals[keep], rcond=None)
        bg_small = (A_full @ coeffs).reshape((sh, sw)).astype(np.float32)
        bg_full = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_CUBIC)

        # Subtract gradient while keeping median pedestal constant
        bg_med = float(np.median(bg_full))
        out[:, :, c] = rgb[:, :, c] - (bg_full - bg_med)

    return out


def color_calibrate(rgb: np.ndarray) -> np.ndarray:
    """
    Background neutralization + star-based white balance (average-star calibration).
    Operates on linear float32 RGB data.
    """
    out = rgb.copy()
    # 1. Background neutralization (align R, G, B sky medians to zero pedestal)
    bgs = np.array([np.median(out[::4, ::4, c]) for c in range(3)], dtype=np.float32)
    out -= bgs[None, None, :]

    # 2. Star-based white balance: detect unsaturated stars in luminance
    lum = 0.2126 * out[:, :, 0] + 0.7152 * out[:, :, 1] + 0.0722 * out[:, :, 2]
    sig = max(1.0, float(1.4826 * np.median(np.abs(lum[::4, ::4]))))
    # Use high-SNR, non-saturated star pixels
    max_ch = np.max(out, axis=2)
    star_mask = (lum > 15.0 * sig) & (max_ch < 45000.0) & (out[:, :, 0] > 0) & (out[:, :, 1] > 0) & (out[:, :, 2] > 0)

    if int(np.sum(star_mask)) >= 50:
        r_vals = out[:, :, 0][star_mask]
        g_vals = out[:, :, 1][star_mask]
        b_vals = out[:, :, 2][star_mask]
        # Median ratios to green channel
        rg = float(np.median(r_vals / np.maximum(g_vals, 1e-3)))
        bg = float(np.median(b_vals / np.maximum(g_vals, 1e-3)))
        # Clamp multipliers to sane range to avoid wild color casts on emission-dominated fields
        r_gain = float(np.clip(1.0 / max(rg, 0.2), 0.55, 1.85))
        b_gain = float(np.clip(1.0 / max(bg, 0.2), 0.55, 1.85))
        out[:, :, 0] *= r_gain
        out[:, :, 2] *= b_gain

    return out


def scnr_green(rgb: np.ndarray, amount: float = 0.65) -> np.ndarray:
    """Subtractive Chromatic Noise Reduction (suppress excess green cast, standard for OSC RGGB)."""
    out = rgb.copy()
    avg_rb = 0.5 * (out[:, :, 0] + out[:, :, 2])
    g_clamped = np.minimum(out[:, :, 1], avg_rb)
    out[:, :, 1] = out[:, :, 1] * (1.0 - amount) + g_clamped * amount
    return out


def mtf_stretch(x: np.ndarray, midtone: float) -> np.ndarray:
    """PixInsight-style Midtone Transfer Function (MTF) for x in [0, 1]."""
    m = float(np.clip(midtone, 1e-5, 1.0 - 1e-5))
    num = (m - 1.0) * x
    den = (2.0 * m - 1.0) * x - m
    return np.clip(num / np.where(np.abs(den) < 1e-12, 1e-12, den), 0.0, 1.0)


def asinh_color_stretch(rgb_01: np.ndarray, beta: float = 12.0) -> np.ndarray:
    """
    Color-preserving Arcsinh stretch (Lupton et al. / PixInsight ArcsinhStretch).
    Stretches luminance via asinh(beta * L) / asinh(beta) while preserving R:G:B color ratios.
    """
    if beta <= 0.1:
        return rgb_01
    lum = 0.2126 * rgb_01[:, :, 0] + 0.7152 * rgb_01[:, :, 1] + 0.0722 * rgb_01[:, :, 2]
    denom = math.asinh(beta)
    stretched_lum = np.arcsinh(beta * np.maximum(lum, 0.0)) / denom
    scale = np.divide(stretched_lum, np.maximum(lum, 1e-7), out=np.zeros_like(lum), where=lum > 1e-7)
    return np.clip(rgb_01 * scale[:, :, None], 0.0, 1.0)


def post_process(
    linear_rgb: np.ndarray,
    target_bg: float = 0.10,
    asinh_beta: float = 12.0,
    saturation: float = 1.25,
    denoise_strength: float = 0.5,
) -> np.ndarray:
    """
    Full deep-sky astrophotography post-processing pipeline.
    Input: stacked linear float32 RGB (arbitrary ADU scale).
    Output: processed float32 RGB in [0, 1].
    """
    # 1. Remove light pollution / vignetting gradient
    img = remove_background_gradient(linear_rgb, grid_n=16, poly_deg=2)

    # 2. Background neutralization & star-based white balance
    img = color_calibrate(img)

    # 3. Robust black-point and dynamic-range normalization to [0, 1]
    # Re-measure sky noise after calibration
    lum = 0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]
    med = float(np.median(lum[::4, ::4]))
    sig = max(1e-3, float(1.4826 * np.median(np.abs(lum[::4, ::4] - med))))

    # Black point at med - 2.6 * sigma (keeps background noise smooth, avoids harsh black clipping)
    black_pt = med - 2.6 * sig
    # White point: 99.985th percentile (prevents a few saturated stars from crushing dynamic range)
    white_pt = float(np.percentile(img[::4, ::4, :], 99.985))
    white_pt = max(white_pt, med + 50.0 * sig)

    norm = np.clip((img - black_pt) / (white_pt - black_pt), 0.0, 1.0)

    # 4. Mild SCNR before stretching to keep background & nebulae free of green cast
    norm = scnr_green(norm, amount=0.60)

    # 5. Color-preserving Arcsinh stretch (brings out faint nebulosity while keeping star colors)
    stretched = asinh_color_stretch(norm, beta=asinh_beta)

    # 6. Auto-MTF stretch so sky background sits cleanly at target_bg (~0.10)
    cur_bg = float(np.median(stretched[::4, ::4, :]))
    if 1e-5 < cur_bg < 0.85:
        # Solve MTF(cur_bg, m) = target_bg for m:
        # m = cur_bg * (target_bg - 1) / (2*cur_bg*target_bg - cur_bg - target_bg)
        denom = 2.0 * cur_bg * target_bg - cur_bg - target_bg
        if abs(denom) > 1e-6:
            m = float(np.clip((cur_bg * (target_bg - 1.0)) / denom, 0.01, 0.99))
            stretched = mtf_stretch(stretched, m)

    # 7. Gentle chrominance denoising + light shadow luminance smoothing
    if denoise_strength > 0:
        u8 = np.clip(stretched * 255.0, 0, 255).astype(np.uint8)
        lab = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB).astype(np.float32)
        # Smooth chroma channels (a, b) with bilateral filter to kill color mottle without bleeding stars
        lab[:, :, 1] = cv2.bilateralFilter(lab[:, :, 1], d=7, sigmaColor=14 * denoise_strength + 4, sigmaSpace=7)
        lab[:, :, 2] = cv2.bilateralFilter(lab[:, :, 2], d=7, sigmaColor=14 * denoise_strength + 4, sigmaSpace=7)
        # Very gentle shadow-only luminance denoising (protects stars & bright nebula filaments)
        l_ch = lab[:, :, 0]
        l_smooth = cv2.bilateralFilter(l_ch, d=5, sigmaColor=8 * denoise_strength + 2, sigmaSpace=5)
        shadow_w = np.clip(1.0 - (l_ch / 75.0), 0.0, 1.0) * (0.45 * denoise_strength)
        lab[:, :, 0] = l_ch * (1.0 - shadow_w) + l_smooth * shadow_w
        denoised_u8 = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
        # Blend with original float32 to preserve 16-bit smoothness
        stretched = stretched * 0.25 + (denoised_u8.astype(np.float32) / 255.0) * 0.75

    # 8. Subtle local contrast enhancement (CLAHE on luminance, blended gently)
    u16_l = np.clip((0.2126 * stretched[:, :, 0] + 0.7152 * stretched[:, :, 1] + 0.0722 * stretched[:, :, 2]) * 65535.0, 0, 65535).astype(np.uint16)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    cl_l = clahe.apply(u16_l).astype(np.float32) / 65535.0
    orig_l = u16_l.astype(np.float32) / 65535.0
    # Blend only 25% of CLAHE so sky stays natural
    target_l = orig_l * 0.75 + cl_l * 0.25
    l_ratio = np.divide(target_l, np.maximum(orig_l, 1e-4), out=np.ones_like(orig_l), where=orig_l > 1e-4)
    l_ratio = np.clip(l_ratio, 0.7, 1.4)
    stretched = np.clip(stretched * l_ratio[:, :, None], 0.0, 1.0)

    # 9. Saturation boost (only above sky background so sky noise doesn't turn colorful)
    if abs(saturation - 1.0) > 1e-3:
        lum_final = 0.2126 * stretched[:, :, 0] + 0.7152 * stretched[:, :, 1] + 0.0722 * stretched[:, :, 2]
        # Smooth mask: 0 in deep sky, 1 in nebula/stars
        sat_mask = np.clip((lum_final - target_bg * 1.1) / 0.12, 0.0, 1.0)
        eff_sat = 1.0 + (saturation - 1.0) * sat_mask
        stretched = np.clip(
            lum_final[:, :, None] + (stretched - lum_final[:, :, None]) * eff_sat[:, :, None],
            0.0,
            1.0,
        )

    # 10. Final gentle SCNR pass + subtle S-curve contrast
    stretched = scnr_green(stretched, amount=0.35)
    # Re-anchor black level gently so background is rich dark neutral (~0.075)
    bg_end = float(np.percentile(stretched[::4, ::4, :], 15))
    if bg_end > 0.08:
        shift = (bg_end - 0.075) * 0.75
        stretched = np.clip((stretched - shift) / (1.0 - shift), 0.0, 1.0)

    return stretched


# =============================================================================
# 6. Target Processing Driver & Reporting
# =============================================================================

def save_outputs(
    out_dir: str,
    target_name: str,
    linear_rgb: Optional[np.ndarray],
    processed_rgb: np.ndarray,
    meta: Dict[str, object],
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    safe_name = target_name.replace(" ", "_")

    if linear_rgb is not None:
        fits_path = os.path.join(out_dir, f"{safe_name}_stacked_linear.fit")
        write_fits_rgb(fits_path, linear_rgb, meta=meta)

    # Save 16-bit processed PNG (lossless) + high-quality JPG preview
    u16 = np.clip(np.rint(processed_rgb * 65535.0), 0, 65535).astype(np.uint16)
    # OpenCV saves 16-bit PNG in BGR order
    png_path = os.path.join(out_dir, f"{safe_name}_processed.png")
    cv2.imwrite(png_path, cv2.cvtColor(u16, cv2.COLOR_RGB2BGR))

    u8 = np.clip(np.rint(processed_rgb * 255.0), 0, 255).astype(np.uint8)
    jpg_path = os.path.join(out_dir, f"{safe_name}_preview.jpg")
    Image.fromarray(u8, mode="RGB").save(jpg_path, quality=94)


def save_quality_report(out_dir: str, frames: List[FrameInfo]) -> None:
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "quality_report.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "filename", "exposure_s", "n_stars", "med_elongation", "med_fwhm_px",
            "sky_bg", "score", "accepted", "weight", "reject_reason",
        ])
        for fr in frames:
            writer.writerow([
                fr.filename,
                f"{fr.exposure:.1f}",
                fr.n_stars,
                f"{fr.med_elong:.3f}",
                f"{fr.med_fwhm:.2f}",
                f"{fr.sky_bg:.1f}",
                f"{fr.score:.3f}",
                "YES" if fr.accepted else "NO",
                f"{fr.weight:.3f}" if fr.accepted else "0.000",
                fr.reject_reason,
            ])


def process_target(target_dir: str, output_root: str, args: argparse.Namespace) -> Dict[str, object]:
    t0 = time.time()
    target_name = os.path.basename(os.path.normpath(target_dir))
    safe_name = target_name.replace(" ", "_")
    out_dir = os.path.join(output_root, target_name)
    linear_fits_path = os.path.join(out_dir, f"{safe_name}_stacked_linear.fit")

    print(f"\n{'=' * 65}")
    print(f"Target: {target_name}")
    print(f"{'=' * 65}")

    if args.reprocess_only and os.path.exists(linear_fits_path):
        print(f"  [Reprocess-only] Loading existing linear stack: {linear_fits_path}")
        cube, hdr = read_fits(linear_fits_path)
        linear_rgb = np.transpose(cube, (1, 2, 0))
        processed = post_process(
            linear_rgb,
            target_bg=args.stretch_bg,
            asinh_beta=args.asinh_beta,
            saturation=args.saturation,
            denoise_strength=args.denoise,
        )
        save_outputs(out_dir, target_name, None, processed, meta={})
        dt = time.time() - t0
        print(f"  Done reprocessing {target_name} in {dt:.1f}s -> {out_dir}")
        return {"target": target_name, "reprocessed": True, "elapsed_s": dt}

    fits_files = sorted(
        glob.glob(os.path.join(target_dir, "*.fit"))
        + glob.glob(os.path.join(target_dir, "*.fits"))
    )
    if not fits_files:
        print(f"  No FITS files found in {target_dir}, skipping.")
        return {"target": target_name, "total": 0, "stacked": 0}

    # Stage 1: Parallel quality analysis
    print(f"  [1/4] Analyzing {len(fits_files)} frames for wind trails & sharpness...")
    frames: List[FrameInfo] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(analyze_frame, p): p for p in fits_files}
        for fut in as_completed(futs):
            frames.append(fut.result())
    frames.sort(key=lambda x: x.filename)

    accepted, ref_frame = select_good_frames(
        frames,
        max_elong=args.max_elong,
        fwhm_factor=args.fwhm_factor,
        min_star_ratio=args.min_star_ratio,
    )
    rej_count = len(frames) - len(accepted)
    print(
        f"  Kept {len(accepted)}/{len(frames)} frames "
        f"(rejected {rej_count} wind-trailed/bloated/cloudy frames)."
    )
    print(
        f"  Reference: {ref_frame.filename} "
        f"(stars={ref_frame.n_stars}, elong={ref_frame.med_elong:.3f}, fwhm={ref_frame.med_fwhm:.2f}px)"
    )

    # Stage 2 & 3: Alignment & Kappa-Sigma Stacking
    print(f"  [2/4] Aligning & [3/4] Kappa-Sigma stacking (kappa={args.kappa})...")
    linear_rgb, n_stacked, crop_box = stack_frames(
        accepted,
        ref_frame,
        kappa=args.kappa,
        max_workers=args.workers,
    )
    total_exp = sum(f.exposure for f in accepted if f.accepted)

    # Save quality report after alignment (so any align_failed frames are recorded)
    save_quality_report(out_dir, frames)

    # Stage 4: Post-Processing
    print(f"  [4/4] Post-processing (ABE + Color Calibration + Asinh/MTF + Denoise)...")
    processed = post_process(
        linear_rgb,
        target_bg=args.stretch_bg,
        asinh_beta=args.asinh_beta,
        saturation=args.saturation,
        denoise_strength=args.denoise,
    )

    # Preserve astrometry keywords from reference frame so Siril platesolve & PCC work directly
    _, ref_hdr = read_fits(ref_frame.path)
    meta: Dict[str, object] = {
        "OBJECT": target_name,
        "NSTACKED": n_stacked,
        "NTOTAL": len(frames),
        "EXPTIME": round(total_exp, 1),
    }
    for k in ("RA", "DEC", "FOCALLEN", "XPIXSZ", "YPIXSZ"):
        if k in ref_hdr:
            try:
                meta[k] = float(ref_hdr[k])
            except ValueError:
                meta[k] = ref_hdr[k]
    for k in ("INSTRUME", "DATE-OBS", "TELESCOP"):
        if k in ref_hdr:
            meta[k] = ref_hdr[k]
    save_outputs(out_dir, target_name, linear_rgb, processed, meta=meta)

    dt = time.time() - t0
    print(
        f"  Completed {target_name} in {dt:.1f}s | "
        f"Stacked: {n_stacked}/{len(frames)} ({total_exp:.0f}s total) | "
        f"Output: {out_dir}"
    )
    return {
        "target": target_name,
        "total": len(frames),
        "stacked": n_stacked,
        "rejected": len(frames) - n_stacked,
        "total_exp_s": total_exp,
        "ref_fwhm": ref_frame.med_fwhm,
        "ref_elong": ref_frame.med_elong,
        "elapsed_s": dt,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Wind-resistant Astrophotography FITS Stacker & Processor")
    parser.add_argument("--input-dir", default=".", help="Root directory containing target folders (default: .)")
    parser.add_argument("--output-dir", default="output", help="Output directory (default: ./output)")
    parser.add_argument("--target", nargs="*", help="Specific target folder name(s) to process")
    parser.add_argument("--max-elong", type=float, default=1.35, help="Max median star elongation (default: 1.35)")
    parser.add_argument("--fwhm-factor", type=float, default=1.38, help="Max FWHM multiplier vs sharpest frames (default: 1.38)")
    parser.add_argument("--min-star-ratio", type=float, default=0.45, help="Min star count ratio vs 75th percentile (default: 0.45)")
    parser.add_argument("--kappa", type=float, default=2.5, help="Kappa-sigma clipping threshold (default: 2.5)")
    parser.add_argument("--stretch-bg", type=float, default=0.10, help="Target stretched background level (default: 0.10)")
    parser.add_argument("--asinh-beta", type=float, default=12.0, help="Arcsinh color-preserving stretch factor (default: 12.0)")
    parser.add_argument("--saturation", type=float, default=1.25, help="Color saturation multiplier (default: 1.25)")
    parser.add_argument("--denoise", type=float, default=0.5, help="Denoise strength 0..1 (default: 0.5)")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 4), help="Parallel worker threads")
    parser.add_argument("--reprocess-only", action="store_true", help="Skip stacking and reprocess existing linear FITS")
    args = parser.parse_args()

    # Discover target directories
    if args.target:
        target_dirs = [os.path.join(args.input_dir, t) for t in args.target]
    else:
        target_dirs = []
        for entry in sorted(os.listdir(args.input_dir)):
            full = os.path.join(args.input_dir, entry)
            if os.path.isdir(full) and not entry.startswith(".") and entry != os.path.basename(args.output_dir):
                if glob.glob(os.path.join(full, "*.fit")) or glob.glob(os.path.join(full, "*.fits")):
                    target_dirs.append(full)

    if not target_dirs:
        print("No target directories with FITS files found.")
        sys.exit(1)

    print(f"Found {len(target_dirs)} target(s): {[os.path.basename(d) for d in target_dirs]}")
    summaries = []
    for td in target_dirs:
        summaries.append(process_target(td, args.output_dir, args))

    print(f"\n{'=' * 65}")
    print("BATCH SUMMARY")
    print(f"{'=' * 65}")
    for s in summaries:
        if "stacked" in s and s.get("total", 0) > 0:
            print(
                f"  {s['target']:12s}: stacked {s['stacked']:3d}/{s['total']:3d} "
                f"(rejected {s['rejected']:3d}) | exp={s['total_exp_s']:5.0f}s | "
                f"best FWHM={s['ref_fwhm']:.2f}px | {s['elapsed_s']:.1f}s"
            )


if __name__ == "__main__":
    main()
