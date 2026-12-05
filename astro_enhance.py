#!/usr/bin/env python3
"""
Astrophotography BXT v5 Deconvolution & Enhanced Post-Processing Module
-----------------------------------------------------------------------
Runs after stacking (`*_stacked_linear.fit`):
  1. Pre-BXT linear preparation:
     - Automatic Background Extraction (2D polynomial gradient removal)
     - Background neutralization & star-based white balance
  2. BlurXTerminator v5 AI deconvolution (Core ML .mlpackage) on linear data
     with reversible STF pre-stretch (saves `*_stacked_bxt.fit`)
  3. Enhanced deep-sky post-processing:
     - Color-preserving Arcsinh + MTF stretching
     - Background-masked Vibrance + Saturation boost (rich nebula/star colors, clean sky)
     - Gentle Lab chroma & shadow denoising + subtle local contrast & S-curve
     - Outputs 16-bit lossless PNG (`*_bxt_final.png`) and JPG preview (`*_bxt_preview.jpg`)

Usage:
  /opt/anaconda3/bin/python3 astro_enhance.py --target "M 42"
  /opt/anaconda3/bin/python3 astro_enhance.py --reprocess-only --saturation 1.65 --vibrance 0.45
"""

import argparse
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# Import pure-numpy FITS I/O & calibration helpers from astro_stack
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from astro_stack import (
    asinh_color_stretch,
    color_calibrate,
    mtf_stretch,
    read_fits,
    remove_background_gradient,
    scnr_green,
    write_fits_rgb,
)

DEFAULT_BXT_DIR = "/Users/xlisp/PyPro/bxt-hack/v5"


# =============================================================================
# 1. BXT v5 Core ML Integration (In-Process, Model Loaded Once)
# =============================================================================

class BXTv5Runner:
    """Wrapper around /Users/xlisp/PyPro/bxt-hack/v5/run_bxt.py Core ML model."""

    def __init__(self, bxt_dir: str = DEFAULT_BXT_DIR, compute: str = "cpu"):
        bxt_path = Path(bxt_dir)
        if not bxt_path.exists():
            raise FileNotFoundError(f"BXT v5 directory not found: {bxt_dir}")
        if str(bxt_path) not in sys.path:
            sys.path.insert(0, str(bxt_path))

        import run_bxt  # type: ignore

        self._mod = run_bxt
        model_path = bxt_path / "BlurXTerminator.5.mlpackage"
        if not model_path.exists():
            raise FileNotFoundError(f"BXT v5 model not found: {model_path}")

        print(f"[BXT v5] Loading Core ML model: {model_path} (compute={compute})...")
        t0 = time.time()
        self.model = run_bxt.load_model(str(model_path), compute=compute)
        print(f"[BXT v5] Model loaded in {time.time() - t0:.1f}s")

    def run_linear(
        self,
        linear_rgb: np.ndarray,
        sharpen_stars: float = 0.5,
        adjust_halos: float = 0.0,
        psf_diameter: float = 0.0,
        auto_psf: float = 1.0,
        sharpen_nonstellar: float = 0.9,
        downscale: float = 1.0,
        overlap: float = 0.2,
    ) -> np.ndarray:
        """
        Run BXT v5 on calibrated linear float32 RGB data (arbitrary ADU scale).
        Uses reversible STF pre-stretch as required by BXT v5, then maps back to linear ADU.
        """
        rb = self._mod

        # Normalize linear image cleanly into [0, 1] while preserving pedestal
        # Shift so min is 0 (clipped at -3*sigma below median to avoid negative spikes)
        med = np.median(linear_rgb[::4, ::4, :], axis=(0, 1)).astype(np.float32)
        mad = (1.4826 * np.median(np.abs(linear_rgb[::4, ::4, :] - med), axis=(0, 1))).astype(np.float32)
        lo_offset = np.minimum(0.0, med - 4.0 * np.maximum(mad, 1.0))
        shifted = linear_rgb - lo_offset[None, None, :]

        # Scale by max or 65535 (keep strictly in [0, 1])
        scale = float(max(65535.0, float(np.max(shifted))))
        unit = np.clip(shifted / scale, 0.0, 1.0).astype(np.float32)

        # Reversible per-channel STF pre-stretch (required by BXT v5)
        c0, m = rb.stf_params(unit, target=0.25, k=2.8)
        stretched_in = rb.stretch_fwd(unit, c0, m)

        params = [
            float(sharpen_stars),
            float(adjust_halos),
            float(psf_diameter) * 0.5,
            float(auto_psf),
            float(sharpen_nonstellar),
            0.0,
        ]

        def prog(done: int, total: int) -> None:
            print(f"\r  [BXT v5] tiles {done}/{total}", end="", flush=True)

        if downscale != 1.0:
            H, W = stretched_in.shape[:2]
            sh = (max(1, round(H * downscale)), max(1, round(W * downscale)))
            small = rb.resize(stretched_in, sh)
            delta = rb.run_tiled(self.model, small, params=params, progress=prog, overlap=overlap) - small
            out_stretched = np.clip(stretched_in + rb.resize(delta, (H, W)), 0.0, 1.0)
        else:
            out_stretched = np.clip(
                rb.run_tiled(self.model, stretched_in, params=params, progress=prog, overlap=overlap),
                0.0,
                1.0,
            )
        print()

        # Exact inverse STF back to linear domain
        out_unit = rb.stretch_inv(out_stretched, c0, m)
        out_linear = out_unit * scale + lo_offset[None, None, :]
        return out_linear.astype(np.float32)


# =============================================================================
# 2. Enhanced Deep-Sky Post-Processing (Rich Color, Vibrance & Contrast)
# =============================================================================

def boost_vibrance_and_saturation(
    rgb: np.ndarray,
    bg_level: float,
    vibrance: float = 0.40,
    saturation: float = 1.50,
) -> np.ndarray:
    """
    Astrophotography-safe color enhancement:
      - Computes a smooth sky-protection mask so dark background stays completely neutral.
      - Applies vibrance (boosts muted nebula/galaxy hues more strongly than already-vivid pixels).
      - Applies chroma saturation boost in perceptual luminance-preserving space.
    """
    out = rgb.copy()
    lum = 0.2126 * out[:, :, 0] + 0.7152 * out[:, :, 1] + 0.0722 * out[:, :, 2]

    # Smooth mask: 0 in sky background, ramps smoothly to 1 in faint nebulosity & stars
    # Protect pure saturated white star cores (>0.92) from color ringing
    fg_mask = np.clip((lum - bg_level * 1.02) / 0.10, 0.0, 1.0)
    hi_protect = np.clip((0.98 - lum) / 0.12, 0.25, 1.0)
    mask = fg_mask * hi_protect

    # 1. Vibrance in HSV space (lifts subtle H-alpha reds, OIII teals, reflection blues)
    if vibrance > 1e-3:
        hsv = cv2.cvtColor(np.clip(out, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2HSV)
        s = hsv[:, :, 1]
        # Pixels with lower saturation get a stronger lift; already-saturated pixels are protected
        vib_boost = vibrance * (1.0 - s) * mask
        hsv[:, :, 1] = np.clip(s + vib_boost * (0.65 + 0.35 * s), 0.0, 1.0)
        out = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    # 2. Perceptual chroma saturation boost around luminance
    if abs(saturation - 1.0) > 1e-3:
        lum2 = 0.2126 * out[:, :, 0] + 0.7152 * out[:, :, 1] + 0.0722 * out[:, :, 2]
        eff_sat = 1.0 + (saturation - 1.0) * mask
        out = np.clip(
            lum2[:, :, None] + (out - lum2[:, :, None]) * eff_sat[:, :, None],
            0.0,
            1.0,
        )

    return out


def gentle_s_curve(rgb: np.ndarray, strength: float = 0.22, pivot: float = 0.22) -> np.ndarray:
    """Subtle photographic S-curve that deepens dark dust lanes and adds punch to midtones."""
    if strength <= 1e-4:
        return rgb
    x = np.clip(rgb, 0.0, 1.0)
    # Smooth contrast curve anchored at 0, pivot, and 1
    # Push shadows slightly down, lift midtones/highlights gently
    k = 1.0 + strength * 2.2
    below = pivot * np.power(np.clip(x / max(pivot, 1e-5), 0.0, 1.0), k)
    above = 1.0 - (1.0 - pivot) * np.power(np.clip((1.0 - x) / max(1.0 - pivot, 1e-5), 0.0, 1.0), k)
    curved = np.where(x < pivot, below, above)
    return np.clip(x * (1.0 - strength) + curved * strength, 0.0, 1.0).astype(np.float32)


def enhanced_post_process(
    linear_rgb: np.ndarray,
    already_calibrated: bool = True,
    target_bg: float = 0.095,
    asinh_beta: float = 16.0,
    saturation: float = 1.50,
    vibrance: float = 0.40,
    contrast: float = 0.22,
    denoise_strength: float = 0.45,
) -> np.ndarray:
    """
    Enhanced deep-sky post-processing tailored for BXT-deconvolved linear data.
    """
    img = linear_rgb.copy()
    if not already_calibrated:
        img = remove_background_gradient(img, grid_n=16, poly_deg=2)
        img = color_calibrate(img)
    else:
        # Light second-pass background neutralization after BXT to ensure zero residual cast
        bgs = np.array([np.median(img[::4, ::4, c]) for c in range(3)], dtype=np.float32)
        img = img - bgs[None, None, :]

    # 1. Dynamic range normalization (robust black point & highlight headroom)
    lum = 0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]
    med = float(np.median(lum[::4, ::4]))
    sig = max(1e-3, float(1.4826 * np.median(np.abs(lum[::4, ::4] - med))))

    black_pt = med - 2.6 * sig
    white_pt = float(np.percentile(img[::4, ::4, :], 99.988))
    white_pt = max(white_pt, med + 50.0 * sig)

    norm = np.clip((img - black_pt) / (white_pt - black_pt), 0.0, 1.0)

    # 2. Pre-stretch SCNR (removes residual green cast from RGGB)
    norm = scnr_green(norm, amount=0.55)

    # 3. Color-preserving Arcsinh stretch (preserves vivid star & nebula color ratios)
    stretched = asinh_color_stretch(norm, beta=asinh_beta)

    # 4. Auto-MTF stretch to anchor sky background cleanly at target_bg
    cur_bg = float(np.median(stretched[::4, ::4, :]))
    if 1e-5 < cur_bg < 0.85:
        denom = 2.0 * cur_bg * target_bg - cur_bg - target_bg
        if abs(denom) > 1e-6:
            m = float(np.clip((cur_bg * (target_bg - 1.0)) / denom, 0.01, 0.99))
            stretched = mtf_stretch(stretched, m)

    # 5. Gentle chrominance denoising + shadow-only luminance smoothing
    if denoise_strength > 0:
        u8 = np.clip(stretched * 255.0, 0, 255).astype(np.uint8)
        lab = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab[:, :, 1] = cv2.bilateralFilter(lab[:, :, 1], d=7, sigmaColor=14 * denoise_strength + 4, sigmaSpace=7)
        lab[:, :, 2] = cv2.bilateralFilter(lab[:, :, 2], d=7, sigmaColor=14 * denoise_strength + 4, sigmaSpace=7)
        l_ch = lab[:, :, 0]
        l_smooth = cv2.bilateralFilter(l_ch, d=5, sigmaColor=7 * denoise_strength + 2, sigmaSpace=5)
        shadow_w = np.clip(1.0 - (l_ch / 70.0), 0.0, 1.0) * (0.40 * denoise_strength)
        lab[:, :, 0] = l_ch * (1.0 - shadow_w) + l_smooth * shadow_w
        denoised_u8 = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
        stretched = stretched * 0.25 + (denoised_u8.astype(np.float32) / 255.0) * 0.75

    # 6. Subtle local contrast (CLAHE on luminance, 22% blend)
    orig_l = 0.2126 * stretched[:, :, 0] + 0.7152 * stretched[:, :, 1] + 0.0722 * stretched[:, :, 2]
    u16_l = np.clip(orig_l * 65535.0, 0, 65535).astype(np.uint16)
    clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8))
    cl_l = clahe.apply(u16_l).astype(np.float32) / 65535.0
    target_l = orig_l * 0.78 + cl_l * 0.22
    l_ratio = np.divide(target_l, np.maximum(orig_l, 1e-4), out=np.ones_like(orig_l), where=orig_l > 1e-4)
    l_ratio = np.clip(l_ratio, 0.72, 1.38)
    stretched = np.clip(stretched * l_ratio[:, :, None], 0.0, 1.0)

    # 7. Background-protected Vibrance & Saturation boost
    bg_now = float(np.median(stretched[::4, ::4, :]))
    stretched = boost_vibrance_and_saturation(
        stretched,
        bg_level=bg_now,
        vibrance=vibrance,
        saturation=saturation,
    )

    # 8. Gentle S-curve contrast + final light SCNR + dark sky anchor
    stretched = gentle_s_curve(stretched, strength=contrast, pivot=0.20)
    stretched = scnr_green(stretched, amount=0.35)

    bg_end = float(np.percentile(stretched[::4, ::4, :], 15))
    if bg_end > 0.075:
        shift = (bg_end - 0.070) * 0.75
        stretched = np.clip((stretched - shift) / (1.0 - shift), 0.0, 1.0)

    return stretched


def _load_font(size: int, prefer_cjk: bool = True) -> ImageFont.FreeTypeFont:
    """Load a clean macOS font supporting Chinese + Latin characters."""
    candidates = (
        [
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/System/Library/Fonts/STHeiti Light.ttc",
            "/System/Library/Fonts/Supplemental/Songti.ttc",
            "/System/Library/Fonts/STHeiti Medium.ttc",
        ]
        if prefer_cjk
        else [
            "/System/Library/Fonts/Avenir Next.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/STHeiti Light.ttc",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def apply_signature(
    rgb_01: np.ndarray,
    title: str,
    signature: str = "葫芦天文 2026-11-28",
) -> np.ndarray:
    """
    Overlay a subtle gallery-style title (top-center, modest size) and
    bottom-right small signature onto a float32 [0, 1] RGB image.
    """
    h, w, _ = rgb_01.shape
    min_dim = min(h, w)

    # Render overlay on an RGBA canvas for crisp anti-aliasing & soft drop shadow
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    shadow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw_fg = ImageDraw.Draw(overlay)
    draw_sh = ImageDraw.Draw(shadow)

    # 1. Top-center target name (modest size: ~2.0% of image height, upper margin ~3.0%)
    if title:
        title_size = max(18, int(round(min_dim * 0.020)))
        has_cjk = any(ord(ch) > 127 for ch in title)
        font_title = _load_font(title_size, prefer_cjk=has_cjk)
        bbox = draw_fg.textbbox((0, 0), title, font=font_title)
        tw = bbox[2] - bbox[0]
        tx = (w - tw) * 0.5 - bbox[0]
        ty = h * 0.030 - bbox[1]
        draw_sh.text((tx + 2, ty + 2), title, font=font_title, fill=(0, 0, 0, 170))
        draw_fg.text((tx, ty), title, font=font_title, fill=(242, 244, 248, 215))

    # 2. Bottom-right small signature (~1.35% of image height)
    if signature:
        sig_size = max(14, int(round(min_dim * 0.0135)))
        font_sig = _load_font(sig_size, prefer_cjk=True)
        bbox = draw_fg.textbbox((0, 0), signature, font=font_sig)
        sw = bbox[2] - bbox[0]
        sh_h = bbox[3] - bbox[1]
        margin_x = w * 0.028
        margin_y = h * 0.024
        sx = w - margin_x - sw - bbox[0]
        sy = h - margin_y - sh_h - bbox[1]
        draw_sh.text((sx + 2, sy + 2), signature, font=font_sig, fill=(0, 0, 0, 175))
        draw_fg.text((sx, sy), signature, font=font_sig, fill=(235, 238, 245, 195))

    # Soften shadow and composite onto float32 RGB (preserving 16-bit precision elsewhere)
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=max(1.5, min_dim * 0.0012)))
    combined = Image.alpha_composite(shadow, overlay)
    ov_arr = np.asarray(combined, dtype=np.float32) / 255.0
    alpha = ov_arr[:, :, 3:4]
    fg_rgb = ov_arr[:, :, :3]
    out = rgb_01 * (1.0 - alpha) + fg_rgb * alpha
    return np.clip(out, 0.0, 1.0).astype(np.float32)


# =============================================================================
# 3. Target Driver
# =============================================================================

def enhance_target(
    target_name: str,
    output_root: str,
    bxt_runner: Optional[BXTv5Runner],
    args: argparse.Namespace,
) -> Dict[str, object]:
    t0 = time.time()
    safe_name = target_name.replace(" ", "_")
    out_dir = os.path.join(output_root, target_name)
    linear_path = os.path.join(out_dir, f"{safe_name}_stacked_linear.fit")
    bxt_fits_path = os.path.join(out_dir, f"{safe_name}_stacked_bxt.fit")

    if not os.path.exists(linear_path):
        print(f"  [Skip] Linear stack not found: {linear_path}")
        return {"target": target_name, "status": "missing_linear"}

    print(f"\n{'=' * 65}")
    print(f"Enhancing Target: {target_name}")
    print(f"{'=' * 65}")

    use_bxt = (not args.skip_bxt) and (bxt_runner is not None)

    if use_bxt and (not args.force_bxt) and os.path.exists(bxt_fits_path):
        print(f"  [BXT v5] Reusing cached BXT linear FITS: {bxt_fits_path}")
        cube, hdr = read_fits(bxt_fits_path)
        work_linear = np.transpose(cube, (1, 2, 0))
        already_cal = True
    elif use_bxt:
        print(f"  [1/3] Loading linear stack & pre-BXT ABE + Color Calibration...")
        cube, hdr = read_fits(linear_path)
        linear_rgb = np.transpose(cube, (1, 2, 0))
        cal_linear = remove_background_gradient(linear_rgb, grid_n=16, poly_deg=2)
        cal_linear = color_calibrate(cal_linear)

        print(
            f"  [2/3] Running BlurXTerminator v5 "
            f"(stars={args.bxt_stars}, halos={args.bxt_halos}, nonstellar={args.bxt_nonstellar}, "
            f"downscale={args.bxt_downscale})..."
        )
        t_bxt = time.time()
        work_linear = bxt_runner.run_linear(
            cal_linear,
            sharpen_stars=args.bxt_stars,
            adjust_halos=args.bxt_halos,
            psf_diameter=args.bxt_psf,
            auto_psf=0.0 if args.bxt_psf > 0 else 1.0,
            sharpen_nonstellar=args.bxt_nonstellar,
            downscale=args.bxt_downscale,
        )
        print(f"  [BXT v5] Done in {time.time() - t_bxt:.1f}s -> saving {bxt_fits_path}")
        meta = {
            "OBJECT": target_name,
            "BXTVER": "5",
            "BXTSTAR": args.bxt_stars,
            "BXTNSTR": args.bxt_nonstellar,
        }
        write_fits_rgb(bxt_fits_path, work_linear, meta=meta)
        already_cal = True
    else:
        print(f"  [Skip BXT] Loading linear stack: {linear_path}")
        cube, hdr = read_fits(linear_path)
        work_linear = np.transpose(cube, (1, 2, 0))
        already_cal = False

    print(
        f"  [3/3] Enhanced post-processing "
        f"(asinh={args.asinh_beta}, sat={args.saturation}, vib={args.vibrance}, contrast={args.contrast})..."
    )
    processed = enhanced_post_process(
        work_linear,
        already_calibrated=already_cal,
        target_bg=args.stretch_bg,
        asinh_beta=args.asinh_beta,
        saturation=args.saturation,
        vibrance=args.vibrance,
        contrast=args.contrast,
        denoise_strength=args.denoise,
    )

    if not getattr(args, "no_signature", False):
        title_text = getattr(args, "title", None) or target_name
        sig_text = getattr(args, "signature", "葫芦天文 2026-11-28")
        processed = apply_signature(processed, title=title_text, signature=sig_text)

    suffix = "bxt" if use_bxt else "enhanced"
    png_path = os.path.join(out_dir, f"{safe_name}_{suffix}_final.png")
    jpg_path = os.path.join(out_dir, f"{safe_name}_{suffix}_preview.jpg")

    u16 = np.clip(np.rint(processed * 65535.0), 0, 65535).astype(np.uint16)
    cv2.imwrite(png_path, cv2.cvtColor(u16, cv2.COLOR_RGB2BGR))

    u8 = np.clip(np.rint(processed * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="RGB").save(jpg_path, quality=95)

    dt = time.time() - t0
    print(f"  Completed {target_name} in {dt:.1f}s -> {jpg_path}")
    return {"target": target_name, "status": "ok", "elapsed_s": dt, "preview": jpg_path}


def discover_targets(output_root: str) -> List[str]:
    targets = []
    if not os.path.isdir(output_root):
        return targets
    for entry in sorted(os.listdir(output_root)):
        full = os.path.join(output_root, entry)
        safe = entry.replace(" ", "_")
        if os.path.isdir(full) and os.path.exists(os.path.join(full, f"{safe}_stacked_linear.fit")):
            targets.append(entry)
    return targets


def add_enhance_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--bxt-dir", default=DEFAULT_BXT_DIR, help=f"BXT v5 directory (default: {DEFAULT_BXT_DIR})")
    parser.add_argument("--bxt-compute", choices=["cpu", "all", "cpu_gpu", "cpu_ne"], default="cpu", help="Core ML compute unit (default: cpu)")
    parser.add_argument("--bxt-stars", type=float, default=0.5, help="BXT v5 sharpenStars p0 (0..1, default: 0.5)")
    parser.add_argument("--bxt-halos", type=float, default=0.0, help="BXT v5 adjustStarHalos p1 (0..1, default: 0.0)")
    parser.add_argument("--bxt-psf", type=float, default=0.0, help="Manual PSF diameter in px (0 = autoPSF)")
    parser.add_argument("--bxt-nonstellar", type=float, default=0.9, help="BXT v5 sharpenNonstellar p4 (0..1, default: 0.9)")
    parser.add_argument("--bxt-downscale", type=float, default=1.0, help="BXT downscale factor (default: 1.0)")
    parser.add_argument("--skip-bxt", action="store_true", help="Skip BXT v5 deconvolution")
    parser.add_argument("--force-bxt", action="store_true", help="Force re-running BXT v5 even if *_stacked_bxt.fit exists")
    parser.add_argument("--stretch-bg", type=float, default=0.095, help="Target stretched background level (default: 0.095)")
    parser.add_argument("--asinh-beta", type=float, default=16.0, help="Arcsinh color-preserving stretch factor (default: 16.0)")
    parser.add_argument("--saturation", type=float, default=1.50, help="Chroma saturation multiplier (default: 1.50)")
    parser.add_argument("--vibrance", type=float, default=0.40, help="Vibrance lift for muted nebula/star hues (default: 0.40)")
    parser.add_argument("--contrast", type=float, default=0.22, help="Gentle S-curve contrast strength (default: 0.22)")
    parser.add_argument("--denoise", type=float, default=0.45, help="Denoise strength 0..1 (default: 0.45)")
    parser.add_argument("--title", default=None, help="Override top-center title text (default: target name)")
    parser.add_argument("--signature", default="葫芦天文 2026-11-28", help="Bottom-right signature text")
    parser.add_argument("--no-signature", action="store_true", help="Disable title & signature overlay")


def main() -> None:
    parser = argparse.ArgumentParser(description="BXT v5 + Enhanced Astrophotography Post-Processing")
    parser.add_argument("--output-dir", default="output", help="Output directory containing stacked linear FITS")
    parser.add_argument("--target", nargs="*", help="Specific target name(s) to enhance")
    add_enhance_args(parser)
    args = parser.parse_args()

    targets = args.target if args.target else discover_targets(args.output_dir)
    if not targets:
        print(f"No stacked linear FITS found in {args.output_dir}")
        sys.exit(1)

    bxt_runner = None
    if not args.skip_bxt:
        # Only load the 190MB Core ML model if at least one target needs BXT inference
        need_model = args.force_bxt or any(
            not os.path.exists(os.path.join(args.output_dir, t, f"{t.replace(' ', '_')}_stacked_bxt.fit"))
            for t in targets
        )
        if need_model:
            bxt_runner = BXTv5Runner(args.bxt_dir, compute=args.bxt_compute)
        else:
            # Dummy non-None sentinel? No, create lightweight marker or just pass runner=True?
            # Actually enhance_target checks bxt_runner is not None to know use_bxt=True;
            # let's load only if needed by passing a lazy loader!
            class _CachedOnly:
                pass
            bxt_runner = _CachedOnly()  # type: ignore

    print(f"Enhancing {len(targets)} target(s): {targets}")
    for t in targets:
        enhance_target(t, args.output_dir, bxt_runner, args)


if __name__ == "__main__":
    main()
