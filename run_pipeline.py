#!/usr/bin/env python3
"""
Master End-to-End Astrophotography Pipeline
-------------------------------------------
Chains the full workflow in one command:
  Stage 1 (astro_stack.py):
    - Wind-trail & FWHM star quality analysis and rejection
    - Geometric triangle star registration & RGGB debayering
    - Memory-efficient background-normalized Kappa-Sigma stacking
    -> saves `output/<target>/<target>_stacked_linear.fit` + `quality_report.csv`

  Stage 2 (astro_enhance.py):
    - Pre-BXT Automatic Background Extraction (ABE) + Star Color Calibration
    - BlurXTerminator v5 AI deconvolution (/Users/xlisp/PyPro/bxt-hack/v5)
    -> saves `output/<target>/<target>_stacked_bxt.fit`
    - Enhanced deep-sky post-processing (Arcsinh + MTF + Vibrance & Saturation boost
      + gentle denoising + S-curve contrast)
    -> saves `output/<target>/<target>_bxt_final.png` & `*_bxt_preview.jpg`

Smart caching:
  - Reuses existing `*_stacked_linear.fit` unless `--force-stack` is set.
  - Reuses existing `*_stacked_bxt.fit` unless `--force-bxt` is set.
  - Auto-switches to `/opt/anaconda3/bin/python3` if `coremltools` is not in current Python.

Examples:
  python3 run_pipeline.py                              # Run full pipeline on all targets
  python3 run_pipeline.py --target "M 42" "NGC 1333"   # Run on specific targets
  python3 run_pipeline.py --target "Alnitak" --force-stack --max-elong 1.22
  python3 run_pipeline.py --saturation 1.65 --vibrance 0.45   # Instant re-tune (uses cache)
"""

import argparse
import glob
import os
import sys
import time
from pathlib import Path

ANACONDA_PYTHON = "/opt/anaconda3/bin/python3"


def _ensure_coreml_python() -> None:
    """If BXT is enabled and current Python lacks coremltools, re-exec with Anaconda Python."""
    if "--skip-bxt" in sys.argv:
        return
    try:
        import coremltools  # noqa: F401
        return
    except ImportError:
        if os.path.exists(ANACONDA_PYTHON) and os.path.realpath(sys.executable) != os.path.realpath(ANACONDA_PYTHON):
            print(f"[Pipeline] Switching to {ANACONDA_PYTHON} for Core ML (BXT v5) support...")
            os.execv(ANACONDA_PYTHON, [ANACONDA_PYTHON] + sys.argv)


_ensure_coreml_python()

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import astro_enhance  # noqa: E402
import astro_stack  # noqa: E402


def discover_input_targets(input_dir: str, output_dir: str) -> list:
    targets = []
    out_base = os.path.basename(os.path.normpath(output_dir))
    for entry in sorted(os.listdir(input_dir)):
        full = os.path.join(input_dir, entry)
        if os.path.isdir(full) and not entry.startswith(".") and entry != out_base:
            if glob.glob(os.path.join(full, "*.fit")) or glob.glob(os.path.join(full, "*.fits")):
                targets.append(entry)
    return targets


def main() -> None:
    parser = argparse.ArgumentParser(
        description="End-to-End Astrophotography Pipeline: Wind-Filter -> Stack -> BXT v5 -> Enhanced Post-Process"
    )
    # General
    parser.add_argument("--input-dir", default=".", help="Root directory containing target folders (default: .)")
    parser.add_argument("--output-dir", default="output", help="Output directory (default: ./output)")
    parser.add_argument("--target", nargs="*", help="Specific target folder name(s) to process")
    parser.add_argument("--force-stack", action="store_true", help="Force re-stacking even if *_stacked_linear.fit exists")
    parser.add_argument("--skip-enhance", action="store_true", help="Only run stacking (skip BXT v5 & enhanced post-processing)")

    # Stage 1: Stacking arguments
    stack_grp = parser.add_argument_group("Stage 1: Wind-Trail Rejection & Stacking")
    stack_grp.add_argument("--max-elong", type=float, default=1.35, help="Max median star elongation (default: 1.35)")
    stack_grp.add_argument("--fwhm-factor", type=float, default=1.38, help="Max FWHM multiplier vs sharpest frames (default: 1.38)")
    stack_grp.add_argument("--min-star-ratio", type=float, default=0.45, help="Min star count ratio vs 75th percentile (default: 0.45)")
    stack_grp.add_argument("--kappa", type=float, default=2.5, help="Kappa-sigma clipping threshold (default: 2.5)")
    stack_grp.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 4), help="Parallel worker threads")

    # Stage 2: BXT v5 + Enhanced Post-Processing arguments
    enh_grp = parser.add_argument_group("Stage 2: BXT v5 Deconvolution & Enhanced Post-Processing")
    astro_enhance.add_enhance_args(enh_grp)

    args = parser.parse_args()
    args.reprocess_only = False  # used by astro_stack.process_target

    targets = args.target if args.target else discover_input_targets(args.input_dir, args.output_dir)
    if not targets:
        print("No target folders with FITS files found.")
        sys.exit(1)

    t_all = time.time()
    print("=" * 70)
    print(f"MASTER ASTROPHOTOGRAPHY PIPELINE | {len(targets)} target(s): {targets}")
    print("=" * 70)

    # ------------------------------------------------------------------
    # Stage 1: Stacking (reuse cached *_stacked_linear.fit if present)
    # ------------------------------------------------------------------
    stack_results = {}
    for target_name in targets:
        safe = target_name.replace(" ", "_")
        linear_path = os.path.join(args.output_dir, target_name, f"{safe}_stacked_linear.fit")
        target_dir = os.path.join(args.input_dir, target_name)

        if (not args.force_stack) and os.path.exists(linear_path):
            print(f"[Stage 1] {target_name}: reusing existing linear stack -> {linear_path}")
            stack_results[target_name] = {"cached": True}
        else:
            if not os.path.isdir(target_dir):
                print(f"[Stage 1] {target_name}: input folder not found ({target_dir}), skipping.")
                continue
            stack_results[target_name] = astro_stack.process_target(target_dir, args.output_dir, args)

    if args.skip_enhance:
        print(f"\nAll done (stack-only) in {time.time() - t_all:.1f}s.")
        return

    # ------------------------------------------------------------------
    # Stage 2: BXT v5 Deconvolution + Enhanced High-Saturation Post-Proc
    # ------------------------------------------------------------------
    bxt_runner = None
    if not args.skip_bxt:
        need_model = args.force_bxt or args.force_pcc or any(
            not os.path.exists(os.path.join(args.output_dir, t, f"{t.replace(' ', '_')}_stacked_bxt.fit"))
            for t in targets
        )
        if need_model:
            bxt_runner = astro_enhance.BXTv5Runner(args.bxt_dir, compute=args.bxt_compute)
        else:
            class _CachedOnly:
                pass
            bxt_runner = _CachedOnly()  # type: ignore

    enh_results = []
    for target_name in targets:
        res = astro_enhance.enhance_target(target_name, args.output_dir, bxt_runner, args, input_dir=args.input_dir)
        enh_results.append(res)

    print("\n" + "=" * 70)
    print(f"PIPELINE COMPLETE in {time.time() - t_all:.1f}s")
    print("=" * 70)
    for r in enh_results:
        status = r.get("status", "unknown")
        if status == "ok":
            print(f"  {r['target']:12s} | OK ({r['elapsed_s']:5.1f}s) -> {r['preview']}")
        else:
            print(f"  {r['target']:12s} | {status}")


if __name__ == "__main__":
    main()
