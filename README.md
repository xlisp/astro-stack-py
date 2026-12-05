# 深空天文摄影 FITS 全流程处理流水线（筛片 + 叠加 + BXT v5 + 增强后期 + 签名）

针对 **2026-11-28 ~ 2026-11-29 大风夜** 拍摄的深空 FITS 亮场数据编写的一体化自动化处理工程，包含三个模块化脚本：

- [`run_pipeline.py`](./run_pipeline.py)：**总控一键流水线**，自动串联叠加、BXT v5 去卷积、自然饱和度增强与签名水印；具备智能缓存（自动复用已生成的线性堆栈与 BXT 结果），并在需要 Core ML 时自动切换至 `/opt/anaconda3/bin/python3`。
- [`astro_stack.py`](./astro_stack.py)：**大风筛片、星点配准与低内存 Kappa-Sigma 叠加**。
- [`astro_enhance.py`](./astro_enhance.py)：**BXT v5 去卷积（信噪比安全混合）+ 增强后期 + 作品签名**。

---

## 拍摄器材与数据信息（来自 FITS Header）

- **主相机**：ZWO ASI533MC Pro（3008 × 3008，16-bit，`BAYERPAT = RGGB`，Gain 460，Offset 70，制冷 0°C）
- **导星相机**：ZWO ASI462MC
- **控制端**：ZWO ASIAIR Mini + EQMod Mount
- **光学焦距**：约 1197 mm（像元 3.76 μm，像素采样约 `0.65"/px`）
- **拍摄日期**：2026-11-28 晚至 2026-11-29 凌晨（大风天气，存在明显阵风拉线与高频风振）
- **数据总量**：9 个深空目标，共 **827 帧** FITS 亮场

---

## 完整处理流程

### 第一阶段：大风筛片、对齐与叠加（`astro_stack.py`）
1. **风振拉线检测与自动剔片**
   - 对原始 Bayer 图像做 2×2 亮度合并，扣除平滑背景后计算星点二阶矩：
     - **椭圆度（`med_elong`）**：抓方向性风吹拉线（默认 `> 1.35` 剔除）。
     - **半高全宽（`med_fwhm`）**：抓高频风振导致的星点发胖（高于最锐利 15% 帧基线 `1.38×` 剔除）。
     - **星点数量（`n_stars`）**：抓阵风剧烈抖动或薄云遮挡（低于 75 分位 `45%` 剔除）。
   - 自动选取综合评分最高帧为参考帧，按 `1 / (FWHM² × elong²)` 分配质量权重。
2. **解拜耳与亚像素配准**
   - 针对 `RGGB` 拜耳排布使用 OpenCV `COLOR_BAYER_BG2RGB` 解马赛克。
   - 基于亮星三角形星群几何哈希（`cKDTree`）+ RANSAC 相似变换实现亚像素精确配准。
3. **背景归一化 + 低内存 Kappa-Sigma 叠加**
   - 逐帧对天光背景和信号尺度做线性归一化，通过磁盘 `memmap` + 192 行分条带向量化迭代 Kappa-Sigma 裁剪（`kappa = 2.5`）完成加权叠加，自动裁切公共重叠区，输出 32 位浮点线性 FITS（`*_stacked_linear.fit`）。

### 第二阶段：Siril 星表光度校色（PCC）+ BXT v5 去卷积 + 增强后期 + 签名（`astro_enhance.py`）
1. **去卷积前线性预处理 & Siril 星表光度色彩校准（PCC）**
   - 16×16 网格 2 阶多项式 **ABE 背景渐变消除**。
   - 自动写入/补全 `RA`、`DEC`、`FOCALLEN`、`XPIXSZ`、`YPIXSZ` 天文头，调用本机 `/Applications/Siril.app/Contents/MacOS/siril-cli` 执行：
     - `platesolve`（优先使用 Siril 本地 Gaia 星表离线解析，未安装时自动回退在线 Gaia / NOMAD / APASS）
     - `pcc`（**Photometric Color Calibration**，以星表中真实恒星光谱色温为准做科学白平衡与背景中性化）
   - 校准结果缓存为 `*_stacked_pcc.fit`；若当前环境无本地星表且离线，会自动提示安装方式并回退内置星点校色，确保流水线不中断。
2. **BlurXTerminator v5 AI 去卷积**
   - 直接调用 `/Users/xlisp/PyPro/bxt-hack/v5/BlurXTerminator.5.mlpackage`（Core ML，CPU 模式 + 可逆 STF 预拉伸）。
   - 采用柔和自然的光学去卷积参数（默认 `sharpenStars=0.25`, `sharpenNonstellar=0.35`, `autoPSF=1`），并引入 **信噪比 + 核心保护混合（`blend_bxt_snr_safe`, 默认 `0.65`）**：
     - 暗天光背景（`< 2σ`）保持原图平滑天光，防止把背景噪点锐化成假彩噪；
     - 极亮星云核心（如 `M 42` 中心）平滑滚降保护，杜绝高亮色斑与振铃。
   - 输出线性去卷积结果 `*_stacked_bxt.fit` 供缓存复调或导入 PixInsight/Siril。
3. **自然增强后期与作品签名**
   - SCNR 去绿噪 → 保色 `Arcsinh`（`beta=10`）+ MTF 自动拉伸（背景锚定 `0.090`）→ Lab 空间双尺度色度降噪与暗部中性化 → 轻度 CLAHE（12% 融合）→ **背景与高亮双保护的自然饱和度/色度提升**（`saturation=1.32`, `vibrance=0.18`）→ 柔和 S 曲线对比度（`0.12`）。
   - **签名水印**：画面顶部居中偏上以适中字号标注星体名称，右下角小字标注 `葫芦天文 2026-11-28`（带柔和阴影，不影响线性 FITS 科学数据）。

---

## 批量处理记录（共 827 帧，保留 457 帧，剔除 370 帧）

| 目标 | 单帧曝光 | 保留 / 总帧数 | 剔除帧数 | 累计有效曝光 | 参考帧 FWHM | 输出目录 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Alnitak**（参宿一 & 火焰星云） | 10 s | 43 / 100 | 57 | 430 s | 6.28 px | [`output/Alnitak/`](./output/Alnitak/) |
| **M 1**（蟹状星云） | 10 s | 20 / 36 | 16 | 200 s | 6.11 px | [`output/M 1/`](./output/M%201/) |
| **M 37**（御夫座疏散星团） | 5 s | 7 / 14 | 7 | 35 s | 6.07 px | [`output/M 37/`](./output/M%2037/) |
| **M 42**（猎户座大星云） | 2 s / 10 s* | 51 / 72 | 21 | 102 s | 6.40 px | [`output/M 42/`](./output/M%2042/) |
| **M 45**（昴星团） | 10 s | 51 / 100 | 49 | 510 s | 6.86 px | [`output/M 45/`](./output/M%2045/) |
| **M 74**（幻影星系） | 10 s | 85 / 100 | 15 | 850 s | 6.99 px | [`output/M 74/`](./output/M%2074/) |
| **NGC 1333**（胚胎星云） | 10 s | 144 / 200 | 56 | 1440 s | 5.86 px | [`output/NGC 1333/`](./output/NGC%201333/) |
| **NGC 2024**（火焰星云） | 10 s | 31 / 100 | 69 | 310 s | 8.16 px | [`output/NGC 2024/`](./output/NGC%202024/) |
| **NGC 404**（奎宿九之幽灵） | 10 s | 25 / 105 | 80 | 250 s | 7.22 px | [`output/NGC 404/`](./output/NGC%20404/) |

> \* `M 42` 中 2 帧 10s 曝光均因严重风吹拉线被自动剔除，保留的 51 帧均为 2s 曝光。

### 每个目标的输出文件（`output/<目标名>/`）

- `*_stacked_linear.fit`：32 位浮点线性 RGB FITS（原始叠加结果）
- `*_stacked_bxt.fit`：32 位浮点线性 RGB FITS（ABE + 白平衡 + BXT v5 柔和去卷积后）
- `*_bxt_final.png`：16 位无损最终成品（含增强后期与签名）
- `*_bxt_preview.jpg`：高清最终预览图（含增强后期与签名）
- `*_processed.png` / `*_preview.jpg`：未跑 BXT 的基础版本（便于前后对比）
- `quality_report.csv`：逐帧质检明细（星点数、椭圆度、FWHM、权重、剔除原因）

---

## 常用命令

```bash
# 1. 一键跑全流程（所有目标：自动复用已有叠加与 BXT 缓存，仅跑缺失步骤）
python3 run_pipeline.py

# 2. 只处理指定目标
python3 run_pipeline.py --target "M 42" "M 1"

# 3. 调整饱和度 / 拉伸 / 签名并秒级重新出图（自动复用 *_stacked_bxt.fit，几秒出图）
python3 run_pipeline.py --target "M 42" --saturation 1.38 --vibrance 0.22 --asinh-beta 11

# 4. 自定义顶部标题或关闭签名
python3 run_pipeline.py --target "M 42" --title "M 42 · Orion Nebula" --signature "葫芦天文 2026-11-28"
python3 run_pipeline.py --target "M 42" --no-signature

# 5. 使用 Siril 星表光度校色（platesolve + PCC）重跑全部目标（建议在已装好本地 Gaia 星表或联网终端运行）
python3 run_pipeline.py --force-pcc

# 指定星表（localgaia / nomad / apass / gaia / auto）
python3 run_pipeline.py --target "M 42" --force-pcc --pcc-catalog localgaia

# 6. 强制重跑 BXT v5（修改去卷积参数时需加 --force-bxt）
python3 run_pipeline.py --target "M 74" --force-bxt --bxt-stars 0.20 --bxt-nonstellar 0.30 --bxt-blend 0.60

# 7. 收紧大风拉线阈值并强制重新叠加 + 全流程
python3 run_pipeline.py --target "Alnitak" --force-stack --force-pcc --max-elong 1.22
```

### 核心参数速查

| 参数 | 默认值 | 说明 |
| :--- | :---: | :--- |
| `--max-elong` | `1.35` | 筛片最大星点椭圆度（越小对拉线越严格） |
| `--fwhm-factor` | `1.38` | 筛片最大 FWHM 相对最锐利帧倍数 |
| `--kappa` | `2.5` | Kappa-Sigma 叠加裁剪阈值 |
| `--pcc-catalog` | `auto` | Siril `platesolve`/`pcc` 星表（`auto` 优先本地 Gaia，可选 `localgaia`/`nomad`/`apass`/`gaia`） |
| `--force-pcc` / `--skip-pcc` | `False` | 强制重跑 Siril PCC（及后续 BXT）/ 跳过 Siril PCC |
| `--bxt-stars` | `0.25` | BXT v5 恒星锐化强度（`p0`，`0~1`） |
| `--bxt-nonstellar` | `0.35` | BXT v5 星云/星系非恒星锐化（`p4`，`0~1`） |
| `--bxt-blend` | `0.65` | 信噪比安全混合比例（`0~1`，暗背景自动保护） |
| `--asinh-beta` | `10.0` | Arcsinh 保色拉伸强度 |
| `--saturation` | `1.32` | 背景/高亮双保护的色彩饱和度倍率 |
| `--vibrance` | `0.18` | 自然鲜艳度提升 |
| `--contrast` | `0.12` | 柔和 S 曲线对比度 |
| `--denoise` | `0.55` | Lab 色度与暗部降噪强度 |
| `--signature` | `葫芦天文 2026-11-28` | 右下角签名文字 |
| `--force-stack` / `--force-bxt` | `False` | 强制重新叠加 / 强制重跑 BXT v5 |
