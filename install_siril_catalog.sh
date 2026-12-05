#!/usr/bin/env bash
set -euo pipefail

DEST_DIR="$HOME/Library/Application Support/org.siril.Siril/siril"
CFG_FILE="$DEST_DIR/config.1.4.ini"
CAT_NAME="siril_cat_healpix8_astro.dat"
BZ2_NAME="${CAT_NAME}.bz2"
BZ2_PATH="$DEST_DIR/$BZ2_NAME"
DAT_PATH="$DEST_DIR/$CAT_NAME"

mkdir -p "$DEST_DIR"

echo "============================================================"
echo "Siril 本地 Gaia 天文测量星表（Local Astrometry）离线安装脚本"
echo "目标路径: $DAT_PATH"
echo "============================================================"

if [ -f "$DAT_PATH" ] && [ -s "$DAT_PATH" ]; then
  echo "[OK] 已检测到本地星表文件: $DAT_PATH"
else
  # 官方镜像列表（避开被拦截的 zenodo.org；支持断点续传与终端代理）
  URLS=(
    "https://huggingface.co/datasets/siril-spcc/gaia/resolve/main/${BZ2_NAME}"
    "http://siril-spcc-public-az-mumbai.s3-website.ap-south-mum.io.cloud.ovh.net/${BZ2_NAME}"
    "http://siril-spcc-public-lz-man.s3-website.eu-west-lz-mnc-a.cloud.ovh.net/${BZ2_NAME}"
    "http://gaia.wheep.co.uk/${BZ2_NAME}"
    "https://zenodo.org/records/14692304/files/${BZ2_NAME}"
  )

  DOWNLOADED=0
  for url in "${URLS[@]}"; do
    echo ""
    echo "[尝试下载] $url"
    if curl -fL -C - --connect-timeout 15 --retry 2 -o "$BZ2_PATH" "$url"; then
      # 简单校验是否为合法 bzip2 文件头 ("BZh")
      if head -c 3 "$BZ2_PATH" | grep -q "BZh"; then
        echo "[成功] 已下载: $BZ2_PATH"
        DOWNLOADED=1
        break
      else
        echo "[跳过] 该镜像未提供此文件或返回非 bz2 数据，切换下一个镜像..."
        rm -f "$BZ2_PATH"
      fi
    else
      echo "[失败] 无法从此镜像下载，切换下一个镜像..."
    fi
  done

  if [ "$DOWNLOADED" -ne 1 ]; then
    echo ""
    echo "[错误] 所有镜像均下载失败。"
    echo "如果您有代理，请在终端先设置代理后再运行，例如："
    echo "  export https_proxy=http://127.0.0.1:7890 http_proxy=http://127.0.0.1:7890"
    echo "  bash install_siril_catalog.sh"
    echo ""
    echo "或者手动用浏览器下载后放到以下目录再运行本脚本："
    echo "  下载地址: https://zenodo.org/records/14692304/files/${BZ2_NAME}"
    echo "  放置路径: $BZ2_PATH"
    exit 1
  fi

  echo ""
  echo "[解压中] 正在解压 ${BZ2_NAME}（文件较大，请稍候）..."
  bunzip2 -f "$BZ2_PATH"
  echo "[完成] 已解压到: $DAT_PATH"
fi

# 自动写入 Siril 1.4 配置文件
if [ -f "$CFG_FILE" ]; then
  if grep -q "^catalogue_gaia_astro=" "$CFG_FILE"; then
    python3 -c "
from pathlib import Path
p = Path('$CFG_FILE')
txt = p.read_text(encoding='utf-8')
lines = []
for ln in txt.splitlines():
    if ln.startswith('catalogue_gaia_astro='):
        lines.append('catalogue_gaia_astro=$DAT_PATH')
    else:
        lines.append(ln)
p.write_text('\n'.join(lines) + '\n', encoding='utf-8')
"
    echo "[配置已更新] $CFG_FILE -> catalogue_gaia_astro=$DAT_PATH"
  fi
fi

echo ""
echo "全部完成！重启 Siril 后，Tools -> Astrometry -> Image Plate Solver 即可选 Local 离线解析。"
echo "现在也可以直接在终端跑全套流水线："
echo "  python3 run_pipeline.py --force-pcc"
