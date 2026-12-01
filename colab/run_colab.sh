#!/usr/bin/env bash
# DeskCheck —— Colab 端一键训练脚本
#
# 由 colab/deskcheck_train_colab.ipynb 调用, 也可以在 Colab 终端里直接跑:
#     bash /content/deskcheck/colab/run_colab.sh
#
# 环境变量(全部可选):
#   ROOT       工作根目录, 默认 /content/deskcheck
#   ARM        实验臂名, 默认 baseline
#   MEMBER     成员标识(写进归档目录名), 默认 colab
#   DO_EVAL    1=训练完自动评测 val/test, 默认 1
#   ULTRA_VER  ultralytics 版本, 默认 8.4.224 —— **三人必须一致**, 8.4.219 起 AP 规则变过
#   OUT        产物 zip 输出路径, 默认 /content/deskcheck_results.zip
#
# 产物:
#   $ROOT/analysis/runs/<成员>/<臂名>__<时间戳>/   训练与评测结果
#   $OUT                                          上述目录的压缩包, 用于回传
set -euo pipefail

ROOT="${ROOT:-/content/deskcheck}"
ARM="${ARM:-baseline}"
MEMBER="${MEMBER:-colab}"
DO_EVAL="${DO_EVAL:-1}"
ULTRA_VER="${ULTRA_VER:-8.4.224}"
OUT="${OUT:-/content/deskcheck_results.zip}"

cd "$ROOT"

echo "=============================================="
echo " DeskCheck 训练  arm=$ARM  member=$MEMBER"
echo " ultralytics 目标版本 = $ULTRA_VER"
echo "=============================================="

# ---------------------------------------------------------------- 1. 硬件与依赖
echo "--- 运行环境 ---"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || echo "(无 GPU)"
free -g | head -2
python3 -V

echo "--- 安装 ultralytics==${ULTRA_VER} (三人必须同版本) ---"
pip install -q "ultralytics==${ULTRA_VER}" 2>&1 | tail -3
python3 -c "import ultralytics, torch; print('ultralytics', ultralytics.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"

# ---------------------------------------------------------------- 2. 数据自检
echo "--- 数据自检 ---"
python3 - <<'PY'
import os
from pathlib import Path
root = os.environ.get("ROOT", "/content/deskcheck")
missing = 0
total = 0
for split in ("train", "val", "test"):
    p = Path(root) / "splits" / f"{split}.txt"
    lines = [l.strip() for l in p.read_text().splitlines() if l.strip()]
    total += len(lines)
    miss = [l for l in lines if not Path(l).exists()]
    missing += len(miss)
    print(f"  {split}: {len(lines)} 张, 缺失 {len(miss)}")
print(f"  合计 {total} 张, 缺失 {missing}")
if missing:
    raise SystemExit("数据不完整, 请先解压 deskcheck_data.zip")
PY

# ---------------------------------------------------------------- 3. 训练
echo "--- 开始训练 ---"
EXTRA=""
if [ "$DO_EVAL" = "1" ]; then EXTRA="--eval"; fi
python3 tools/run_experiment.py --arm "$ARM" --member "$MEMBER" $EXTRA

# ---------------------------------------------------------------- 4. 打包回传
echo "--- 打包产物 ---"
RUN_DIR=$(ls -dt "$ROOT"/analysis/runs/"$MEMBER"/"$ARM"__* 2>/dev/null | head -1)
if [ -n "$RUN_DIR" ]; then
  rm -f "$OUT"
  (cd "$(dirname "$RUN_DIR")" && zip -qr "$OUT" "$(basename "$RUN_DIR")")
  echo "产物包: $OUT  ($(du -h "$OUT" | cut -f1))"
  if [ -d /content/drive ]; then
    DEST="/content/drive/MyDrive/COMP4423_T2/deskcheck"
    mkdir -p "$DEST"
    cp "$OUT" "$DEST/$(basename "$OUT" .zip)_$(date +%Y%m%d-%H%M%S).zip"
    echo "已回传到: $DEST"
  else
    echo "(未挂载 Drive, 请手动下载 $OUT)"
  fi
fi

echo "=============================================="
echo " 完成。指标表: analysis/runs/$MEMBER/$ARM__*/eval_*.csv"
echo "=============================================="
