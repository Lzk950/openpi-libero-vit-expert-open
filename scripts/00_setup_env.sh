#!/bin/bash
# =============================================================================
# 00_setup_env.sh —— 从零搭好 openpi + LIBERO-10 环境（单卡 24GB）
#
# 用法：
#   bash 00_setup_env.sh /root/gpufree-data        # 参数是数据盘挂载点
#
# 全程幂等：已装好的步骤会自动跳过，中断后重跑不重复劳动。
# 预计耗时：30~60 分钟（主要在 uv sync 装 427 个包 + 下载 12GB 权重）
# =============================================================================
set -euo pipefail

ROOT="${1:-/root/gpufree-data}"
PROJECT_ROOT="$ROOT/openpi_libero"
OPENPI_DIR="$PROJECT_ROOT/openpi"
VENV="$OPENPI_DIR/.venv"
PY="$VENV/bin/python"

echo "========================================================"
echo " openpi LIBERO-10 环境搭建"
echo " 数据盘: $ROOT"
echo " 项目根: $PROJECT_ROOT"
echo "========================================================"

# ---------------------------------------------------------------------------
# [1/8] 系统依赖
#   libegl1 / libgl1-mesa-dri  —— MuJoCo 无头渲染（评测必需，缺了会报 GL 错误）
#   ffmpeg                      —— 评测视频编码
#   aria2                       —— 权重下载（比 gsutil 快 4~5 倍，见 docs/坑清单.md 坑 3）
# ---------------------------------------------------------------------------
echo ""
echo "[1/8] 系统依赖"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq 2>/dev/null || true
apt-get install -y -qq \
    git curl unzip aria2 ffmpeg \
    libegl1 libegl-mesa0 libgl1 libgl1-mesa-dri libglew-dev \
    build-essential 2>/dev/null || true

# ---------------------------------------------------------------------------
# [2/8] uv（Python 包管理器，比 pip 快很多）
# ---------------------------------------------------------------------------
echo ""
echo "[2/8] uv"
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
command -v uv >/dev/null 2>&1 || { echo "✗ uv 安装失败，重开 shell 后重跑本脚本"; exit 1; }
uv --version

# ---------------------------------------------------------------------------
# [3/8] 拉取 openpi 源码
#   锁定 commit 215abfb2（2026-08-24），本实验基于此版本
#   国内用 gh-proxy 加速；能直连 GitHub 就把 GIT_PROXY 设为空
# ---------------------------------------------------------------------------
echo ""
echo "[3/8] openpi 源码"
OPENPI_COMMIT="215abfb217dbac7d5f1273282331b9b1866c0479"
GIT_PROXY="${GIT_PROXY:-https://gh-proxy.com/https://github.com/}"

if [ ! -d "$OPENPI_DIR/.git" ]; then
    mkdir -p "$PROJECT_ROOT"
    git clone "${GIT_PROXY}https://github.com/Physical-Intelligence/openpi.git" "$OPENPI_DIR"
fi
cd "$OPENPI_DIR"
git fetch --all --tags 2>/dev/null || true
git checkout "$OPENPI_COMMIT" 2>/dev/null || {
    echo "  ⚠ 未能 checkout 到指定 commit，使用当前 HEAD"
    git log -1 --format='  当前: %H %ci'
}

# git 代理（uv sync 拉 GitHub 依赖时必需）
git config --global url."$GIT_PROXY".insteadOf "https://github.com/"

# ---------------------------------------------------------------------------
# [4/8] 应用本实验对 openpi 的修改（关键！）
#   官方仓库不能直接跑本实验，必须打这些补丁：
#     - config.py    新增 pi05_libero_vit_expert_open / pi05_libero_low_mem_finetune 配置
#     - gemma.py     LoRA alpha 16 -> 32
#     - pi0_config.py 去掉 pytorch_compile_mode（与当前 flax 版本冲突）
#     - optimizer.py 支持 mu_dtype="bfloat16"（24GB 跑全参训练的必要条件）
#   详见 patches/README.md
# ---------------------------------------------------------------------------
echo ""
echo "[4/8] 应用 openpi 补丁"
PATCH_DIR="$(cd "$(dirname "$0")/.." && pwd)/patches"
if [ -d "$PATCH_DIR" ]; then
    for p in "$PATCH_DIR"/*.patch; do
        [ -e "$p" ] || continue
        name=$(basename "$p")
        # 幂等：已打过就跳过
        if git apply --check --reverse "$p" 2>/dev/null; then
            echo "  已应用，跳过: $name"
        elif git apply --check "$p" 2>/dev/null; then
            git apply "$p"
            echo "  ✓ 已应用: $name"
        else
            echo "  ⚠ 无法应用（可能版本不匹配）: $name"
            echo "    请手动参考 patches/README.md 修改"
        fi
    done
else
    echo "  ⚠ 未找到 patches 目录: $PATCH_DIR"
    echo "    请确认仓库完整克隆"
fi

# ---------------------------------------------------------------------------
# [5/8] Python 虚拟环境 + 依赖
#   Python 3.11（openpi 要求 >=3.11；tensorflow-cpu 2.15 只有 cp311 wheel）
# ---------------------------------------------------------------------------
echo ""
echo "[5/8] venv + 依赖（首次约 427 个包，比较慢）"
export UV_CACHE_DIR="$PROJECT_ROOT/.cache/uv"
export UV_INDEX_URL="${UV_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
export GIT_LFS_SKIP_SMUDGE=1

if [ ! -x "$PY" ]; then
    uv venv "$VENV" --python 3.11
fi
uv sync 2>&1 | tail -20

# ---------------------------------------------------------------------------
# [6/8] 安装 LIBERO（评测基准，含 BDDL 任务定义与仿真环境）
# ---------------------------------------------------------------------------
echo ""
echo "[6/8] LIBERO"
LIBERO_DIR="$PROJECT_ROOT/LIBERO"
if [ ! -d "$LIBERO_DIR" ]; then
    git clone "${GIT_PROXY}https://github.com/Lifelong-Robot-Learning/LIBERO.git" "$LIBERO_DIR"
fi
cd "$LIBERO_DIR"
if ! "$PY" -c "import libero" 2>/dev/null; then
    uv pip install -e . 2>&1 | tail -5 || pip install -e . 2>&1 | tail -5
fi
# LIBERO 的资产与初始状态文件
"$PY" -c "
from libero.libero import benchmark
b = benchmark.get_benchmark_dict()['libero_10']()
print('  LIBERO-10 任务数:', b.n_tasks)
" 2>&1 | grep -v -i 'warning\|macro' || echo "  ⚠ LIBERO 自检失败，见 docs/坑清单.md"

# ---------------------------------------------------------------------------
# [7/8] 下载 pi05_base 预训练权重（12GB）
#   关键：用 aria2 多线程，不要用 gsutil -m（实测 0.6MB/s vs 2.8MB/s）
#   关键：目标路径必须是 OPENPI_DATA_HOME/openpi-assets/checkpoints/pi05_base/params
#         下错位置 openpi 永远找不到（坑清单 坑 1）
# ---------------------------------------------------------------------------
echo ""
echo "[7/8] pi05_base 权重（12GB）"
export OPENPI_DATA_HOME="$PROJECT_ROOT/.cache/openpi"
BASE_CKPT="$OPENPI_DATA_HOME/openpi-assets/checkpoints/pi05_base/params"
BUCKET_URL="https://storage.googleapis.com/openpi-assets/checkpoints/pi05_base/params"

if [ -d "$BASE_CKPT" ]; then
    echo "  权重已存在: $(du -sh "$BASE_CKPT" | cut -f1)，跳过"
else
    DEST="$BASE_CKPT.partial"
    mkdir -p "$DEST"
    echo "  生成对象清单（gsutil）..."
    GSUTIL=$(command -v gsutil || echo /opt/conda/bin/gsutil)
    if [ -x "$GSUTIL" ] || command -v gsutil >/dev/null 2>&1; then
        timeout 120 "$GSUTIL" ls -r "gs://openpi-assets/checkpoints/pi05_base/params" 2>/dev/null \
            | grep '^gs://' | grep -v '/$' > /tmp/pi05_objects.txt || true
    fi
    OBJ=$(wc -l < /tmp/pi05_objects.txt 2>/dev/null || echo 0)

    if [ "$OBJ" -lt 5 ]; then
        echo "  ⚠ gsutil 清单获取失败，改用 HF 镜像下载"
        "$PY" - <<'PYEOF'
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from huggingface_hub import snapshot_download
p = snapshot_download(
    repo_id="Felix-Zhenghao/pi05_base",
    local_dir=os.environ["OPENPI_DATA_HOME"] + "/openpi-assets/checkpoints/pi05_base",
    allow_patterns=["params/*"],
)
print("  下载完成:", p)
PYEOF
    else
        echo "  对象数: $OBJ，aria2 下载中（12GB，国内约 2~3MB/s）..."
        rm -f /tmp/pi05_aria2.txt
        while read -r obj; do
            rel=${obj#"gs://openpi-assets/checkpoints/pi05_base/params"/}
            printf '%s\n  out=%s\n' "$BUCKET_URL/$rel" "$rel" >> /tmp/pi05_aria2.txt
        done < /tmp/pi05_objects.txt
        cd "$DEST"
        aria2c -i /tmp/pi05_aria2.txt -x 16 -s 16 -j 8 -k 4M \
            --file-allocation=none --continue=true \
            --dir="$DEST" --console-log-level=error --summary-interval=60 \
            > /tmp/aria2_pi05.log 2>&1 || true
        if [ -d "$DEST" ] && [ "$(du -sm "$DEST" | cut -f1)" -gt 10000 ]; then
            mv "$DEST" "$BASE_CKPT"
            echo "  ✓ 权重就位: $(du -sh "$BASE_CKPT" | cut -f1)"
        else
            echo "  ✗ 下载未完成，重跑本脚本会断点续传"
            exit 1
        fi
    fi
fi

# paligemma tokenizer
mkdir -p "$OPENPI_DATA_HOME/big_vision"
[ -f "$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model" ] || \
    aria2c -x 8 -s 8 --dir="$OPENPI_DATA_HOME/big_vision" \
        -o paligemma_tokenizer.model \
        "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model" 2>/dev/null || true

# ---------------------------------------------------------------------------
# [8/8] 自检：JAX 认到 GPU + cuDNN 正常
#   关键：必须让 venv 自带的新版 cuDNN 压过系统旧版，否则报 cudnnGetLibConfig
#   这段 LD_LIBRARY_PATH 已写进 scripts/env.sh
# ---------------------------------------------------------------------------
echo ""
echo "[8/8] 环境自检"
cd "$OPENPI_DIR"
# shellcheck source=/dev/null
source "$(cd "$(dirname "$0")" && pwd)/env.sh"

"$PY" - <<'PYEOF' 2>&1 | grep -v -i 'warning\|macro' || true
import sys
print("  python:", sys.version.split()[0])
try:
    import jax
    devs = jax.devices()
    print("  jax:", jax.__version__)
    print("  devices:", devs)
    assert "gpu" in str(devs[0]).lower(), "JAX 没认到 GPU"
    print("  ✓ JAX GPU 正常")
except Exception as e:
    print("  ✗ JAX 自检失败:", type(e).__name__, e)
    print("    多半是 cuDNN，检查 scripts/env.sh 的 LD_LIBRARY_PATH")
    sys.exit(1)
for m in ["flax", "optax", "transformers", "torch", "lerobot", "libero"]:
    try:
        mod = __import__(m)
        print(f"  {m}:", getattr(mod, "__version__", "?"))
    except Exception as e:
        print(f"  ✗ {m}:", type(e).__name__)
PYEOF

echo ""
echo "========================================================"
echo " 环境搭建完成"
echo "========================================================"
echo "下一步："
echo "  bash 01_prepare_data.sh          # 下载 LIBERO-10 训练数据"
echo "  bash 02_train.sh                 # 开始训练"
echo ""
echo "每次新开 shell 都要先 source 环境："
echo "  source $(cd "$(dirname "$0")" && pwd)/env.sh"
