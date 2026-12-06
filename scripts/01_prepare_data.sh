#!/bin/bash
# =============================================================================
# 01_prepare_data.sh —— 下载 LIBERO-10 训练数据 + 计算 norm stats
#
# 用法：bash 01_prepare_data.sh
#
# 数据集：Felix-Zhenghao/libero-10-lerobot（LeRobot v2.0 格式，379 episode / 101499 帧）
# 关键：设 HF_HUB_OFFLINE=1 训练时完全不联网，避免 429 限流卡死
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=/dev/null
source "$HERE/env.sh"

PY="$PROJECT_ROOT/openpi/.venv/bin/python"
REPO_ID="Felix-Zhenghao/libero-10-lerobot"

echo "========================================================"
echo " 准备 LIBERO-10 训练数据"
echo " 数据集: $REPO_ID"
echo "========================================================"

# ---------------------------------------------------------------------------
# [1/3] 下载数据集到 HF_LEROBOT_HOME
#   HF_LEROBOT_HOME 已在 env.sh 里指向 $PROJECT_ROOT/.cache/huggingface
#   ierobot 0.1.0 会在其下找 <repo_id>/{meta,data,videos}
# ---------------------------------------------------------------------------
echo ""
echo "[1/3] 下载数据集"
"$PY" - <<PYEOF
import os
os.environ.setdefault("HF_ENDPOINT", "$HF_ENDPOINT")
from huggingface_hub import snapshot_download
p = snapshot_download(
    repo_id="$REPO_ID",
    repo_type="dataset",
    local_dir=os.environ["HF_LEROBOT_HOME"] + "/hub/datasets--Felix-Zhenghao--libero-10-lerobot",
)
print("  数据目录:", p)
PYEOF

# ---------------------------------------------------------------------------
# [2/3] 校验数据完整性
#   本数据集是 v2.0 布局：data/chunk-000/episode_XXXXXX.parquet
#                        videos/chunk-000/<cam>/episode_XXXXXX.mp4
#   注意目录层级顺序是 videos/chunk-XXX/<相机名>/，不是 videos/<相机名>/chunk-XXX/
#   （放反了 lerobot 会认为文件缺失而反复联网 —— 坑清单 坑 10）
# ---------------------------------------------------------------------------
echo ""
echo "[2/3] 校验数据"
DATA_DIR="$HF_LEROBOT_HOME/hub/datasets--Felix-Zhenghao--libero-10-lerobot"
"$PY" - <<PYEOF
import json, os, glob
d = "$DATA_DIR"
info_p = os.path.join(d, "meta", "info.json")
info = json.load(open(info_p))
print("  codebase_version:", info["codebase_version"])
print("  total_episodes  :", info["total_episodes"])
print("  total_frames    :", info["total_frames"])
print("  total_tasks     :", info["total_tasks"])
print("  data_path 模板  :", info["data_path"])
print("  video_path 模板 :", info["video_path"])

pq = glob.glob(os.path.join(d, "data", "chunk-*", "*.parquet"))
print(f"  parquet 文件数  : {len(pq)} (期望 {info['total_episodes']})")
assert len(pq) == info["total_episodes"], "parquet 数量与 info.json 不符"

# 抽检一个 episode 能否正常读取
os.environ["HF_HUB_OFFLINE"] = "1"
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset("$REPO_ID", root=d)
print("  数据集帧数      :", len(ds))
print("  ✓ 数据校验通过")
PYEOF

# ---------------------------------------------------------------------------
# [3/3] 计算 norm stats
#   关键：compute_norm_stats.py 输出到 assets/<config>/<repo_id>/
#         但训练时按 assets/<config>/<asset_id> 找（本配置 asset_id == repo_id，
#         所以路径天然一致；但如果你改了 asset_id，必须手动复制 —— 坑清单 坑 12）
#   关键：训练日志必须出现 "Loaded norm stats from ..."，否则归一化没生效
# ---------------------------------------------------------------------------
echo ""
echo "[3/3] 计算 norm stats"
cd "$PROJECT_ROOT/openpi"
"$PY" scripts/compute_norm_stats.py pi05_libero_vit_expert_open 2>&1 | tail -10

NORM="$PROJECT_ROOT/openpi/assets/pi05_libero_vit_expert_open/Felix-Zhenghao/libero-10-lerobot/norm_stats.json"
if [ -f "$NORM" ]; then
    echo "  ✓ norm_stats.json 已生成: $(du -h "$NORM" | cut -f1)"
else
    echo "  ⚠ 未在预期路径找到 norm_stats.json: $NORM"
    echo "    实际生成位置："
    find "$PROJECT_ROOT/openpi/assets/pi05_libero_vit_expert_open" -name 'norm_stats.json' 2>/dev/null
    echo "    若路径不同，请复制到上面的预期路径（坑清单 坑 12）"
fi

echo ""
echo "========================================================"
echo " 数据准备完成"
echo "========================================================"
echo "下一步：bash 02_train.sh 25000"
