#!/bin/bash
# =============================================================================
# 02_train.sh —— 训练 pi05_libero_vit_expert_open
#
# 用法：
#   bash 02_train.sh 25000            # 正式训练 25000 步（本实验配置）
#   bash 02_train.sh 5                # 冒烟测试 5 步，先验证链路
#
# 关键设计：
#   - setsid 脱离 SSH 会话，断连不影响训练
#   - checkpoint 落盘要求 "单个 ckpt 大小 x 2" 的余量（Orbax 先写临时目录再 rename）
#   - 启动后强制回查 PID + 日志 + GPU 三样，确认真的在跑
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=/dev/null
source "$HERE/env.sh"

STEPS="${1:-25000}"
EXP_NAME="${EXP_NAME:-vit_open_25k}"
SAVE_INTERVAL="${SAVE_INTERVAL:-5000}"
LOG_INTERVAL="${LOG_INTERVAL:-50}"
BATCH_SIZE="${BATCH_SIZE:-8}"
CKPT_BASE_DIR="${CKPT_BASE_DIR:-$PROJECT_ROOT/openpi/checkpoints}"
LOG_FILE="${LOG_FILE:-/tmp/train_${EXP_NAME}.log}"

PY="$PROJECT_ROOT/openpi/.venv/bin/python"
cd "$PROJECT_ROOT/openpi"

echo "========================================================"
echo " 训练 pi05_libero_vit_expert_open"
echo " 步数        : $STEPS"
echo " batch_size  : $BATCH_SIZE"
echo " save_interval: $SAVE_INTERVAL"
echo " keep_period : $SAVE_INTERVAL"
echo " 实验名      : $EXP_NAME"
echo " 日志        : $LOG_FILE"
echo "========================================================"

# ---------------------------------------------------------------------------
# [1/4] 磁盘空间预检
#   单个 checkpoint 约 11GB（ViT+action expert 全参 + AdamW 状态）
#   Orbax 保存时新旧两份并存 → 峰值约 22GB
# ---------------------------------------------------------------------------
echo ""
echo "[1/4] 磁盘空间预检"
CKPT_PARENT=$(dirname "$CKPT_BASE_DIR")
AVAIL=$(df -BG --output=avail "$CKPT_PARENT" 2>/dev/null | tail -1 | tr -dc '0-9')
echo "  checkpoint 所在盘: $CKPT_PARENT"
echo "  可用空间: ${AVAIL}GB（需要至少 25GB）"
if [ "${AVAIL:-0}" -lt 25 ]; then
    echo "  ✗ 空间不足！请指定更大的盘："
    echo "    CKPT_BASE_DIR=/path/to/big/disk bash 02_train.sh $STEPS"
    echo "  说明：--checkpoint_base_dir 是 checkpoint_dir 的源字段，可以安全覆盖"
    exit 1
fi

# ---------------------------------------------------------------------------
# [2/4] 断点续训检测
#   若已有 checkpoint，train.py 会自动 resume（从最新 ckpt 继续）
# ---------------------------------------------------------------------------
echo ""
echo "[2/4] 断点续训检测"
CKPT_DIR="$CKPT_BASE_DIR/pi05_libero_vit_expert_open/$EXP_NAME"
if [ -d "$CKPT_DIR" ]; then
    LATEST=$(find "$CKPT_DIR" -maxdepth 1 -type d -name '[0-9]*' 2>/dev/null | sort -n | tail -1)
    if [ -n "$LATEST" ]; then
        echo "  发现已有 checkpoint: $(basename "$LATEST")"
        echo "  → train.py 会自动从该步 resume（不要加 --overwrite，否则会清空）"
        echo "  如需从头训练，先删掉: rm -rf $CKPT_DIR"
    fi
else
    echo "  无历史 checkpoint，从 pi05_base 预训练权重开始"
fi

# ---------------------------------------------------------------------------
# [3/4] 启动训练
#   注意 checkpoint 命名：最后一次落盘在 step = num_train_steps - 1
#   所以 25000 步的最终目录名是 24999，不是 25000（坑清单 坑 18）
# ---------------------------------------------------------------------------
echo ""
echo "[3/4] 启动训练"
echo "  实际命令："
cat <<EOF
  setsid $PY scripts/train.py pi05_libero_vit_expert_open \\
    --exp-name $EXP_NAME \\
    --num_train_steps $STEPS \\
    --batch_size $BATCH_SIZE \\
    --save_interval $SAVE_INTERVAL \\
    --keep_period $SAVE_INTERVAL \\
    --log_interval $LOG_INTERVAL \\
    --checkpoint_base_dir $CKPT_BASE_DIR \\
    < /dev/null > $LOG_FILE 2>&1 &
EOF

setsid "$PY" scripts/train.py pi05_libero_vit_expert_open \
    --exp-name "$EXP_NAME" \
    --num_train_steps "$STEPS" \
    --batch_size "$BATCH_SIZE" \
    --save_interval "$SAVE_INTERVAL" \
    --keep_period "$SAVE_INTERVAL" \
    --log_interval "$LOG_INTERVAL" \
    --checkpoint_base_dir "$CKPT_BASE_DIR" \
    < /dev/null > "$LOG_FILE" 2>&1 &

TRAIN_PID=$!
echo "  已启动 PID: $TRAIN_PID"

# ---------------------------------------------------------------------------
# [4/4] 启动后回查（关键！别只看"已启动"）
#   坑清单 坑 16：服务器 SSH 假死会导致"以为启动了其实没启动"
# ---------------------------------------------------------------------------
echo ""
echo "[4/4] 启动回查（等 60 秒让 JAX 完成编译）"
sleep 60

echo "  --- 进程 ---"
if ps -p "$TRAIN_PID" > /dev/null 2>&1; then
    ps -o pid,etime,cmd -p "$TRAIN_PID" | tail -1
    echo "  ✓ 进程存活"
else
    echo "  ✗ 进程已退出！查看日志："
    tail -40 "$LOG_FILE"
    exit 1
fi

echo "  --- GPU ---"
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader

echo "  --- 日志尾部 ---"
tail -5 "$LOG_FILE"

echo ""
echo "========================================================"
echo " 训练已启动"
echo "========================================================"
echo "监控命令："
echo "  tail -f $LOG_FILE                        # 实时日志"
echo "  grep '^Step ' $LOG_FILE | tail -20        # loss 曲线"
echo "  grep -o 'Progress on:.*' $LOG_FILE | tail -1   # 进度+剩余时间"
echo "  nvidia-smi                                # GPU"
echo ""
echo "训练完成后（预计 25000 步 x 1.3s/it ≈ 9 小时）："
echo "  bash 03_orchestrate_eval.sh              # 跑完整评测矩阵"
echo ""
echo "注意：最终 checkpoint 目录名是 $((STEPS - 1))，不是 $STEPS"
