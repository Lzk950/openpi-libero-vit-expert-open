#!/bin/bash
# =============================================================================
# 03_orchestrate_eval.sh —— 跑完整评测矩阵（5 ckpt × 2 replan_steps）
#
# 用法：
#   bash 03_orchestrate_eval.sh              # 默认 trials=5
#   TRIALS=10 bash 03_orchestrate_eval.sh    # 复核用 trials=10
#
# 评测矩阵：ckpt ∈ {5000,10000,15000,20000,24999} × replan ∈ {1,5}
# 单组耗时：r1≈37min / r5≈15min（trials=5，50 episode）
# 全部 10 组约 4.5 小时
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=/dev/null
source "$HERE/env.sh"

PY="$PROJECT_ROOT/openpi/.venv/bin/python"
EXP_NAME="${EXP_NAME:-vit_open_25k}"
TRIALS="${TRIALS:-5}"
CKPT_BASE="$PROJECT_ROOT/openpi/checkpoints/pi05_libero_vit_expert_open/$EXP_NAME"
RESULTS="$PROJECT_ROOT/results"
PORT="${PORT:-8001}"

# 最终 ckpt 是 num_train_steps - 1
FINAL_STEP="${FINAL_STEP:-24999}"
STEPS="${STEPS:-5000 10000 15000 20000 $FINAL_STEP}"
REPLANS="${REPLANS:-1 5}"

mkdir -p "$RESULTS"

echo "========================================================"
echo " 评测矩阵编排"
echo " ckpt    : $STEPS"
echo " replan  : $REPLANS"
echo " trials  : $TRIALS（每任务 episode 数，共 10 任务）"
echo " 结果目录: $RESULTS"
echo "========================================================"

# ---------------------------------------------------------------------------
# [1/3] 检查 ckpt 齐全
# ---------------------------------------------------------------------------
echo ""
echo "[1/3] 检查 checkpoint"
MISSING=0
for s in $STEPS; do
    if [ -d "$CKPT_BASE/$s" ]; then
        echo "  ✓ $s ($(du -sh "$CKPT_BASE/$s" 2>/dev/null | cut -f1))"
    else
        echo "  ✗ $s 不存在"
        MISSING=1
    fi
done
if [ "$MISSING" -eq 1 ]; then
    echo ""
    echo "  缺少 checkpoint。注意最终目录名是 num_train_steps - 1："
    echo "    训练 25000 步 → 目录名 24999（不是 25000）"
    echo "  查看实际有哪些：ls $CKPT_BASE"
    exit 1
fi

# ---------------------------------------------------------------------------
# [2/3] 逐组评测
#   每组：起 policy server → 跑 client → 关 server
#   eval_ckpt.py 内部已封装这个流程
# ---------------------------------------------------------------------------
echo ""
echo "[2/3] 逐组评测"
TOTAL_START=$(date +%s)

for s in $STEPS; do
    for r in $REPLANS; do
        TAG="s${s}_r${r}"
        [ "$TRIALS" != "5" ] && TAG="${TAG}_t${TRIALS}"

        # 跳过已完成的
        if [ -f "$RESULTS/EVAL_${TAG}.txt" ] && grep -q "Total success rate" "$RESULTS/EVAL_${TAG}.txt" 2>/dev/null; then
            RATE=$(grep "Total success rate" "$RESULTS/EVAL_${TAG}.txt" | tail -1 | awk '{print $NF}')
            echo "  跳过已完成: $TAG (Total success rate = $RATE)"
            continue
        fi

        echo ""
        echo "  --- 评测 $TAG（ckpt=$s replan=$r trials=$TRIALS）---"
        START=$(date +%s)

        if "$PY" "$HERE/eval_ckpt.py" \
                --step "$s" \
                --replan "$r" \
                --trials "$TRIALS" \
                --tag "$TAG" 2>&1 | tail -20; then
            END=$(date +%s)
            MINS=$(( (END - START) / 60 ))
            RATE=$(grep "Total success rate" "$RESULTS/EVAL_${TAG}.txt" 2>/dev/null | tail -1 | awk '{print $NF}')
            echo "  ✓ $TAG 完成：Total success rate = $RATE（耗时 ${MINS}min）"
        else
            echo "  ✗ $TAG 失败，查看 $RESULTS/eval_final_${TAG}.log"
        fi
    done
done

TOTAL_END=$(date +%s)
echo ""
echo "  全部评测耗时: $(( (TOTAL_END - TOTAL_START) / 60 )) 分钟"

# ---------------------------------------------------------------------------
# [3/3] 汇总矩阵
# ---------------------------------------------------------------------------
echo ""
echo "[3/3] 汇总矩阵"
"$PY" - <<'PYEOF'
import glob, os, re

RESULTS = os.environ["PROJECT_ROOT"] + "/results"
FINAL_STEP = os.environ.get("FINAL_STEP", "24999")
STEPS = [5000, 10000, 15000, 20000, int(FINAL_STEP)]

rows = []
for step in STEPS:
    for replan in (1, 5):
        for trials, sfx in ((5, ""), (10, "_t10")):
            tag = f"s{step}_r{replan}{sfx}"
            p = os.path.join(RESULTS, f"EVAL_{tag}.txt")
            if not os.path.exists(p):
                continue
            txt = open(p, encoding="utf-8", errors="replace").read()
            m = re.search(r"Total success rate:\s*([\d.]+)", txt)
            if not m:
                continue
            total = float(m.group(1))
            # 逐任务成功率从 eval_final 日志提取
            logp = os.path.join(RESULTS, f"eval_final_{tag}.log")
            per = []
            if os.path.exists(logp):
                for line in open(logp, encoding="utf-8", errors="replace"):
                    mm = re.search(r"Current task success rate:\s*([\d.]+)", line)
                    if mm:
                        per.append(float(mm.group(1)))
            rows.append((step, replan, trials, total, per))

lines = ["=== LIBERO-10 评测汇总矩阵 ===", ""]
lines.append(f"{'ckpt':>7} {'replan':>7} {'trials':>7} {'total':>8}  逐任务(10 任务序)")
for step, replan, trials, total, per in rows:
    ps = " ".join(f"{v:.1f}" for v in per) if per else "(未采集)"
    lines.append(f"{step:>7} {replan:>7} {trials:>7} {total*100:>7.1f}%  {ps}")
lines += ["", "口径说明: total 取 EVAL_*.txt 的 `Total success rate`；",
          "          EVAL_*.txt 中的「成功率(按视频)」因视频数远少于 episode 数，不可信。"]

out = os.path.join(RESULTS, "FINAL_MATRIX.txt")
open(out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
print(f"\n已写入: {out}")
PYEOF

echo ""
echo "========================================================"
echo " 评测完成"
echo "========================================================"
echo "结果文件："
ls -la "$RESULTS"/EVAL_*.txt 2>/dev/null
echo ""
echo "汇总矩阵: $RESULTS/FINAL_MATRIX.txt"
