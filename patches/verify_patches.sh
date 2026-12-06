#!/bin/bash
# 验证 patches 是否都已正确应用
# 用法：bash patches/verify_patches.sh /path/to/openpi
set -uo pipefail

OPENPI_DIR="${1:-$(pwd)}"
cd "$OPENPI_DIR" || { echo "✗ 目录不存在: $OPENPI_DIR"; exit 1; }

echo "=========================================="
echo " 验证 openpi 补丁"
echo " 目录: $OPENPI_DIR"
echo "=========================================="
FAIL=0

chk() {
    local desc="$1" expect="$2" actual="$3"
    if [ "$expect" = "$actual" ]; then
        echo "  ✓ $desc"
    else
        echo "  ✗ $desc (期望 $expect，实际 $actual)"
        FAIL=1
    fi
}

# 1. LoRA alpha
echo ""
echo "[1/4] gemma.py LoRA alpha"
N=$(grep -c 'alpha=32.0' src/openpi/models/gemma.py 2>/dev/null || echo 0)
chk "alpha=32.0 出现次数" "2" "$N"

# 2. pytorch_compile_mode 已移除
echo ""
echo "[2/4] pi0_config.py"
N=$(grep -c 'pytorch_compile_mode' src/openpi/models/pi0_config.py 2>/dev/null || echo 0)
chk "pytorch_compile_mode 已移除" "0" "$N"

# 3. mu_dtype
echo ""
echo "[3/4] optimizer.py mu_dtype"
N=$(grep -c 'mu_dtype' src/openpi/training/optimizer.py 2>/dev/null || echo 0)
if [ "$N" -ge 2 ]; then
    echo "  ✓ mu_dtype 出现 $N 次（字段声明 + optax 调用）"
else
    echo "  ✗ mu_dtype 仅出现 $N 次，应 >= 2"
    FAIL=1
fi

# 4. 两个配置
echo ""
echo "[4/4] config.py 训练配置"
for name in pi05_libero_vit_expert_open pi05_libero_low_mem_finetune; do
    if grep -q "name=\"$name\"" src/openpi/training/config.py 2>/dev/null; then
        echo "  ✓ $name 已注入"
    else
        echo "  ✗ $name 未找到"
        FAIL=1
    fi
done

# 5. 配置可解析（最关键）
echo ""
echo "[5/5] 配置能否被 openpi 解析"
if [ -x ".venv/bin/python" ]; then
    .venv/bin/python - <<'PYEOF' 2>&1 | grep -v -i 'warning\|macro'
from openpi.training import config as c
for name in ("pi05_libero_vit_expert_open", "pi05_libero_low_mem_finetune"):
    try:
        cfg = c.get_config(name)
        print(f"  ✓ {name}")
        print(f"      batch_size      : {cfg.batch_size}")
        print(f"      num_train_steps : {cfg.num_train_steps}")
        print(f"      optimizer       : {cfg.optimizer}")
    except Exception as e:
        print(f"  ✗ {name}: {type(e).__name__}: {e}")
PYEOF
else
    echo "  ⚠ 未找到 .venv/bin/python，跳过运行时验证"
fi

echo ""
echo "=========================================="
if [ "$FAIL" -eq 0 ]; then
    echo " 全部通过"
else
    echo " 有检查项未通过，见上方 ✗"
    echo " 修复建议：重跑 scripts/00_setup_env.sh（幂等）"
fi
echo "=========================================="
exit $FAIL
