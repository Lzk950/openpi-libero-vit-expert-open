"""注入本实验的两个训练配置到 openpi 的 config.py。

用法（在 openpi 仓库根目录执行）：
    python patches/04_inject_configs.py /path/to/openpi/src/openpi/training/config.py

为什么需要这个脚本：
    openpi 官方仓库没有 pi05 的 LIBERO LoRA 配置，也没有本实验的
    pi05_libero_vit_expert_open 配置。必须手工注入。

幂等：已注入过会跳过。
"""
import ast
import sys
from pathlib import Path

CONFIGS = '''
    # ======================================================================
    # 旧基线：官方低显存 LoRA 微调（双 LoRA，ViT 冻结）
    #   本实验对照组，20000 步，LIBERO-10 上得到 17% 成功率
    # ======================================================================
    TrainConfig(
        name="pi05_libero_low_mem_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            discrete_state_input=False,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ),
        data=LeRobotLiberoDataConfig(
            repo_id="Felix-Zhenghao/libero-10-lerobot",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
        ),
        batch_size=8,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=None,  # LoRA 微调关闭 EMA
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "{WEIGHT_PATH}"
        ),
        num_train_steps=20_000,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            discrete_state_input=False,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ).get_freeze_filter(),
    ),
    # ======================================================================
    # 方案 D：ViT + connector + action expert 全参训练，仅 LLM 用 LoRA
    #   - paligemma_variant="gemma_2b_lora"   -> LLM 主干走 LoRA (rank 16, alpha 32)
    #   - action_expert_variant="gemma_300m"  -> action expert 全参打开（无 _lora 后缀）
    #   - freeze_filter 手工构造：只冻结 LLM 主干的非 lora 参数
    #     => PaliGemma/img (SigLIP ViT) 与 PaliGemma/img/head (connector) 全参训练
    #   - lr 不 decay：decay_lr == peak_lr
    #   - mu_dtype="bfloat16"：AdamW 状态存 bf16，省约 3.6GB 显存
    #     单卡 24GB 下 ViT+action expert 全参训练必须开，否则 OOM
    # ======================================================================
    TrainConfig(
        name="pi05_libero_vit_expert_open",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            discrete_state_input=False,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m",
        ),
        data=LeRobotLiberoDataConfig(
            repo_id="Felix-Zhenghao/libero-10-lerobot",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
        ),
        batch_size=8,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,  # == peak_lr, 即不 decay
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0, mu_dtype="bfloat16"),
        ema_decay=None,  # LLM 用 LoRA -> 关闭 EMA（若改为 LLM 全参则应设 0.99）
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "{WEIGHT_PATH}"
        ),
        num_train_steps=63_435,  # bs=8 下 5 epoch；实际用 --num_train_steps 25000 覆盖
        # 冻结策略：仅冻结 LLM 主干（llm 且非 llm_1）的非 lora 参数
        #   PaliGemma/llm/...       -> LLM 主干，冻结其非 lora 部分
        #   PaliGemma/llm/..._1/... -> action expert，全参训练
        #   PaliGemma/img/...       -> ViT + connector，全参训练
        freeze_filter=nnx.All(
            nnx_utils.PathRegex(r".*PaliGemma/llm/.*"),
            nnx.Not(nnx_utils.PathRegex(r".*_1.*")),
            nnx.Not(nnx_utils.PathRegex(r".*lora.*")),
        ),
    ),
'''

IMPORT_LINE = "import openpi.shared.nnx_utils as nnx_utils"


def main():
    if len(sys.argv) < 2:
        print("用法: python 04_inject_configs.py /path/to/openpi/src/openpi/training/config.py")
        sys.exit(1)

    cfg_path = Path(sys.argv[1])
    if not cfg_path.exists():
        print(f"✗ 找不到 config.py: {cfg_path}")
        sys.exit(1)

    # 权重路径：默认按本实验的目录结构
    weight_path = (
        sys.argv[2]
        if len(sys.argv) > 2
        else "/root/gpufree-data/openpi_libero/.cache/openpi/"
        "openpi-assets/checkpoints/pi05_base/params/"
    )
    print(f"权重路径: {weight_path}")

    s = cfg_path.read_text(encoding="utf-8")

    # 幂等检查
    if 'name="pi05_libero_vit_expert_open"' in s:
        print("配置已存在，跳过注入")
        return

    # 1) 补 import（freeze_filter 需要 nnx_utils）
    if IMPORT_LINE not in s:
        anchor = "import openpi.shared.normalize as _normalize"
        if anchor not in s:
            print("✗ 找不到 import 锚点，openpi 版本可能不匹配")
            sys.exit(1)
        s = s.replace(anchor, anchor + "\n" + IMPORT_LINE, 1)
        print("✓ 已补充 nnx_utils import")

    # 2) 在 _CONFIGS 列表末尾插入两个配置
    #    找最后一个 "    )," 后紧跟 "]\n\n_CONFIGS_DICT" 的位置
    marker = "_CONFIGS_DICT"
    idx = s.index(marker)
    # 往前找列表结束的 "]"
    close = s.rindex("]", 0, idx)
    insert_at = close
    block = CONFIGS.replace("{WEIGHT_PATH}", weight_path)
    s = s[:insert_at] + block + s[insert_at:]
    print("✓ 已注入 2 个配置")

    # 3) 语法校验
    try:
        ast.parse(s)
    except SyntaxError as e:
        print(f"✗ 语法错误: {e}")
        print("  请检查 config.py 结构是否与预期一致")
        sys.exit(1)

    cfg_path.write_text(s, encoding="utf-8")
    print(f"✓ 写入完成: {cfg_path}")

    # 4) 验证
    s2 = cfg_path.read_text(encoding="utf-8")
    for key in [
        'name="pi05_libero_vit_expert_open"',
        'name="pi05_libero_low_mem_finetune"',
        "mu_dtype=\"bfloat16\"",
        "nnx_utils.PathRegex",
    ]:
        assert key in s2, f"验证失败，缺少: {key}"
    print("✓ 验证通过：两个配置均已就位")


if __name__ == "__main__":
    main()
