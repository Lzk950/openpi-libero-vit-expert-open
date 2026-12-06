#!/bin/bash
# 从最近 checkpoint 续训，并把 keep_period 改为 5000 以保住 5k/10k/15k/20k/25k 全部拐点。
# 原运行 keep_period=10000 只会永久留 10k/20k，5k 和 15k 会被滚动删除。
# 磁盘已扩到 148G（可用 82G），5 个 ckpt 约 55G，完全够。
source /root/gpufree-data/openpi_libero/my_env.sh
cd /root/gpufree-data/openpi_libero/openpi
export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.97

.venv/bin/python scripts/train.py pi05_libero_vit_expert_open \
  --exp-name vit_open_25k \
  --num_train_steps 25000 \
  --save_interval 5000 \
  --keep_period 5000 \
  --log_interval 50 \
  --resume \
  >> /tmp/train_vit25k.log 2>&1
echo "EXIT=$?" >> /tmp/train_vit25k.log
