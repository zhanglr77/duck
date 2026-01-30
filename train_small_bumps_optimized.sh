#!/bin/bash
# 小凸起地形训练脚本 - GPU 版本

echo "=== 小凸起地形训练（GPU 加速）==="
echo "地形配置: 20cm 固定间隔的 1cm 凸起"
echo ""

# 加载 CUDA 环境配置
source setup_cuda_env.sh

echo "✓ CUDA 环境已配置"
echo "  CUDA_HOME: $CUDA_HOME"
echo ""

# 训练参数
uv run --env-file <(cat setup_cuda_env.sh) playground/open_duck_mini_v2/runner.py \
    --task small_bumps \
    --num_timesteps 150000000 \
    --output_dir checkpoints/small_bumps_20cm

echo ""
echo "训练完成！检查点保存在: checkpoints/small_bumps_20cm"
echo ""
echo "查看训练进度:"
echo "  uv run tensorboard --logdir=checkpoints/small_bumps_20cm"
