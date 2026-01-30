#!/bin/bash
# CPU 训练脚本 - 稳定可靠的备选方案

export JAX_PLATFORMS=cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false

echo "=========================================="
echo "   小凸起地形 CPU 训练"
echo "=========================================="
echo "任务: small_bumps"
echo "环境数: 512 (优化配置)"
echo "训练步数: 150,000,000"
echo "预计时间: 3-7 天"
echo "=========================================="
echo ""

# 检查 Python 环境
echo "检测环境..."
uv run python -c "import jax; print('JAX version:', jax.__version__); print('Backend:', jax.default_backend()); print('Devices:', jax.devices())"

echo ""
echo "开始训练..."
echo ""

# 使用优化的 runner（512 环境，减少内存使用）
uv run playground/open_duck_mini_v2/runner_optimized.py \
    --task small_bumps \
    --num_timesteps 150000000 \
    --output_dir checkpoints/small_bumps_20cm

echo ""
echo "=========================================="
echo "训练完成！"
echo "检查点保存在: checkpoints/small_bumps_20cm"
echo ""
echo "查看训练进度："
echo "  uv run tensorboard --logdir=checkpoints/small_bumps_20cm"
echo "=========================================="
