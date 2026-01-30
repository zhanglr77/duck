#!/bin/bash
# 小凸起地形训练 - GPU 直接运行版本

echo "=== 小凸起地形训练（GPU 加速）==="
echo ""

# Get the directory of this script
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# Set CUDA library paths from nvidia Python packages
NVIDIA_LIB_PATH=$(find "${SCRIPT_DIR}/.venv/lib/python3.12/site-packages/nvidia/*/lib" -type d 2>/dev/null | tr '\n' ':')
export LD_LIBRARY_PATH="${NVIDIA_LIB_PATH}/usr/local/cuda-12.1/lib64:${LD_LIBRARY_PATH}"
export CUDA_HOME=/usr/local/cuda-12.1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.75

# Verify GPU is available
echo "检测 GPU..."
uv run python -c "import jax; print('设备:', jax.devices()); print('后端:', jax.default_backend())"

if [ $? -ne 0 ]; then
    echo "错误: 无法检测到 GPU。退出。"
    exit 1
fi

echo ""
echo "开始训练..."
echo "输出目录: checkpoints/small_bumps_20cm"
echo ""

uv run playground/open_duck_mini_v2/runner.py \
    --task small_bumps \
    --num_timesteps 150000000 \
    --num_envs 8192 \
    --output_dir checkpoints/small_bumps_20cm

echo ""
echo "训练完成！"
