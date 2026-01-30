#!/bin/bash
# GPU 训练启动脚本

# 设置 NVIDIA Python 包的库路径 - 必须在系统 CUDA 之前！
VENV_NVIDIA_LIBS=".venv/lib/python3.12/site-packages/nvidia"
export LD_LIBRARY_PATH="\
${VENV_NVIDIA_LIBS}/cublas/lib:\
${VENV_NVIDIA_LIBS}/cuda_cupti/lib:\
${VENV_NVIDIA_LIBS}/cuda_nvrtc/lib:\
${VENV_NVIDIA_LIBS}/cuda_runtime/lib:\
${VENV_NVIDIA_LIBS}/cudnn/lib:\
${VENV_NVIDIA_LIBS}/cufft/lib:\
${VENV_NVIDIA_LIBS}/cusolver/lib:\
${VENV_NVIDIA_LIBS}/cusparse/lib:\
${VENV_NVIDIA_LIBS}/nccl/lib:\
${VENV_NVIDIA_LIBS}/nvjitlink/lib:\
${LD_LIBRARY_PATH}"

# 不再添加系统 CUDA 路径，让 PyPI 包自包含
export CUDA_HOME=/usr/local/cuda-12.1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_ALLOCATOR=platform
# export XLA_PYTHON_CLIENT_MEM_FRACTION=0.90 # Disable mem fraction when using platform allocator
export JAX_TRACEBACK_FILTERING=off
# export XLA_FLAGS="--xla_gpu_deterministic_ops=true"  # 禁用确定性运算以尝试避免 cuSolver 错误

echo "=== GPU 训练 - 小凸起地形 ==="
echo ""
echo "检测 GPU..."
uv run python -c "import jax; devs = jax.devices(); print(f'设备: {devs}'); print(f'后端: {jax.default_backend()}'); print(f'GPU 可用: {len([d for d in devs if \"gpu\" in str(d).lower() or \"cuda\" in str(d).lower()]) > 0}')"

echo ""
echo "开始训练（150M 步，2048 环境 - 优化配置）..."
echo "输出: checkpoints/small_bumps_20cm"
echo ""

uv run playground/open_duck_mini_v2/runner_optimized.py \
    --task small_bumps \
    --num_timesteps 150000000 \
    --output_dir checkpoints/small_bumps_20cm

echo ""
echo "训练完成！"
