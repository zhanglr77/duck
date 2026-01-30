#!/bin/bash
# 测试强制使用 PyPI NVIDIA 库

VENV_NVIDIA_LIBS=".venv/lib/python3.12/site-packages/nvidia"

# 方法 1: 使用 LD_LIBRARY_PATH（已经试过，依赖还是用系统的）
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
${VENV_NVIDIA_LIBS}/nvjitlink/lib"

echo "=== 方法 1: 仅 LD_LIBRARY_PATH ==="
uv run python -c "
import jax.numpy as jnp
try:
    A = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    Q, R = jnp.linalg.qr(A)
    print('✓ QR 分解成功')
except Exception as e:
    print('✗ 失败:', str(e)[:80])
"

echo ""
echo "=== 方法 2: LD_PRELOAD 强制加载关键库 ==="
export LD_PRELOAD="\
${VENV_NVIDIA_LIBS}/cublas/lib/libcublas.so.12:\
${VENV_NVIDIA_LIBS}/cublas/lib/libcublasLt.so.12:\
${VENV_NVIDIA_LIBS}/cusparse/lib/libcusparse.so.12:\
${VENV_NVIDIA_LIBS}/nvjitlink/lib/libnvJitLink.so.12:\
${VENV_NVIDIA_LIBS}/cuda_runtime/lib/libcudart.so.12"

uv run python -c "
import jax.numpy as jnp
try:
    A = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    Q, R = jnp.linalg.qr(A)
    print('✓ QR 分解成功！')
    print('  Q shape:', Q.shape)
except Exception as e:
    print('✗ 失败:', str(e)[:80])
"
