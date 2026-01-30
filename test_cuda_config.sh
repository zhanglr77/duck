#!/bin/bash
# 测试不同的 CUDA 配置

echo "=== 测试 1: 使用 PyPI NVIDIA 库 ==="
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
${VENV_NVIDIA_LIBS}/nvjitlink/lib"

echo "LD_LIBRARY_PATH设置为 PyPI 包路径"
uv run python -c "import jax; print('Devices:', jax.devices())"

echo ""
echo "=== 测试 2: 创建一个简单的 JAX 计算 ==="
uv run python -c "
import jax
import jax.numpy as jnp
print('JAX version:', jax.__version__)
print('Devices:', jax.devices())
print('Testing simple computation...')
try:
    x = jnp.array([1.0, 2.0, 3.0])
    y = jnp.dot(x, x)
    print('  dot product result:', y)
    print('  ✓ 简单计算成功')
except Exception as e:
    print('  ✗ 失败:', e)
"

echo ""
echo "=== 测试 3: 测试 vmap（可能触发 cuSolver）==="
uv run python -c "
import jax
import jax.numpy as jnp
print('Testing vmap...')
try:
    def f(x):
        return jnp.linalg.norm(x)
    
    xs = jnp.ones((10, 3))
    result = jax.vmap(f)(xs)
    print('  vmap result shape:', result.shape)
    print('  ✓ vmap 成功')
except Exception as e:
    print('  ✗ 失败:', type(e).__name__, str(e)[:100])
"

echo ""
echo "=== 测试 4: 测试矩阵分解（直接使用 cuSolver）==="
uv run python -c "
import jax
import jax.numpy as jnp
print('Testing matrix decomposition (uses cuSolver)...')
try:
    A = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    Q, R = jnp.linalg.qr(A)
    print('  QR decomposition successful')
    print('  Q shape:', Q.shape)
    print('  ✓ cuSolver 调用成功')
except Exception as e:
    print('  ✗ 失败:', type(e).__name__)
    print('  错误:', str(e)[:200])
"
