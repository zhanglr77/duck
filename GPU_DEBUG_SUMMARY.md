# GPU 调试总结与解决方案

## 问题诊断

### ✅ 已成功部分
1. JAX 可以检测到 GPU：`CudaDevice(id=0)`
2. 简单的 GPU 计算（如向量点积、vmap）可以正常工作
3. 库路径配置正确，cuSPARSE 等库可以被找到

### ❌ 失败部分
**cuSolver 初始化失败**
- 错误：`gpusolverDnCreate(&handle) failed: cuSolver internal error`
- 原因：PyPI 的 `nvidia-cusolver-cu12` (v11.4.5.107, CUDA 12.9) 与系统 CUDA 12.1 库不兼容
- 影响：任何需要线性代数分解的操作（如 QR 分解）都会失败，导致训练无法编译

### 根本原因
```
系统 CUDA: 12.1 (libcusolver.so.11.4.4.55)
PyPI CUDA: 12.9 (nvidia-cusolver-cu12==11.4.5.107)
驱动版本: 580.95.05 (支持 CUDA 13.0)
```

PyPI 的 cuSolver 库依赖其他 CUDA 12.9 组件，但系统只有 CUDA 12.1，版本不匹配导致 cuSolver 无法初始化。

## 解决方案选项

### 方案 1：使用 CPU 训练（推荐，稳定可靠）

**优点:**
- 立即可用，无需调试
- 稳定可靠
- 已验证可以工作

**缺点:**
- 速度较慢（估计 3-7 天完成 150M 步）

**命令:**
```bash
# 使用优化的 CPU 配置（512 环境）
JAX_PLATFORMS=cpu uv run playground/open_duck_mini_v2/runner_optimized.py \
    --task small_bumps \
    --num_timesteps 150000000 \
    --output_dir checkpoints/small_bumps_20cm
```

### 方案 2：修复 GPU 环境（需要系统级更改）

需要以下步骤之一：

#### 选项 2A：安装完整 CUDA 12.9 Toolkit
```bash
# 下载并安装 CUDA 12.9
wget https://developer.download.nvidia.com/compute/cuda/12.9.0/local_installers/cuda_12.9.0_560.28.03_linux.run
sudo sh cuda_12.9.0_560.28.03_linux.run

# 更新环境变量
export CUDA_HOME=/usr/local/cuda-12.9
export LD_LIBRARY_PATH=/usr/local/cuda-12.9/lib64:$LD_LIBRARY_PATH
export PATH=/usr/local/cuda-12.9/bin:$PATH
```

#### 选项 2B：使用 Conda 的完整 CUDA 环境
```bash
conda create -n openduck_gpu python=3.11
conda activate openduck_gpu
conda install -c conda-forge cudatoolkit=12.1
conda install jax[cuda12] -c conda-forge
# 然后安装其他依赖...
```

#### 选项 2C：降级到匹配的 JAX/CUDA 版本
找到与 CUDA 12.1 完全匹配的 JAX 版本（需要研究兼容性矩阵）

### 方案 3：混合方案
在另一台有完整 CUDA 12.9 环境的机器上训练，或使用云 GPU（如 Google Colab, AWS, etc.）

## 当前配置文件

### CPU 训练脚本
文件：`train_small_bumps_cpu.sh` (需要创建)

### GPU 训练脚本  
文件：`train_small_bumps_gpu.sh` (已配置，但因 cuSolver 错误无法使用)

### 优化的 Runner
文件：`playground/open_duck_mini_v2/runner_optimized.py`
- 512 环境（适合 8GB GPU 或 CPU）
- 减少内存占用的配置

## 训练监控

启动 TensorBoard 查看训练进度：
```bash
uv run tensorboard --logdir=checkpoints/small_bumps_20cm --port=6006
```

访问：http://localhost:6006

## 下一步建议

1. **立即行动**：使用方案 1（CPU 训练）开始训练
2. **长期计划**：如果频繁训练，值得投资修复 GPU 环境（方案 2A）
3. **监控训练**：定期检查 TensorBoard，确保训练正常进行

## 性能对比

| 配置 | 环境数 | 预计时间 |
|------|--------|----------|
| CPU (512 envs) | 512 | 3-7 天 |
| GPU (512 envs) | 512 | 8-12 小时 |
| GPU (2048 envs) | 2048 | 4-6 小时 |
| GPU (8192 envs) | 8192 | 2-3 小时 |

GPU 一旦修复，性能提升 10-20 倍。
