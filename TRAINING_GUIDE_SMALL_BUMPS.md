# 小凸起地形训练说明

## 📋 地形配置
- **凸起高度**: 1cm (0.01m)
- **凸起间隔**: 20cm (0.2m)
- **凸起形状**: 圆柱形（直径 6cm）
- **分布范围**: X: -2.0m 到 4.0m，Y: -1.0m 到 1.0m
- **地形模式**: 固定网格，边缘密集，中心稀疏

## 🚀 开始训练

### 方式一：使用脚本（推荐）
```bash
chmod +x train_small_bumps_optimized.sh
./train_small_bumps_optimized.sh
```

### 方式二：直接命令
```bash
# 设置 GPU 内存使用
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.75

# 开始训练
uv run playground/open_duck_mini_v2/runner.py \
    --task small_bumps \
    --num_timesteps 150000000 \
    --output_dir checkpoints/small_bumps_20cm
```

## 📊 监控训练

```bash
# 实时查看训练指标
uv run tensorboard --logdir=checkpoints/small_bumps_20cm

# 在浏览器打开: http://localhost:6006
```

## 🎮 测试模型

```bash
# 在仿真中测试（替换为实际模型文件名）
uv run playground/open_duck_mini_v2/mujoco_infer.py \
    -o checkpoints/small_bumps_20cm/2026_XX_XX_XXXXXX_XXXXXXXX.onnx
```

## ⚙️ 训练参数

当前配置：
- **并行环境数**: 8192
- **训练步数**: 150,000,000 (约 1.5 亿步)
- **预计时间**: 4-8 小时（RTX 4060）
- **GPU 内存**: 约 6-7GB

如果遇到 GPU 内存不足，可以修改 `playground/open_duck_mini_v2/runner.py` 中的参数：
```python
# 在 joystick.py 的 default_config() 中
num_envs: 4096  # 减半
```

## 🔧 故障排查

### CUDA 错误
如果仍然出现 cuSPARSE 错误，尝试：
```bash
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
export CUDA_HOME=/usr/local/cuda
```

### 内存不足 (OOM)
降低并行环境数量或使用 `runner_optimized.py`

## 📈 预期结果

训练成功后，机器人应该能够：
- ✅ 在凸起地形上稳定行走
- ✅ 适应 1cm 高度变化
- ✅ 保持平衡通过障碍物
- ✅ 响应方向控制指令

## 📝 地形设计说明

当前地形布局：
- **边缘区域** (Y = ±1.0, ±0.8): 密集凸起（每 20cm）
- **中间区域** (Y = -0.6 到 0.6): 稀疏凸起（每 1m）

如需调整密度，编辑 `playground/open_duck_mini_v2/xmls/scene_small_bumps.xml`

source .venv/bin/activate