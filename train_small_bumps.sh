#!/bin/bash
# 小凸起地形训练脚本 - CPU 优化版本

echo "=== Open Duck 小凸起地形训练 ==="
echo "地形特点: 平地 + 1cm 高度的随机凸起障碍物"
echo ""

# 设置环境变量（尝试启用 CUDA，如果失败则使用 CPU）
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
export JAX_PLATFORMS=cpu  # 强制使用 CPU（避免 CUDA 错误）

# 训练参数
TASK="small_bumps"
OUTPUT_DIR="checkpoints/small_bumps_terrain"
NUM_TIMESTEPS=50000000  # 5000万步（CPU 模式下减少步数）

echo "任务: $TASK"
echo "输出目录: $OUTPUT_DIR"
echo "训练步数: $NUM_TIMESTEPS"
echo ""
echo "开始训练..."
echo ""

# 运行训练（使用较小的环境数量避免 OOM）
uv run playground/open_duck_mini_v2/runner.py \
    --env joystick \
    --task $TASK \
    --num_timesteps $NUM_TIMESTEPS \
    --output_dir $OUTPUT_DIR

echo ""
echo "训练完成！检查点保存在: $OUTPUT_DIR"
echo ""
echo "启动 Tensorboard 查看训练曲线:"
echo "  uv run tensorboard --logdir=$OUTPUT_DIR"
echo ""
echo "测试训练好的模型:"
echo "  uv run playground/open_duck_mini_v2/mujoco_infer.py -o $OUTPUT_DIR/your_model.onnx"
