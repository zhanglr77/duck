# Open Duck 地形修改训练指南

## 📁 地形相关文件结构

```
playground/open_duck_mini_v2/
├── xmls/
│   ├── scene_flat_terrain.xml              # 平地场景
│   ├── scene_flat_terrain_backlash.xml     # 平地场景（带齿轮间隙）
│   ├── scene_rough_terrain_backlash.xml    # 崎岖地形（带齿轮间隙）
│   └── assets/
│       └── hfield.png                       # 高度图文件（用于崎岖地形）
├── constants.py                             # 场景路径映射
└── runner.py                                # 训练入口
```

---

## 🎯 方法一：使用现有地形训练

### 1. 平地训练（推荐入门）
```bash
uv run playground/open_duck_mini_v2/runner.py \
    --env joystick \
    --task flat_terrain \
    --num_timesteps 150000000
```

### 2. 崎岖地形训练
```bash
uv run playground/open_duck_mini_v2/runner.py \
    --env joystick \
    --task rough_terrain_backlash \
    --num_timesteps 300000000
```

### 3. 带齿轮间隙的平地训练（更真实）
```bash
uv run playground/open_duck_mini_v2/runner.py \
    --env joystick \
    --task flat_terrain_backlash \
    --num_timesteps 300000000
```

---

## 🏔️ 方法二：创建自定义地形

### 选项 A：修改高度图（Height Field）

**1. 创建高度图**
- 使用图像编辑软件（GIMP、Photoshop）创建灰度图
- 尺寸建议：512x512 或 1024x1024
- 像素值：黑色(0) = 低点，白色(255) = 高点
- 保存为 PNG 格式

**示例高度图类型：**
```python
# 山丘地形
import numpy as np
from PIL import Image

size = 512
x = np.linspace(-5, 5, size)
y = np.linspace(-5, 5, size)
X, Y = np.meshgrid(x, y)

# 创建波浪状地形
Z = 0.1 * (np.sin(X) + np.cos(Y))
Z = ((Z - Z.min()) / (Z.max() - Z.min()) * 255).astype(np.uint8)

Image.fromarray(Z).save('playground/open_duck_mini_v2/xmls/assets/hills_terrain.png')
```

**2. 创建场景 XML 文件**

创建 `playground/open_duck_mini_v2/xmls/scene_custom_terrain.xml`:

```xml
<mujoco model="Custom Terrain">
  <include file="open_duck_mini_v2.xml"/>

  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="160" elevation="-20"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" 
             width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" 
             rgb1="0.4 0.6 0.4" rgb2="0.3 0.5 0.3" markrgb="0.8 0.8 0.8" 
             width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" 
              texrepeat="5 5" reflectance="0.2"/>
    
    <!-- 高度图：size="长 宽 垂直缩放 基准高度" -->
    <hfield name="custom_hfield" file="assets/hills_terrain.png" 
            size="10 10 0.5 0.1"/>
  </asset>

  <worldbody>
    <body name="floor">
      <geom name="floor" type="hfield" hfield="custom_hfield" 
            material="groundplane" contype="1" conaffinity="0" 
            priority="1" friction="0.8"/>
    </body>
  </worldbody>

  <keyframe>
    <key name="home" qpos="0 0 0.2 1 0 0 0 0.002 0.053 -0.63 1.368 -0.784 0 0 0 0 -0.003 -0.065 0.635 1.379 -0.796"
         ctrl="0.002 0.053 -0.63 1.368 -0.784 0 0 0 0 -0.003 -0.065 0.635 1.379 -0.796"/>
  </keyframe>
</mujoco>
```

**重要参数说明：**
- `size="10 10 0.5 0.1"`: 
  - 前两个数：地形的水平尺寸（米）
  - 第三个数：垂直缩放（影响地形起伏高度）
  - 第四个数：基准高度偏移
- `friction="0.8"`: 摩擦系数（0.6-1.2 适合行走）

### 选项 B：使用程序化地形（Procedural Terrain）

**创建障碍物地形**

创建 `playground/open_duck_mini_v2/xmls/scene_obstacles.xml`:

```xml
<mujoco model="Obstacle Terrain">
  <include file="open_duck_mini_v2.xml"/>

  <visual>
    <global azimuth="160" elevation="-20"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="1 1 1" rgb2="0.6 0.8 1"/>
    <texture type="2d" name="groundplane" builtin="checker" 
             rgb1="1 1 1" rgb2="0.9 0.9 0.9" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texrepeat="10 10"/>
    <material name="obstacle" rgba="0.6 0.4 0.2 1"/>
  </asset>

  <worldbody>
    <!-- 地面 -->
    <body name="floor">
      <geom name="floor" size="20 20 0.01" type="plane" 
            material="groundplane" friction="0.8"/>
    </body>

    <!-- 添加随机障碍物 -->
    <!-- 小台阶 -->
    <geom name="step1" type="box" size="0.3 0.5 0.03" 
          pos="0.5 0 0.03" material="obstacle" friction="0.8"/>
    <geom name="step2" type="box" size="0.3 0.5 0.06" 
          pos="1.0 0 0.06" material="obstacle" friction="0.8"/>
    
    <!-- 斜坡 -->
    <geom name="ramp" type="box" size="0.5 0.3 0.05" 
          pos="2.0 0.5 0.05" euler="0 0.2 0" material="obstacle" friction="0.9"/>
    
    <!-- 圆柱障碍 -->
    <geom name="cylinder1" type="cylinder" size="0.1 0.08" 
          pos="1.5 -0.5 0.08" material="obstacle"/>
  </worldbody>

  <keyframe>
    <key name="home" qpos="0 0 0.15 1 0 0 0 0.002 0.053 -0.63 1.368 -0.784 0 0 0 0 -0.003 -0.065 0.635 1.379 -0.796"
         ctrl="0.002 0.053 -0.63 1.368 -0.784 0 0 0 0 -0.003 -0.065 0.635 1.379 -0.796"/>
  </keyframe>
</mujoco>
```

### 选项 C：楼梯地形

创建 `playground/open_duck_mini_v2/xmls/scene_stairs.xml`:

```xml
<mujoco model="Stairs Terrain">
  <include file="open_duck_mini_v2.xml"/>

  <visual>
    <global azimuth="160" elevation="-20"/>
  </visual>

  <asset>
    <material name="groundplane" rgba="0.7 0.7 0.7 1"/>
    <material name="stairs" rgba="0.8 0.6 0.4 1"/>
  </asset>

  <worldbody>
    <body name="floor">
      <geom name="floor" size="20 20 0.01" type="plane" material="groundplane" friction="0.8"/>
    </body>

    <!-- 生成楼梯 -->
    <geom name="stair0" type="box" size="0.3 0.5 0.02" pos="0.3 0 0.02" material="stairs"/>
    <geom name="stair1" type="box" size="0.3 0.5 0.04" pos="0.6 0 0.04" material="stairs"/>
    <geom name="stair2" type="box" size="0.3 0.5 0.06" pos="0.9 0 0.06" material="stairs"/>
    <geom name="stair3" type="box" size="0.3 0.5 0.08" pos="1.2 0 0.08" material="stairs"/>
    <geom name="stair4" type="box" size="0.3 0.5 0.10" pos="1.5 0 0.10" material="stairs"/>
  </worldbody>

  <keyframe>
    <key name="home" qpos="0 0 0.15 1 0 0 0 0.002 0.053 -0.63 1.368 -0.784 0 0 0 0 -0.003 -0.065 0.635 1.379 -0.796"
         ctrl="0.002 0.053 -0.63 1.368 -0.784 0 0 0 0 -0.003 -0.065 0.635 1.379 -0.796"/>
  </keyframe>
</mujoco>
```

---

## 🔧 步骤三：注册新地形

**修改 `playground/open_duck_mini_v2/constants.py`：**

```python
# 在文件顶部添加新地形路径
CUSTOM_TERRAIN_XML = ROOT_PATH / "xmls" / "scene_custom_terrain.xml"
OBSTACLES_TERRAIN_XML = ROOT_PATH / "xmls" / "scene_obstacles.xml"
STAIRS_TERRAIN_XML = ROOT_PATH / "xmls" / "scene_stairs.xml"

# 在 task_to_xml 函数中添加映射
def task_to_xml(task_name: str) -> epath.Path:
    return {
        "flat_terrain": FLAT_TERRAIN_XML,
        "rough_terrain": ROUGH_TERRAIN_XML,
        "flat_terrain_backlash": FLAT_TERRAIN_BACKLASH_XML,
        "rough_terrain_backlash": ROUGH_TERRAIN_BACKLASH_XML,
        "custom_terrain": CUSTOM_TERRAIN_XML,           # 新增
        "obstacles": OBSTACLES_TERRAIN_XML,             # 新增
        "stairs": STAIRS_TERRAIN_XML,                   # 新增
    }[task_name]
```

---

## 🚀 步骤四：开始训练

```bash
# 使用自定义地形训练
uv run playground/open_duck_mini_v2/runner.py \
    --env joystick \
    --task custom_terrain \
    --num_timesteps 150000000 \
    --output_dir checkpoints/custom_terrain

# 使用障碍物地形训练
uv run playground/open_duck_mini_v2/runner.py \
    --env joystick \
    --task obstacles \
    --num_timesteps 200000000

# 使用楼梯地形训练
uv run playground/open_duck_mini_v2/runner.py \
    --env joystick \
    --task stairs \
    --num_timesteps 250000000
```

---

## 📊 监控训练进度

```bash
# 启动 Tensorboard
uv run tensorboard --logdir=checkpoints/custom_terrain

# 访问 http://localhost:6006
```

---

## 🎮 测试训练好的模型

```bash
# 在自定义地形中测试
uv run playground/open_duck_mini_v2/mujoco_infer.py \
    -o checkpoints/custom_terrain/your_model.onnx
```

---

## ⚙️ 高级技巧

### 1. 调整地形难度渐进训练

**容易 → 困难的训练流程：**
```bash
# 第一阶段：平地训练 (50M 步)
uv run playground/open_duck_mini_v2/runner.py --task flat_terrain --num_timesteps 50000000

# 第二阶段：小幅度起伏 (100M 步，使用上一阶段的检查点)
uv run playground/open_duck_mini_v2/runner.py --task gentle_hills --num_timesteps 100000000 \
    --restore_checkpoint_path checkpoints/your_checkpoint_path

# 第三阶段：崎岖地形 (150M 步)
uv run playground/open_duck_mini_v2/runner.py --task rough_terrain --num_timesteps 150000000 \
    --restore_checkpoint_path checkpoints/your_checkpoint_path
```

### 2. 随机地形变化

修改 `playground/common/randomize.py` 添加地形随机化：

```python
# 在 domain_randomize 函数中添加
def domain_randomize(model: mjx.Model, rng: jax.Array):
    # ... 现有代码 ...
    
    # 随机化地面高度（如果使用 hfield）
    # 这需要在训练时动态修改地形
    
    return (geom_friction, body_ipos, dof_frictionloss, ...)
```

### 3. 混合地形训练

创建包含多种地形元素的场景：
```xml
<!-- scene_mixed_terrain.xml -->
<worldbody>
  <geom name="flat_area" type="plane" size="5 5 0.01" pos="0 0 0"/>
  <hfield name="rough_area" file="assets/rough.png" size="5 5 0.3 0.1" pos="10 0 0"/>
  <!-- 楼梯区域 -->
  <!-- 斜坡区域 -->
  <!-- 障碍物区域 -->
</worldbody>
```

---

## 🐛 常见问题

### Q1: 机器人在新地形中无法站立
**解决方案：**
- 调整 `keyframe` 中的初始高度（qpos 的第三个值）
- 增加初始训练步数
- 调整奖励函数中的 `alive` 权重

### Q2: 地形太陡/太平
**解决方案：**
- 修改 hfield 的 `size` 参数中的垂直缩放值
- 调整高度图的对比度

### Q3: 训练不收敛
**解决方案：**
- 降低地形难度
- 使用 curriculum learning（从简单到困难）
- 增加 Domain Randomization
- 调整奖励函数权重

---

## 📝 地形设计最佳实践

1. **从简单开始**：先在平地训练稳定后再增加复杂度
2. **渐进式难度**：使用 curriculum learning
3. **合理的尺度**：地形特征大小应与机器人尺寸匹配（机器人约 15cm 高）
4. **摩擦力调整**：不同材质使用不同摩擦系数
5. **充足的训练步数**：复杂地形需要更多训练时间
6. **定期测试**：每隔一定步数保存检查点并测试

---

## 🎯 推荐训练参数

```python
# 简单地形（平地、小斜坡）
num_timesteps: 150,000,000 步
训练时间: ~3-6 小时（RTX 3090）

# 中等地形（起伏、障碍物）
num_timesteps: 250,000,000 步
训练时间: ~6-10 小时

# 困难地形（崎岖、楼梯）
num_timesteps: 300,000,000 步
训练时间: ~10-15 小时
```

---

## 📚 参考资源

- [MuJoCo Height Field 文档](https://mujoco.readthedocs.io/en/latest/XMLreference.html#asset-hfield)
- [地形生成工具](https://github.com/NVlabs/terrain-generator)
- 现有场景文件：
  - `scene_flat_terrain.xml` - 平地参考
  - `scene_rough_terrain_backlash.xml` - 崎岖地形参考
