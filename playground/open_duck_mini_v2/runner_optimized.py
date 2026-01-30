"""
优化的训练脚本 - 适用于 CPU 或内存有限的环境
减少并行环境数量以避免 OOM (Out of Memory)
"""

import argparse
from playground.common import randomize
from playground.common.runner import BaseRunner
from playground.open_duck_mini_v2 import joystick, standing
from mujoco_playground.config import locomotion_params


class OptimizedRunner(BaseRunner):
    def __init__(self, args):
        super().__init__(args)
        available_envs = {
            "joystick": (joystick, joystick.Joystick),
            "standing": (standing, standing.Standing),
        }
        if args.env not in available_envs:
            raise ValueError(f"Unknown env {args.env}")

        self.env_file = available_envs[args.env]
        self.env_config = self.env_file[0].default_config()
        self.env = self.env_file[1](task=args.task)
        self.eval_env = self.env_file[1](task=args.task)
        self.randomizer = randomize.domain_randomize
        self.action_size = self.env.action_size
        self.obs_size = int(self.env.observation_size["state"][0])
        self.restore_checkpoint_path = args.restore_checkpoint_path
        print(f"Observation size: {self.obs_size}")
    
    def train(self) -> None:
        import functools
        from brax.training.agents.ppo import networks as ppo_networks, train as ppo
        from mujoco_playground import wrapper
        
        # 获取默认 PPO 配置
        self.ppo_params = locomotion_params.brax_ppo_config(
            "BerkeleyHumanoidJoystickFlatTerrain"
        )
        self.ppo_training_params = dict(self.ppo_params)
        
        # ===== 优化参数以减少内存使用 =====
        self.ppo_training_params['num_envs'] = 512  # 从 2048 降回 512
        self.ppo_training_params['batch_size'] = 128  # 128 * 4 = 512, 512 % 512 == 0
        self.ppo_training_params['num_minibatches'] = 4  # 4
        self.ppo_training_params['unroll_length'] = 20  # 恢复到 20
        
        
        print(f"✓ 优化后的配置（减少GPU内存使用）:")
        print(f"  - 并行环境数: {self.ppo_training_params['num_envs']}")
        print(f"  - 批次大小: {self.ppo_training_params['batch_size']}")
        print(f"  - Mini-batch 数: {self.ppo_training_params['num_minibatches']}")
        print(f"  - Unroll 长度: {self.ppo_training_params['unroll_length']}")

        if "network_factory" in self.ppo_params:
            network_factory = functools.partial(
                ppo_networks.make_ppo_networks, **self.ppo_params.network_factory
            )
            del self.ppo_training_params["network_factory"]
        else:
            network_factory = ppo_networks.make_ppo_networks
        
        self.ppo_training_params["num_timesteps"] = self.num_timesteps
        print(f"PPO params: {self.ppo_training_params}")

        train_fn = functools.partial(
            ppo.train,
            **self.ppo_training_params,
            network_factory=network_factory,
            randomization_fn=self.randomizer,
            progress_fn=self.progress_callback,
            policy_params_fn=self.policy_params_fn,
            restore_checkpoint_path=self.restore_checkpoint_path,
        )

        _, params, _ = train_fn(
            environment=self.env,
            eval_env=self.eval_env,
            wrap_env_fn=wrapper.wrap_for_brax_training,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="优化的 Open Duck Mini 训练脚本")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="checkpoints/small_bumps",
        help="检查点保存目录",
    )
    parser.add_argument(
        "--num_timesteps", 
        type=int, 
        default=50000000,
        help="训练步数（CPU 模式建议 5000 万）"
    )
    parser.add_argument(
        "--env", 
        type=str, 
        default="joystick", 
        help="环境类型"
    )
    parser.add_argument(
        "--task", 
        type=str, 
        default="small_bumps", 
        help="任务名称"
    )
    parser.add_argument(
        "--restore_checkpoint_path",
        type=str,
        default=None,
        help="恢复训练的检查点路径",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Open Duck Mini - 小凸起地形训练")
    print("=" * 60)
    print(f"任务: {args.task}")
    print(f"环境: {args.env}")
    print(f"训练步数: {args.num_timesteps:,}")
    print(f"输出目录: {args.output_dir}")
    print("=" * 60)

    runner = OptimizedRunner(args)
    runner.train()


if __name__ == "__main__":
    main()
