# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Note that we don't combine the main with ray_trainer as ray_trainer is used by other main.
"""

import json
import os
import tempfile

import ray
from omegaconf import OmegaConf

from ..single_controller.ray import RayWorkerGroup
from ..utils.tokenizer import get_processor, get_tokenizer
from ..workers.fsdp_workers import FSDPWorker
from ..workers.reward import CustomRewardManager
from .config import PPOConfig
from .ray_trainer import RayPPOTrainer, ResourcePoolManager, Role


# please make sure main_task is not scheduled on head
@ray.remote(num_cpus=1)
class Runner:
    """A runner for RL training."""

    def __init__(self):
        """初始化 Runner，添加错误捕获以便调试"""
        try:
            import sys
            print(f"Runner.__init__ started, Python version: {sys.version}")
            print(f"CUDA_VISIBLE_DEVICES: {os.getenv('CUDA_VISIBLE_DEVICES', 'not set')}")
            import torch
            print(f"PyTorch CUDA available: {torch.cuda.is_available()}")
            if torch.cuda.is_available():
                print(f"PyTorch CUDA device count: {torch.cuda.device_count()}")
            print("Runner.__init__ completed successfully")
        except Exception as e:
            print(f"ERROR in Runner.__init__: {e}")
            import traceback
            traceback.print_exc()
            raise

    def run(self, config: PPOConfig):
        try:
            print("Runner.run started")
            # print config
            config.deep_post_init()
            print("Runner.run deep_post_init done")
            print(json.dumps(config.to_dict(), indent=2))

            # instantiate tokenizer
            tokenizer = get_tokenizer(
                config.worker.actor.model.model_path,
                trust_remote_code=config.worker.actor.model.trust_remote_code,
                use_fast=True,
            )
            processor = get_processor(
                config.worker.actor.model.model_path,
                trust_remote_code=config.worker.actor.model.trust_remote_code,
                use_fast=True,
            )
            print("Runner.run tokenizer/processor loaded")

            # define worker classes
            ray_worker_group_cls = RayWorkerGroup
            role_worker_mapping = {
                Role.ActorRollout: ray.remote(FSDPWorker),
                Role.Critic: ray.remote(FSDPWorker),
                Role.RefPolicy: ray.remote(FSDPWorker),
            }
            global_pool_id = "global_pool"
            resource_pool_spec = {
                global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
            }
            mapping = {
                Role.ActorRollout: global_pool_id,
                Role.Critic: global_pool_id,
                Role.RefPolicy: global_pool_id,
            }
            resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)

            reward_fn = CustomRewardManager(tokenizer=tokenizer, compute_score=config.worker.reward.compute_score)
            val_reward_fn = CustomRewardManager(tokenizer=tokenizer, compute_score=config.worker.reward.compute_score)

            trainer = RayPPOTrainer(
                config=config,
                tokenizer=tokenizer,
                processor=processor,
                role_worker_mapping=role_worker_mapping,
                resource_pool_manager=resource_pool_manager,
                ray_worker_group_cls=ray_worker_group_cls,
                reward_fn=reward_fn,
                val_reward_fn=val_reward_fn,
            )
            print("Runner.run trainer initialized, calling init_workers")
            trainer.init_workers()
            print("Runner.run init_workers done, starting fit")
            trainer.fit()
            print("Runner.run completed successfully")
        except Exception as e:
            print(f"ERROR in Runner.run: {e}")
            import traceback
            traceback.print_exc()
            raise


def main():
    cli_args = OmegaConf.from_cli()
    default_config = OmegaConf.structured(PPOConfig())

    if hasattr(cli_args, "config"):
        config_path = cli_args.pop("config", None)
        file_config = OmegaConf.load(config_path)
        default_config = OmegaConf.merge(default_config, file_config)

    ppo_config = OmegaConf.merge(default_config, cli_args)
    ppo_config = OmegaConf.to_object(ppo_config)

    if not ray.is_initialized():
        # this is for local ray cluster
        env_vars = {"TOKENIZERS_PARALLELISM": "true", "NCCL_DEBUG": "WARN"}
        # 如果设置了 CUDA_VISIBLE_DEVICES，传递到 Ray runtime_env
        cuda_visible_devices = os.getenv("CUDA_VISIBLE_DEVICES")
        if cuda_visible_devices:
            env_vars["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
        
        # 使用独立的 Ray 存储路径，避免与其他 Ray 集群冲突
        ray_temp_dir = os.path.join(tempfile.gettempdir(), f"ray_{os.getuid()}")
        os.makedirs(ray_temp_dir, exist_ok=True)
        
        # 初始化 Ray，使用 ignore_reinit_error 避免与其他集群冲突
        # 注意：Ray 会根据 CUDA_VISIBLE_DEVICES 环境变量自动检测可见的 GPU 数量
        try:
            ray.init(
                ignore_reinit_error=True,
                runtime_env={"env_vars": env_vars},
                _temp_dir=ray_temp_dir,
                num_cpus=None,  # 自动检测
                num_gpus=None,  # 根据 CUDA_VISIBLE_DEVICES 自动检测
            )
            print(f"Ray initialized successfully. Available resources: {ray.available_resources()}")
        except Exception as e:
            print(f"Ray initialization failed: {e}")
            raise

    # 为 Runner actor 也设置 runtime_env，确保环境变量正确传递
    runner_runtime_env = None
    cuda_visible_devices = os.getenv("CUDA_VISIBLE_DEVICES")
    if cuda_visible_devices:
        runner_runtime_env = {"env_vars": {"CUDA_VISIBLE_DEVICES": cuda_visible_devices, "TOKENIZERS_PARALLELISM": "true", "NCCL_DEBUG": "WARN"}}
    
    if runner_runtime_env:
        RunnerRemote = Runner.options(runtime_env=runner_runtime_env)
    else:
        RunnerRemote = Runner
    runner = RunnerRemote.remote()
    ray.get(runner.run.remote(ppo_config))


if __name__ == "__main__":
    main()
