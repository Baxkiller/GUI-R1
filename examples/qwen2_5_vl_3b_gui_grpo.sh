set -x

# 停止现有的 Ray 集群（如果存在）
ray stop --force 2>/dev/null || true

# 只使用 GPU1
export CUDA_VISIBLE_DEVICES=1

# 禁用Tensorflow相关包
export TRANSFORMERS_NO_TF=1
export USE_TF=0

# 设置 CUDA 相关环境变量
export NCCL_DEBUG=WARN
export TOKENIZERS_PARALLELISM=true

# 抑制 TensorFlow/XLA 的重复注册警告（这些警告是无害的）
export TF_CPP_MIN_LOG_LEVEL=1  # 只显示 ERROR，抑制 INFO/WARNING
export XLA_FLAGS="--xla_gpu_strict_conv_algorithm_picker=false"

MODEL_PATH=/home/hnzhang/Qwen2.5-VL-3B  # replace it with your local file path

SYSTEM_PROMPT=""""""

python3 -m verl.trainer.main \
    config=examples/config.yaml \
    data.train_files=/home/hnzhang/GUI_dataset/GUI-R1-3K/train.parquet \
    data.val_files=/home/hnzhang/GUI_dataset/GUI-R1-3K/test.parquet \
    data.system_prompt="${SYSTEM_PROMPT}" \
    worker.actor.model.model_path=${MODEL_PATH} \
    worker.rollout.tensor_parallel_size=1 \
    worker.rollout.enable_chunked_prefill=false \
    worker.reward.compute_score=r1gui \
    trainer.experiment_name=qwen2_5_vl_3b_guir1_grpo \
    trainer.n_gpus_per_node=1 \
    data.max_pixels=1258291 \
    data.max_prompt_length=2048 \
    data.max_response_length=1024 \
    data.val_batch_size=8 \
    data.rollout_batch_size=32 \
    worker.rollout.gpu_memory_utilization=0.4 
    # worker.actor.fsdp.enable_cpu_offload=true
