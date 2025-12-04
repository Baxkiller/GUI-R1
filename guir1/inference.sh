set -x

# 停止现有的 Ray 集群（如果存在）
# ray stop --force 2>/dev/null || true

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

MODEL_PATH=/home/hnzhang/Qwen3-VL-4B
# MODEL_PATH=/home/hnzhang/GUI-R1/GUI-R1/checkpoints/easy_r1/qwen2_5_vl_3b_guir1_grpo_step150
DATA_DIR=/home/hnzhang/GUI_dataset/GUI-R1-3K

python inference/inference_vllm_android.py --model_path ${MODEL_PATH} --data_path ${DATA_DIR}/androidcontrol_high_test.parquet --num_actor 1
python inference/inference_vllm_android.py --model_path ${MODEL_PATH} --data_path ${DATA_DIR}/androidcontrol_low_test.parquet
# python inference/inference_vllm_guiact_web.py --model_path ${MODEL_PATH} --data_path ${DATA_DIR}/guiact_web_test.parquet --num_actor 1
# python inference/inference_vllm_guiodyssey.py --model_path ${MODEL_PATH} --data_path ${DATA_DIR}/guiodyssey_test.parquet --num_actor 1
# python inference/inference_vllm_omniact_desktop.py --model_path ${MODEL_PATH} --data_path ${DATA_DIR}/omniact_desktop_test.parquet --num_actor 1
# python inference/inference_vllm_omniact_web.py --model_path ${MODEL_PATH} --data_path ${DATA_DIR}/omniact_web_test.parquet --num_actor 1
# python inference/inference_vllm_screenspot.py --model_path ${MODEL_PATH} --data_path ${DATA_DIR}/screenspot_test.parquet --num_actor 1
# python inference/inference_vllm_screenspot.py --model_path ${MODEL_PATH} --data_path ${DATA_DIR}/screenspot_pro_test.parquet --num_actor 1