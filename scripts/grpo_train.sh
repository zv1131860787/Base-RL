#!/usr/bin/env bash
# run_grpo.sh — 2 GPU: vLLM rollout on GPU0, trainer on GPU1
# 用法：
#   chmod +x run_grpo.sh
#   ./run_grpo.sh
# 或覆盖参数：
#   MODEL=Qwen/Qwen2.5-1.5B-Instruct NUM_GENERATIONS=1 ./run_grpo.sh

set -euo pipefail

########################
# 你需要改的：训练入口
########################
TRAIN_ENTRY="${TRAIN_ENTRY:-run_grpo.py}"   # 你的训练脚本路径，比如 ./scripts/train_grpo.py

########################
# 基本参数（可用环境变量覆盖）
########################
MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"

# 两张卡：vLLM 用 0，训练用 1
VLLM_GPU="${VLLM_GPU:-0}"
TRAIN_GPU="${TRAIN_GPU:-1}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
VLLM_BASE_URL="${VLLM_BASE_URL:-http://${HOST}:${PORT}}"

# vLLM server 侧
MAX_MODEL_LEN="${MAX_MODEL_LEN:-2048}"
VLLM_GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.90}"
TENSOR_PARALLEL="${TENSOR_PARALLEL:-1}"
DATA_PARALLEL="${DATA_PARALLEL:-1}"

# TRL/GRPO 侧（你代码里需要支持这些参数名；不支持就删掉对应行）
LR="${LR:-1e-6}"
MAX_STEPS="${MAX_STEPS:-2000}"          # 推荐：用步数控训练时长
NUM_EPOCHS="${NUM_EPOCHS:-1}"           # 如果你不用 max_steps 再用它
WARMUP_STEPS="${WARMUP_STEPS:-100}"
NUM_GENERATIONS="${NUM_GENERATIONS:-8}"
MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-512}"
MAX_COMPLETION_LEN="${MAX_COMPLETION_LEN:-2048}"
TRAIN_BSZ="${TRAIN_BSZ:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
BF16="${BF16:-1}"                        # 1=bf16, 0=fp16
OUTPUT_DIR="${OUTPUT_DIR:-./grpo_out}"
LOGGING_STEPS="${LOGGING_STEPS:-10}"
TOP_P="${TOP_P:-0.9}"
TOP_K="${TOP_K:-50}"
TEMPERATURE="${TEMPERATURE:-0.6}"
REPORT_TO="${REPORT_TO:-wandb}"

# accelerate
ACCELERATE_PROCESSES="${ACCELERATE_PROCESSES:-1}"

# 日志
LOG_DIR="${LOG_DIR:-./logs}"
mkdir -p "$LOG_DIR"
VLLM_LOG="$LOG_DIR/vllm_server.log"
TRAIN_LOG="$LOG_DIR/train.log"

########################
# 启动 vLLM server（GPU0）
########################
echo "[INFO] Starting vLLM server on GPU=${VLLM_GPU} at ${HOST}:${PORT}"
CUDA_VISIBLE_DEVICES="${VLLM_GPU}" \
  trl vllm-serve \
    --model "${MODEL}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --tensor-parallel-size "${TENSOR_PARALLEL}" \
    --data-parallel-size "${DATA_PARALLEL}" \
    --gpu_memory_utilization "${VLLM_GPU_MEM_UTIL}" \
    --max_model_len "${MAX_MODEL_LEN}" \
  >"${VLLM_LOG}" 2>&1 &

VLLM_PID=$!
echo "[INFO] vLLM PID=${VLLM_PID}, log=${VLLM_LOG}"

cleanup() {
  echo "[INFO] Cleaning up..."
  if kill -0 "${VLLM_PID}" >/dev/null 2>&1; then
    kill "${VLLM_PID}" >/dev/null 2>&1 || true
    sleep 1
    kill -9 "${VLLM_PID}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

########################
# 等待端口就绪
########################
echo "[INFO] Waiting for vLLM port ${PORT} ..."
python - <<PY
import socket, time
host="${HOST}"; port=int("${PORT}")
deadline=time.time()+120
ok=False
while time.time()<deadline:
    s=socket.socket()
    s.settimeout(1.0)
    try:
        s.connect((host, port))
        print("[OK] vLLM is reachable.")
        ok=True
        break
    except Exception:
        time.sleep(1.0)
    finally:
        try: s.close()
        except: pass
if not ok:
    raise SystemExit("[ERR] vLLM is not reachable, aborting.")
PY

########################
# 启动训练（GPU1）
########################
echo "[INFO] Starting training on GPU=${TRAIN_GPU}"
echo "[INFO] Train entry: ${TRAIN_ENTRY}"
echo "[INFO] vLLM base url: ${VLLM_BASE_URL}"
BF16_ARG=""
if [[ "${BF16}" == "1" ]]; then
  BF16_ARG="--bf16"
fi
CUDA_VISIBLE_DEVICES="${TRAIN_GPU}" \
accelerate launch --num_processes "${ACCELERATE_PROCESSES}" "${TRAIN_ENTRY}" \
  --model_name "${MODEL}" \
  --learning_rate "${LR}" \
  --max_steps "${MAX_STEPS}" \
  --num_train_epochs "${NUM_EPOCHS}" \
  --warmup_steps "${WARMUP_STEPS}" \
  --use_vllm true \
  --vllm_mode server \
  --vllm_server_base_url "${VLLM_BASE_URL}" \
  --num_generations "${NUM_GENERATIONS}" \
  --max_prompt_length "${MAX_PROMPT_LEN}" \
  --max_completion_length "${MAX_COMPLETION_LEN}" \
  --per_device_train_batch_size "${TRAIN_BSZ}" \
  --gradient_accumulation_steps "${GRAD_ACCUM}" \
  ${BF16_ARG} \
  --logging_steps "${LOGGING_STEPS}" \
  --output_dir "${OUTPUT_DIR}" \
  --top_p "${TOP_P}" \
  --top_k "${TOP_K}" \
  --temperature "${TEMPERATURE}" \
  --report_to "${REPORT_TO}" \
  >"${TRAIN_LOG}" 2>&1

echo "[INFO] Done. train log=${TRAIN_LOG}, output_dir=${OUTPUT_DIR}"
