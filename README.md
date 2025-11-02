
# RL4LM Suite — SFT / DPO / GRPO / DAPO  (FSDP & DeepSpeed, TensorBoard Logs)

一个统一的 LLM 训练仓库，支持四种训练方式：

- **SFT**（监督微调）
- **DPO**（偏好对，离线）
- **GRPO**（在线 RL，基于 TRL 的 GRPOTrainer）
- **DAPO**（在线 RL，**无偏好对**，在 GRPO 思路上的改进：**非对称剪切 + 动态采样**，可选轻量 KL 护栏）

本仓库默认**启用 TensorBoard 日志**。所有训练会把事件写到 `--output_dir/tb` 下。

---

## 安装

```bash
pip install -r requirements.txt
# (可选) 交互式配置 accelerate
accelerate config
```

> 你需要安装与显卡匹配的 `torch` CUDA 版本。

---

## 数据格式

- **SFT** (`data/sft_train.jsonl`)
```json
{"prompt": "写个祝福语。", "response": "祝你事事顺心，天天开心！"}
```
- **DPO** (`data/dpo_train.jsonl`)
```json
{"prompt":"...","chosen":"...","rejected":"..."}
```
- **GRPO / DAPO** (`data/grpo_train.jsonl`)
```json
{"prompt":"Q: 2+3 等于？请在末尾输出 final_answer: <num>", "ref_answer":"5"}
```
`ref_answer` 可选，仅当你的奖励函数需要时使用。奖励函数在 `src/rewarding/rules.py`，可自定义。

---

## 启动（FSDP）

```bash
# SFT
accelerate launch --config_file configs/accelerate_fsdp.yaml   train.py --algo sft   --model_name Qwen2.5-7B-Instruct   --dataset_path data/sft_train.jsonl   --output_dir outputs/sft_fsdp

# DPO
accelerate launch --config_file configs/accelerate_fsdp.yaml   train.py --algo dpo   --model_name Qwen2.5-7B-Instruct   --dataset_path data/dpo_train.jsonl   --output_dir outputs/dpo_fsdp

# GRPO
accelerate launch --config_file configs/accelerate_fsdp.yaml   train.py --algo grpo   --model_name Qwen2.5-7B-Instruct   --dataset_path data/grpo_train.jsonl   --output_dir outputs/grpo_fsdp

# DAPO（在线无偏好对）
accelerate launch --config_file configs/accelerate_fsdp.yaml   train.py --algo dapo   --model_name Qwen2.5-7B-Instruct   --dataset_path data/grpo_train.jsonl   --output_dir outputs/dapo_fsdp
```

## 启动（DeepSpeed ZeRO-3）

```bash
accelerate launch --config_file configs/accelerate_deepspeed.yaml   train.py --algo dpo   --model_name Qwen2.5-7B-Instruct   --dataset_path data/dpo_train.jsonl   --output_dir outputs/dpo_ds
```

> 其他算法仅需切换 `--algo`。

---

## 查看日志（TensorBoard）

所有算法默认写入 `--output_dir/tb/`。例如：
```bash
tensorboard --logdir outputs/sft_fsdp/tb     # SFT
tensorboard --logdir outputs/dpo_fsdp/tb     # DPO
tensorboard --logdir outputs/grpo_fsdp/tb    # GRPO
tensorboard --logdir outputs/dapo_fsdp/tb    # DAPO
```

打开浏览器访问提示的本地地址即可查看曲线。

**指标约定**：
- SFT/DPO/GRPO（基于 HF/TRL 的 Trainer）：`train/loss`、`lr`、`epoch/step` 等
- DAPO（自定义循环）：`dapo/loss`、`dapo/reward_mean`、`dapo/ratio_mean`、`dapo/K`、`dapo/kl` 等

---

## 关键参数（统一入口）

- 通用：`--model_name --dataset_path --output_dir --seed --use_lora/--no_lora --qlora/--no_qlora`
- SFT：`--sft_max_length --sft_learning_rate --sft_num_train_epochs --sft_per_device_train_batch_size`
- DPO：`--dpo_beta --max_steps --learning_rate --per_device_train_batch_size --gradient_accumulation_steps`
- GRPO（在线）：`--num_generations --max_prompt_len --max_new_tokens --kl_coeff --target_kl --use_vllm`
- **DAPO（在线）**：
  - 采样：`--dapo_k_min --dapo_k_max --dapo_sched_interval`
  - 剪切：`--dapo_clip_low --dapo_clip_high`（非对称）
  - 正则：`--dapo_len_norm --dapo_kl`
  - 生成：`--max_prompt_len --max_new_tokens --temperature --top_p --top_k`

---

## 结构

```
.
├── configs/
│   ├── accelerate_fsdp.yaml
│   ├── accelerate_deepspeed.yaml
│   └── ds_zero3.json
├── data/
│   ├── sft_train.jsonl
│   ├── dpo_train.jsonl
│   └── grpo_train.jsonl
├── src/
│   ├── utils.py
│   ├── rewarding/rules.py
│   └── algos/
│       ├── sft_runner.py
│       ├── dpo_runner.py
│       ├── grpo_runner.py
│       └── dapo_runner.py
├── train.py
└── requirements.txt
```

---

## 注意
- **DAPO** 是**在线**方法，不需要 `chosen/rejected` 对；它与 TRL 的 GRPO 相同数据输入，但在**比率剪切与采样策略**上改进。
- 如果你想用 **vLLM** 加速 GRPO 采样，可在环境中安装并加 `--use_vllm`。
- 大模型/长上下文：如需全参 + 超大规模，请优先使用 DeepSpeed ZeRO-3 并考虑 offload。

祝顺利！
