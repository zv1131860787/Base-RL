# RL4LM Suite — SFT / DPO / GRPO / DAPO (FSDP & DeepSpeed, TensorBoard Logs)

Un repositorio unificado para el entrenamiento de modelos LLM que soporta cuatro métodos de entrenamiento:

- **SFT** (Fine-tuning supervisado)
- **DPO** (Parejas de preferencias, offline)
- **GRPO** (Refuerzo de aprendizaje en línea, basado en el GRPOTrainer de TRL)
- **DAPO** (Refuerzo de aprendizaje en línea **sin parejas de preferencias**, una mejora de GRPO: **recorte asimétrico + muestreo dinámico**, con opción de una ligera barrera de KL)

Este repositorio tiene activados los registros de TensorBoard de forma predeterminada. Todos los procesos de entrenamiento escriben los eventos en el directorio `--output_dir/tb`.

---

## Instalación

```bash
pip install -r requirements.txt
# (opcional) Configura accelerate de forma interactiva
accelerate config
```

> Necesitas instalar la versión de `torch` CUDA que coincida con tu tarjeta gráfica.

---

## Formato de los datos

- **SFT** (`data/sft_train.jsonl`)
```json
{"prompt": "Escribe un saludo.", "response": "¡Que tengas un buen día y mucha felicidad!"}
```
- **DPO** (`data/dpo_train.jsonl`)
```json
{"prompt":"...","chosen":"...","rejected":"..."}
```
- **GRPO / DAPO** (`data/grpo_train.jsonl`)
```json
{"prompt":"Q: 2+3 ¿es igual a? Por favor, escribe final_answer: <num> al final", "ref_answer":"5"}
```
`ref_answer` es opcional y solo se utiliza si tu función de recompensa lo necesita. La función de recompensa está definida en `src/rewarding/rules.py` y puede personalizarse.

---

## Ejecutar (FSDP)

```bash
# SFT
accelerate launch --config_file configs/accelerate_fsdp.yaml   train.py --algo sft   --model_name Qwen2.5-7B-Instruct   --dataset_path data/sft_train.jsonl   --output_dir outputs/sft_fsdp

# DPO
accelerate launch --config_file configs/accelerate_fsdp.yaml   train.py --algo dpo   --model_name Qwen2.5-7B-Instruct   --dataset_path data/dpo_train.jsonl   --output_dir outputs/dpo_fsdp

# GRPO
accelerate launch --config_file configs/accelerate_fsdp.yaml   train.py --algo grpo   --model_name Qwen2.5-7B-Instruct   --dataset_path data/grpo_train.jsonl   --output_dir outputs/grpo_fsdp

# DAPO (RL en línea sin parejas de preferencias)
accelerate launch --config_file configs/accelerate_fsdp.yaml   train.py --algo dapo   --model_name Qwen2.5-7B-Instruct   --dataset_path data/grpo_train.jsonl   --output_dir outputs/dapo_fsdp
```

## Ejecutar (DeepSpeed ZeRO-3)

```bash
accelerate launch --config_file configs/accelerate_deepspeed.yaml   train.py --algo dpo   --model_name Qwen2.5-7B-Instruct   --dataset_path data/dpo_train.jsonl   --output_dir outputs/dpo_ds
```

> Para los demás algoritmos, solo necesitas cambiar el parámetro `--algo`.

---

## Visualizar registros (TensorBoard)

Todos los algoritmos escriben en `--output_dir/tb/` de forma predeterminada. Por ejemplo:
```bash
tensorboard --logdir outputs/sft_fsdp/tb     # SFT
tensorboard --logdir outputs/dpo_fsdp/tb     # DPO
tensorboard --logdir outputs/grpo_fsdp/tb    # GRPO
tensorboard --logdir outputs/dapo_fsdp/tb    # DAPO
```

Abre un navegador y visita la dirección local que se muestra para ver los gráficos.

**Convención de métricas**:
- SFT/DPO/GRPO (basado en el Trainer de HF/TRL): `train/loss`, `lr`, `epoch/step`, etc.
- DAPO (ciclo personalizado): `dapo/loss`, `dapo/reward_mean`, `dapo/ratio_mean`, `dapo/K`, `dapo/kl`, etc.

---

## Parámetros clave (entrada unificada)

- Comunes: `--model_name --dataset_path --output_dir --seed --use_lora/--no_lora --qlora/--no_qlora`
- SFT: `--sft_max_length --sft_learning_rate --sft_num_train_epochs --sft_per_device_train_batch_size`
- DPO: `--dpo_beta --max_steps --learning_rate --per_device_train_batch_size --gradient_accumulation_steps`
- GRPO (en línea): `--num_generations --max_prompt_len --max_new_tokens --kl_coeff --target_kl --use_vllm`
- **DAPO (en línea)**:
  - Muestreo: `--dapo_k_min --dapo_k_max --dapo_sched_interval`
  - Recorte: `--dapo_clip_low --dapo_clip_high` (asimétrico)
  - Regularización: `--dapo_len_norm --dapo_kl`
  - Generación: `--max_prompt_len --max_new_tokens --temperature --top_p --top_k`

---

## Estructura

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

## Notas
- **DAPO** es un método **en línea** que no requiere parejas `chosen/rejected`. Es similar a GRPO de TRL en términos de entrada de datos, pero con mejoras en la estrategia de recorte de ratios y muestreo.
- Si deseas utilizar **vLLM** para acelerar el muestreo de GRPO, instálalo en tu entorno y agrega `--use_vllm`.
- Para modelos grandes y contextos largos: si necesitas entrenar todo el modelo y escalas grandes, utiliza DeepSpeed ZeRO-3 y considera el offload.

¡Éxito!
