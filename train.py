
import argparse, random
import numpy as np
import torch
from src.algos.sft_runner import run_sft, SFTArgs
from src.algos.dpo_runner import run_dpo, DPOArgs
from src.algos.grpo_runner import run_grpo, GRPOArgs
from src.algos.dapo_runner import run_dapo, DAPOArgs

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["sft","dpo","grpo","dapo"], required=True)
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="outputs/run")
    parser.add_argument("--seed", type=int, default=42)
    # LoRA/QLoRA flags (builder内部默认开启，可用下面开关控制)
    parser.add_argument("--use_lora", action="store_true", default=True)
    parser.add_argument("--no_lora", dest="use_lora", action="store_false")
    parser.add_argument("--qlora", action="store_true", default=True)
    parser.add_argument("--no_qlora", dest="qlora", action="store_false")

    # SFT
    parser.add_argument("--sft_max_length", type=int, default=2048)
    parser.add_argument("--sft_learning_rate", type=float, default=2e-5)
    parser.add_argument("--sft_num_train_epochs", type=int, default=1)
    parser.add_argument("--sft_per_device_train_batch_size", type=int, default=1)

    # DPO/GRPO/DAPO shared
    parser.add_argument("--max_steps", type=int, default=1000)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=200)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--learning_rate", type=float, default=5e-6)

    # DPO
    parser.add_argument("--dpo_beta", type=float, default=0.1)

    # GRPO/DAPO generation
    parser.add_argument("--max_prompt_len", type=int, default=1024)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--num_generations", type=int, default=4)
    parser.add_argument("--kl_coeff", type=float, default=0.02)
    parser.add_argument("--target_kl", type=float, default=1.0)
    parser.add_argument("--use_vllm", action="store_true", default=False)
    parser.add_argument("--vllm_gpu_memory_utilization", type=float, default=0.9)

    # DAPO extras
    parser.add_argument("--dapo_k_min", type=int, default=2)
    parser.add_argument("--dapo_k_max", type=int, default=6)
    parser.add_argument("--dapo_sched_interval", type=int, default=200)
    parser.add_argument("--dapo_clip_low", type=float, default=0.2)
    parser.add_argument("--dapo_clip_high", type=float, default=0.2)
    parser.add_argument("--dapo_len_norm", action="store_true", default=True)
    parser.add_argument("--dapo_kl", type=float, default=0.005)

    args = parser.parse_args()
    set_seed(args.seed)

    if args.algo == "sft":
        a = SFTArgs(
            model_name=args.model_name,
            dataset_path=args.dataset_path,
            output_dir=args.output_dir,
            sft_max_length=args.sft_max_length,
            learning_rate=args.sft_learning_rate,
            num_train_epochs=args.sft_num_train_epochs,
            per_device_train_batch_size=args.sft_per_device_train_batch_size,
        )
        run_sft(a)

    elif args.algo == "dpo":
        a = DPOArgs(
            model_name=args.model_name,
            dataset_path=args.dataset_path,
            output_dir=args.output_dir,
            dpo_beta=args.dpo_beta,
            learning_rate=args.learning_rate,
            per_device_train_batch_size=args.per_device_train_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            max_steps=args.max_steps,
            logging_steps=args.logging_steps,
            save_steps=args.save_steps,
            warmup_ratio=args.warmup_ratio,
            weight_decay=args.weight_decay,
        )
        run_dpo(a)

    elif args.algo == "grpo":
        a = GRPOArgs(
            model_name=args.model_name,
            dataset_path=args.dataset_path,
            output_dir=args.output_dir,
            max_prompt_len=args.max_prompt_len,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            num_generations=args.num_generations,
            learning_rate=args.learning_rate,
            warmup_ratio=args.warmup_ratio,
            weight_decay=args.weight_decay,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            per_device_train_batch_size=args.per_device_train_batch_size,
            max_steps=args.max_steps,
            logging_steps=args.logging_steps,
            save_steps=args.save_steps,
            kl_coeff=args.kl_coeff,
            target_kl=args.target_kl,
            use_lora=args.use_lora,
            qlora=args.qlora,
            use_vllm=args.use_vllm,
            vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        )
        run_grpo(a)

    elif args.algo == "dapo":
        a = DAPOArgs(
            model_name=args.model_name,
            dataset_path=args.dataset_path,
            output_dir=args.output_dir,
            dapo_k_min=args.dapo_k_min,
            dapo_k_max=args.dapo_k_max,
            dapo_sched_interval=args.dapo_sched_interval,
            max_prompt_len=args.max_prompt_len,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            learning_rate=args.learning_rate,
            per_device_train_batch_size=args.per_device_train_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            warmup_ratio=args.warmup_ratio,
            max_steps=args.max_steps,
            logging_steps=args.logging_steps,
            save_steps=args.save_steps,
            weight_decay=args.weight_decay,
            dapo_clip_low=args.dapo_clip_low,
            dapo_clip_high=args.dapo_clip_high,
            dapo_len_norm=args.dapo_len_norm,
            dapo_kl=args.dapo_kl,
            use_lora=args.use_lora,
            qlora=args.qlora,
        )
        run_dapo(a)

if __name__ == "__main__":
    main()
