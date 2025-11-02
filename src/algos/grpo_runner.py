
from dataclasses import dataclass
from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer
from ..utils import build_model_and_tokenizer
from ..rewarding.rules import reward_fn

@dataclass
class GRPOArgs:
    model_name: str
    dataset_path: str
    output_dir: str = "outputs/grpo"
    max_prompt_len: int = 1024
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    num_generations: int = 4
    learning_rate: float = 5e-6
    warmup_ratio: float = 0.05
    weight_decay: float = 0.0
    gradient_accumulation_steps: int = 4
    per_device_train_batch_size: int = 1
    max_steps: int = 1000
    logging_steps: int = 10
    save_steps: int = 200
    eval_steps: int = 0
    kl_coeff: float = 0.02
    target_kl: float = 1.0
    use_lora: bool = True
    qlora: bool = True
    use_vllm: bool = False
    vllm_gpu_memory_utilization: float = 0.90

def run_grpo(a: GRPOArgs):
    import json
    rows = []
    with open(a.dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            rows.append({"prompt": j["prompt"], "meta": {"ref_answer": j.get("ref_answer")}})
    ds = Dataset.from_list(rows)

    model, tokenizer = build_model_and_tokenizer(a.model_name, qlora=a.qlora, use_lora=a.use_lora)

    cfg = GRPOConfig(
        output_dir=a.output_dir,
        per_device_train_batch_size=a.per_device_train_batch_size,
        gradient_accumulation_steps=a.gradient_accumulation_steps,
        learning_rate=a.learning_rate,
        weight_decay=a.weight_decay,
        warmup_ratio=a.warmup_ratio,
        logging_steps=a.logging_steps,
        save_steps=a.save_steps,
        max_steps=a.max_steps,
        dataloader_num_workers=2,
        bf16=True,
        remove_unused_columns=False,
        max_prompt_length=a.max_prompt_len,
        max_new_tokens=a.max_new_tokens,
        temperature=a.temperature,
        top_p=a.top_p,
        top_k=a.top_k,
        num_generations=a.num_generations,
        kl_coef=a.kl_coeff,
        target_kl=a.target_kl,
        use_vllm=a.use_vllm,
        vllm_gpu_memory_utilization=a.vllm_gpu_memory_utilization,
        report_to=["tensorboard"],
        logging_dir=f"{a.output_dir}/tb",
    )

    trainer = GRPOTrainer(model=model, processing_class=tokenizer, reward_func=reward_fn, args=cfg, train_dataset=ds)
    trainer.train()
    trainer.save_model(a.output_dir)
    tokenizer.save_pretrained(a.output_dir)
