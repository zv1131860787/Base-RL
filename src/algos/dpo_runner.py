
from dataclasses import dataclass
from datasets import Dataset
from trl import DPOTrainer, DPOConfig
from ..utils import build_model_and_tokenizer

@dataclass
class DPOArgs:
    model_name: str
    dataset_path: str
    output_dir: str = "outputs/dpo"
    dpo_beta: float = 0.1
    learning_rate: float = 5e-6
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    max_steps: int = 1000
    logging_steps: int = 10
    save_steps: int = 200
    warmup_ratio: float = 0.05
    weight_decay: float = 0.0

def run_dpo(a: DPOArgs):
    import json
    rows = []
    with open(a.dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            rows.append({"prompt": j["prompt"], "chosen": j["chosen"], "rejected": j["rejected"]})
    ds = Dataset.from_list(rows)

    model, tokenizer = build_model_and_tokenizer(a.model_name, qlora=True, use_lora=True)

    cfg = DPOConfig(
        output_dir=a.output_dir,
        per_device_train_batch_size=a.per_device_train_batch_size,
        gradient_accumulation_steps=a.gradient_accumulation_steps,
        learning_rate=a.learning_rate,
        warmup_ratio=a.warmup_ratio,
        weight_decay=a.weight_decay,
        bf16=True,
        logging_steps=a.logging_steps,
        save_steps=a.save_steps,
        max_steps=a.max_steps,
        beta=a.dpo_beta,
        report_to=["tensorboard"],
        logging_dir=f"{a.output_dir}/tb",
    )

    trainer = DPOTrainer(model=model, processing_class=tokenizer, args=cfg, train_dataset=ds)
    trainer.train()
    trainer.save_model(a.output_dir)
    tokenizer.save_pretrained(a.output_dir)
