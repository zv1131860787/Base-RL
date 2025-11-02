
from dataclasses import dataclass
from typing import Dict
from datasets import Dataset
from transformers import Trainer, TrainingArguments, DataCollatorForLanguageModeling
from ..utils import build_model_and_tokenizer

@dataclass
class SFTArgs:
    model_name: str
    dataset_path: str
    output_dir: str = "outputs/sft"
    sft_max_length: int = 2048
    learning_rate: float = 2e-5
    num_train_epochs: int = 1
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    warmup_ratio: float = 0.05
    weight_decay: float = 0.0
    logging_steps: int = 10
    save_steps: int = 200

def _load_sft(path: str) -> Dataset:
    import json
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            rows.append(j)
    return Dataset.from_list(rows)

def run_sft(a: SFTArgs):
    model, tokenizer = build_model_and_tokenizer(a.model_name, qlora=True, use_lora=True)
    ds = _load_sft(a.dataset_path)

    EOS = tokenizer.eos_token or "</s>"

    def to_example(ex: Dict):
        text = f"{ex['prompt']}{EOS}{ex['response']}{EOS}"
        tok = tokenizer(text, truncation=True, max_length=a.sft_max_length)
        input_ids = tok["input_ids"]
        # mask loss on prompt
        prompt_ids = tokenizer(f"{ex['prompt']}{EOS}", truncation=True, max_length=a.sft_max_length)["input_ids"]
        labels = [-100]*len(prompt_ids) + input_ids[len(prompt_ids):]
        labels = labels[:len(input_ids)]
        return {"input_ids": input_ids, "labels": labels}

    ds = ds.map(to_example, remove_columns=ds.column_names)
    ds.set_format(type="torch")

    collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)
    args = TrainingArguments(
        output_dir=a.output_dir,
        per_device_train_batch_size=a.per_device_train_batch_size,
        gradient_accumulation_steps=a.gradient_accumulation_steps,
        num_train_epochs=a.num_train_epochs,
        learning_rate=a.learning_rate,
        warmup_ratio=a.warmup_ratio,
        weight_decay=a.weight_decay,
        logging_steps=a.logging_steps,
        save_steps=a.save_steps,
        bf16=True,
        report_to=["tensorboard"],
        logging_dir=f"{a.output_dir}/tb",
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds, data_collator=collator, tokenizer=tokenizer)
    trainer.train()
    trainer.save_model(a.output_dir)
    tokenizer.save_pretrained(a.output_dir)
