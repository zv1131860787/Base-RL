from trl import GRPOConfig
from dataclasses import dataclass, field, fields

@dataclass
class GRPOArguments(GRPOConfig):
    train_dir_path: str = field(default="data/train", metadata={"help": "Path to the directory containing the training data."})
    max_prompt_length: int = field(default=512, metadata={"help": "Maximum length of the prompt."})
    max_completion_length: int = field(default=2048, metadata={"help": "Maximum length of the completion."})
    num_generations: int = field(default=8, metadata={"help": "Number of generations per prompt."})
    per_device_train_batch_size: int = field(default=1, metadata={"help": "Batch size per GPU/TPU core/CPU for training."})
    gradient_accumulation_steps: int = field(default=4, metadata={"help": "Number of updates steps to accumulate before performing a backward/update pass."})
    bf16: bool = field(default=True, metadata={"help": "Use bf16 precision."})
    logging_steps: int = field(default=10, metadata={"help": "Log every X updates steps."})
    train_file_format: str = field(default="parquet", metadata={"help": "Format of the training file."})

    wandb_project: str = field(default="", metadata={"help": "Wandb project name."})
    wandb_run_name: str = field(default="", metadata={"help": "Wandb run name."})

    top_p: float = field(default=0.9, metadata={"help": "Top p for nucleus sampling."})
    top_k: int = field(default=50, metadata={"help": "Top k for top-k sampling."})
    temperature: float = field(default=0.6, metadata={"help": "Temperature for sampling."})
    
