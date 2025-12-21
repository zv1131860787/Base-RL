from trl import GRPOTrainer
from datasets import load_dataset
from utils import list_files_by_suffix
from transformers import AutoModelForCausalLM, HfArgumentParser
from component.mapper import gsm8k_to_prompt_mapper
from component.arguments import GRPOArguments
from component.rewards import accuracy_reward

if __name__ == "__main__":
    args = GRPOArguments()
    parser = HfArgumentParser(GRPOArguments)
    (train_args, ) = parser.parse_args_into_dataclasses()

    if args.wandb_project:
        import wandb
        wandb.init(project=args.wandb_project, name=args.wandb_run_name)


    data_files = list_files_by_suffix(train_args.train_dir_path, train_args.train_file_format)
    train_dataset = load_dataset(train_args.train_file_format, data_files=data_files, split="train")
    train_dataset = train_dataset.map(gsm8k_to_prompt_mapper, remove_columns=train_dataset.column_names)

    grpo_trainer = GRPOTrainer(
        model=AutoModelForCausalLM.from_pretrained(train_args.model_name),
        args=train_args,
        train_dataset=train_dataset, 
        reward_funcs = [accuracy_reward]
    )
    grpo_trainer.train()