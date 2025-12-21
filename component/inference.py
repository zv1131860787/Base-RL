#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Generator, Sequence, Tuple

from transformers import AutoTokenizer
from datasets import load_dataset

from component.inference_data import load_prompts, write_jsonl_stream
from component.mapper import gsm8k_to_prompt_mapper
import hashlib

SYSTEM_PROMPT = (
    "You are a careful math reasoning assistant. Solve the problem step by step, "
    "explain briefly, and put the final answer in \\boxed{...}."
)

def calculate_md5(data, encoding='utf-8'):
    """
    计算字符串或字节数据的MD5哈希值
    
    参数:
        data: 要计算哈希值的字符串或字节数据
        encoding: 字符串编码方式，默认为'utf-8'
    
    返回:
        小写十六进制格式的MD5哈希字符串
    """
    md5_hash = hashlib.md5()
    
    if isinstance(data, str):
        data = data.encode(encoding)
    
    md5_hash.update(data)
    return md5_hash.hexdigest()

def format_prompt(
    template: str,
    messages: Sequence[dict[str, str]],
    tokenizer=None,
    enable_thinking: bool = False,
) -> str:
    name = template.lower()
    if name == "plain":
        text_chunks = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            text_chunks.append(f"{role}: {content}")
        return "\n".join(text_chunks)
    if name == "qwen":
        if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
            try:
                return tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            except Exception:
                pass
        system_text = ""
        user_text = ""
        for msg in messages:
            if msg.get("role") == "system":
                system_text = msg.get("content", "")
            if msg.get("role") == "user":
                user_text = msg.get("content", "")
        return (
            f"<|im_start|>system\n{system_text}\n<|im_end|>\n"
            f"<|im_start|>user\n{user_text}\n<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    raise ValueError("template must be one of: plain, qwen")


@dataclass
class GenerationArgs:
    max_new_tokens: int
    temperature: float
    top_p: float
    top_k: int | None
    num_samples: int
    dtype: str | None
    batch_size: int


def _generate_vllm(
    model_path: str,
    lora_path: str | None,
    tokenizer_path: str | None,
    dataset_list: list | None,
    template: str,
    gen_args: GenerationArgs,
    enable_thinking: bool = False,
) -> Generator[Tuple[Sequence[dict[str, str]], str, int, int], None, None]:
    try:
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest
    except ImportError as exc:  # pragma: no cover - env dependent
        raise RuntimeError("vLLM is not installed") from exc

    sampling_params = SamplingParams(
        temperature=gen_args.temperature,
        top_p=gen_args.top_p,
        top_k=gen_args.top_k,
        max_tokens=gen_args.max_new_tokens,
        n=gen_args.num_samples,
    )

    llm_kwargs = dict(
        model=model_path,
        tokenizer=tokenizer_path or model_path,
        dtype=gen_args.dtype or "auto",
    )
    use_lora = bool(lora_path)
    if use_lora:
        llm_kwargs.update(enable_lora=True, max_lora_rank=16, max_loras=1)

    llm = LLM(**llm_kwargs)
    lora_req = None
    if use_lora:
        lora_req = LoRARequest("my_lora", 1, lora_path)

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path or model_path)
    if tokenizer.padding_side != "left":
        tokenizer.padding_side = "left"

    formatted_prompts = [
        [format_prompt(
            template,
            data["messages"],
            tokenizer=tokenizer,
            enable_thinking=enable_thinking,
        ), data["answer"], data["id"]]
        for data in dataset_list
    ]

    for start in range(0, len(formatted_prompts), gen_args.batch_size):
        batch = formatted_prompts[start : start + gen_args.batch_size]
        batch_messages = [temp[0] for temp in batch]
        outputs = llm.generate(
            list(batch_messages),
            sampling_params=sampling_params,
            lora_request=lora_req,
        )
        for index, (bth, output) in enumerate(zip(batch, outputs)):
            for choice_idx, curr_output in enumerate(output.outputs):
                yield bth[2], bth[0], bth[1], curr_output.text


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="vLLM inference runner.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--lora-path", default=None)
    parser.add_argument("--tokenizer-path", default=None)
    parser.add_argument("--prompts-file", required=True)
    parser.add_argument("--prompts-format", default="parquet")
    parser.add_argument("--output", default="preds.jsonl")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--template", default="plain", choices=["plain", "qwen"])
    parser.add_argument("--preview-first", action="store_true")
    parser.add_argument("--enable-thinking", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    dataset = load_dataset(args.prompts_format, data_files=[args.prompts_file])["train"]
    dataset = dataset.map(gsm8k_to_prompt_mapper, remove_columns=dataset.column_names)
    dataset_list = [{"id": calculate_md5(sample["prompt"]), "messages": sample["prompt"], "answer": sample["solution"]}  for sample in dataset]

    gen_args = GenerationArgs(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        num_samples=args.num_samples,
        dtype=args.dtype,
        batch_size=args.batch_size,
    )

    generator = _generate_vllm(
        args.model_path,
        args.lora_path,
        args.tokenizer_path,
        dataset_list,
        args.template,
        gen_args,
        enable_thinking=args.enable_thinking,
    )

    written, matched, total_eval = write_jsonl_stream(
        args.output,
        generator,
        preview_first=args.preview_first,
    )
    print(f"Wrote {written} responses to {args.output}")
    if total_eval:
        accuracy = matched / total_eval
        print(f"Evaluation accuracy: {accuracy:.2%} ({matched}/{total_eval} with references)")


if __name__ == "__main__":
    main()
