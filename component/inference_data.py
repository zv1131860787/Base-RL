from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple


@dataclass
class PromptSample:
    prompt: str
    answer: str | None = None
    md5: str | None = None


def load_prompts(path: str) -> List[PromptSample]:
    prompts: List[PromptSample] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                maybe_json = json.loads(line)
                if isinstance(maybe_json, dict) and "prompt" in maybe_json:
                    prompt_text = str(maybe_json["prompt"])
                    md5 = maybe_json.get("md5")
                    raw_answer = maybe_json.get("answer")
                    answer_text = None if raw_answer is None else str(raw_answer)
                    prompts.append(PromptSample(prompt=prompt_text, answer=answer_text, md5=md5))
                elif isinstance(maybe_json, str):
                    prompts.append(PromptSample(prompt=maybe_json))
                else:
                    prompts.append(PromptSample(prompt=line))
            except json.JSONDecodeError:
                prompts.append(PromptSample(prompt=line))
    if not prompts:
        raise ValueError(f"No prompts found in {path}")
    return prompts


def extract_boxed_answer(text: str) -> str | None:
    idx = text.rfind(r"\boxed")
    if idx == -1:
        numbers = re.findall(r"-?\d+(?:\.\d+)?", text)
        return numbers[-1] if numbers else None

    start = text.find("{", idx)
    if start == -1:
        numbers = re.findall(r"-?\d+(?:\.\d+)?", text)
        return numbers[-1] if numbers else None

    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                content = text[start + 1 : i].strip()
                return content or None

    numbers = re.findall(r"-?\d+(?:\.\d+)?", text)
    return numbers[-1] if numbers else None


def write_jsonl_stream(
    out_path: str,
    pairs: Iterable[Tuple[str, str, int, int]],
    preview_first: bool = False,
    progress_every: int = 50,
    answers: Sequence[str | None] | None = None,
    md5s: Sequence[str | None] | None = None,
) -> Tuple[int, int, int]:
    def _normalize_text(text: str | None) -> str | None:
        if text is None:
            return None
        return text.strip()

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    count = 0
    matched = 0
    total_eval = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for _, (prompt, response, sample_idx, choice_idx) in enumerate(pairs):
            extracted_answer = _normalize_text(extract_boxed_answer(response))
            reference_answer = None
            if answers is not None and sample_idx < len(answers):
                reference_answer = _normalize_text(answers[sample_idx])

            md5 = None
            if md5s is not None and sample_idx < len(md5s):
                md5 = md5s[sample_idx]

            is_true: bool | None = None
            if reference_answer is not None:
                total_eval += 1
                if extracted_answer is not None and extracted_answer == reference_answer:
                    is_true = True
                    matched += 1
                else:
                    is_true = False

            record = {
                "prompt": prompt,
                "response": response,
                "is_true": is_true,
                "extracted_answer": extracted_answer,
                "reference_answer": reference_answer,
                "sample_idx": sample_idx,
                "choice_idx": choice_idx,
                "md5": md5,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            count += 1
            if preview_first and count == 1:
                print("\n=== Preview of first response ===")
                print(response)
                print("=== End preview ===\n", flush=True)
            elif progress_every and count % progress_every == 0:
                print(f"Generated {count} responses so far...", flush=True)
    return count, matched, total_eval
