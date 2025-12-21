SYSTEM_PROMPT = (
    "You are a careful math reasoning assistant. Solve the problem step by step, "
    "explain briefly, and put the final answer in \\boxed{...}."
)

def gsm8k_to_prompt_mapper(example):
    system = SYSTEM_PROMPT
    question = example.get("question", "")
    answer = example.get("answer", "")
    solution = answer.split("####")[-1].strip()
    prompt = [
        {
            "role": "system",
            "content": system,
        },
        {
            "role": "user",
            "content": question,
        }
    ]
    return {
        "prompt": prompt,
        "solution": solution,
    }

