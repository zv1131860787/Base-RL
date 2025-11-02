
import re
from typing import Any, Dict, List, Optional

FINAL_ANS_RE = re.compile(r"final_answer\s*:\s*([-\d\.]+)", re.IGNORECASE)

def extract_final_answer(text: str) -> Optional[str]:
    m = FINAL_ANS_RE.search(text)
    return m.group(1) if m else None

def compute_rule_reward(prompt: str, output: str, ref_answer: Optional[str]) -> float:
    score = 0.0
    if output and "final_answer" in output.lower():
        score += 0.2
    L = len((output or "").split())
    if 10 <= L <= 800:
        score += 0.1
    else:
        score -= 0.05
    if ref_answer is not None:
        pred = extract_final_answer(output or "")
        if pred is not None and pred.strip() == str(ref_answer).strip():
            score += 1.0
    if any(k in (output or "").lower() for k in ["因此", "所以", "we have", "推理", "hence", "because"]):
        score += 0.1
    return max(0.0, min(1.0, score))

def reward_fn(samples: List[Dict[str, Any]]) -> List[float]:
    rewards = []
    for s in samples:
        prompt = s.get("prompt", "")
        output = s.get("output", "")
        ref = s.get("meta", {}).get("ref_answer", None)
        r = compute_rule_reward(prompt, output, ref)
        rewards.append(r)
    return rewards
