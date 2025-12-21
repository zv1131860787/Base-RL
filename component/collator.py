from __future__ import annotations

from typing import List, Dict, Any, Optional

import torch
from transformers import PreTrainedTokenizerBase

SYSTEM_PROMPT = (
    "You are a careful math reasoning assistant. Solve the problem step by step, "
    "explain briefly, and put the final answer in \\boxed{...}."
)

