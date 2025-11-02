
from dataclasses import dataclass
from typing import List, Dict
import os, copy, torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from datasets import Dataset
from transformers import get_scheduler
from ..utils import build_model_and_tokenizer
from ..rewarding.rules import reward_fn

@dataclass
class DAPOArgs:
    model_name: str
    dataset_path: str
    output_dir: str = "outputs/dapo"
    # generation
    dapo_k_min: int = 2
    dapo_k_max: int = 6
    dapo_sched_interval: int = 200   # steps to grow K
    max_prompt_len: int = 1024
    max_new_tokens: int = 256
    temperature: float = 0.8
    top_p: float = 0.9
    top_k: int = 50
    # optimization
    learning_rate: float = 5e-6
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    warmup_ratio: float = 0.05
    max_steps: int = 1000
    logging_steps: int = 10
    save_steps: int = 200
    weight_decay: float = 0.0
    # clipping & reg
    dapo_clip_low: float = 0.2     # for negative advantages: ratio >= 1 - clip_low
    dapo_clip_high: float = 0.2    # for positive advantages: ratio <= 1 + clip_high
    dapo_len_norm: bool = True
    dapo_kl: float = 0.005          # tiny KL to frozen ref (optional)
    # LoRA/QLoRA
    use_lora: bool = True
    qlora: bool = True

def _load_prompts(path: str) -> Dataset:
    import json
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            rows.append({"prompt": j["prompt"], "meta": {"ref_answer": j.get("ref_answer")}})
    return Dataset.from_list(rows)

def _seq_logprob_and_len(model, tokenizer, prompt: str, resp: str, max_length: int):
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        p = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length).to(device)
        r = tokenizer(resp, return_tensors="pt", truncation=True, max_length=max_length).to(device)
        input_ids = torch.cat([p.input_ids, r.input_ids[:,1:]], dim=1)
        attn = torch.ones_like(input_ids)
        out = model(input_ids=input_ids, attention_mask=attn)
        logits = out.logits[:, :-1, :]
        labels = input_ids[:, 1:]
        resp_start = p.input_ids.shape[1]-1
        resp_logits = logits[:, resp_start:, :]
        resp_labels = labels[:, resp_start:]
        logprobs = torch.log_softmax(resp_logits, dim=-1)
        token_lp = logprobs.gather(-1, resp_labels.unsqueeze(-1)).squeeze(-1)
        return token_lp.sum(dim=1), resp_labels.shape[1]

def _generate_k(model, tokenizer, prompt: str, K: int, max_new_tokens: int, temperature: float, top_p: float, top_k: int) -> List[str]:
    device = next(model.parameters()).device
    p = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096).to(device)
    gens = []
    for _ in range(K):
        out = model.generate(
            **p,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        text = tokenizer.decode(out[0], skip_special_tokens=True)
        base = tokenizer.decode(p.input_ids[0], skip_special_tokens=True)
        gens.append(text[len(base):].strip())
    return gens

def run_dapo(a: DAPOArgs):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.output_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=os.path.join(a.output_dir, "tb"))

    policy, tokenizer = build_model_and_tokenizer(a.model_name, qlora=a.qlora, use_lora=a.use_lora)
    policy.to(device)
    behavior = copy.deepcopy(policy).eval()
    for p in behavior.parameters(): p.requires_grad_(False)
    ref = copy.deepcopy(policy).eval()
    for p in ref.parameters(): p.requires_grad_(False)

    ds = _load_prompts(a.dataset_path)
    dl = DataLoader(ds, batch_size=a.per_device_train_batch_size, shuffle=True)

    optim = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=a.learning_rate, weight_decay=a.weight_decay)
    total_updates = a.max_steps
    warmup = int(total_updates * a.warmup_ratio)
    sched = get_scheduler("cosine", optimizer=optim, num_warmup_steps=warmup, num_training_steps=total_updates)

    step = 0
    policy.train()
    while step < a.max_steps:
        for batch in dl:
            if step >= a.max_steps: break
            loss_acc = 0.0
            reward_mean = 0.0
            ratio_mean = 0.0
            K_now = min(a.dapo_k_max, a.dapo_k_min + step // max(1, a.dapo_sched_interval))
            micro = max(1, a.gradient_accumulation_steps)

            for m in range(micro):
                if m >= len(batch["prompt"]): break
                prompt = batch["prompt"][m]
                meta = batch.get("meta", [{}])[m]

                candidates = _generate_k(policy, tokenizer, prompt, K_now, a.max_new_tokens, a.temperature, a.top_p, a.top_k)
                samples = [{"prompt": prompt, "output": c, "meta": meta} for c in candidates]
                rewards = reward_fn(samples)
                r = torch.tensor(rewards, dtype=torch.float32, device=device)
                adv = r - r.mean()
                reward_mean += r.mean().item() / micro

                lp_new_list, lp_old_list, lp_ref_list, lens = [], [], [], []
                for c in candidates:
                    lp_new, L = _seq_logprob_and_len(policy, tokenizer, prompt, c, a.max_prompt_len)
                    lp_old, _ = _seq_logprob_and_len(behavior, tokenizer, prompt, c, a.max_prompt_len)
                    lp_ref, _ = _seq_logprob_and_len(ref, tokenizer, prompt, c, a.max_prompt_len)
                    lp_new_list.append(lp_new.squeeze(0)); lp_old_list.append(lp_old.squeeze(0)); lp_ref_list.append(lp_ref.squeeze(0)); lens.append(L)
                lp_new = torch.stack(lp_new_list)
                lp_old = torch.stack(lp_old_list)
                lp_ref = torch.stack(lp_ref_list)
                lens_t = torch.tensor(lens, dtype=torch.float32, device=device)

                ratio = torch.exp(lp_new - lp_old)
                ratio_mean += ratio.mean().item() / micro

                pos = adv > 0
                neg = ~pos
                ratio_clipped = ratio.clone()
                if a.dapo_clip_high > 0:
                    ratio_clipped[pos] = torch.minimum(ratio[pos], torch.tensor(1.0 + a.dapo_clip_high, device=device))
                if a.dapo_clip_low > 0:
                    ratio_clipped[neg] = torch.maximum(ratio[neg], torch.tensor(1.0 - a.dapo_clip_low, device=device))

                weight = adv / (lens_t if a.dapo_len_norm else 1.0)
                obj = ratio_clipped * weight
                loss = -obj.mean()

                if a.dapo_kl > 0:
                    kl = (lp_new - lp_ref).mean()
                    loss = loss + a.dapo_kl * kl
                    writer.add_scalar("dapo/kl", kl.item(), step)

                loss = loss / micro
                loss.backward()
                loss_acc += float(loss.item())

            optim.step(); sched.step(); optim.zero_grad(set_to_none=True)
            step += 1

            if step % a.logging_steps == 0:
                writer.add_scalar("dapo/loss", loss_acc, step)
                writer.add_scalar("dapo/reward_mean", reward_mean, step)
                writer.add_scalar("dapo/ratio_mean", ratio_mean, step)
                writer.add_scalar("dapo/K", K_now, step)

            if step % a.save_steps == 0:
                policy.save_pretrained(a.output_dir)

            if step % max(50, a.dapo_sched_interval) == 0:
                behavior.load_state_dict(policy.state_dict())

            if step >= a.max_steps: break

    policy.save_pretrained(a.output_dir)
    writer.close()
