"""Local generation shared by evaluation and RL rollouts."""

from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class Completion:
    text: str
    token_count: int


def load_model(model_path, device="cpu"):
    kwargs = {"dtype": torch.bfloat16} if str(device).startswith("cuda") else {}
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, **kwargs).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


@torch.no_grad()
def generate_local(
    model,
    tokenizer,
    prompts,
    *,
    n=1,
    max_tokens=512,
    temperature=1.0,
    batch_size=16,
    stop=None,
    add_special_tokens=False,
):
    if n < 1 or batch_size < 1 or max_tokens < 1:
        raise ValueError("n, batch_size, and max_tokens must be positive")
    expanded_prompts = [prompt for prompt in prompts for _ in range(n)]
    device = next(model.parameters()).device
    was_training = model.training
    old_padding_side = tokenizer.padding_side
    completions = []
    model.eval()
    tokenizer.padding_side = "left"
    try:
        for i in range(0, len(expanded_prompts), batch_size):
            inputs = tokenizer(
                expanded_prompts[i : i + batch_size],
                padding=True,
                return_tensors="pt",
                add_special_tokens=add_special_tokens,
            ).to(device)
            kwargs = {"temperature": temperature, "top_p": 1.0, "top_k": 0} if temperature > 0 else {}
            ids = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=temperature > 0,
                pad_token_id=tokenizer.pad_token_id,
                **kwargs,
            )[:, inputs["input_ids"].shape[1] :]
            for row in ids.cpu().tolist():
                if tokenizer.eos_token_id in row:
                    row = row[: row.index(tokenizer.eos_token_id)]
                text = tokenizer.decode(row, skip_special_tokens=True)
                if stop and stop in text:
                    text = text[: text.index(stop) + len(stop)]
                    token_count = len(tokenizer.encode(text, add_special_tokens=False))
                else:
                    token_count = len(row)
                completions.append(Completion(text, token_count))
    finally:
        tokenizer.padding_side = old_padding_side
        model.train(was_training)
    return completions
