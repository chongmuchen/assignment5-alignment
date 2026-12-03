"""Response masks and next-token probabilities for causal language models."""

import torch
import torch.nn.functional as F


def tokenize_prompt_and_output(prompt_strs, output_strs, tokenizer):
    if len(prompt_strs) != len(output_strs):
        raise ValueError("Every prompt needs one output")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("Tokenizer must have a padding or end-of-sequence token")
    prompts = [tokenizer.encode(text, add_special_tokens=False) for text in prompt_strs]
    outputs = [tokenizer.encode(text, add_special_tokens=False) for text in output_strs]
    length = max((len(prompt) + len(output) for prompt, output in zip(prompts, outputs, strict=True)), default=1)
    ids = torch.full((len(prompts), length), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for i, (prompt, output) in enumerate(zip(prompts, outputs, strict=True)):
        combined = prompt + output
        ids[i, : len(combined)] = torch.tensor(combined, dtype=torch.long)
        mask[i, len(prompt) : len(combined)] = True
    return {"input_ids": ids[:, :-1], "labels": ids[:, 1:], "response_mask": mask[:, 1:]}


def get_response_log_probs(model, input_ids, labels, return_token_entropy=False):
    logits = model(input_ids).logits
    log_probs = F.log_softmax(logits, dim=-1, dtype=torch.float32)
    scores = {"log_probs": log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)}
    if return_token_entropy:
        scores["token_entropy"] = torch.special.entr(log_probs.exp()).sum(dim=-1)
    return scores
