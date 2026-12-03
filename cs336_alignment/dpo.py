"""Reference-relative pairwise preference loss for a causal language model."""

import torch
import torch.nn.functional as F

from .instruction_data import format_instruction
from .log_probs import get_response_log_probs


def _sequence_log_prob(model, tokens):
    ids = torch.tensor([tokens], dtype=torch.long, device=next(model.parameters()).device)
    return get_response_log_probs(model, ids[:, :-1], ids[:, 1:])["log_probs"].sum()


def dpo_terms(lm, lm_ref, tokenizer, beta, prompt, response_chosen, response_rejected):
    if tokenizer.eos_token is None:
        raise ValueError("Preference scoring requires an EOS token")
    chosen, rejected = [tokenizer.encode(format_instruction(prompt, response) + tokenizer.eos_token)
                        for response in (response_chosen, response_rejected)]
    policy_margin = _sequence_log_prob(lm, chosen) - _sequence_log_prob(lm, rejected)
    with torch.no_grad():
        reference_margin = _sequence_log_prob(lm_ref, chosen) - _sequence_log_prob(lm_ref, rejected)
    margin = policy_margin - reference_margin.to(policy_margin.device)
    return -F.logsigmoid(beta * margin), policy_margin, margin


def compute_per_instance_dpo_loss(lm, lm_ref, tokenizer, beta, prompt, response_chosen, response_rejected):
    loss, _, _ = dpo_terms(lm, lm_ref, tokenizer, beta, prompt, response_chosen, response_rejected)
    return loss
