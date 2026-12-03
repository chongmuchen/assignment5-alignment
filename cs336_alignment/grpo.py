"""Group-based policy gradient objectives and reduction."""

from math import ceil

import torch


def compute_rollout_rewards(reward_fn, rollout_responses, repeated_ground_truths):
    scores = [
        reward_fn(response, target) for response, target in zip(rollout_responses, repeated_ground_truths, strict=True)
    ]
    if not scores:
        raise ValueError("A rollout batch must contain responses")
    metrics = {
        f"{key}_mean": sum(score[key] for score in scores) / len(scores)
        for key in ("reward", "format_reward", "answer_reward")
    }
    return torch.tensor([score["reward"] for score in scores], dtype=torch.float32), metrics


def compute_group_normalized_rewards(
    raw_rewards, group_size, baseline="mean", advantage_eps=1e-6, advantage_normalizer="std"
):
    if group_size < 1 or raw_rewards.numel() % group_size:
        raise ValueError("The reward batch must contain complete groups")
    if baseline not in ("mean", "none") or advantage_normalizer not in ("std", "none", "mean", "rms"):
        raise ValueError("Unknown baseline or advantage normalizer")
    groups = raw_rewards.reshape(-1, group_size)
    means = groups.mean(dim=-1, keepdim=True)
    spread = groups.std(dim=-1, keepdim=True, correction=min(1, group_size - 1))
    advantages = groups - means if baseline == "mean" else groups
    if advantage_normalizer == "std":
        advantages = advantages / (spread + advantage_eps)
    elif advantage_normalizer == "mean":
        advantages = advantages / (means + advantage_eps)
    elif advantage_normalizer == "rms":
        rms = groups.square().mean(dim=-1, keepdim=True).sqrt()
        advantages = advantages / (rms + advantage_eps)
    return advantages.reshape_as(raw_rewards), {"group_reward_std_mean": spread.mean().detach().item()}


def compute_policy_gradient_loss(
    raw_rewards_or_advantages,
    policy_log_probs,
    importance_reweighting_method="none",
    old_log_probs=None,
    cliprange=None,
    response_mask=None,
):
    advantages = raw_rewards_or_advantages.detach().reshape(-1, 1)
    if importance_reweighting_method == "none":
        return -advantages * policy_log_probs, {}
    if old_log_probs is None or old_log_probs.shape != policy_log_probs.shape:
        raise ValueError("Importance reweighting requires matching behavior-policy log-probabilities")
    log_ratio = policy_log_probs - old_log_probs.detach()
    eligible = torch.ones_like(log_ratio, dtype=torch.bool) if response_mask is None else response_mask.bool()
    if importance_reweighting_method == "gspo":
        counts = eligible.sum(dim=-1, keepdim=True)
        log_ratio = log_ratio.masked_fill(~eligible, 0).sum(dim=-1, keepdim=True) / counts.clamp_min(1)
        eligible = counts > 0
    ratio = log_ratio.exp()
    objective = advantages * ratio
    if importance_reweighting_method == "noclip":
        return -objective, {}
    if importance_reweighting_method not in ("grpo", "gspo") or cliprange is None or cliprange < 0:
        raise ValueError("Clipped importance reweighting requires a nonnegative clip range")
    clipped_objective = advantages * ratio.clamp(1 - cliprange, 1 + cliprange)
    clipped = (clipped_objective < objective).detach()
    metrics = {"clip_count": (clipped & eligible).sum(), "clip_total": eligible.sum()}
    return -torch.minimum(objective, clipped_objective).expand_as(policy_log_probs), metrics


def aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss, mask, loss_normalization="sequence", normalization_constant=None
):
    per_sequence = per_token_policy_gradient_loss.masked_fill(~mask.bool(), 0).sum(dim=-1)
    if loss_normalization == "sequence":
        return (per_sequence / mask.sum(dim=-1).clamp_min(1)).mean()
    if loss_normalization == "constant" and normalization_constant is not None and normalization_constant > 0:
        return per_sequence.sum() / normalization_constant
    raise ValueError("Constant normalization requires a positive normalization constant")


def grpo_train_step(
    model,
    tokenizer,
    optimizer,
    gradient_accumulation_steps,
    max_grad_norm,
    reward_fn,
    repeated_prompts,
    rollout_responses,
    repeated_ground_truths,
    group_size,
    baseline="mean",
    advantage_eps=1e-6,
    advantage_normalizer="std",
    importance_reweighting_method="none",
    old_log_probs=None,
    cliprange=None,
    loss_normalization="sequence",
    normalization_constant=None,
):
    from .log_probs import get_response_log_probs, tokenize_prompt_and_output

    if gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be positive")
    rewards, metrics = compute_rollout_rewards(reward_fn, rollout_responses, repeated_ground_truths)
    advantages, group_metrics = compute_group_normalized_rewards(
        rewards, group_size, baseline, advantage_eps, advantage_normalizer
    )
    metrics.update(group_metrics)
    batch = tokenize_prompt_and_output(repeated_prompts, rollout_responses, tokenizer)
    device = next(model.parameters()).device
    if batch["input_ids"].shape[1] == 0:
        raise ValueError("An update requires at least one sequence with two or more tokens")
    batch = {key: value.to(device) for key, value in batch.items()}
    if importance_reweighting_method != "none":
        if old_log_probs is None or old_log_probs.shape != batch["labels"].shape:
            raise ValueError("Expected behavior-policy scores for every shifted input position")
        old_log_probs = old_log_probs.to(device)
    advantages = advantages.to(device)
    num_rows = len(rollout_responses)
    indices = torch.arange(num_rows, device=device)
    relevant = (advantages.reshape(-1) != 0) & batch["response_mask"].any(dim=-1)
    indices = indices[relevant]
    optimizer.zero_grad(set_to_none=True)
    total_loss = torch.zeros((), device=device)
    entropy_sum = torch.zeros((), device=device)
    num_response_tokens = torch.zeros((), device=device)
    clip_count = torch.zeros((), device=device)
    clip_total = torch.zeros((), device=device)
    if indices.numel() == 0:
        metrics.update(gradient_norm=total_loss, token_entropy=total_loss, clip_fraction=total_loss)
        return total_loss, metrics

    for microbatch in indices.split(ceil(num_rows / gradient_accumulation_steps)):
        mask = batch["response_mask"][microbatch]
        scores = get_response_log_probs(model, batch["input_ids"][microbatch], batch["labels"][microbatch], True)
        behavior = old_log_probs[microbatch] if old_log_probs is not None else None
        per_token_loss, loss_metrics = compute_policy_gradient_loss(
            advantages[microbatch],
            scores["log_probs"],
            importance_reweighting_method,
            behavior,
            cliprange,
            mask,
        )
        if "clip_count" in loss_metrics:
            clip_count += loss_metrics["clip_count"]
            clip_total += loss_metrics["clip_total"]
        micro_loss = aggregate_loss_across_microbatch(per_token_loss, mask, loss_normalization, normalization_constant)
        if loss_normalization == "sequence":
            micro_loss = micro_loss * (len(microbatch) / num_rows)
        micro_loss.backward()
        total_loss += micro_loss.detach()
        entropy_sum += scores["token_entropy"].detach().masked_fill(~mask, 0).sum()
        num_response_tokens += mask.sum()

    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_grad_norm if max_grad_norm is not None else float("inf")
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    metrics.update(
        gradient_norm=norm.detach(),
        token_entropy=entropy_sum / num_response_tokens.clamp_min(1),
        clip_fraction=clip_count / clip_total.clamp_min(1),
        active_rows=len(indices),
    )
    return total_loss, metrics
