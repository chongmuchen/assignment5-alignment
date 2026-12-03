"""Group-based policy gradient objectives and reduction."""

import torch


def compute_rollout_rewards(reward_fn, rollout_responses, repeated_ground_truths):
    scores = [reward_fn(response, target) for response, target in
              zip(rollout_responses, repeated_ground_truths, strict=True)]
    if not scores:
        raise ValueError("A rollout batch must contain responses")
    metrics = {f"{key}_mean": sum(score[key] for score in scores) / len(scores)
               for key in ("reward", "format_reward", "answer_reward")}
    return torch.tensor([score["reward"] for score in scores], dtype=torch.float32), metrics


def compute_group_normalized_rewards(raw_rewards, group_size, baseline="mean", advantage_eps=1e-6,
                                     advantage_normalizer="std"):
    if group_size < 1 or raw_rewards.numel() % group_size:
        raise ValueError("The reward batch must contain complete groups")
    if baseline != "mean" or advantage_normalizer != "std":
        raise NotImplementedError("This step implements standard GRPO")
    groups = raw_rewards.reshape(-1, group_size)
    means = groups.mean(dim=-1, keepdim=True)
    spread = groups.std(dim=-1, keepdim=True, correction=min(1, group_size - 1))
    advantages = (groups - means) / (spread + advantage_eps)
    return advantages.reshape_as(raw_rewards), {"group_reward_std_mean": spread.mean().detach().item()}


def compute_policy_gradient_loss(raw_rewards_or_advantages, policy_log_probs, importance_reweighting_method="none",
                                 old_log_probs=None, cliprange=None, response_mask=None):
    if importance_reweighting_method != "none":
        raise NotImplementedError("This step implements on-policy GRPO")
    advantages = raw_rewards_or_advantages.detach().reshape(-1, 1)
    return -advantages * policy_log_probs, {}


def aggregate_loss_across_microbatch(per_token_policy_gradient_loss, mask, loss_normalization="sequence",
                                     normalization_constant=None):
    if loss_normalization != "sequence":
        raise NotImplementedError("This step implements sequence-averaged GRPO")
    per_sequence = per_token_policy_gradient_loss.masked_fill(~mask.bool(), 0).sum(dim=-1)
    return (per_sequence / mask.sum(dim=-1).clamp_min(1)).mean()
