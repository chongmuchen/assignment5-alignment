"""Run a deterministic one-token policy-gradient smoke experiment on CPU."""

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
import torch
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from .generation import generate_local
from .train_grpo import TrainConfig, train_grpo


def tiny_model(seed):
    tokens = ["<pad>", "<eos>", "<unk>", "Question", "even", "odd", "yes", "no"]
    vocab = {word: index for index, word in enumerate(tokens)}
    native = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    native.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=native, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>"
    )
    torch.manual_seed(seed)
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=len(vocab),
            n_positions=512,
            n_layer=1,
            n_head=2,
            n_embd=16,
            eos_token_id=1,
            bos_token_id=1,
            pad_token_id=0,
        )
    )
    return model, tokenizer


def experiment(variant, seed, steps, importance="none", off_policy=False):
    model, tokenizer = tiny_model(seed)
    train = [("Question even", "yes"), ("Question odd", "no")]
    validation = train * 32

    def generate(prompts, n, rollout_seed):
        torch.manual_seed(rollout_seed)
        return generate_local(model, tokenizer, prompts, n=n, max_tokens=1, batch_size=64)

    def reward(response, target):
        formatted = float(response in ("yes", "no"))
        correct = float(response == target)
        return {"format_reward": formatted, "answer_reward": correct, "reward": correct}

    reweighted = importance != "none"
    train_batch_size = 8 if off_policy or reweighted else None
    config = TrainConfig(
        steps=steps,
        group_size=8,
        rollout_batch_size=16,
        accumulation=2,
        learning_rate=0.015,
        validation_every=steps,
        seed=seed,
        variant=variant,
        normalization_constant=16,
        train_batch_size=train_batch_size,
        importance=importance,
        cliprange=0.2 if reweighted else None,
    )
    rows = []
    train_grpo(model, tokenizer, train, validation, generate, reward, config, rows.append)
    training_rows = [row for row in rows if row["split"] == "train"]
    gradient_norms = [row["gradient_norm"] for row in training_rows]
    assert all(torch.isfinite(torch.tensor(gradient_norms))) and any(norm > 0 for norm in gradient_norms)
    baseline, final = [row["reward"] for row in rows if row["split"] == "validation"]
    return {
        "variant": variant,
        "importance": importance,
        "seed": seed,
        "steps": steps,
        "rollout_batch_size": config.rollout_batch_size,
        "train_batch_size": train_batch_size or config.rollout_batch_size,
        "train_batches": len(training_rows),
        "updates": sum(row.get("active_rows", 0) > 0 for row in training_rows),
        "initial_reward": baseline,
        "final_reward": final,
        "metrics": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-out", type=Path)
    parser.add_argument("--steps", type=int, default=12)
    cases = {"offpolicy_naive": ("grpo", True), "grpo_constant": ("grpo_constant", False)}
    parser.add_argument("--case", choices=cases, help="run one specific coverage check with seed 0")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.case:
        variant, off_policy = cases[args.case]
        results = [experiment(variant, 0, args.steps, off_policy=off_policy)]
    else:
        results = [
            experiment(variant, seed, args.steps, importance)
            for variant, importance in [
                ("grpo", "none"),
                ("dr_grpo", "none"),
                ("rft", "none"),
                ("maxrl", "none"),
                ("rms_advantage", "none"),
                ("grpo", "noclip"),
                ("grpo", "grpo"),
                ("grpo", "gspo"),
            ]
            for seed in (0, 1, 2, 3)
        ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if args.model_out:
        model, tokenizer = tiny_model(0)
        model.save_pretrained(args.model_out)
        tokenizer.save_pretrained(args.model_out)
    for run in results:
        print({key: value for key, value in run.items() if key != "metrics"}, flush=True)


if __name__ == "__main__":
    main()
