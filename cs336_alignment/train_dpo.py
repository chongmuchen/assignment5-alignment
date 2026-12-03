"""Train DPO from a local SFT checkpoint and preference-pair dataset."""

import argparse
import json
from pathlib import Path
import random

import torch

from .dpo import dpo_terms
from .generation import load_model
from .preference_data import load_preference_pairs


def score_pair(lm, reference, tokenizer, beta, pair):
    return dpo_terms(lm, reference, tokenizer, beta, pair.prompt, pair.chosen, pair.rejected)


@torch.no_grad()
def evaluate(model, reference, tokenizer, beta, pairs):
    model.eval()
    totals = [0.0, 0, 0]
    for pair in pairs:
        loss, policy, relative = score_pair(model, reference, tokenizer, beta, pair)
        totals[0] += loss.item()
        totals[1] += int(policy.item() > 0)
        totals[2] += int(relative.item() > 0)
    return {
        key: value / len(pairs)
        for key, value in zip(("validation_loss", "accuracy", "reference_relative_accuracy"), totals, strict=True)
    }


def train(model, reference, tokenizer, train_pairs, validation, args, log):
    optimizer = torch.optim.RMSprop(model.parameters(), lr=args.learning_rate)
    rng = random.Random(args.seed)
    reference.eval().requires_grad_(False)
    best_accuracy = -1.0
    step = 0
    log({"step": step, **evaluate(model, reference, tokenizer, args.beta, validation)})
    for epoch in range(args.epochs):
        order = rng.sample(train_pairs, len(train_pairs))
        for start in range(0, len(order), args.accumulation):
            model.train()
            microbatches = order[start : start + args.accumulation]
            optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            for pair in microbatches:
                loss, _, _ = score_pair(model, reference, tokenizer, args.beta, pair)
                (loss / len(microbatches)).backward()
                total_loss += loss.detach().item()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            step += 1
            metrics = {
                "step": step,
                "epoch": epoch + 1,
                "loss": total_loss / len(microbatches),
                "gradient_norm": norm.item(),
            }
            final = step == args.max_steps or (epoch + 1 == args.epochs and start + args.accumulation >= len(order))
            if step % args.eval_every == 0 or final:
                validation_metrics = evaluate(model, reference, tokenizer, args.beta, validation)
                metrics.update(validation_metrics)
                if validation_metrics["accuracy"] > best_accuracy:
                    best_accuracy = validation_metrics["accuracy"]
                    model.save_pretrained(args.output / "best")
                    tokenizer.save_pretrained(args.output / "best")
            log(metrics)
            if final:
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("preferences", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--reference-device", default="cpu")
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--accumulation", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--validation-size", type=int, default=200)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if min(args.accumulation, args.epochs, args.validation_size, args.eval_every, args.max_steps or 1) < 1:
        parser.error("training and validation counts must be positive")
    if args.beta <= 0:
        parser.error("--beta must be positive")
    torch.manual_seed(args.seed)
    pairs = load_preference_pairs(args.preferences)
    if len(pairs) <= args.validation_size:
        parser.error("the dataset must have more single-turn pairs than --validation-size")
    random.Random(args.seed).shuffle(pairs)
    validation, train_pairs = pairs[: args.validation_size], pairs[args.validation_size :]
    model, tokenizer = load_model(args.model, args.device)
    reference, _ = load_model(args.model, args.reference_device)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "metrics.jsonl").open("x", encoding="utf-8") as file:

        def log(row):
            line = json.dumps(row)
            file.write(line + "\n")
            file.flush()
            print(line, flush=True)

        train(model, reference, tokenizer, train_pairs, validation, args, log)


if __name__ == "__main__":
    main()
