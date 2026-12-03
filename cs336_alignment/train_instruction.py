"""Supervised instruction fine-tuning with packed examples."""

import argparse
from itertools import islice
import json
import math
from pathlib import Path
import random

import torch
import torch.nn.functional as F

from .generation import load_model
from .instruction_data import PackedSFTDataset, iterate_batches


def batch_sum(model, batch, device):
    ids, labels = batch["input_ids"].to(device), batch["labels"].to(device)
    logits = model(ids).logits.float()
    return F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="sum")


@torch.no_grad()
def validation_loss(model, batches, device):
    model.eval()
    loss, tokens = 0.0, 0
    for batch in batches:
        loss += batch_sum(model, batch, device).item()
        tokens += batch["labels"].numel()
    return loss / tokens


def train_instruction(model, train, validation, args, log):
    train_batches = iterate_batches(train, args.batch_size, shuffle=True)
    valid_batches = iterate_batches(validation, args.batch_size, shuffle=False)
    if not len(train_batches) or not len(valid_batches):
        raise ValueError("Both training and validation require at least one full packed sequence")
    if min(args.accumulation, args.epochs, args.max_steps or 1, args.log_every) < 1:
        raise ValueError("Training counts must be positive")
    total_steps = math.ceil(len(train_batches) / args.accumulation) * args.epochs
    total_steps = min(total_steps, args.max_steps) if args.max_steps else total_steps
    warmup = int(total_steps * args.warmup_ratio)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    def lr_scale(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    device = next(model.parameters()).device
    log({"step": 0, "validation_loss": validation_loss(model, valid_batches, device)})
    step = 0
    for _ in range(args.epochs):
        source = iter(train_batches)
        while batches := list(islice(source, args.accumulation)):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            tokens = sum(batch["labels"].numel() for batch in batches)
            updated_loss = 0.0
            for batch in batches:
                loss = batch_sum(model, batch, device) / tokens
                loss.backward()
                updated_loss += loss.detach().item()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            learning_rate = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            step += 1
            metrics = {"step": step, "loss": updated_loss, "lr": learning_rate, "gradient_norm": norm.item()}
            if step % args.log_every == 0 or step == total_steps:
                metrics["validation_loss"] = validation_loss(model, valid_batches, device)
            log(metrics)
            if step == total_steps:
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("train", type=Path)
    parser.add_argument("validation", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seq-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulation", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    model, tokenizer = load_model(args.model, args.device)
    train = PackedSFTDataset(tokenizer, args.train, args.seq_length, shuffle=True)
    validation = PackedSFTDataset(tokenizer, args.validation, args.seq_length, shuffle=False)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "metrics.jsonl").open("x", encoding="utf-8") as file:

        def log(row):
            line = json.dumps(row)
            file.write(line + "\n")
            file.flush()
            print(line, flush=True)

        train_instruction(model, train, validation, args, log)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
