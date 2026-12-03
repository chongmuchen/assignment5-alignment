"""Run GRPO on GSM8K with local generation or a configured vLLM server."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
from time import perf_counter

import torch

from .generation import Completion, generate_local, load_model
from .grpo import grpo_train_step
from .log_probs import get_response_log_probs, tokenize_prompt_and_output
from .prompting import PROMPT_FILES, get_math_prompt, load_examples, prepare_math, score_math
from .vllm_utils import VLLMServer


VARIANTS = {
    "grpo": ("mean", "std", "sequence"),
    "grpo_constant": ("mean", "std", "constant"),
    "dr_grpo": ("mean", "none", "constant"),
    "rft": ("none", "none", "constant"),
    "maxrl": ("mean", "mean", "constant"),
    "rms_advantage": ("mean", "rms", "constant"),
}


@dataclass
class TrainConfig:
    steps: int = 200
    group_size: int = 8
    rollout_batch_size: int = 256
    accumulation: int = 32
    learning_rate: float = 1e-5
    max_grad_norm: float = 1.0
    validation_every: int = 10
    seed: int = 0
    variant: str = "grpo"
    normalization_constant: int | None = None
    train_batch_size: int | None = None
    importance: str = "none"
    cliprange: float | None = None


@torch.no_grad()
def get_behavior_log_probs(model, tokenizer, prompts, responses, microbatch_size):
    batch = tokenize_prompt_and_output(prompts, responses, tokenizer)
    device = next(model.parameters()).device
    results = []
    for start in range(0, len(prompts), microbatch_size):
        stop = start + microbatch_size
        results.append(
            get_response_log_probs(
                model, batch["input_ids"][start:stop].to(device), batch["labels"][start:stop].to(device)
            )["log_probs"].cpu()
        )
    return torch.cat(results)


def train_grpo(model, tokenizer, train, validation, generate, reward_fn, config, log):
    """Train on groups of sampled completions. The generator takes (prompts, n, seed)."""
    if config.group_size < 1 or config.rollout_batch_size < 1 or config.rollout_batch_size % config.group_size:
        raise ValueError("rollout_batch_size must be a positive multiple of group_size")
    if config.validation_every < 1 or config.steps < 1:
        raise ValueError("steps and validation_every must be positive")
    train_batch_size = config.train_batch_size or config.rollout_batch_size
    if train_batch_size < 1 or config.rollout_batch_size % train_batch_size or train_batch_size % config.group_size:
        raise ValueError("Train batches must divide the rollout batch and contain complete groups")
    if config.accumulation < 1:
        raise ValueError("Gradient accumulation must be positive")
    baseline, normalizer, reduction = VARIANTS[config.variant]
    if reduction == "constant" and (config.normalization_constant is None or config.normalization_constant < 1):
        raise ValueError("Constant reduction needs a positive normalization_constant")
    prompts_per_step = config.rollout_batch_size // config.group_size
    if len(train) < prompts_per_step or not validation:
        raise ValueError("Need enough training examples for one batch and at least one validation example")

    rng = random.Random(config.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, betas=(0.9, 0.95), weight_decay=0)
    val_prompts, val_targets = map(list, zip(*validation, strict=True))
    model.eval()  # Gradients stay enabled; evaluation mode keeps rollout and scoring dropout identical.

    def evaluate(step):
        completions = generate(val_prompts, 1, config.seed)
        metrics, rows = score_math(val_prompts, val_targets, completions, reward_fn)
        log({"split": "validation", "step": step, **metrics, "samples": rows[:3]})

    evaluate(0)
    for step in range(1, config.steps + 1):
        start = perf_counter()
        prompts, targets = map(list, zip(*rng.sample(train, prompts_per_step), strict=True))
        completions = generate(prompts, config.group_size, config.seed + step)
        responses = [completion.text for completion in completions]
        repeated_prompts = [prompt for prompt in prompts for _ in range(config.group_size)]
        repeated_targets = [target for target in targets for _ in range(config.group_size)]
        if len(responses) != len(repeated_prompts):
            raise ValueError("Generator returned the wrong number of training responses")
        train_slices = [slice(i, i + train_batch_size) for i in range(0, len(responses), train_batch_size)]
        # All scores are captured with the behavior policy before the first optimizer step.
        if config.importance != "none":
            behavior = [
                get_behavior_log_probs(
                    model,
                    tokenizer,
                    repeated_prompts[part],
                    responses[part],
                    max(1, train_batch_size // config.accumulation),
                )
                for part in train_slices
            ]
        else:
            behavior = [None] * len(train_slices)
        for update, (part, old_log_probs) in enumerate(zip(train_slices, behavior, strict=True), 1):
            loss, metrics = grpo_train_step(
                model,
                tokenizer,
                optimizer,
                config.accumulation,
                config.max_grad_norm,
                reward_fn,
                repeated_prompts[part],
                responses[part],
                repeated_targets[part],
                config.group_size,
                baseline=baseline,
                advantage_normalizer=normalizer,
                loss_normalization=reduction,
                normalization_constant=config.normalization_constant,
                importance_reweighting_method=config.importance,
                old_log_probs=old_log_probs,
                cliprange=config.cliprange,
            )
            metrics = {
                key: value.item() if isinstance(value, torch.Tensor) else value for key, value in metrics.items()
            }
            if update == 1 and (step == 1 or step % 40 == 0):
                metrics["rollouts"] = responses[: config.group_size]
            log(
                {
                    "split": "train",
                    "step": step,
                    "update": update,
                    "loss": loss.item(),
                    "seconds": perf_counter() - start,
                    **metrics,
                }
            )
        if step % config.validation_every == 0 or step == config.steps:
            evaluate(step)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="local or cached model and tokenizer")
    parser.add_argument("output", type=Path)
    parser.add_argument("--train", type=Path, default=Path("data/gsm8k/train.jsonl"))
    parser.add_argument("--validation", type=Path, default=Path("data/gsm8k/test.jsonl"))
    parser.add_argument("--train-limit", type=int, default=6400)
    parser.add_argument("--validation-limit", type=int, default=1024)
    parser.add_argument("--prompt", choices=PROMPT_FILES, default="r1_zero")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--vllm-port", type=int, help="use an existing local vLLM NCCL weight-transfer server")
    parser.add_argument("--vllm-model-id", help="override the model name registered with the server")
    parser.add_argument("--generation-batch-size", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--rollout-batch-size", type=int, default=256)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--train-batch-size", type=int, help="defaults to the rollout batch size")
    parser.add_argument("--importance", choices=("none", "noclip", "grpo", "gspo"), default="none")
    parser.add_argument("--cliprange", type=float)
    parser.add_argument("--accumulation", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--validation-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--variant", choices=VARIANTS, default="grpo")
    parser.add_argument(
        "--normalization-constant", type=int, help="defaults to rollout batch size times maximum generation length"
    )
    args = parser.parse_args()
    if args.vllm_port is not None and not args.device.startswith("cuda"):
        parser.error("vLLM NCCL weight synchronization requires a CUDA training device")
    torch.manual_seed(args.seed)
    model, tokenizer = load_model(args.model, args.device)
    template, reward_fn, stop = get_math_prompt(args.prompt)
    server = None
    if args.vllm_port is not None:
        server = VLLMServer(args.vllm_model_id or args.model, port=args.vllm_port, launch_server=False)
        server.start()
        server.init_weight_sync(args.device)

    def generate(prompts, n, seed):
        if server is None:
            torch.manual_seed(seed)
            return generate_local(
                model,
                tokenizer,
                prompts,
                n=n,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                batch_size=args.generation_batch_size,
                stop=stop,
            )
        server.sync_policy_weights(model)
        outputs = server.generate_completions(
            prompts,
            {
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "n": n,
                "seed": seed,
                "stop": [stop] if stop else None,
                "include_stop_str_in_output": True,
            },
            args.generation_batch_size,
        )
        return [Completion(output.text, len(output.token_ids)) for output in outputs]

    train = prepare_math(load_examples(args.train, args.train_limit), template)
    val = prepare_math(load_examples(args.validation, args.validation_limit), template)
    cliprange = args.cliprange
    if cliprange is None:
        cliprange = {"grpo": 0.2, "gspo": 3e-4}.get(args.importance)
    config = TrainConfig(
        steps=args.steps,
        group_size=args.group_size,
        rollout_batch_size=args.rollout_batch_size,
        accumulation=args.accumulation,
        learning_rate=args.learning_rate,
        max_grad_norm=args.max_grad_norm,
        validation_every=args.validation_every,
        seed=args.seed,
        variant=args.variant,
        normalization_constant=args.normalization_constant
        or (args.train_batch_size or args.rollout_batch_size) * args.max_tokens,
        train_batch_size=args.train_batch_size,
        importance=args.importance,
        cliprange=cliprange,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "metrics.jsonl").open("x", encoding="utf-8") as file:

        def log(row):
            line = json.dumps(row)
            print(line, flush=True)
            file.write(line + "\n")
            file.flush()

        train_grpo(model, tokenizer, train, val, generate, reward_fn, config, log)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
