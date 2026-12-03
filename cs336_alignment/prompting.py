"""Evaluate the three provided GSM8K reasoning prompts."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from .generation import Completion, generate_local, load_model
from .vllm_utils import generate_completions

PROMPT_FILES = {
    "question_only": "question_only.prompt",
    "r1_zero": "r1_zero.prompt",
    "r1_zero_three_shot": "r1_zero_three_shot_gsm8k.prompt",
}
PROMPT_DIR = Path(__file__).with_name("prompts")


def load_examples(path, limit=None):
    with open(path, encoding="utf-8") as source:
        examples = [json.loads(line) for line in source if line.strip()]
    return examples if limit is None else examples[:limit]


def get_math_prompt(prompt_name):
    from .drgrpo_grader import question_only_reward_fn, r1_zero_reward_fn

    template = (PROMPT_DIR / PROMPT_FILES[prompt_name]).read_text(encoding="utf-8").rstrip("\n")
    if prompt_name == "question_only":
        return template.replace(r"\\boxed", r"\boxed"), question_only_reward_fn, None
    return template, r1_zero_reward_fn, "</answer>"


def prepare_math(examples, template):
    return [
        (template.format(question=row["question"]), row["answer"].rsplit("####", 1)[-1].strip()) for row in examples
    ]


def score_math(prompts, truths, completions, reward_fn):
    rows = []
    for prompt, truth, completion in zip(prompts, truths, completions, strict=True):
        result = reward_fn(completion.text, truth)
        rows.append(
            {
                "prompt": prompt,
                "answer": truth,
                "response": completion.text,
                "response_tokens": completion.token_count,
                **result,
            }
        )
    if not rows:
        raise ValueError("Need at least one evaluation example")
    summary = {
        key: sum(row[key] for row in rows) / len(rows)
        for key in ("reward", "format_reward", "answer_reward", "response_tokens")
    }
    summary["categories"] = {
        "correct": sum(row["answer_reward"] == 1 for row in rows),
        "formatted_incorrect": sum(row["format_reward"] == 1 and row["answer_reward"] == 0 for row in rows),
        "unformatted": sum(row["format_reward"] == 0 for row in rows),
    }
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="cached or local model directory, or model ID on an existing vLLM server")
    parser.add_argument("--data", type=Path, default=Path("data/gsm8k/test.jsonl"))
    parser.add_argument("--prompt", choices=PROMPT_FILES, action="append")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--vllm-url")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    examples = load_examples(args.data, args.limit)
    if not examples:
        parser.error("provide at least one example")
    if not args.vllm_url:
        model, tokenizer = load_model(args.model, args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.prompt or PROMPT_FILES:
        template, reward_fn, stop = get_math_prompt(name)
        prompts, truths = map(list, zip(*prepare_math(examples, template), strict=True))
        torch.manual_seed(args.seed)
        start = perf_counter()
        if args.vllm_url:
            samples = generate_completions(
                args.vllm_url,
                args.model,
                prompts,
                {
                    "temperature": 1.0,
                    "max_tokens": args.max_tokens,
                    "n": 1,
                    "seed": args.seed,
                    "stop": [stop] if stop else None,
                    "include_stop_str_in_output": True,
                },
                batch_size=args.batch_size,
            )
            completions = [Completion(sample.text, len(sample.token_ids)) for sample in samples]
        else:
            completions = generate_local(
                model, tokenizer, prompts, max_tokens=args.max_tokens, batch_size=args.batch_size, stop=stop
            )
        elapsed = perf_counter() - start
        metrics, rows = score_math(prompts, truths, completions, reward_fn)
        metrics.update(seconds=elapsed, examples_per_second=len(prompts) / max(elapsed, 1e-9))
        (args.out / f"{name}.json").write_text(
            json.dumps({"metrics": metrics, "rows": rows}, indent=2), encoding="utf-8"
        )
        print(json.dumps({"prompt": name, **metrics}))


if __name__ == "__main__":
    main()
