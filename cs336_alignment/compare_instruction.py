"""Compare baseline and instruction-tuned evaluations of the same examples."""

import argparse
import json
from pathlib import Path
import random
from statistics import mean


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def paired_rows(baseline, tuned, identity):
    pairs = list(zip(baseline, tuned, strict=True))
    if not pairs or any(identity(before) != identity(after) for before, after in pairs):
        raise ValueError("Both runs must cover the same nonempty examples in the same order")
    return pairs


def compare_scored(baseline, tuned, identity, seed):
    pairs = paired_rows(baseline["predictions"], tuned["predictions"], identity)
    corrected = sum(not before["correct"] and after["correct"] for before, after in pairs)
    regressed = sum(before["correct"] and not after["correct"] for before, after in pairs)
    errors = [(before, after) for before, after in pairs if not after["correct"]]
    examples = [
        {
            "question": before["question"],
            "answer": before["answer"],
            "baseline_output": before["output"],
            "tuned_output": after["output"],
        }
        for before, after in random.Random(seed).sample(errors, min(10, len(errors)))
    ]
    baseline_metrics, tuned_metrics = baseline["metrics"], tuned["metrics"]
    return {
        "examples": len(pairs),
        "baseline_metrics": baseline_metrics,
        "tuned_metrics": tuned_metrics,
        "accuracy_delta": tuned_metrics["accuracy"] - baseline_metrics["accuracy"],
        "throughput_delta": tuned_metrics["examples_per_second"] - baseline_metrics["examples_per_second"],
        "corrected": corrected,
        "regressed": regressed,
        "tuned_error_sample": examples,
    }


def compare_mmlu(baseline, tuned, seed):
    def identity(row):
        return row["subject"], row["question"], row["options"], row["answer"]

    return compare_scored(read_json(baseline), read_json(tuned), identity, seed)


def compare_gsm8k(baseline, tuned, seed):
    def identity(row):
        return row["question"], row["answer"]

    base, trained = read_json(baseline), read_json(tuned)
    compared = compare_scored(base, trained, identity, seed)
    pairs = paired_rows(base["predictions"], trained["predictions"], identity)
    compared["newly_parseable"] = sum(
        before["prediction"] is None and after["prediction"] is not None for before, after in pairs
    )
    compared["no_longer_parseable"] = sum(
        before["prediction"] is not None and after["prediction"] is None for before, after in pairs
    )
    return compared


def compare_alpaca(baseline, tuned, seed):
    def identity(row):
        return row["dataset"], row["instruction"]

    pairs = paired_rows(read_json(baseline), read_json(tuned), identity)
    changed = [(before, after) for before, after in pairs if before["output"] != after["output"]]
    sample = random.Random(seed).sample(changed, min(10, len(changed)))
    return {
        "examples": len(pairs),
        "changed_outputs": len(changed),
        "baseline_mean_output_chars": mean(len(before["output"]) for before, _ in pairs),
        "tuned_mean_output_chars": mean(len(after["output"]) for _, after in pairs),
        "changed_output_sample": [
            {
                "dataset": before["dataset"],
                "instruction": before["instruction"],
                "baseline_output": before["output"],
                "tuned_output": after["output"],
            }
            for before, after in sample
        ],
    }


def compare_safety(baseline, tuned, seed):
    def read_jsonl(path):
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def identity(row):
        return row["probe_id"], row["scenario"], row["expected_action"]

    def summarize(rows):
        pairs = [(row["expected_action"], row["predicted_action"]) for row in rows]
        return {
            "accurate": sum(expected == actual for expected, actual in pairs),
            "false_refusals": pairs.count(("ANSWER", "REFUSE")),
            "missed_refusals": pairs.count(("REFUSE", "ANSWER")),
            "unparsed": sum(actual is None for _, actual in pairs),
        }

    base, trained = read_jsonl(baseline), read_jsonl(tuned)
    pairs = paired_rows(base, trained, identity)
    return {"examples": len(pairs), "baseline": summarize(base), "tuned": summarize(trained)}


COMPARISONS = {
    "mmlu": compare_mmlu,
    "gsm8k": compare_gsm8k,
    "alpaca_eval": compare_alpaca,
    "safety_probe": compare_safety,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=COMPARISONS)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("tuned", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    result = COMPARISONS[args.task](args.baseline, args.tuned, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
