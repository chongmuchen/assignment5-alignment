"""Read single-turn preference pairs from local JSONL or gzip JSONL files."""

from dataclasses import dataclass
import gzip
import json
from pathlib import Path


@dataclass(frozen=True)
class PreferencePair:
    prompt: str
    chosen: str
    rejected: str
    source: str


def _split_turn(conversation):
    text = conversation.strip()
    if not text.startswith("Human:"):
        return None
    question, separator, answer = text.removeprefix("Human:").partition("\n\nAssistant:")
    if not separator or "\n\nHuman:" in question or "\n\nHuman:" in answer or "\n\nAssistant:" in answer:
        return None
    return question.strip(), answer.strip()


def load_preference_pairs(path):
    path = Path(path)
    files = sorted(path.glob("*.jsonl*")) if path.is_dir() else [path]
    pairs = []
    for file in files:
        open_text = gzip.open if file.suffix == ".gz" else open
        with open_text(file, "rt", encoding="utf-8") as source:
            for line in source:
                if not line.strip():
                    continue
                row = json.loads(line)
                if "prompt" in row:
                    question, preferred, dispreferred = (row[key].strip() for key in ("prompt", "chosen", "rejected"))
                else:
                    chosen, rejected = (_split_turn(row[key]) for key in ("chosen", "rejected"))
                    if chosen is None or rejected is None or chosen[0] != rejected[0]:
                        continue
                    question, preferred = chosen
                    dispreferred = rejected[1]
                if question and preferred and dispreferred:
                    pairs.append(PreferencePair(question, preferred, dispreferred, file.name))
    return pairs
