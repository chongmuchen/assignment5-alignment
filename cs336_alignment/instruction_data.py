"""Alpaca instruction formatting and contiguous SFT token packing."""

from array import array
import json
from pathlib import Path
import random

import torch
from torch.utils.data import DataLoader, Dataset

ALPACA_TEMPLATE = (
    Path(__file__)
    .with_name("prompts_safety")
    .joinpath("alpaca_sft.prompt")
    .read_text(encoding="utf-8")
    .removesuffix("\n")
)


def format_instruction(instruction, response=""):
    return ALPACA_TEMPLATE.format(instruction=instruction, response=response)


class PackedSFTDataset(Dataset):
    def __init__(self, tokenizer, dataset_path, seq_length, shuffle):
        if seq_length <= 0 or tokenizer.eos_token is None:
            raise ValueError("Packing requires a positive sequence length and an EOS token")
        with open(dataset_path, encoding="utf-8") as source:
            documents = [json.loads(line) for line in source if line.strip()]
        if shuffle:
            random.shuffle(documents)
        ids = array("q")
        for row in documents:
            ids.extend(tokenizer.encode(format_instruction(row["prompt"], row["response"]) + tokenizer.eos_token))
        self.tokens = torch.frombuffer(ids, dtype=torch.long) if ids else torch.empty(0, dtype=torch.long)
        self.seq_length = seq_length

    def __len__(self):
        return max(0, (len(self.tokens) - 1) // self.seq_length)

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        start = index * self.seq_length
        stop = start + self.seq_length
        return {"input_ids": self.tokens[start:stop], "labels": self.tokens[start + 1 : stop + 1]}


def iterate_batches(dataset, batch_size, shuffle):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle and len(dataset) > 0)
