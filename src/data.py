"""Data utilities for LM baseline."""
from __future__ import annotations

import ast
import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset


def load_tokenizer(tokenizer_path: Path) -> Dict:
    tokenizer = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    return tokenizer


def categorize_token(token: str) -> int:
    if token.startswith("DRUG_S_"):
        return 2
    if token.startswith("DRUG_C_"):
        return 3
    if token.startswith("IND_"):
        return 4
    if token.startswith("SEX_") or token.startswith("AGE_"):
        return 1
    return 0


def build_type_lookup(token2id: Dict[str, int]) -> np.ndarray:
    vocab_size = len(token2id)
    type_lookup = np.zeros(vocab_size, dtype=np.int64)
    for token, idx in token2id.items():
        type_lookup[idx] = categorize_token(token)
    return type_lookup


def load_adr_vocab(vocab_path: Path) -> Dict[str, int]:
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    adr2id = vocab.get("adr2id")
    if not adr2id:
        raise ValueError(f"No 'adr2id' field in {vocab_path}")
    return adr2id


def safe_list(cell: str) -> List[str]:
    if cell is None:
        return []
    stripped = cell.strip()
    if stripped == "":
        return []
    try:
        parsed = ast.literal_eval(stripped)
        if isinstance(parsed, (list, tuple)):
            return [str(item) for item in parsed]
        return [str(parsed)]
    except Exception:
        stripped = stripped.strip("[]")
        if not stripped:
            return []
        return [item.strip().strip("'\"") for item in stripped.split(",") if item.strip()]


def build_label_matrix(csv_path: Path, adr2id: Dict[str, int], num_labels: int) -> tuple[np.ndarray, List[str]]:
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    labels = np.zeros((len(rows), num_labels), dtype=np.float32)
    case_ids: List[str] = []
    for idx, row in enumerate(rows):
        case_ids.append(row.get("case_id", ""))
        for adr_code in safe_list(row.get("SE", "")):
            adr_idx = adr2id.get(adr_code)
            if adr_idx is not None:
                labels[idx, adr_idx] = 1.0
    return labels, case_ids


class TokenizedPatientDataset(Dataset):
    """PyTorch dataset wrapping tokenized sequences + ADR labels."""

    def __init__(
        self,
        npz_path: Path,
        csv_path: Path,
        adr2id: Dict[str, int],
        type_lookup: np.ndarray,
    ):
        if not npz_path.exists():
            raise FileNotFoundError(npz_path)
        if not csv_path.exists():
            raise FileNotFoundError(csv_path)

        data = np.load(npz_path, allow_pickle=True)
        input_ids_np = data["input_ids"].astype(np.int64)
        attention_mask_np = data["attention_mask"].astype(np.int64)

        token_case_ids = data["case_ids"] if "case_ids" in data.files else None

        type_ids_np = type_lookup[input_ids_np]
        labels_np, csv_case_ids = build_label_matrix(csv_path, adr2id, num_labels=len(adr2id))

        if labels_np.shape[0] != input_ids_np.shape[0]:
            raise ValueError(
                f"Label rows ({labels_np.shape[0]}) do not match tokenized rows ({input_ids_np.shape[0]})."
            )

        if token_case_ids is not None:
            np_case_ids = np.asarray(token_case_ids).astype(str)
            csv_case_ids_np = np.asarray(csv_case_ids).astype(str)
            if not np.array_equal(np_case_ids, csv_case_ids_np):
                raise ValueError(
                    f"Case IDs mismatch between {npz_path} and {csv_path}; please regenerate tokenized data."
                )
            self.case_ids = np_case_ids
        else:
            self.case_ids = np.asarray(csv_case_ids, dtype=str)

        self.input_ids = torch.from_numpy(input_ids_np)
        self.attention_mask = torch.from_numpy(attention_mask_np)
        self.type_ids = torch.from_numpy(type_ids_np.astype(np.int64))
        self.labels = torch.from_numpy(labels_np)

    def __len__(self) -> int:
        return self.input_ids.shape[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "type_ids": self.type_ids[idx],
            "labels": self.labels[idx],
        }
