#!/usr/bin/env python
"""Evaluate a trained checkpoint on the test split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from data import TokenizedPatientDataset, build_type_lookup, load_adr_vocab, load_tokenizer
from model import TransADR


def hit_at_k(y_true: np.ndarray, y_prob: np.ndarray, k: int = 10) -> float:
    num_samples, num_labels = y_true.shape
    if num_labels == 0:
        return float("nan")
    k = min(k, num_labels)
    if k <= 0:
        return float("nan")
    topk_idx = np.argpartition(-y_prob, kth=k - 1, axis=1)[:, :k]
    hits = (y_true[np.arange(num_samples)[:, None], topk_idx].sum(axis=1) > 0).astype(np.float32)
    return float(hits.mean())


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    num_labels = y_true.shape[1]
    auc_list, aupr_list, valid_cols = [], [], []
    for c in range(num_labels):
        y_col = y_true[:, c]
        if y_col.max() == y_col.min():
            continue
        try:
            auc_list.append(roc_auc_score(y_col, y_prob[:, c]))
            aupr_list.append(average_precision_score(y_col, y_prob[:, c]))
            valid_cols.append(c)
        except ValueError:
            continue
    auc = float(np.mean(auc_list)) if auc_list else float("nan")
    aupr = float(np.mean(aupr_list)) if aupr_list else float("nan")
    if valid_cols:
        preds = (y_prob[:, valid_cols] >= 0.5).astype(np.int32)
        f1 = f1_score(y_true[:, valid_cols].ravel(), preds.ravel(), average="binary")
    else:
        f1 = float("nan")
    hit10 = hit_at_k(y_true, y_prob, k=10)
    return {"auc": auc, "aupr": aupr, "f1": float(f1), "hit10": hit10, "valid_cols": float(len(valid_cols))}


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, Dict[str, float]]:
    model.eval()
    total_loss = 0.0
    total_examples = 0
    probs_list = []
    labels_list = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        type_ids = batch["type_ids"].to(device)
        labels = batch["labels"].to(device)
        logits = model(input_ids=input_ids, type_ids=type_ids, attention_mask=attention_mask)
        loss = criterion(logits, labels)
        batch_size = input_ids.size(0)
        total_loss += loss.item() * batch_size
        total_examples += batch_size
        probs_list.append(torch.sigmoid(logits).cpu())
        labels_list.append(labels.cpu())
    if total_examples == 0:
        return float("nan"), {"auc": float("nan"), "aupr": float("nan"), "f1": float("nan"), "valid_cols": 0.0}
    probs = torch.cat(probs_list, dim=0).numpy()
    labels = torch.cat(labels_list, dim=0).numpy()
    metrics = compute_metrics(labels, probs)
    avg_loss = total_loss / total_examples
    return avg_loss, metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate LM baseline checkpoint.")
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--test_npz", required=True)
    p.add_argument("--test_csv", required=True)
    p.add_argument("--adr_vocab", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--num_layers", type=int, default=4)
    p.add_argument("--num_heads", type=int, default=8)
    p.add_argument("--ff_dim", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--output_json", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer_state = load_tokenizer(Path(args.tokenizer))
    token2id = dict(tokenizer_state["token2id"])
    type_lookup = build_type_lookup(token2id)
    type_vocab_size = int(type_lookup.max() + 1)
    vocab_size = len(token2id)

    adr2id = load_adr_vocab(Path(args.adr_vocab))
    num_labels = int(len(adr2id))

    dataset = TokenizedPatientDataset(Path(args.test_npz), Path(args.test_csv), adr2id, type_lookup)
    loader = DataLoader(dataset, batch_size=int(args.batch_size), shuffle=False, num_workers=int(args.num_workers))

    model = TransADR(
        vocab_size=vocab_size,
        type_vocab_size=type_vocab_size,
        num_labels=num_labels,
        d_model=int(args.d_model),
        num_layers=int(args.num_layers),
        num_heads=int(args.num_heads),
        dim_feedforward=int(args.ff_dim),
        dropout=float(args.dropout),
    ).to(device)
    state = torch.load(Path(args.checkpoint), map_location=device)
    if isinstance(state, dict) and "model_state" in state:
        model.load_state_dict(state["model_state"], strict=True)
    else:
        model.load_state_dict(state, strict=True)

    criterion = nn.BCEWithLogitsLoss()
    test_loss, metrics = evaluate(model, loader, criterion, device)
    summary = {"test_loss": test_loss}
    summary.update({f"test_{k}": v for k, v in metrics.items()})
    print(json.dumps(summary, ensure_ascii=False))
    if args.output_json:
        args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
