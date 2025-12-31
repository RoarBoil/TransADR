#!/usr/bin/env python
"""Train TransADR for ADR prediction."""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict, Sequence, Tuple
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from data import (
    TokenizedPatientDataset,
    build_type_lookup,
    load_adr_vocab,
    load_tokenizer,
)
from model import TransADR

MASK_TOKEN = "[MASK]"
DEFAULT_SPECIAL_TOKENS = ("[PAD]", "[CLS]", "[SEP]")
DEFAULT_MLM_TYPE_IDS = (2, 3, 4)


class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = torch.where(targets > 0.5, probs, 1.0 - probs)
        alpha_t = torch.where(targets > 0.5, self.alpha, 1.0 - self.alpha)
        focal = alpha_t * (1.0 - p_t).pow(self.gamma) * bce
        if self.reduction == "mean":
            return focal.mean()
        if self.reduction == "sum":
            return focal.sum()
        return focal


def ensure_mask_token(token2id: Dict[str, int]) -> int:
    """Ensure [MASK] exists in token2id."""
    if MASK_TOKEN not in token2id:
        token2id[MASK_TOKEN] = len(token2id)
    return token2id[MASK_TOKEN]


def get_special_token_ids(token2id: Dict[str, int], names: Sequence[str]) -> Tuple[int, ...]:
    return tuple(token2id[name] for name in names if name in token2id)


def parse_mask_types(raw: str) -> Tuple[int, ...]:
    cleaned = [part.strip() for part in raw.split(",") if part.strip()]
    if not cleaned:
        return tuple()
    try:
        return tuple(sorted(set(int(part) for part in cleaned)))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid mlm_mask_types '{raw}': {exc}") from exc


def mask_inputs_for_mlm(
    input_ids: torch.Tensor,
    type_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    mask_token_id: int,
    vocab_size: int,
    mask_prob: float,
    special_token_ids: Tuple[int, ...],
    eligible_types: Tuple[int, ...],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """BERT-style masking. Returns masked inputs and labels."""
    device = input_ids.device
    maskable = attention_mask.bool()
    if eligible_types:
        type_mask = torch.zeros_like(maskable)
        for type_id in eligible_types:
            type_mask |= type_ids == type_id
        maskable &= type_mask
    if special_token_ids:
        special_mask = torch.zeros_like(maskable)
        for special_id in special_token_ids:
            special_mask |= input_ids == special_id
        maskable &= ~special_mask

    probs = torch.rand(maskable.shape, device=device)
    selected = (probs < mask_prob) & maskable

    # Guarantee at least one masked token per sequence when possible
    for row in range(selected.size(0)):
        if selected[row].any():
            continue
        candidates = torch.nonzero(maskable[row], as_tuple=False).flatten()
        if candidates.numel() == 0:
            continue
        rand_idx = torch.randint(0, candidates.numel(), (1,), device=device)
        choice = candidates[rand_idx]
        selected[row, choice] = True

    labels = input_ids.clone()
    labels[~selected] = -100

    masked_inputs = input_ids.clone()
    replace_probs = torch.rand(maskable.shape, device=device)
    mask80 = selected & (replace_probs < 0.8)
    random10 = selected & (replace_probs >= 0.8) & (replace_probs < 0.9)

    masked_inputs[mask80] = mask_token_id
    if random10.any():
        random_tokens = torch.randint(
            low=0,
            high=vocab_size,
            size=(int(random10.sum().item()),),
            device=device,
        )
        masked_inputs[random10] = random_tokens
    # Remaining 10% keep the original token as-is
    return masked_inputs, labels


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_grad_norm: float,
) -> float:
    model.train()
    total_loss = 0.0
    total_examples = 0
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        type_ids = batch["type_ids"].to(device)
        labels = batch["labels"].to(device)
        logits = model(input_ids=input_ids, type_ids=type_ids, attention_mask=attention_mask)
        loss = criterion(logits, labels)
        loss.backward()
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        batch_size = input_ids.size(0)
        total_loss += loss.item() * batch_size
        total_examples += batch_size
    return total_loss / max(total_examples, 1)


def train_mlm_epoch(
    model: TransADR,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    criterion: nn.Module,
    mask_token_id: int,
    vocab_size: int,
    mask_prob: float,
    special_token_ids: Tuple[int, ...],
    eligible_types: Tuple[int, ...],
    max_grad_norm: float,
) -> float:
    model.train()
    total_loss = 0.0
    total_predictions = 0
    for batch in loader:
        optimizer.zero_grad(set_to_none=True)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        type_ids = batch["type_ids"].to(device)
        masked_inputs, labels = mask_inputs_for_mlm(
            input_ids=input_ids,
            type_ids=type_ids,
            attention_mask=attention_mask,
            mask_token_id=mask_token_id,
            vocab_size=vocab_size,
            mask_prob=mask_prob,
            special_token_ids=special_token_ids,
            eligible_types=eligible_types,
        )
        logits = model.forward_mlm(masked_inputs, type_ids, attention_mask)
        loss = criterion(logits.view(-1, vocab_size), labels.view(-1))
        loss.backward()
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        num_predictions = int((labels != -100).sum().item())
        total_predictions += max(num_predictions, 1)
        total_loss += loss.item() * max(num_predictions, 1)
    return total_loss / max(total_predictions, 1)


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
    parser = argparse.ArgumentParser(description="Train LM Transformer baseline for ADR prediction.")
    parser.add_argument("--tokenizer", required=True, help="Path to tokenizer.json from preprocessing.")
    parser.add_argument("--train_npz", required=True, help="tokenized_train.npz path.")
    parser.add_argument("--val_npz", required=True, help="tokenized_val.npz path.")
    parser.add_argument("--test_npz", required=True, help="tokenized_test.npz path.")
    parser.add_argument("--train_csv", required=True, help="patient_safety_train.csv path.")
    parser.add_argument("--val_csv", required=True, help="patient_safety_val.csv path.")
    parser.add_argument("--test_csv", required=True, help="patient_safety_test.csv path.")
    parser.add_argument("--adr_vocab", required=True, help="graph_out/vocab.json containing adr2id.")
    parser.add_argument("--output_dir", required=True, help="Directory to store checkpoints and logs.")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument(
        "--run_suffix",
        type=str,
        default="",
        help="Optional suffix added to saved checkpoints (auto timestamp when empty).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device string such as 'cuda:0' or 'cpu'. Auto-select if omitted.",
    )
    parser.add_argument("--mlm_epochs", type=int, default=8, help="Number of MLM pretraining epochs (0 to disable).")
    parser.add_argument("--mlm_lr", type=float, default=5e-4, help="Learning rate used during MLM pretraining.")
    parser.add_argument("--mlm_weight_decay", type=float, default=1e-2)
    parser.add_argument(
        "--mlm_mask_prob",
        type=float,
        default=0.15,
        help="Fraction of eligible tokens to mask for MLM.",
    )
    parser.add_argument(
        "--mlm_mask_types",
        type=str,
        default=",".join(str(t) for t in DEFAULT_MLM_TYPE_IDS),
        help="Comma separated token-type ids eligible for masking (empty to allow all non-special tokens).",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--ff_dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--loss", choices=["bce", "focal"], default="bce")
    parser.add_argument("--focal_alpha", type=float, default=0.25)
    parser.add_argument("--focal_gamma", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_start", type=int, default=6, help="Start running validation after this epoch.")
    parser.add_argument("--eval_every", type=int, default=1, help="Validate every N epochs once eval starts.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    run_suffix = args.run_suffix.strip()
    if not run_suffix:
        run_suffix = datetime.now().strftime("%Y%m%d_%H%M%S")
    args.run_suffix = run_suffix

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer_state = load_tokenizer(Path(args.tokenizer))
    token2id = dict(tokenizer_state["token2id"])
    mask_token_id = ensure_mask_token(token2id)
    type_lookup = build_type_lookup(token2id)
    type_vocab_size = int(type_lookup.max() + 1)
    vocab_size = len(token2id)
    special_token_ids = get_special_token_ids(
        token2id,
        DEFAULT_SPECIAL_TOKENS + (MASK_TOKEN,),
    )
    if args.mlm_mask_types and args.mlm_mask_types.strip():
        mlm_mask_types = parse_mask_types(args.mlm_mask_types)
    else:
        mlm_mask_types = tuple()

    adr2id = load_adr_vocab(Path(args.adr_vocab))

    train_ds = TokenizedPatientDataset(Path(args.train_npz), Path(args.train_csv), adr2id, type_lookup)
    val_ds = TokenizedPatientDataset(Path(args.val_npz), Path(args.val_csv), adr2id, type_lookup)
    test_ds = TokenizedPatientDataset(Path(args.test_npz), Path(args.test_csv), adr2id, type_lookup)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    if args.device:
        device_str = args.device.strip()
    else:
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but CUDA is not available.")
    device = torch.device(device_str)
    args.device = device_str

    model = TransADR(
        vocab_size=vocab_size,
        type_vocab_size=type_vocab_size,
        num_labels=len(adr2id),
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dim_feedforward=args.ff_dim,
        dropout=args.dropout,
    ).to(device)

    if args.mlm_epochs > 0:
        mlm_optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.mlm_lr,
            weight_decay=args.mlm_weight_decay,
        )
        mlm_criterion = nn.CrossEntropyLoss(ignore_index=-100)
        for epoch in range(1, args.mlm_epochs + 1):
            mlm_loss = train_mlm_epoch(
                model=model,
                loader=train_loader,
                optimizer=mlm_optimizer,
                device=device,
                criterion=mlm_criterion,
                mask_token_id=mask_token_id,
                vocab_size=vocab_size,
                mask_prob=args.mlm_mask_prob,
                special_token_ids=special_token_ids,
                eligible_types=mlm_mask_types,
                max_grad_norm=args.max_grad_norm,
            )
            print(json.dumps({"phase": "mlm", "epoch": epoch, "mlm_loss": mlm_loss}))
        pretrain_state = {
            "model_state": model.state_dict(),
            "epoch": args.mlm_epochs,
            "run_suffix": run_suffix,
            "mask_prob": args.mlm_mask_prob,
        }
        pretrain_path = output_dir / f"mlm_pretrain_{run_suffix}.pt"
        torch.save(pretrain_state, pretrain_path)
        print(json.dumps({"phase": "mlm", "status": "saved", "path": str(pretrain_path)}))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    if args.loss == "focal":
        criterion = FocalLoss(alpha=args.focal_alpha, gamma=args.focal_gamma)
    else:
        criterion = nn.BCEWithLogitsLoss()

    best_auc = -math.inf
    best_state = None

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, args.max_grad_norm)
        scheduler.step()
        # Print a training summary line for this epoch
        train_line = {"epoch": epoch, "train_loss": train_loss}
        print(json.dumps(train_line))

        # Run evaluation only after eval_start, then every eval_every epochs.
        if epoch >= args.eval_start and (epoch - args.eval_start) % args.eval_every == 0:
            val_loss, val_metrics = evaluate(model, val_loader, criterion, device)
            val_line = {"epoch": epoch, "phase": "val", "val_loss": val_loss}
            val_line.update({f"val_{k}": v for k, v in val_metrics.items()})
            print(json.dumps(val_line))

            # Keep existing best-model selection logic
            if not math.isnan(val_metrics["auc"]) and val_metrics["auc"] > best_auc:
                best_auc = val_metrics["auc"]
                best_state = {
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                }
                # torch.save(best_state, output_dir / f"best_model_{run_suffix}.pt")

    if best_state is None:
        torch.save({"model_state": model.state_dict()}, output_dir / "last_model.pt")
        best_model = model
    else:
        # help type-checkers: best_state must be non-None in this branch
        assert best_state is not None
        model.load_state_dict(best_state["model_state"])
        best_model = model

    test_loss, test_metrics = evaluate(best_model, test_loader, criterion, device)
    torch.save(best_model.state_dict(), output_dir / f"best_model_{run_suffix}.pt")
    summary = {"test_loss": test_loss, "run_suffix": run_suffix, "best_auc": best_auc}
    summary.update({f"test_{k}": v for k, v in test_metrics.items()})
    summary["hyperparams"] = {k: v for k, v in vars(args).items()}
    print(json.dumps(summary))
    (output_dir / f"test_metrics_{run_suffix}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
