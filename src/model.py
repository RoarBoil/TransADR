"""TransADR encoder with MLM + ADR heads."""
from __future__ import annotations

import torch
import torch.nn as nn


class TransADR(nn.Module):
    """TransADR encoder for MLM and ADR classification."""

    def __init__(
        self,
        vocab_size: int,
        type_vocab_size: int,
        num_labels: int,
        d_model: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        tie_mlm_weights: bool = True,
    ):
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.type_embed = nn.Embedding(type_vocab_size, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.attention_pool = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Tanh(),
            nn.Linear(d_model, 1, bias=False),
        )
        self.classifier = nn.Linear(d_model, num_labels)
        self.mlm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_mlm_weights:
            self.mlm_head.weight = self.token_embed.weight

    def encode(self, input_ids: torch.Tensor, type_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        token_emb = self.token_embed(input_ids)
        type_emb = self.type_embed(type_ids)
        hidden = token_emb + type_emb
        key_padding_mask = attention_mask == 0
        encoded = self.encoder(hidden, src_key_padding_mask=key_padding_mask)
        return self.norm(encoded)

    def forward(
        self,
        input_ids: torch.Tensor,
        type_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """ADR classification head."""
        encoded = self.encode(input_ids, type_ids, attention_mask)
        scores = self.attention_pool(encoded).squeeze(-1)
        mask = attention_mask == 0
        scores = scores.masked_fill(mask, float("-inf"))
        attn = torch.softmax(scores, dim=1).unsqueeze(-1)
        pooled = torch.sum(encoded * attn, dim=1)
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)
        return logits

    def forward_mlm(
        self,
        input_ids: torch.Tensor,
        type_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Runs the MLM head and returns token-level logits [B, T, vocab_size].
        """
        encoded = self.encode(input_ids, type_ids, attention_mask)
        encoded = self.dropout(encoded)
        return self.mlm_head(encoded)


# Backward-compatible alias
TransformerADRModel = TransADR
