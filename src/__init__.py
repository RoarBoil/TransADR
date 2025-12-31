"""Lightweight TransADR package surface."""

from __future__ import annotations

# Re-export primary data utilities
from .data import (
    TokenizedPatientDataset,
    load_tokenizer,
    build_type_lookup,
    load_adr_vocab,
)

# Re-export model
from .model import TransADR, TransformerADRModel

__all__ = [
    "TokenizedPatientDataset",
    "load_tokenizer",
    "build_type_lookup",
    "load_adr_vocab",
    "TransADR",
    "TransformerADRModel",
]

# Basic package version (bump as needed)
__version__ = "0.0.0"

