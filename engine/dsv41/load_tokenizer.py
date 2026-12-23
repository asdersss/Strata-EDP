"""Load the byte-level BPE tokenizer stored in a .basalt pack.

The pack holds tokenizer/vocab.json, merges.txt, token_type.json and
tokenizer.json. The encoder is Basalt's tools/tokenizer.py (MIT).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASALT = Path(__file__).resolve().parents[1] / "third_party" / "basalt"
sys.path.insert(0, str(BASALT / "tools"))

from model_file import ModelFile  # noqa: E402
from tokenizer import Tokenizer  # noqa: E402


def tokenizer_from_pack(path: str | Path) -> Tokenizer:
    mf = ModelFile(str(path))
    need = ("tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/tokenizer.json")
    missing = [name for name in need if name not in mf.sections]
    if missing:
        raise ValueError(f"{path}: pack is missing {', '.join(missing)}")
    vocab = json.loads(mf.read("tokenizer/vocab.json"))
    if not isinstance(vocab, dict) or not vocab:
        raise ValueError(f"{path}: tokenizer/vocab.json is not a token-to-id map")
    n = max(int(i) for i in vocab.values()) + 1
    tokens = [""] * n
    for token, idx in vocab.items():
        tokens[int(idx)] = token
    merges = mf.read("tokenizer/merges.txt").decode("utf-8").splitlines()
    types = None
    if "tokenizer/token_type.json" in mf.sections:
        types = json.loads(mf.read("tokenizer/token_type.json"))
    cfg = json.loads(mf.read("tokenizer/tokenizer.json"))
    pre = cfg.get("pre") or "joyai-llm"
    special = {k: int(v) for k, v in (cfg.get("special_ids") or {}).items()}
    return Tokenizer(tokens, merges, types, pre, special)


def pack_architecture(path: str | Path) -> str:
    mf = ModelFile(str(path))
    meta = json.loads(mf.read("meta"))
    kv = meta.get("gguf_kv") or {}
    arch = kv.get("general.architecture") or meta.get("architecture") or ""
    return str(arch)
