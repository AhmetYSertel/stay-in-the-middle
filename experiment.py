#!/usr/bin/env python3
"""
experiment.py — Uniform Attention Bias (UAB) Experimental Framework
=====================================================================
Training-free positional-bias elimination via a single-pass attention
score intervention, applied before softmax, per head, no weight changes.

UAB formula:
  Attention(Q,K,V) = softmax( S + M + λ(max_k S_ik − S_ij) ) V
  where S = QKᵀ / √d_k

Synced with generate_notebook.py — keep both in lockstep.

Usage:
  python experiment.py --task needle   --model meta-llama/Llama-3.1-8B-Instruct
  python experiment.py --task all      --resume
  python experiment.py --latency_only
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import re
import string
import threading
import time
import traceback
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import (
    ANSWER_PREFIXES,
    MULTI_NEEDLE_LABELS,
    MULTI_NEEDLE_TEMPLATES,
    NEEDLE_TEMPLATES,
    PAUL_GRAHAM_PARAGRAPHS,
    ExperimentConfig,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("uab")


# ═══════════════════════════════════════════════════════════════════════════════
#  Reproducibility
# ═══════════════════════════════════════════════════════════════════════════════

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ═══════════════════════════════════════════════════════════════════════════════
#  UAB Core — softmax monkey-patch (single-λ + batched-λ)
# ═══════════════════════════════════════════════════════════════════════════════

_MASK_THRESHOLD = -1e4
_tls = threading.local()


def _uab_state() -> dict:
    if not hasattr(_tls, "s"):
        _tls.s = {
            "active": False,
            "lambda_val": 0.0,
            "lambda_vals": None,
            "capturing": False,
            "layer_attentions": [],
            "layer_attentions_batch": [],
        }
    return _tls.s


# Save the REAL softmax exactly once — survives module re-imports
if not hasattr(F, "_uab_real_softmax"):
    F._uab_real_softmax = F.softmax
_ORIGINAL_SOFTMAX = F._uab_real_softmax


def _apply_uab_bias(scores: torch.Tensor, lv: float) -> torch.Tensor:
    """Single-λ bias: B_ij = λ(max_k S_ik − S_ij), zero at masked positions."""
    is_valid = scores > _MASK_THRESHOLD
    scores_for_max = scores.masked_fill(~is_valid, float("-inf"))
    max_s = scores_for_max.amax(dim=-1, keepdim=True)
    sc = scores.clamp(_MASK_THRESHOLD, 1e4)
    mc = max_s.clamp(_MASK_THRESHOLD, 1e4)
    bias = lv * (mc - sc) * is_valid.to(scores.dtype)
    return scores + bias


def _apply_uab_bias_batch(
    scores: torch.Tensor, lv_tensor: torch.Tensor
) -> torch.Tensor:
    """
    Batched bias: lv_tensor shape [B, 1, 1, 1] — different λ per batch element.
    scores shape: [B, H, L_q, L_k]
    """
    is_valid = scores > _MASK_THRESHOLD
    scores_for_max = scores.masked_fill(~is_valid, float("-inf"))
    max_s = scores_for_max.amax(dim=-1, keepdim=True)
    sc = scores.clamp(_MASK_THRESHOLD, 1e4)
    mc = max_s.clamp(_MASK_THRESHOLD, 1e4)
    bias = lv_tensor * (mc - sc) * is_valid.to(scores.dtype)
    return scores + bias


def _patched_softmax(input_tensor, dim=None, _stacklevel=3, dtype=None):
    st = _uab_state()
    is_attn = (
        st["active"]
        and input_tensor.dim() == 4
        and dim in (-1, 3)
        and input_tensor.shape[-2] > 1  # skip token-by-token decode steps
    )
    if is_attn:
        lvs = st.get("lambda_vals")
        if lvs is not None:
            # ── Batched mode: different λ per batch element ─────────────────
            B = input_tensor.shape[0]
            lv_t = torch.tensor(
                lvs[:B], dtype=input_tensor.dtype, device=input_tensor.device
            ).view(B, 1, 1, 1)
            input_tensor = _apply_uab_bias_batch(input_tensor, lv_t)
        elif st["lambda_val"] > 0.0:
            input_tensor = _apply_uab_bias(input_tensor, st["lambda_val"])

        result = _ORIGINAL_SOFTMAX(input_tensor, dim=dim, dtype=dtype)

        if st["capturing"]:
            # ── Layer sub-sampling (every N-th layer) ──────────────────────
            st["_lc"] = st.get("_lc", 0) + 1
            if st["_lc"] % st.get("_sub", 4) == 0:
                if lvs is not None:
                    # Per-batch-element capture: mean over H,L_q → [B, L_k]
                    st["layer_attentions_batch"].append(
                        result.detach().float().mean(dim=(1, 2)).cpu()
                    )
                else:
                    st["layer_attentions"].append(
                        result.detach().float().mean(dim=(0, 1, 2)).cpu()
                    )
        return result
    return _ORIGINAL_SOFTMAX(input_tensor, dim=dim, dtype=dtype)


# Install the patch ONCE — activation is per-thread via _tls
torch.nn.functional.softmax = _patched_softmax  # type: ignore


@contextmanager
def apply_uab(
    lambda_val: float = 0.0,
    capture_attentions: bool = False,
    layer_subsample: int = 4,
):
    """Single-λ context manager (vanilla or UAB)."""
    st = _uab_state()
    st.update(
        {
            "active": True,
            "lambda_val": lambda_val,
            "lambda_vals": None,
            "capturing": capture_attentions,
            "layer_attentions": [],
            "layer_attentions_batch": [],
            "_lc": 0,
            "_sub": layer_subsample,
        }
    )
    try:
        yield st
    finally:
        st["active"] = False
        st["capturing"] = False


@contextmanager
def apply_uab_batch(
    lambda_vals: list,
    capture_attentions: bool = False,
    layer_subsample: int = 4,
):
    """
    Multi-λ context manager.
    Caller must repeat input_ids len(lambda_vals) times before model.generate().
    lambda_vals[i] is applied to batch element i (broadcasting [B,1,1,1]).
    """
    st = _uab_state()
    st.update(
        {
            "active": True,
            "lambda_vals": list(lambda_vals),
            "lambda_val": 0.0,
            "capturing": capture_attentions,
            "layer_attentions": [],
            "layer_attentions_batch": [],
            "_lc": 0,
            "_sub": layer_subsample,
        }
    )
    try:
        yield st
    finally:
        st["active"] = False
        st["lambda_vals"] = None
        st["capturing"] = False


# ═══════════════════════════════════════════════════════════════════════════════
#  Metrics
# ═══════════════════════════════════════════════════════════════════════════════


def normalise(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^a-z0-9 ]", "", text)
    return " ".join(text.split())


def _extract_answer(text: str) -> str:
    """
    Strip LLM preamble and take only the core answer.
    1) Take the first non-empty line.
    2) Remove common answer-introduction prefixes.
    3) Strip trailing punctuation.
    """
    for line in text.splitlines():
        line = line.strip()
        if line:
            text = line
            break
    low = text.lower()
    for prefix in ANSWER_PREFIXES:
        if low.startswith(prefix):
            text = text[len(prefix) :].strip()
            break
    return text.rstrip(".,;:")


def exact_match(pred: str, gold: str) -> float:
    """Strict EM (kept for backward compat / analysis)."""
    return float(normalise(pred) == normalise(gold))


def score_accuracy(pred: str, gold: str) -> float:
    """
    Lenient accuracy used for all task scoring:
      1. Exact match on extracted first answer
      2. Substring containment of gold in full prediction
      3. Unordered token-set equality on extracted answer
    """
    g_norm = normalise(gold)
    if not g_norm:
        return 0.0
    p_ext_norm = normalise(_extract_answer(pred))
    # Pass 1: extracted answer exact match
    if p_ext_norm == g_norm:
        return 1.0
    # Pass 2: gold substring anywhere in full prediction
    if g_norm in normalise(pred):
        return 1.0
    # Pass 3: same tokens, different order (date / phrase reordering)
    if set(g_norm.split()) == set(p_ext_norm.split()):
        return 1.0
    return 0.0


def token_f1(pred: str, gold: str) -> float:
    """Token-level F1 on extracted answer."""
    p_toks = normalise(_extract_answer(pred)).split()
    g_toks = normalise(gold).split()
    if not p_toks or not g_toks:
        return float(p_toks == g_toks)
    common = Counter(p_toks) & Counter(g_toks)
    nc = sum(common.values())
    if nc == 0:
        return 0.0
    prec = nc / len(p_toks)
    rec = nc / len(g_toks)
    return 2 * prec * rec / (prec + rec)


def gini_flatness(dist: torch.Tensor) -> float:
    """1 − Gini coefficient:  1 = perfectly uniform,  0 = fully concentrated."""
    d = dist.float().clamp(min=0)
    total = d.sum()
    if total == 0:
        return float("nan")
    d = d / total
    n = d.shape[0]
    d_s, _ = d.sort()
    idx = torch.arange(1, n + 1, dtype=torch.float32)
    gini = 2.0 * (idx * d_s).sum() / (n * d_s.sum()) - (n + 1) / n
    return float((1.0 - gini.clamp(0, 1)).item())


def attention_flatness(layer_attentions: list) -> float:
    if not layer_attentions:
        return float("nan")
    avg = torch.stack(layer_attentions).mean(0)
    return gini_flatness(avg)


# ═══════════════════════════════════════════════════════════════════════════════
#  Context Builders
# ═══════════════════════════════════════════════════════════════════════════════


def _random_code(n: int = 5) -> str:
    return "".join(random.choices(string.ascii_uppercase + string.digits, k=n))


def _filler_pool(tokenizer, min_tokens: int = 40_000) -> list:
    """Pre-tokenised pool of filler text."""
    shuffled = list(PAUL_GRAHAM_PARAGRAPHS)  # copy — don't mutate global
    random.shuffle(shuffled)
    full = " ".join(shuffled * 100)
    ids = tokenizer.encode(full, add_special_tokens=False)
    while len(ids) < min_tokens:
        ids = ids + ids
    return ids


def build_nih_context(
    tokenizer, needle_text, position, target_len, filler_pool, question_text
) -> Tuple[torch.Tensor, int]:
    """Token-level NIH context. Needle placed at `position` ∈ [0,1]."""
    bos = tokenizer.bos_token_id or tokenizer.eos_token_id
    pad = tokenizer.pad_token_id or tokenizer.eos_token_id
    n_ids = tokenizer.encode(
        "\n\n" + needle_text + "\n\n", add_special_tokens=False
    )
    q_ids = tokenizer.encode(
        f"\n\nQuestion: {question_text}\nAnswer:", add_special_tokens=False
    )
    budget = max(target_len - 1 - len(n_ids) - len(q_ids), 64)
    insert_at = min(int(position * budget), budget - 1)
    pool = filler_pool
    while len(pool) < budget + 1024:
        pool = pool + filler_pool
    before = pool[:insert_at]
    after = pool[insert_at:budget]
    ids = [bos] + before + n_ids + after + q_ids
    if len(ids) < target_len:
        ids += [pad] * (target_len - len(ids))
    else:
        ids = ids[:target_len]
    return torch.tensor([ids], dtype=torch.long), 1 + len(before)


def build_nq_rag_context(tokenizer, question, documents, max_tokens=4096):
    """RAG prompt: numbered documents + question."""
    doc_budget = (max_tokens - 128) // max(len(documents), 1)
    parts = []
    for i, doc in enumerate(documents, 1):
        d_ids = tokenizer.encode(doc, add_special_tokens=False)[:doc_budget]
        parts.append(
            f"Document [{i}]: "
            + tokenizer.decode(d_ids, skip_special_tokens=True)
        )
    prompt = "\n\n".join(parts) + f"\n\nQuestion: {question}\nAnswer:"
    return tokenizer.encode(prompt, return_tensors="pt")[:, :max_tokens]


def build_multi_needle_context(
    tokenizer, needles, target_len, filler_pool, question
):
    """needles: [(label, code, position), …]"""
    bos = tokenizer.bos_token_id or tokenizer.eos_token_id
    pad = tokenizer.pad_token_id or tokenizer.eos_token_id
    q_ids = tokenizer.encode(
        f"\n\nQuestion: {question}\nAnswer:", add_special_tokens=False
    )
    n_id_ls = []
    for label, code, _ in needles:
        t = random.choice(MULTI_NEEDLE_TEMPLATES).format(label=label, code=code)
        n_id_ls.append(
            tokenizer.encode("\n\n" + t + "\n\n", add_special_tokens=False)
        )

    total_n = sum(len(x) for x in n_id_ls)
    budget = max(target_len - 1 - total_n - len(q_ids), 64)
    sorted_n = sorted(zip(needles, n_id_ls), key=lambda x: x[0][2])

    segs, prev = [], 0
    for (_, _, pos), nids in sorted_n:
        ins = min(max(int(pos * budget), prev), budget - 1)
        segs.append(filler_pool[prev:ins])
        segs.append(nids)
        prev = ins
    segs.append(filler_pool[prev:budget])
    segs.append(q_ids)

    ids = [bos] + [tok for seg in segs for tok in seg]
    if len(ids) < target_len:
        ids += [pad] * (target_len - len(ids))
    else:
        ids = ids[:target_len]
    return torch.tensor([ids], dtype=torch.long)


# ═══════════════════════════════════════════════════════════════════════════════
#  NQ-RAG Data Loading
# ═══════════════════════════════════════════════════════════════════════════════


def _synthetic_nq(n: int = 200, num_docs: int = 20) -> list:
    topics = [
        (
            "What year was the Eiffel Tower completed?",
            "1889",
            "The Eiffel Tower was completed in 1889 and stands 330 metres tall.",
        ),
        (
            "Who wrote the play Hamlet?",
            "William Shakespeare",
            "Hamlet is a tragedy written by William Shakespeare around 1600.",
        ),
        (
            "What is the chemical formula for water?",
            "H2O",
            "Water has the chemical formula H2O, two hydrogen atoms and one oxygen.",
        ),
        (
            "In what year did World War II end?",
            "1945",
            "World War II ended in 1945 with Germany's surrender in May.",
        ),
        (
            "What is the speed of light in metres per second?",
            "299792458",
            "The speed of light in a vacuum is 299792458 metres per second.",
        ),
    ]
    out = []
    for i in range(n):
        q, a, gold = topics[i % len(topics)]
        dist = [
            PAUL_GRAHAM_PARAGRAPHS[j % len(PAUL_GRAHAM_PARAGRAPHS)]
            for j in range(num_docs - 1)
        ]
        out.append(
            {"question": q, "answer": a, "gold_doc": gold, "distractors": dist}
        )
    return out


def load_nq_rag_data(config: ExperimentConfig) -> list:
    path = Path(config.nq_data_path)
    if path.exists():
        logger.info("Loading NQ-RAG from %s", path)
        with open(path) as f:
            return [json.loads(l) for l in f if l.strip()][: config.nq_max_samples]

    try:
        from datasets import load_dataset

        logger.info("Downloading NQ-open from HuggingFace …")
        nq = load_dataset("nq_open", split="validation", streaming=True)
        wiki = load_dataset(
            "wikimedia/wikipedia", "20231101.en", split="train", streaming=True
        )
        wiki_it, wiki_pool, examples = iter(wiki), [], []
        for row in nq:
            if len(examples) >= config.nq_max_samples:
                break
            q, ans = row["question"], row["answer"]
            if not ans:
                continue
            gold = f"According to reference sources, {q.rstrip('?')} is {ans[0]}."
            while len(wiki_pool) < config.nq_num_docs - 1:
                try:
                    wiki_pool.append(next(wiki_it)["text"][:500])
                except StopIteration:
                    break
            dist = random.sample(
                wiki_pool, min(config.nq_num_docs - 1, len(wiki_pool))
            )
            examples.append(
                {
                    "question": q,
                    "answer": ans[0],
                    "gold_doc": gold,
                    "distractors": dist,
                }
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for ex in examples:
                f.write(json.dumps(ex) + "\n")
        logger.info("Cached %d examples to %s", len(examples), path)
        return examples
    except Exception as e:
        logger.warning("Could not load HuggingFace NQ (%s). Using synthetic.", e)
        return _synthetic_nq(config.nq_max_samples, config.nq_num_docs)


# ═══════════════════════════════════════════════════════════════════════════════
#  Results Manager (streaming JSONL + resume)
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class TrialResult:
    model: str
    task: str
    context_length: int
    needle_position: float
    lambda_val: float
    trial_id: int
    accuracy: float
    f1: float
    attention_flatness: float
    latency_ms: float
    memory_mb: float
    timestamp: str


class ResultsManager:
    """Append-only JSONL writer. Reads existing file on init for resume."""

    def __init__(self, path: str):
        self.path = Path(path)
        self._done: Set[Tuple] = set()
        self._file = None
        self._load()

    def _load(self):
        if not self.path.exists():
            return
        with open(self.path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    self._done.add(
                        (
                            r["model"],
                            r["task"],
                            r["context_length"],
                            round(r["needle_position"], 4),
                            round(r["lambda_val"], 4),
                            r["trial_id"],
                        )
                    )
                except Exception:
                    pass
        logger.info(
            "Resume: %d completed trials found in %s",
            len(self._done),
            self.path.name,
        )

    def is_done(self, model, task, ctx, pos, lv, tid):
        return (model, task, ctx, round(pos, 4), round(lv, 4), tid) in self._done

    def open(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "a", buffering=1)

    def write(self, r: TrialResult):
        self._file.write(json.dumps(asdict(r)) + "\n")
        self._file.flush()
        # Update in-memory set so is_done() works within the same session
        self._done.add(
            (
                r.model,
                r.task,
                r.context_length,
                round(r.needle_position, 4),
                round(r.lambda_val, 4),
                r.trial_id,
            )
        )

    def close(self):
        if self._file:
            self._file.close()
            self._file = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *_):
        self.close()


# ═══════════════════════════════════════════════════════════════════════════════
#  Model Loading & Inference Helpers
# ═══════════════════════════════════════════════════════════════════════════════

_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


class GatedRepoError(Exception):
    """Raised when a HuggingFace model requires licence acceptance."""


def load_model(model_name: str, config: ExperimentConfig):
    """Load model + tokenizer with eager attention (required for softmax hook)."""
    dtype = _DTYPE_MAP.get(config.dtype, torch.bfloat16)
    logger.info("Loading %s …", model_name)

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    except OSError as e:
        if "gated repo" in str(e).lower() or "403" in str(e):
            raise GatedRepoError(model_name) from e
        raise

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs = dict(
        torch_dtype=dtype,
        device_map=config.device_map,
        attn_implementation=config.attn_implementation,
    )

    if config.use_4bit:
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        load_kwargs.pop("torch_dtype", None)

    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    except OSError as e:
        if "gated repo" in str(e).lower() or "403" in str(e):
            raise GatedRepoError(model_name) from e
        raise

    model.eval()
    if hasattr(model.config, "sliding_window"):
        model.config.sliding_window = None  # disable for Qwen

    params_b = sum(p.numel() for p in model.parameters()) / 1e9
    logger.info(
        "Loaded  %.2fB params | dtype=%s | 4-bit=%s",
        params_b,
        config.dtype,
        config.use_4bit,
    )
    return model, tokenizer


def _decode_new(tokenizer, input_ids, output_ids):
    return tokenizer.decode(
        output_ids[0, input_ids.shape[1] :], skip_special_tokens=True
    ).strip()


def safe_generate(model, tokenizer, input_ids, max_new_tokens, do_sample=False):
    """Generate with OOM retry (truncates context by 20% each attempt)."""
    ids = input_ids.to(model.device)
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    while ids.shape[1] >= 64:
        try:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                out = model.generate(
                    ids,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    pad_token_id=pad_id,
                )
            mem = (
                torch.cuda.max_memory_allocated() / 1024**2
                if torch.cuda.is_available()
                else 0.0
            )
            return out, mem
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            new_len = int(ids.shape[1] * 0.8)
            logger.warning("OOM → truncating %d → %d", ids.shape[1], new_len)
            ids = ids[:, :new_len]
    return None, 0.0


def _batched_generate(
    model,
    tokenizer,
    input_ids,
    lambdas: list,
    max_tokens: int,
    do_sample: bool = False,
    layer_subsample: int = 4,
):
    """
    Run all lambdas in ONE batched forward pass.
    Falls back to chunk_sz=2 then 1 on OOM.

    input_ids : [1, L] — single-element batch (will be repeated inside)
    lambdas   : list of effective λ values (≥ 0.0)
    """
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    L = input_ids.shape[1]
    n = len(lambdas)

    _tried: set = set()
    for chunk_sz in [n, 2, 1]:
        if chunk_sz in _tried or chunk_sz > n:
            continue
        _tried.add(chunk_sz)
        try:
            out_list = []
            for i in range(0, n, chunk_sz):
                chunk_lvs = lambdas[i : i + chunk_sz]
                ids = input_ids.repeat(len(chunk_lvs), 1).to(model.device)
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                with apply_uab_batch(
                    chunk_lvs,
                    capture_attentions=True,
                    layer_subsample=layer_subsample,
                ) as st:
                    with torch.no_grad():
                        out = model.generate(
                            ids,
                            max_new_tokens=max_tokens,
                            do_sample=do_sample,
                            pad_token_id=pad_id,
                        )
                mem = (
                    torch.cuda.max_memory_allocated() / 1024**2
                    if torch.cuda.is_available()
                    else 0.0
                )
                # Per-element flatness from per-batch captures
                batch_attns = st.get("layer_attentions_batch", [])
                for j in range(len(chunk_lvs)):
                    pred = tokenizer.decode(
                        out[j, L:], skip_special_tokens=True
                    ).strip()
                    if batch_attns:
                        elem_layers = [a[j] for a in batch_attns]
                        flat = attention_flatness(elem_layers)
                    else:
                        flat = float("nan")
                    out_list.append((pred, mem, flat))
            return out_list
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if chunk_sz == 1:
                return [(None, 0.0, float("nan"))] * n
    return [(None, 0.0, float("nan"))] * n


def measure_latency(model, tokenizer, input_ids, max_new_tokens, n_runs=10):
    ids = input_ids.to(model.device)
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    with torch.no_grad():  # warmup
        model.generate(
            ids, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad_id
        )
    times = []
    for _ in range(n_runs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            model.generate(
                ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(times))


def _fmt_eta(seconds: float) -> str:
    """Format seconds → 'Xh Ym Zs' string."""
    seconds = max(0, int(seconds))
    h, r = divmod(seconds, 3600)
    m, s = divmod(r, 60)
    return (f"{h}h " if h else "") + (f"{m}m " if m else "") + f"{s}s"


# ═══════════════════════════════════════════════════════════════════════════════
#  Task 1 — Needle-in-Haystack (batched-λ)
# ═══════════════════════════════════════════════════════════════════════════════


def run_needle_task(model, tokenizer, config, results, model_name, pool):
    MAX_TOK = config.nih_max_new_tokens
    SUB = config.attn_layer_subsample
    Q = "What is the secret code?"
    non_ro_lvs = [lv for lv in config.lambdas if lv != -2.0]
    has_reorder = -2.0 in config.lambdas

    total_pbar = (
        len(config.nih_context_lengths)
        * len(config.nih_positions)
        * len(config.lambdas)
        * config.nih_trials
    )

    _t0 = time.perf_counter()
    _n = 0  # batched forward-pass calls (for ETA)

    with tqdm(
        total=total_pbar,
        desc=f"NIH · {model_name.split('/')[-1]}",
        unit="trial",
        dynamic_ncols=True,
    ) as pbar:
        for ctx_len in config.nih_context_lengths:
            _ro_cache: dict = {}

            for tid in range(config.nih_trials):
                seed_everything(config.seed + tid)
                code_str = _random_code()
                needle = random.choice(NEEDLE_TEMPLATES).format(code=code_str)

                # ── Pre-compute context_reorder ONCE per (ctx_len, tid) ───
                if has_reorder and tid not in _ro_cache:
                    if not results.is_done(
                        model_name, "needle", ctx_len, 0.0, -2.0, tid
                    ):
                        try:
                            r_ids, _ = build_nih_context(
                                tokenizer, needle, 0.0, ctx_len, pool, Q
                            )
                            t0 = time.perf_counter()
                            res_ro = _batched_generate(
                                model, tokenizer, r_ids, [0.0], MAX_TOK,
                                config.do_sample, SUB,
                            )
                            lat = (time.perf_counter() - t0) * 1000
                            _n += 1
                            pred_ro, mem_ro, flat_ro = res_ro[0]
                            if pred_ro is not None:
                                _ro_cache[tid] = (
                                    score_accuracy(pred_ro, code_str),
                                    token_f1(pred_ro, code_str),
                                    flat_ro, lat, mem_ro,
                                )
                            else:
                                _ro_cache[tid] = None
                        except Exception:
                            logger.error(
                                "reorder ctx=%d t=%d:\n%s",
                                ctx_len, tid, traceback.format_exc(),
                            )
                            _ro_cache[tid] = None

                for position in config.nih_positions:
                    lvs_todo = [
                        lv for lv in non_ro_lvs
                        if not results.is_done(
                            model_name, "needle", ctx_len, position, lv, tid
                        )
                    ]
                    ro_todo = has_reorder and not results.is_done(
                        model_name, "needle", ctx_len, position, -2.0, tid
                    )

                    if not lvs_todo and not ro_todo:
                        pbar.update(len(config.lambdas))
                        continue

                    # ── Build context once for all non-reorder λ ─────────
                    if lvs_todo:
                        try:
                            ids, _ = build_nih_context(
                                tokenizer, needle, position, ctx_len, pool, Q
                            )
                        except Exception:
                            pbar.update(len(config.lambdas))
                            continue

                        eff_lvs = [max(lv, 0.0) for lv in lvs_todo]
                        try:
                            t0 = time.perf_counter()
                            batch_res = _batched_generate(
                                model, tokenizer, ids, eff_lvs, MAX_TOK,
                                config.do_sample, SUB,
                            )
                            lat_total = (time.perf_counter() - t0) * 1000
                            _n += 1
                            lat_per = lat_total / max(len(eff_lvs), 1)

                            for lv, (pred, mem, flatness) in zip(
                                lvs_todo, batch_res
                            ):
                                pbar.update(1)
                                if pred is None:
                                    continue
                                acc = score_accuracy(pred, code_str)
                                f1 = token_f1(pred, code_str)
                                results.write(
                                    TrialResult(
                                        model=model_name, task="needle",
                                        context_length=ctx_len,
                                        needle_position=position,
                                        lambda_val=lv, trial_id=tid,
                                        accuracy=acc, f1=f1,
                                        attention_flatness=flatness,
                                        latency_ms=lat_per, memory_mb=mem,
                                        timestamp=datetime.now(
                                            timezone.utc
                                        ).isoformat(),
                                    )
                                )
                        except Exception:
                            pbar.update(len(lvs_todo))
                            logger.error(
                                "batch ctx=%d pos=%.1f t=%d:\n%s",
                                ctx_len, position, tid, traceback.format_exc(),
                            )

                    # ── Write cached context_reorder result ───────────────
                    if ro_todo:
                        pbar.update(1)
                        cached = _ro_cache.get(tid)
                        if cached is not None:
                            acc, f1, flatness, lat, mem = cached
                            results.write(
                                TrialResult(
                                    model=model_name, task="needle",
                                    context_length=ctx_len,
                                    needle_position=position,
                                    lambda_val=-2.0, trial_id=tid,
                                    accuracy=acc, f1=f1,
                                    attention_flatness=flatness,
                                    latency_ms=lat, memory_mb=mem,
                                    timestamp=datetime.now(
                                        timezone.utc
                                    ).isoformat(),
                                )
                            )

                    # ── Already-done lambdas still need a pbar tick ───────
                    n_already = len(config.lambdas) - len(lvs_todo) - (
                        1 if ro_todo else 0
                    )
                    if n_already > 0:
                        pbar.update(n_already)

                    # Live ETA
                    _el = time.perf_counter() - _t0
                    _rate = _n / max(_el, 1e-3)
                    _rem = (total_pbar - pbar.n) / max(_rate, 1e-6)
                    pbar.set_postfix(
                        {"ctx": f"{ctx_len // 1024}K", "ETA": _fmt_eta(_rem)},
                        refresh=False,
                    )


# ═══════════════════════════════════════════════════════════════════════════════
#  Task 2 — Multi-Needle (batched-λ)
# ═══════════════════════════════════════════════════════════════════════════════


def run_multi_needle_task(model, tokenizer, config, results, model_name, pool):
    n = config.multi_needle_count
    labels = MULTI_NEEDLE_LABELS[:n]
    base_pos = [i / (n + 1) for i in range(1, n + 1)]
    MAX_TOK = config.mn_max_new_tokens
    SUB = config.attn_layer_subsample
    non_ro_lvs = [lv for lv in config.lambdas if lv != -2.0]
    has_reorder = -2.0 in config.lambdas
    total = len(config.nih_context_lengths) * len(config.lambdas) * config.nih_trials

    with tqdm(
        total=total, desc=f"Multi-Needle · {model_name.split('/')[-1]}"
    ) as pbar:
        for ctx_len in config.nih_context_lengths:
            for tid in range(config.nih_trials):
                seed_everything(config.seed + tid + 10_000)
                codes = [_random_code() for _ in labels]
                needles = list(zip(labels, codes, base_pos))
                question = (
                    "What are the passwords for "
                    + ", ".join(labels[:-1])
                    + f", and {labels[-1]}?"
                )

                # ── Non-reorder λ: ONE batched forward pass ───────────────
                lvs_todo = [
                    lv for lv in non_ro_lvs
                    if not results.is_done(
                        model_name, "multi_needle", ctx_len, -1.0, lv, tid
                    )
                ]
                if lvs_todo:
                    try:
                        ids_normal = build_multi_needle_context(
                            tokenizer, needles, ctx_len, pool, question
                        )
                        eff_lvs = [max(lv, 0.0) for lv in lvs_todo]
                        t0 = time.perf_counter()
                        batch_res = _batched_generate(
                            model, tokenizer, ids_normal, eff_lvs, MAX_TOK,
                            config.do_sample, SUB,
                        )
                        lat_total = (time.perf_counter() - t0) * 1000
                        lat_per = lat_total / max(len(eff_lvs), 1)
                        for lv, (pred, mem, flatness) in zip(lvs_todo, batch_res):
                            pbar.update(1)
                            if pred is None:
                                continue
                            found = sum(
                                1 for c in codes if c.lower() in pred.lower()
                            )
                            acc = found / n
                            f1 = float(
                                np.mean([token_f1(pred, c) for c in codes])
                            )
                            results.write(
                                TrialResult(
                                    model=model_name, task="multi_needle",
                                    context_length=ctx_len,
                                    needle_position=-1.0,
                                    lambda_val=lv, trial_id=tid,
                                    accuracy=acc, f1=f1,
                                    attention_flatness=flatness,
                                    latency_ms=lat_per, memory_mb=mem,
                                    timestamp=datetime.now(
                                        timezone.utc
                                    ).isoformat(),
                                )
                            )
                    except Exception:
                        pbar.update(len(lvs_todo))
                        logger.error(
                            "multi-batch ctx=%d t=%d:\n%s",
                            ctx_len, tid, traceback.format_exc(),
                        )

                # ── context_reorder: separate context, single vanilla pass
                if has_reorder and not results.is_done(
                    model_name, "multi_needle", ctx_len, -1.0, -2.0, tid
                ):
                    try:
                        reord = [
                            (l, c, i * 0.03)
                            for i, (l, c, _) in enumerate(needles)
                        ]
                        ids_ro = build_multi_needle_context(
                            tokenizer, reord, ctx_len, pool, question
                        )
                        t0 = time.perf_counter()
                        res_ro = _batched_generate(
                            model, tokenizer, ids_ro, [0.0], MAX_TOK,
                            config.do_sample, SUB,
                        )
                        lat = (time.perf_counter() - t0) * 1000
                        pred, mem, flatness = res_ro[0]
                        if pred is not None:
                            found = sum(
                                1 for c in codes if c.lower() in pred.lower()
                            )
                            acc = found / n
                            f1 = float(
                                np.mean([token_f1(pred, c) for c in codes])
                            )
                            results.write(
                                TrialResult(
                                    model=model_name, task="multi_needle",
                                    context_length=ctx_len,
                                    needle_position=-1.0,
                                    lambda_val=-2.0, trial_id=tid,
                                    accuracy=acc, f1=f1,
                                    attention_flatness=flatness,
                                    latency_ms=lat, memory_mb=mem,
                                    timestamp=datetime.now(
                                        timezone.utc
                                    ).isoformat(),
                                )
                            )
                    except Exception:
                        logger.error(
                            "multi-reorder ctx=%d t=%d:\n%s",
                            ctx_len, tid, traceback.format_exc(),
                        )
                    finally:
                        pbar.update(1)

                # ── Already-done ticks ────────────────────────────────────
                n_skip = (len(non_ro_lvs) - len(lvs_todo)) + (
                    1
                    if (
                        has_reorder
                        and results.is_done(
                            model_name, "multi_needle", ctx_len, -1.0, -2.0, tid
                        )
                        and -2.0 in config.lambdas
                    )
                    else 0
                )
                if n_skip > 0:
                    pbar.update(n_skip)


# ═══════════════════════════════════════════════════════════════════════════════
#  Task 3 — NQ-RAG (batched-λ)
# ═══════════════════════════════════════════════════════════════════════════════


def run_nq_rag_task(model, tokenizer, config, results, model_name, nq_data):
    num_docs = config.nq_num_docs
    positions = [i / (num_docs - 1) for i in range(num_docs)]
    ctx_proxy = 4096
    NQ_TOK = config.nq_max_new_tokens
    SUB = config.attn_layer_subsample
    non_ro_lvs = [lv for lv in config.lambdas if lv != -2.0]
    has_reorder = -2.0 in config.lambdas
    total = len(nq_data) * num_docs * len(config.lambdas)

    with tqdm(
        total=total, desc=f"NQ-RAG · {model_name.split('/')[-1]}"
    ) as pbar:
        for tid, ex in enumerate(nq_data):
            q, ans = ex["question"], ex["answer"]
            gold = ex["gold_doc"]
            dists = ex["distractors"][: num_docs - 1]
            while len(dists) < num_docs - 1:
                dists.append(
                    PAUL_GRAHAM_PARAGRAPHS[len(dists) % len(PAUL_GRAHAM_PARAGRAPHS)]
                )

            for gidx in range(num_docs):
                gpos = positions[gidx]

                # ── Non-reorder λ: batch all in ONE forward pass ──────────
                lvs_todo = [
                    lv for lv in non_ro_lvs
                    if not results.is_done(
                        model_name, "nq_rag", ctx_proxy, gpos, lv, tid
                    )
                ]
                if lvs_todo:
                    try:
                        docs_normal = list(dists)
                        docs_normal.insert(gidx, gold)
                        ids_normal = build_nq_rag_context(tokenizer, q, docs_normal)
                        eff_lvs = [max(lv, 0.0) for lv in lvs_todo]
                        t0 = time.perf_counter()
                        batch_res = _batched_generate(
                            model, tokenizer, ids_normal, eff_lvs, NQ_TOK,
                            config.do_sample, SUB,
                        )
                        lat_total = (time.perf_counter() - t0) * 1000
                        lat_per = lat_total / max(len(eff_lvs), 1)
                        for lv, (pred, mem, flatness) in zip(lvs_todo, batch_res):
                            pbar.update(1)
                            if pred is None:
                                continue
                            acc = score_accuracy(pred, ans)
                            f1 = token_f1(pred, ans)
                            results.write(
                                TrialResult(
                                    model=model_name, task="nq_rag",
                                    context_length=ctx_proxy,
                                    needle_position=gpos,
                                    lambda_val=lv, trial_id=tid,
                                    accuracy=acc, f1=f1,
                                    attention_flatness=flatness,
                                    latency_ms=lat_per, memory_mb=mem,
                                    timestamp=datetime.now(
                                        timezone.utc
                                    ).isoformat(),
                                )
                            )
                    except Exception:
                        pbar.update(len(lvs_todo))
                        logger.error(
                            "nq-batch q=%s… pos=%d:\n%s",
                            q[:30], gidx, traceback.format_exc(),
                        )

                # ── context_reorder: gold always first ─────────────────────
                if has_reorder and not results.is_done(
                    model_name, "nq_rag", ctx_proxy, gpos, -2.0, tid
                ):
                    try:
                        docs_ro = [gold] + [
                            d
                            for d in (list(dists[:gidx]) + list(dists[gidx:]))
                            if d != gold
                        ]
                        ids_ro = build_nq_rag_context(tokenizer, q, docs_ro)
                        t0 = time.perf_counter()
                        res_ro = _batched_generate(
                            model, tokenizer, ids_ro, [0.0], NQ_TOK,
                            config.do_sample, SUB,
                        )
                        lat = (time.perf_counter() - t0) * 1000
                        pred, mem, flatness = res_ro[0]
                        if pred is not None:
                            results.write(
                                TrialResult(
                                    model=model_name, task="nq_rag",
                                    context_length=ctx_proxy,
                                    needle_position=gpos,
                                    lambda_val=-2.0, trial_id=tid,
                                    accuracy=score_accuracy(pred, ans),
                                    f1=token_f1(pred, ans),
                                    attention_flatness=flatness,
                                    latency_ms=lat, memory_mb=mem,
                                    timestamp=datetime.now(
                                        timezone.utc
                                    ).isoformat(),
                                )
                            )
                    except Exception:
                        logger.error(
                            "nq-reorder q=%s… pos=%d:\n%s",
                            q[:30], gidx, traceback.format_exc(),
                        )
                    finally:
                        pbar.update(1)

                # ── Already-done ticks ────────────────────────────────────
                n_skip = (len(non_ro_lvs) - len(lvs_todo)) + (
                    1
                    if (
                        has_reorder
                        and results.is_done(
                            model_name, "nq_rag", ctx_proxy, gpos, -2.0, tid
                        )
                        and -2.0 in config.lambdas
                    )
                    else 0
                )
                if n_skip > 0:
                    pbar.update(n_skip)


# ═══════════════════════════════════════════════════════════════════════════════
#  Latency Benchmark
# ═══════════════════════════════════════════════════════════════════════════════


def run_latency_benchmark(model, tokenizer, config, model_name, pool):
    logger.info("Running latency benchmark …")
    lat_rows = []
    for ctx_len in config.nih_context_lengths:
        seed_everything(config.seed)
        c = _random_code()
        ids, _ = build_nih_context(
            tokenizer, f"The secret code is {c}.", 0.5, ctx_len, pool,
            "What is the secret code?",
        )
        for lv_label, eff_lv in [("vanilla", 0.0), ("uab_0.10", 0.10)]:
            try:
                with apply_uab(eff_lv):
                    lat = measure_latency(
                        model, tokenizer, ids, config.nih_max_new_tokens,
                        config.latency_runs,
                    )
                mem = (
                    torch.cuda.max_memory_allocated() / 1024**2
                    if torch.cuda.is_available()
                    else 0.0
                )
                lat_rows.append(
                    {
                        "model": model_name,
                        "context_length": ctx_len,
                        "method": lv_label,
                        "latency_ms": lat,
                        "memory_mb": mem,
                    }
                )
                logger.info(
                    "  %s | ctx=%6d | %10s | %7.1f ms | %6.0f MB",
                    model_name.split("/")[-1], ctx_len, lv_label, lat, mem,
                )
            except Exception as e:
                logger.warning("Latency failed: %s", e)

    lat_path = config.latency_path
    with open(lat_path, "w") as f:
        json.dump(lat_rows, f, indent=2)
    logger.info("Saved to %s", lat_path)
    return lat_rows


# ═══════════════════════════════════════════════════════════════════════════════
#  Orchestration
# ═══════════════════════════════════════════════════════════════════════════════


def run_experiments(config: ExperimentConfig):
    tasks = config.tasks or ["needle", "multi_needle", "nq_rag"]

    # Pre-load NQ data if needed
    nq_data = load_nq_rag_data(config) if "nq_rag" in tasks else []

    _wall_start = time.perf_counter()
    logger.info("Start time: %s", datetime.now().strftime("%H:%M:%S"))

    with ResultsManager(config.results_path) as results:
        for model_name in config.models:
            logger.info("=" * 60)
            logger.info("  Model: %s", model_name)
            logger.info("=" * 60)

            try:
                model, tokenizer = load_model(model_name, config)
            except GatedRepoError:
                logger.error(
                    "ACCESS DENIED: %s — accept licence at "
                    "https://huggingface.co/%s and retry.",
                    model_name, model_name,
                )
                continue

            pool = _filler_pool(tokenizer)

            if "needle" in tasks:
                run_needle_task(model, tokenizer, config, results, model_name, pool)

            if "multi_needle" in tasks:
                run_multi_needle_task(
                    model, tokenizer, config, results, model_name, pool
                )

            if "nq_rag" in tasks:
                run_nq_rag_task(
                    model, tokenizer, config, results, model_name, nq_data
                )

            # Free VRAM
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elapsed = time.perf_counter() - _wall_start
            logger.info(
                "%s done | elapsed so far: %s",
                model_name.split("/")[-1], _fmt_eta(elapsed),
            )

    _total_elapsed = time.perf_counter() - _wall_start
    logger.info("=" * 60)
    logger.info("All experiments complete!")
    logger.info("Total wall time : %s", _fmt_eta(_total_elapsed))
    logger.info("Results         : %s", config.results_path)
    logger.info("=" * 60)


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════════


def main():
    p = argparse.ArgumentParser(description="UAB Experimental Framework")
    p.add_argument(
        "--task", default="all",
        help="Task(s) to run: needle, multi_needle, nq_rag, all (default: all)",
    )
    p.add_argument("--model", nargs="+", help="HuggingFace model name(s)")
    p.add_argument(
        "--lambda_vals", type=float, nargs="+",
        help="Lambda values (default from config)",
    )
    p.add_argument(
        "--context_lengths", type=int, nargs="+",
        help="Context lengths (default from config)",
    )
    p.add_argument("--trials", type=int, help="Number of trials")
    p.add_argument("--results", default="results.jsonl", help="Results path")
    p.add_argument("--resume", action="store_true", help="Skip completed trials")
    p.add_argument(
        "--latency_only", action="store_true", help="Only run latency benchmark"
    )
    p.add_argument("--use_4bit", action="store_true", help="Load in 4-bit")
    p.add_argument("--seed", type=int, default=42)

    args = p.parse_args()
    config = ExperimentConfig()

    if args.model:
        config.models = args.model
    if args.lambda_vals:
        config.lambdas = args.lambda_vals
    if args.context_lengths:
        config.nih_context_lengths = args.context_lengths
    if args.trials:
        config.nih_trials = args.trials
    config.results_path = args.results
    config.use_4bit = args.use_4bit
    config.seed = args.seed

    if args.task != "all":
        config.tasks = [t.strip() for t in args.task.split(",")]

    if args.latency_only:
        for model_name in config.models:
            try:
                model, tokenizer = load_model(model_name, config)
            except GatedRepoError:
                logger.error("ACCESS DENIED: %s", model_name)
                continue
            pool = _filler_pool(tokenizer)
            run_latency_benchmark(model, tokenizer, config, model_name, pool)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return

    run_experiments(config)


if __name__ == "__main__":
    main()
