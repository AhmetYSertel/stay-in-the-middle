#!/usr/bin/env python3
"""
generate_notebook.py
Builds UAB_Experiments.ipynb — a self-contained Google Colab notebook
for the Uniform Attention Bias research framework.
Run:  python generate_notebook.py
"""

import json

# ── Helpers ────────────────────────────────────────────────────────────────────

def md(source: str):
    return {"cell_type": "markdown", "metadata": {}, "source": source}

def code(source: str, form: bool = False):
    meta = {"cellView": "form"} if form else {}
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": meta,
        "outputs": [],
        "source": source,
    }

# ══════════════════════════════════════════════════════════════════════════════
#  CELLS
# ══════════════════════════════════════════════════════════════════════════════
cells = []

# ─────────────────────────────────────────────────────────────────────────────
# 0  TITLE
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""\
# 🧠 Uniform Attention Bias (UAB) — Experimental Framework
### Training-free, single-pass elimination of lost-in-the-middle positional bias

**UAB formula** (applied per-head, before softmax, no weight modification):

$$\\text{Attention}(Q,K,V) = \\text{softmax}\\!\\left(S + M + \\lambda(\\max_k S_{ik} - S_{ij})\\right)V, \\quad S = QK^T/\\sqrt{d_k}$$

---
**Notebook structure**

| # | Section |
|---|---------|
| 1 | Runtime check & GPU info |
| 2 | Install dependencies |
| 3 | Google Drive mount (optional) |
| 4 | HuggingFace login |
| 5 | Imports & reproducibility |
| 6 | Configuration |
| 7 | UAB core mechanism |
| 8 | Metrics (EM, F1, Gini flatness) |
| 9 | Context builders (NIH, NQ-RAG) |
| 10 | NQ-RAG data loading |
| 11 | Results manager (resume support) |
| 12 | Model loading (+ 4-bit for T4) |
| 13 | Task 1 — Needle-in-Haystack |
| 14 | Task 2 — Multi-Needle |
| 15 | Task 3 — NQ-RAG |
| 16 | ▶ **RUN EXPERIMENTS** |
| 17 | Figure 1 — U-shape curve |
| 18 | Figure 2 — λ ablation heatmap |
| 19 | Figure 3 — Attention flatness |
| 20 | Figure 4 — Latency overhead |
| 21 | Table 1 — NQ-RAG LaTeX |
| 22 | Table 2 — Best-λ ablation LaTeX |
| 23 | Export & download results |

> **Before running:** `Runtime → Change runtime type → GPU (T4 or A100)`
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 1  GPU CHECK
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("## 1 · Runtime Check"))
cells.append(code("""\
# @title ⚙️ GPU & Runtime Info
import subprocess, sys, os, platform

print(f"Python : {sys.version.split()[0]}")
print(f"OS     : {platform.system()} {platform.release()}")

try:
    import torch
    print(f"PyTorch: {torch.__version__}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram  = props.total_memory / 1024**3
        print(f"GPU    : {props.name}")
        print(f"VRAM   : {vram:.1f} GB")
        if vram < 20:
            print("⚠️  T4 detected (≤16 GB). Enable 4-bit quantisation in Section 6.")
        else:
            print("✅  A100/V100 detected — bfloat16 full precision supported.")
    else:
        print("❌  No GPU. Go to Runtime → Change runtime type → GPU")
except ImportError:
    print("PyTorch not installed yet — run Section 2 first.")
""", form=True))

# ─────────────────────────────────────────────────────────────────────────────
# 2  INSTALL
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("## 2 · Install Dependencies"))
cells.append(code("""\
# @title 📦 Install (run once per session)
# Colab already ships torch; we only add missing packages.
%pip install -q \\
    "transformers>=4.43.0" \\
    "accelerate>=0.33.0" \\
    "datasets>=2.20.0" \\
    "safetensors>=0.4.3" \\
    "bitsandbytes>=0.43.0" \\
    "seaborn>=0.13.2" \\
    "tqdm>=4.66.0"

print("✅  Dependencies installed.")
""", form=True))

# ─────────────────────────────────────────────────────────────────────────────
# 3  GOOGLE DRIVE
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("## 3 · Google Drive Mount *(optional but recommended)*\nResults are saved here so they survive session disconnects."))
cells.append(code("""\
# @title 💾 Mount Google Drive
MOUNT_DRIVE = True   # @param {type:"boolean"}
DRIVE_FOLDER = "UAB_experiments"  # @param {type:"string"}

import os

if MOUNT_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
    SAVE_DIR = f"/content/drive/MyDrive/{DRIVE_FOLDER}"
else:
    SAVE_DIR = "/content/uab_results"

os.makedirs(SAVE_DIR, exist_ok=True)
RESULTS_PATH  = f"{SAVE_DIR}/results.jsonl"
FIGURES_DIR   = f"{SAVE_DIR}/figures"
TABLES_DIR    = f"{SAVE_DIR}/tables"
LATENCY_PATH  = f"{SAVE_DIR}/latency_results.json"
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(TABLES_DIR,  exist_ok=True)

print(f"📁 Save directory : {SAVE_DIR}")
print(f"📄 Results file   : {RESULTS_PATH}")
""", form=True))

# ─────────────────────────────────────────────────────────────────────────────
# 4  HF LOGIN
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""\
## 4 · HuggingFace Login
Llama-3.1 requires accepting the Meta licence on HuggingFace and passing a token.
Store your token in **Colab Secrets** (`🔑` icon in the left sidebar) as `HF_TOKEN`
to avoid pasting it in the notebook.
"""))
cells.append(code("""\
# @title 🔑 HuggingFace Login
from huggingface_hub import login

try:
    from google.colab import userdata
    _token = userdata.get("HF_TOKEN")
    login(token=_token, add_to_git_credential=False)
    print("✅  Logged in via Colab Secrets.")
except Exception:
    print("No HF_TOKEN secret found — opening interactive login.")
    login()   # prompts for token
""", form=True))

# ─────────────────────────────────────────────────────────────────────────────
# 5  IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("## 5 · Imports & Reproducibility"))
cells.append(code("""\
import json, math, os, random, re, string, threading, time, traceback, warnings
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from tqdm.notebook import tqdm          # notebook-native progress bars
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from transformers import AutoModelForCausalLM, AutoTokenizer

warnings.filterwarnings("ignore", category=UserWarning)
sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
%matplotlib inline
%config InlineBackend.figure_format = 'retina'

def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(42)
print("✅  Imports done.")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 6  CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""\
## 6 · Configuration

> **Süre rehberi — Batched-λ optimisasyonu ile (T4 GPU, Qwen 2.5-7B):**
>
> | Mod | Trial | Context | Forward pass | Tahmini süre |
> |-----|-------|---------|--------------|--------------|
> | `QUICK_TEST` | 2 | 2K–4K | ~22 | **~2 dak** |
> | `COLAB_MODE` (varsayılan) | 10 | 2K–8K | ~242 | **~8–12 dak** |
> | `PAPER_MODE` | 50 | 2K–32K | ~2.750 | **~1–1.5 saat (A100)** |
>
> **λ aralığı:** `S'_ij = (1−λ)·S_ij + λ·max_k S_ik` formülünde λ=1 tüm score'ları
> eşitler (softmax uniform → garbage output). Etkili aralık **λ ∈ [0.01, 0.20]** —
> score gap'leri %1–20 daraltılır, model fokusunu korur.
>
> | λ | Gap koruması | Etki |
> |---|---|---|
> | 0.0 (vanilla) | 100% | Baseline — position bias mevcut |
> | 0.05 | 95% | Hafif bias azaltma |
> | 0.10 | 90% | Orta düzey flatten |
> | 0.20 | 80% | Güçlü flatten — daha fazlası riskli |
"""))
cells.append(code("""\
# @title ⚙️ Experiment Configuration
# @markdown ### Model & Hardware
MODEL_LLAMA  = "meta-llama/Llama-3.1-8B-Instruct"   # @param {type:"string"}
MODEL_QWEN   = "Qwen/Qwen2.5-7B-Instruct"            # @param {type:"string"}
USE_LLAMA    = True    # @param {type:"boolean"}
USE_QWEN     = True    # @param {type:"boolean"}
USE_4BIT     = False   # @param {type:"boolean"}
# @markdown ---
# @markdown ### Run mode
# @markdown - `QUICK_TEST`  — 2 trial, 2–4K ctx, λ∈{0.05,0.10}  (~2 dak)
# @markdown - `COLAB_MODE`  — 10 trial, 2–8K ctx, λ∈{0.01–0.20}  (~8–12 dak) ← **varsayılan**
# @markdown - `PAPER_MODE`  — 50 trial, 2–32K ctx, λ∈{0.01–0.20} dense  (~1–1.5 saat, A100)
RUN_MODE = "COLAB_MODE"  # @param ["QUICK_TEST", "COLAB_MODE", "PAPER_MODE"]
# @markdown ---
# @markdown ### Tasks
RUN_NEEDLE       = True   # @param {type:"boolean"}
RUN_MULTI_NEEDLE = True   # @param {type:"boolean"}
RUN_NQ_RAG       = True   # @param {type:"boolean"}
RUN_LATENCY      = True   # @param {type:"boolean"}

# ── Build config ──────────────────────────────────────────────────────────────
MODELS_TO_RUN = []
if USE_LLAMA: MODELS_TO_RUN.append(MODEL_LLAMA)
if USE_QWEN:  MODELS_TO_RUN.append(MODEL_QWEN)

@dataclass
class ExperimentConfig:
    models: List[str]      = field(default_factory=list)
    lambdas: List[float]   = field(default_factory=lambda: [-1.0, 0.01, 0.05, 0.10, 0.15, 0.20, -2.0])
    nih_positions: List[float] = field(default_factory=lambda:
        [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    nih_context_lengths: List[int] = field(default_factory=lambda:
        [2048, 4096, 8192, 16384, 32768])
    nih_trials: int         = 50
    multi_needle_count: int = 3
    nq_num_docs: int        = 20
    nq_max_samples: int     = 200
    nq_data_path: str       = "/content/uab_nq_rag.jsonl"
    results_path: str       = RESULTS_PATH
    figures_dir: str        = FIGURES_DIR
    tables_dir: str         = TABLES_DIR
    latency_path: str       = LATENCY_PATH
    dtype: str              = "bfloat16"
    attn_implementation: str= "eager"
    device_map: str         = "auto"
    # Task-specific token budgets (NIH answer = 5 chars → 16 tokens is plenty)
    nih_max_new_tokens: int  = 16
    mn_max_new_tokens: int   = 32   # multi-needle: 3 codes
    nq_max_new_tokens: int   = 48   # NQ-RAG: short answer
    do_sample: bool          = False
    latency_runs: int        = 10
    attn_layer_subsample: int = 4   # capture every N-th layer for Gini flatness
    seed: int               = 42
    use_4bit: bool          = False

    def lambda_name(self, lv):
        if lv == -1.0: return "vanilla"
        if lv == -2.0: return "context_reorder"
        return f"uab_{lv:.2f}"

cfg = ExperimentConfig(models=MODELS_TO_RUN, use_4bit=USE_4BIT)

# ── Apply run mode ────────────────────────────────────────────────────────────
if RUN_MODE == "QUICK_TEST":
    cfg.nih_trials          = 2
    cfg.nih_context_lengths = [2048, 4096]
    cfg.nih_positions       = [0.0, 0.25, 0.5, 0.75, 1.0]
    # λ sweep in the "gentle" range that preserves model quality
    cfg.lambdas             = [-1.0, 0.05, 0.10, -2.0]
    cfg.nq_max_samples      = 5
    cfg.nq_num_docs         = 5
    cfg.latency_runs        = 2

elif RUN_MODE == "COLAB_MODE":
    # ── Batched-λ: all non-reorder lambdas in 1 pass → ~4–6 min per model ────
    cfg.nih_trials          = 10
    cfg.nih_context_lengths = [2048, 4096, 8192]
    # Fine-grained λ sweep in the effective range (0.01–0.20)
    cfg.lambdas             = [-1.0, 0.01, 0.05, 0.10, 0.20, -2.0]
    cfg.nq_max_samples      = 20
    cfg.nq_num_docs         = 10    # 10 doc positions instead of 20
    cfg.latency_runs        = 5

elif RUN_MODE == "PAPER_MODE":
    # Full paper settings — needs A100 80GB or local multi-GPU
    # Dense λ sweep in [0.01, 0.20] — the "useful" range where UAB helps
    # without destroying model output (λ ≥ 0.5 makes attention too uniform)
    cfg.nih_trials          = 50
    cfg.nih_context_lengths = [2048, 4096, 8192, 16384, 32768]
    cfg.lambdas             = [-1.0, 0.01, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, -2.0]
    cfg.nq_max_samples      = 200
    cfg.nq_num_docs         = 20
    cfg.latency_runs        = 10

# ── Time estimate (T4, Qwen 2.5-7B bfloat16, BATCHED λ) ─────────────────────
# With batched generation: non-reorder lambdas → 1 pass; reorder → 1 extra pass.
# _SPT = seconds per single batched forward pass (B=4-5 adds ~30% vs B=1).
_SPT = {2048: 0.6, 4096: 1.2, 8192: 2.5, 16384: 5.5, 32768: 12.0}
_has_ro           = -2.0 in cfg.lambdas
_passes_per_pos   = 1 + (1 if _has_ro else 0)   # 1 batched + optional reorder
# Total forward passes across all (ctx, trial, position) combos for NIH
_nih_calls = (len(cfg.nih_context_lengths) * cfg.nih_trials
              * len(cfg.nih_positions) * _passes_per_pos)
_nih_sec   = sum(_SPT.get(c, 2.5) * cfg.nih_trials
                  * len(cfg.nih_positions) * _passes_per_pos
                  for c in cfg.nih_context_lengths)
_total_min = _nih_sec * len(cfg.models) / 60

# Colour palette for plots — sequential blues for increasing λ, red for reorder
PALETTE = {
    "vanilla":         "#555555",
    "uab_0.01":        "#C6DBEF",
    "uab_0.03":        "#9ECAE1",
    "uab_0.05":        "#6BAED6",
    "uab_0.08":        "#4292C6",
    "uab_0.10":        "#2171B5",
    "uab_0.15":        "#084594",
    "uab_0.20":        "#D6604D",
    "context_reorder": "#F4A582",
}

print(f"Run mode    : {RUN_MODE}")
print(f"Models      : {[m.split('/')[-1] for m in cfg.models]}")
print(f"Context lens: {cfg.nih_context_lengths}")
print(f"Trials/cell : {cfg.nih_trials}")
print(f"NIH calls   : {_nih_calls:,} (all models combined)")
print(f"Lambdas     : {cfg.lambdas}")
print(f"4-bit quant : {cfg.use_4bit}")
print(f"Save dir    : {SAVE_DIR}")
print()
print(f"⏱  Estimated NIH time : {_total_min:.0f} min  ({_total_min/60:.1f} h) on T4")
if _total_min > 600:
    print("⚠️  >10 hours — consider COLAB_MODE or a single model / fewer lambdas.")
elif _total_min > 120:
    print("ℹ️  Long run — Drive mount (Section 3) ensures results survive disconnects.")
else:
    print("✅  Should complete within session time limit.")
""", form=True))

cells.append(code("""\
# @title 📝 Filler Text Pool (Paul Graham-style paragraphs)
PAUL_GRAHAM_PARAGRAPHS = [
    "The best way to get a good idea is to get a lot of ideas. Most of them will be "
    "wrong, and what you have to learn is which ones to throw away. If you can learn "
    "to stop before investing too much time in bad ideas, you can afford to try more.",

    "Startups are not just smaller versions of big companies. They are different in "
    "kind. A startup is an organisation designed to grow fast. Being newly founded "
    "does not in itself make a company a startup. The key question is whether the "
    "founders have decided to build a business that can scale quickly.",

    "Programming languages are not just tools for instructing computers; they are "
    "frameworks for thought. The language you use shapes the problems you can see. "
    "A language that makes certain abstractions cheap encourages you to reach for "
    "them even when a simpler solution exists.",

    "Throughout the nineteenth century, the Industrial Revolution transformed "
    "European societies from predominantly agrarian economies into urbanised, "
    "factory-based ones. Steam power, railways, and mechanised textile production "
    "created new classes of industrial workers and factory owners.",

    "Photosynthesis is the process by which plants, algae, and certain bacteria "
    "convert light energy into chemical energy stored as glucose. In the light "
    "reactions, chlorophyll absorbs photons and uses the energy to split water "
    "molecules, releasing oxygen as a byproduct.",

    "The concept of the multiverse arises naturally from several independent "
    "branches of modern physics. Inflationary cosmology predicts that our "
    "observable universe is just one bubble in an eternally inflating sea of "
    "spacetime. Quantum mechanics, in the many-worlds interpretation, holds that "
    "every measurement spawns a branching of reality.",

    "Renaissance humanism represented a decisive shift in European intellectual "
    "life, moving the centre of gravity from theological concerns to the study "
    "of classical antiquity and human achievement. Scholars championed grammar, "
    "rhetoric, poetry, history, and moral philosophy as the most worthy disciplines.",

    "Machine learning models learn by adjusting their parameters to minimise a "
    "loss function computed on training data. The most widely used optimisation "
    "algorithm, stochastic gradient descent, updates parameters in the direction "
    "that reduces the loss most steeply, using gradients computed on mini-batches.",

    "The Amazon rainforest covers approximately 5.5 million square kilometres "
    "and harbours an estimated ten percent of all species on Earth. Its dense "
    "canopy acts as a global carbon sink, absorbing hundreds of millions of tonnes "
    "of carbon dioxide each year.",

    "The development of the transistor at Bell Labs in 1947 set in motion a chain "
    "of innovations that transformed every aspect of modern life. By replacing "
    "vacuum tubes with solid-state devices, engineers made electronics smaller, "
    "cheaper, and more reliable.",

    "Keynesian economics, developed in response to the Great Depression, argues "
    "that aggregate demand is the primary driver of economic output in the short "
    "run. When private spending collapses, governments can stabilise the economy "
    "through deficit-financed public expenditure.",

    "The human immune system employs two complementary defence strategies: innate "
    "immunity, which responds rapidly to generic molecular patterns associated with "
    "pathogens, and adaptive immunity, which generates highly specific antibodies "
    "and T cells tailored to a particular antigen.",

    "Ancient Rome's legal system is one of its most enduring legacies. Roman jurists "
    "developed sophisticated doctrines of property, contract, tort, and family law "
    "that were codified under the Emperor Justinian in the sixth century CE.",

    "Stars are formed when clouds of gas and dust collapse under their own gravity. "
    "As the cloud contracts, gravitational potential energy converts to heat, raising "
    "the core temperature until nuclear fusion ignites.",

    "The Silk Road was not a single road but a network of overland and maritime "
    "trade routes connecting China, Central Asia, the Middle East, and the "
    "Mediterranean from roughly the second century BCE to the fifteenth century CE.",

    "Game theory analyses strategic interaction among rational agents whose outcomes "
    "depend on each other's choices. The Nash equilibrium describes a state in which "
    "no player can improve their payoff by unilaterally changing strategy.",

    "The printing press, introduced to Europe by Johannes Gutenberg around 1440, "
    "did not merely accelerate the diffusion of existing ideas; it restructured "
    "the entire information ecosystem.",

    "Plate tectonics provides a unified explanation for earthquakes, volcanoes, "
    "mountain formation, and the distribution of fossils. Earth's lithosphere is "
    "broken into roughly a dozen major plates that float on the semi-fluid "
    "asthenosphere and move a few centimetres per year.",

    "The philosophy of mind grapples with questions that are easy to state but "
    "extraordinarily hard to answer: What is consciousness? Can mental states be "
    "reduced to physical states? What is the relationship between brain processes "
    "and subjective experience?",

    "Cryptography secures digital communication by transforming plaintext into "
    "ciphertext that can only be read by parties possessing the correct key. "
    "Symmetric encryption uses the same key for both operations and is fast but "
    "requires a secure channel to share the key.",

    "Ocean currents redistribute heat around the planet on timescales ranging "
    "from years to millennia. The thermohaline circulation, driven by differences "
    "in temperature and salinity, forms a global conveyor belt.",

    "The genome of an organism is the complete set of DNA contained in its cells. "
    "In humans, the genome comprises roughly three billion base pairs organised "
    "into 23 pairs of chromosomes. Only about two percent encodes proteins.",

    "Abstract expressionism emerged in New York in the 1940s as a movement "
    "that prioritised spontaneous, unconscious mark-making over representational "
    "or geometric forms.",

    "Reinforcement learning trains agents to maximise cumulative reward through "
    "interaction with an environment. The agent takes actions, receives feedback "
    "in the form of reward signals, and updates its policy to favour actions that "
    "lead to higher long-term returns.",
]

NEEDLE_TEMPLATES = [
    "The secret code is {code}.",
    "The hidden password is {code}.",
    "The special token is {code}.",
    "The access key is {code}.",
    "The verification string is {code}.",
]
MULTI_NEEDLE_LABELS    = ["alpha", "beta", "gamma"]
MULTI_NEEDLE_TEMPLATES = [
    "The password for {label} is {code}.",
    "The code for {label} is {code}.",
    "The key for {label} is {code}.",
]
print(f"✅  Filler pool: {len(PAUL_GRAHAM_PARAGRAPHS)} paragraphs loaded.")
""", form=True))

# ─────────────────────────────────────────────────────────────────────────────
# 7  UAB CORE
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""\
## 7 · UAB Core Mechanism
The key idea: replace `torch.nn.functional.softmax` **once** with a version that
checks thread-local state. When `apply_uab(λ)` is active, any 4-D attention score
tensor `[B, H, L_q, L_k]` (with `L_q > 1`) gets the bias
$B_{ij} = \\lambda(\\max_k S_{ik} - S_{ij})$ added before the softmax.
Masked positions (causal mask ≈ −∞) are excluded from the max and receive zero bias.
Works identically for **Llama** and **Qwen** — both call `nn.functional.softmax`
in their eager-attention forward pass.
"""))
cells.append(code("""\
# @title 🔬 UAB Implementation (with batched-lambda support)
_MASK_THRESHOLD = -1e4
_tls = threading.local()

def _uab_state() -> dict:
    if not hasattr(_tls, "s"):
        _tls.s = {"active": False, "lambda_val": 0.0, "lambda_vals": None,
                  "capturing": False, "layer_attentions": [],
                  "layer_attentions_batch": []}
    return _tls.s

# Save the REAL softmax exactly once — survives Colab cell re-runs
if not hasattr(F, '_uab_real_softmax'):
    F._uab_real_softmax = F.softmax
_ORIGINAL_SOFTMAX = F._uab_real_softmax

def _apply_uab_bias(scores: torch.Tensor, lv: float) -> torch.Tensor:
    \"\"\"Single-λ bias: B_ij = λ(max_k S_ik − S_ij), zero at masked positions.\"\"\"
    is_valid       = scores > _MASK_THRESHOLD
    scores_for_max = scores.masked_fill(~is_valid, float("-inf"))
    max_s          = scores_for_max.amax(dim=-1, keepdim=True)
    sc             = scores.clamp(_MASK_THRESHOLD, 1e4)
    mc             = max_s.clamp(_MASK_THRESHOLD, 1e4)
    bias           = lv * (mc - sc) * is_valid.to(scores.dtype)
    return scores + bias

def _apply_uab_bias_batch(scores: torch.Tensor,
                           lv_tensor: torch.Tensor) -> torch.Tensor:
    \"\"\"
    Batched bias: lv_tensor shape [B, 1, 1, 1] — different λ per batch element.
    scores shape: [B, H, L_q, L_k]
    \"\"\"
    is_valid       = scores > _MASK_THRESHOLD
    scores_for_max = scores.masked_fill(~is_valid, float("-inf"))
    max_s          = scores_for_max.amax(dim=-1, keepdim=True)
    sc             = scores.clamp(_MASK_THRESHOLD, 1e4)
    mc             = max_s.clamp(_MASK_THRESHOLD, 1e4)
    bias           = lv_tensor * (mc - sc) * is_valid.to(scores.dtype)
    return scores + bias

def _patched_softmax(input_tensor, dim=None, _stacklevel=3, dtype=None):
    st = _uab_state()
    is_attn = (
        st["active"]
        and input_tensor.dim() == 4
        and dim in (-1, 3)
        and input_tensor.shape[-2] > 1   # skip token-by-token decode steps
    )
    if is_attn:
        lvs = st.get("lambda_vals")
        if lvs is not None:
            # ── Batched mode: different λ per batch element ─────────────────
            B = input_tensor.shape[0]
            lv_t = torch.tensor(lvs[:B], dtype=input_tensor.dtype,
                                 device=input_tensor.device).view(B, 1, 1, 1)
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
                        result.detach().float().mean(dim=(1, 2)).cpu())
                else:
                    st["layer_attentions"].append(
                        result.detach().float().mean(dim=(0, 1, 2)).cpu())
        return result
    return _ORIGINAL_SOFTMAX(input_tensor, dim=dim, dtype=dtype)

# Install the patch ONCE — activation is per-thread via _tls
torch.nn.functional.softmax = _patched_softmax  # type: ignore

@contextmanager
def apply_uab(lambda_val: float = 0.0, capture_attentions: bool = False,
              layer_subsample: int = 4):
    \"\"\"Single-λ context manager (vanilla or UAB).\"\"\"
    st = _uab_state()
    st.update({"active": True, "lambda_val": lambda_val, "lambda_vals": None,
               "capturing": capture_attentions, "layer_attentions": [],
               "layer_attentions_batch": [], "_lc": 0, "_sub": layer_subsample})
    try:
        yield st
    finally:
        st["active"] = False; st["capturing"] = False

@contextmanager
def apply_uab_batch(lambda_vals: list, capture_attentions: bool = False,
                    layer_subsample: int = 4):
    \"\"\"
    Multi-λ context manager.
    Caller must repeat input_ids len(lambda_vals) times before model.generate().
    lambda_vals[i] is applied to batch element i (broadcasting [B,1,1,1]).
    \"\"\"
    st = _uab_state()
    st.update({"active": True, "lambda_vals": list(lambda_vals), "lambda_val": 0.0,
               "capturing": capture_attentions, "layer_attentions": [],
               "layer_attentions_batch": [], "_lc": 0, "_sub": layer_subsample})
    try:
        yield st
    finally:
        st["active"] = False; st["lambda_vals"] = None; st["capturing"] = False

print("✅  UAB softmax patch installed (single-λ + batched-λ, layer sub-sampling).")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 8  METRICS
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("## 8 · Metrics"))
cells.append(code("""\
# @title 📊 Metrics: EM, F1, Gini Flatness
def normalise(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\\b(a|an|the)\\b", " ", text)
    text = re.sub(r"[^a-z0-9 ]", "", text)
    return " ".join(text.split())

# Common prefixes LLMs add before the actual answer
_ANSWER_PREFIXES = (
    "answer:", "the answer is", "the code is", "the secret code is",
    "the password is", "the key is", "secret code:", "code:",
    "according to the context,", "based on the context,",
    "based on the passage,", "the answer to your question is",
)

def _extract_answer(text: str) -> str:
    \"\"\"
    Strip LLM preamble and take only the core answer.
    1) Take the first non-empty line (drops chain-of-thought continuations).
    2) Remove common answer-introduction prefixes.
    3) Strip trailing punctuation.
    \"\"\"
    for line in text.splitlines():
        line = line.strip()
        if line:
            text = line
            break
    low = text.lower()
    for prefix in _ANSWER_PREFIXES:
        if low.startswith(prefix):
            text = text[len(prefix):].strip()
            break
    return text.rstrip(".,;:")

def exact_match(pred: str, gold: str) -> float:
    \"\"\"Strict EM (kept for backward compat / analysis cells).\"\"\"
    return float(normalise(pred) == normalise(gold))

def score_accuracy(pred: str, gold: str) -> float:
    \"\"\"
    Lenient accuracy used for all task scoring:
      1. Exact match on extracted first answer  (handles 'Answer: X\\n...' format)
      2. Substring containment of gold in full prediction  (handles longer responses)
      3. Unordered token-set equality on extracted answer  (handles date reordering,
         e.g. 'December 14, 1972' vs '14 December 1972')
    Fixes the F1>0 / EM=0 case where the model answers correctly but with
    extra formatting.
    \"\"\"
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
    \"\"\"Token-level F1 on extracted answer.\"\"\"
    p_toks = normalise(_extract_answer(pred)).split()
    g_toks = normalise(gold).split()
    if not p_toks or not g_toks:
        return float(p_toks == g_toks)
    common = Counter(p_toks) & Counter(g_toks)
    nc = sum(common.values())
    if nc == 0: return 0.0
    prec = nc / len(p_toks);  rec = nc / len(g_toks)
    return 2 * prec * rec / (prec + rec)

def gini_flatness(dist: torch.Tensor) -> float:
    \"\"\"1 − Gini coefficient:  1 = perfectly uniform,  0 = fully concentrated.\"\"\"
    d = dist.float().clamp(min=0)
    total = d.sum()
    if total == 0: return float("nan")
    d = d / total
    n = d.shape[0]
    d_s, _ = d.sort()
    idx = torch.arange(1, n + 1, dtype=torch.float32)
    gini = (2.0 * (idx * d_s).sum() / (n * d_s.sum()) - (n + 1) / n)
    return float((1.0 - gini.clamp(0, 1)).item())

def attention_flatness(layer_attentions: list) -> float:
    if not layer_attentions: return float("nan")
    avg = torch.stack(layer_attentions).mean(0)
    return gini_flatness(avg)

print("✅  Metrics defined (score_accuracy = lenient EM + substring fallback).")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 9  CONTEXT BUILDERS
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("## 9 · Context Builders"))
cells.append(code("""\
# @title 🏗️ Context Builders
def _random_code(n=5) -> str:
    return "".join(random.choices(string.ascii_uppercase + string.digits, k=n))

def _filler_pool(tokenizer, min_tokens=40_000) -> List[int]:
    \"\"\"Pre-tokenised pool of filler text. Cached as a module-level variable.\"\"\"
    shuffled = list(PAUL_GRAHAM_PARAGRAPHS)  # copy — don't mutate global
    random.shuffle(shuffled)
    full = " ".join(shuffled * 100)
    ids  = tokenizer.encode(full, add_special_tokens=False)
    while len(ids) < min_tokens: ids = ids + ids
    return ids

def build_nih_context(tokenizer, needle_text, position, target_len,
                      filler_pool, question_text) -> Tuple[torch.Tensor, int]:
    \"\"\"Token-level NIH context. Needle placed at `position` ∈ [0,1].\"\"\"
    bos  = tokenizer.bos_token_id or tokenizer.eos_token_id
    pad  = tokenizer.pad_token_id  or tokenizer.eos_token_id
    n_ids = tokenizer.encode("\\n\\n" + needle_text + "\\n\\n", add_special_tokens=False)
    q_ids = tokenizer.encode(f"\\n\\nQuestion: {question_text}\\nAnswer:",
                              add_special_tokens=False)
    budget     = max(target_len - 1 - len(n_ids) - len(q_ids), 64)
    insert_at  = min(int(position * budget), budget - 1)
    pool       = filler_pool
    while len(pool) < budget + 1024: pool = pool + filler_pool
    before = pool[:insert_at]
    after  = pool[insert_at: budget]
    ids    = [bos] + before + n_ids + after + q_ids
    if len(ids) < target_len:
        ids += [pad] * (target_len - len(ids))
    else:
        ids = ids[:target_len]
    return torch.tensor([ids], dtype=torch.long), 1 + len(before)

def build_nq_rag_context(tokenizer, question, documents, max_tokens=4096):
    \"\"\"RAG prompt: numbered documents + question.\"\"\"
    doc_budget = (max_tokens - 128) // max(len(documents), 1)
    parts = []
    for i, doc in enumerate(documents, 1):
        d_ids = tokenizer.encode(doc, add_special_tokens=False)[:doc_budget]
        parts.append(f"Document [{i}]: " + tokenizer.decode(d_ids, skip_special_tokens=True))
    prompt  = "\\n\\n".join(parts) + f"\\n\\nQuestion: {question}\\nAnswer:"
    return tokenizer.encode(prompt, return_tensors="pt")[:, :max_tokens]

def build_multi_needle_context(tokenizer, needles, target_len, filler_pool, question):
    \"\"\"needles: [(label, code, position), …]\"\"\"
    bos  = tokenizer.bos_token_id or tokenizer.eos_token_id
    pad  = tokenizer.pad_token_id  or tokenizer.eos_token_id
    q_ids   = tokenizer.encode(f"\\n\\nQuestion: {question}\\nAnswer:",
                                add_special_tokens=False)
    n_id_ls = []
    for label, code, _ in needles:
        t = random.choice(MULTI_NEEDLE_TEMPLATES).format(label=label, code=code)
        n_id_ls.append(tokenizer.encode("\\n\\n" + t + "\\n\\n", add_special_tokens=False))

    total_n = sum(len(x) for x in n_id_ls)
    budget  = max(target_len - 1 - total_n - len(q_ids), 64)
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
    if len(ids) < target_len: ids += [pad] * (target_len - len(ids))
    else: ids = ids[:target_len]
    return torch.tensor([ids], dtype=torch.long)

print("✅  Context builders defined.")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 10  DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("## 10 · NQ-RAG Data Loading"))
cells.append(code("""\
# @title 📥 NQ-RAG Data (HuggingFace datasets or synthetic fallback)
def _synthetic_nq(n=200, num_docs=20):
    topics = [
        ("What year was the Eiffel Tower completed?", "1889",
         "The Eiffel Tower was completed in 1889 and stands 330 metres tall."),
        ("Who wrote the play Hamlet?", "William Shakespeare",
         "Hamlet is a tragedy written by William Shakespeare around 1600."),
        ("What is the chemical formula for water?", "H2O",
         "Water has the chemical formula H2O, two hydrogen atoms and one oxygen."),
        ("In what year did World War II end?", "1945",
         "World War II ended in 1945 with Germany's surrender in May."),
        ("What is the speed of light in metres per second?", "299792458",
         "The speed of light in a vacuum is 299792458 metres per second."),
    ]
    out = []
    for i in range(n):
        q, a, gold = topics[i % len(topics)]
        dist = [PAUL_GRAHAM_PARAGRAPHS[j % len(PAUL_GRAHAM_PARAGRAPHS)]
                for j in range(num_docs - 1)]
        out.append({"question": q, "answer": a, "gold_doc": gold, "distractors": dist})
    return out

def load_nq_rag_data(config: ExperimentConfig) -> List[dict]:
    path = Path(config.nq_data_path)
    if path.exists():
        print(f"Loading NQ-RAG from {path}")
        with open(path) as f:
            return [json.loads(l) for l in f if l.strip()][:config.nq_max_samples]

    try:
        from datasets import load_dataset
        print("Downloading NQ-open from HuggingFace …")
        nq   = load_dataset("nq_open", split="validation", streaming=True)
        # wikimedia/wikipedia is the Parquet version — no trust_remote_code needed
        wiki = load_dataset("wikimedia/wikipedia", "20231101.en", split="train",
                             streaming=True)
        wiki_it, wiki_pool, examples = iter(wiki), [], []
        for row in nq:
            if len(examples) >= config.nq_max_samples: break
            q, ans = row["question"], row["answer"]
            if not ans: continue
            gold = f"According to reference sources, {q.rstrip('?')} is {ans[0]}."
            while len(wiki_pool) < config.nq_num_docs - 1:
                try: wiki_pool.append(next(wiki_it)["text"][:500])
                except StopIteration: break
            dist = random.sample(wiki_pool, min(config.nq_num_docs - 1, len(wiki_pool)))
            examples.append({"question": q, "answer": ans[0], "gold_doc": gold,
                              "distractors": dist})
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for ex in examples: f.write(json.dumps(ex) + "\\n")
        print(f"Cached {len(examples)} examples to {path}")
        return examples
    except Exception as e:
        print(f"⚠️  Could not load HuggingFace NQ ({e}). Using synthetic fallback.")
        return _synthetic_nq(config.nq_max_samples, config.nq_num_docs)

print("✅  NQ-RAG data loader defined.")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 11  RESULTS MANAGER
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("## 11 · Results Manager"))
cells.append(code("""\
# @title 💾 Results Manager (streaming JSONL + resume)
@dataclass
class TrialResult:
    model: str;             task: str
    context_length: int;    needle_position: float
    lambda_val: float;      trial_id: int
    accuracy: float;        f1: float
    attention_flatness: float
    latency_ms: float;      memory_mb: float
    timestamp: str

class ResultsManager:
    \"\"\"Append-only JSONL writer.  Reads existing file on init for resume support.\"\"\"
    def __init__(self, path: str):
        self.path = Path(path)
        self._done: Set[Tuple] = set()
        self._file = None
        self._load()

    def _load(self):
        if not self.path.exists(): return
        with open(self.path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    self._done.add((r["model"], r["task"], r["context_length"],
                                    round(r["needle_position"], 4),
                                    round(r["lambda_val"], 4), r["trial_id"]))
                except: pass
        print(f"  Resume: {len(self._done)} completed trials found in {self.path.name}")

    def is_done(self, model, task, ctx, pos, lv, tid):
        return (model, task, ctx, round(pos, 4), round(lv, 4), tid) in self._done

    def open(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "a", buffering=1)

    def write(self, r: TrialResult):
        self._file.write(json.dumps(asdict(r)) + "\\n")
        self._file.flush()
        # Update in-memory set so is_done() works within the same session
        self._done.add((r.model, r.task, r.context_length,
                        round(r.needle_position, 4),
                        round(r.lambda_val, 4), r.trial_id))

    def close(self):
        if self._file: self._file.close(); self._file = None

    def __enter__(self):  self.open();  return self
    def __exit__(self, *_): self.close()

print("✅  ResultsManager defined.")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 12  MODEL LOADING
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("## 12 · Model Loading"))
cells.append(code("""\
# @title 🤖 Model Loading & Inference Helpers
_DTYPE_MAP = {"bfloat16": torch.bfloat16, "float16": torch.float16,
              "float32": torch.float32}

class GatedRepoError(Exception):
    \"\"\"Raised when a HuggingFace model requires licence acceptance.\"\"\"

def load_model(model_name: str, config: ExperimentConfig):
    \"\"\"
    Load model + tokenizer with eager attention (required for the softmax hook).
    If config.use_4bit=True, loads in 4-bit via BitsAndBytes — recommended for T4.
    Raises GatedRepoError with clear instructions if the repo is access-restricted.
    \"\"\"
    dtype = _DTYPE_MAP.get(config.dtype, torch.bfloat16)
    print(f"\\n⏳ Loading {model_name} …")

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    except OSError as e:
        if "gated repo" in str(e).lower() or "403" in str(e):
            raise GatedRepoError(model_name) from e
        raise

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs = dict(
        torch_dtype         = dtype,
        device_map          = config.device_map,
        attn_implementation = config.attn_implementation,  # "eager" — required!
    )

    if config.use_4bit:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit              = True,
            bnb_4bit_compute_dtype    = dtype,
            bnb_4bit_use_double_quant = True,
            bnb_4bit_quant_type       = "nf4",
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
        model.config.sliding_window = None   # disable for Qwen

    params_b = sum(p.numel() for p in model.parameters()) / 1e9
    print(f"  ✅ Loaded  {params_b:.2f}B params | "
          f"dtype={config.dtype} | 4-bit={config.use_4bit}")
    return model, tokenizer

def _decode_new(tokenizer, input_ids, output_ids):
    return tokenizer.decode(output_ids[0, input_ids.shape[1]:],
                             skip_special_tokens=True).strip()

def safe_generate(model, tokenizer, input_ids, max_new_tokens, do_sample=False):
    \"\"\"Generate with OOM retry (truncates context by 20% each attempt).\"\"\"
    ids    = input_ids.to(model.device)
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    while ids.shape[1] >= 64:
        try:
            if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                out = model.generate(ids, max_new_tokens=max_new_tokens,
                                     do_sample=do_sample, pad_token_id=pad_id)
            mem = (torch.cuda.max_memory_allocated() / 1024**2
                   if torch.cuda.is_available() else 0.0)
            return out, mem
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            new_len = int(ids.shape[1] * 0.8)
            print(f"  ⚠️  OOM → truncating {ids.shape[1]} → {new_len}")
            ids = ids[:, :new_len]
    return None, 0.0

def measure_latency(model, tokenizer, input_ids, max_new_tokens, n_runs=10):
    ids    = input_ids.to(model.device)
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    with torch.no_grad():    # warmup
        model.generate(ids, max_new_tokens=max_new_tokens,
                        do_sample=False, pad_token_id=pad_id)
    times = []
    for _ in range(n_runs):
        if torch.cuda.is_available(): torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            model.generate(ids, max_new_tokens=max_new_tokens,
                            do_sample=False, pad_token_id=pad_id)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(times))

def _fmt_eta(seconds: float) -> str:
    \"\"\"Format seconds → 'Xh Ym Zs' string (used by progress bars).\"\"\"
    seconds = max(0, int(seconds))
    h, r = divmod(seconds, 3600)
    m, s = divmod(r, 60)
    return (f"{h}h " if h else "") + (f"{m}m " if m else "") + f"{s}s"

def _batched_generate(model, tokenizer, input_ids, lambdas: list,
                      max_tokens: int, do_sample: bool = False,
                      layer_subsample: int = 4):
    \"\"\"
    Run all lambdas in ONE batched forward pass (prefill) and return per-lambda
    (pred, memory_mb, attention_flatness).  Falls back to chunk_sz=2 then 1 on OOM.

    input_ids : [1, L]  — single-element batch (will be repeated inside)
    lambdas   : list of effective λ values (≥ 0.0)
    \"\"\"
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
                chunk_lvs = lambdas[i: i + chunk_sz]
                ids = input_ids.repeat(len(chunk_lvs), 1).to(model.device)
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                with apply_uab_batch(chunk_lvs, capture_attentions=True,
                                     layer_subsample=layer_subsample) as st:
                    with torch.no_grad():
                        out = model.generate(ids, max_new_tokens=max_tokens,
                                             do_sample=do_sample, pad_token_id=pad_id)
                mem = (torch.cuda.max_memory_allocated() / 1024**2
                       if torch.cuda.is_available() else 0.0)
                # Per-element flatness from per-batch captures
                batch_attns = st.get("layer_attentions_batch", [])
                for j in range(len(chunk_lvs)):
                    pred = tokenizer.decode(out[j, L:],
                                            skip_special_tokens=True).strip()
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

print("✅  Model helpers defined (incl. _batched_generate).")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 13  TASK 1 — NIH
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("## 13 · Task 1 — Needle-in-Haystack"))
cells.append(code("""\
# @title 🪡 Task 1: Needle-in-Haystack  (batched λ)
# Optimisations vs. naïve nested loop:
#  1. Context built ONCE per (ctx_len, position, tid) — reused across all λ
#  2. ALL non-reorder λ values run in ONE batched forward pass per position
#  3. context_reorder: 1 forward pass per (ctx_len, tid) → cached across positions
#  4. max_new_tokens = nih_max_new_tokens (default 16) — answer is 5 chars
#  5. Attention layer sub-sampling: every 4th layer

def run_needle_task(model, tokenizer, config, results, model_name, pool):
    MAX_TOK     = getattr(config, "nih_max_new_tokens", 16)
    SUB         = getattr(config, "attn_layer_subsample", 4)
    Q           = "What is the secret code?"
    non_ro_lvs  = [lv for lv in config.lambdas if lv != -2.0]
    has_reorder = -2.0 in config.lambdas

    total_pbar = (len(config.nih_context_lengths) * len(config.nih_positions)
                  * len(config.lambdas) * config.nih_trials)

    _t0 = time.perf_counter()
    _n  = 0   # batched forward-pass calls (for ETA)

    with tqdm(total=total_pbar, desc=f"NIH · {model_name.split('/')[-1]}",
              unit="trial", dynamic_ncols=True) as pbar:
        for ctx_len in config.nih_context_lengths:
            # ── context_reorder cache per trial: tid → (acc, f1, flat, lat, mem)
            _ro_cache: dict = {}

            for tid in range(config.nih_trials):
                seed_everything(config.seed + tid)
                code_str = _random_code()
                needle   = random.choice(NEEDLE_TEMPLATES).format(code=code_str)

                # ── Pre-compute context_reorder ONCE per (ctx_len, tid) ───────
                if has_reorder and tid not in _ro_cache:
                    if not results.is_done(model_name,"needle",ctx_len,0.0,-2.0,tid):
                        try:
                            r_ids, _ = build_nih_context(
                                tokenizer, needle, 0.0, ctx_len, pool, Q)
                            t0 = time.perf_counter()
                            # Single vanilla forward pass for reorder baseline
                            res_ro = _batched_generate(
                                model, tokenizer, r_ids, [0.0], MAX_TOK,
                                config.do_sample, SUB)
                            lat = (time.perf_counter() - t0) * 1000
                            _n += 1
                            pred_ro, mem_ro, flat_ro = res_ro[0]
                            if pred_ro is not None:
                                _ro_cache[tid] = (
                                    score_accuracy(pred_ro, code_str),
                                    token_f1(pred_ro, code_str),
                                    flat_ro, lat, mem_ro)
                            else:
                                _ro_cache[tid] = None
                        except Exception:
                            print(f"\\n  ❌ reorder ctx={ctx_len} t={tid}:\\n"
                                  f"{traceback.format_exc()}")
                            _ro_cache[tid] = None

                for position in config.nih_positions:
                    # ── Determine which non-reorder λ still need generating ────
                    lvs_todo = [lv for lv in non_ro_lvs
                                if not results.is_done(
                                    model_name,"needle",ctx_len,position,lv,tid)]
                    ro_todo  = (has_reorder and not results.is_done(
                                    model_name,"needle",ctx_len,position,-2.0,tid))

                    if not lvs_todo and not ro_todo:
                        pbar.update(len(config.lambdas))
                        continue

                    # ── Build context once for all non-reorder λ ─────────────
                    if lvs_todo:
                        try:
                            ids, _ = build_nih_context(
                                tokenizer, needle, position, ctx_len, pool, Q)
                        except Exception:
                            pbar.update(len(config.lambdas))
                            continue

                        # ONE batched forward pass for all remaining λ values
                        eff_lvs = [max(lv, 0.0) for lv in lvs_todo]
                        try:
                            t0        = time.perf_counter()
                            batch_res = _batched_generate(
                                model, tokenizer, ids, eff_lvs, MAX_TOK,
                                config.do_sample, SUB)
                            lat_total = (time.perf_counter() - t0) * 1000
                            _n += 1
                            lat_per = lat_total / max(len(eff_lvs), 1)

                            for lv, (pred, mem, flatness) in zip(lvs_todo, batch_res):
                                pbar.update(1)
                                if pred is None: continue
                                acc = score_accuracy(pred, code_str)
                                f1  = token_f1(pred, code_str)
                                results.write(TrialResult(
                                    model=model_name, task="needle",
                                    context_length=ctx_len, needle_position=position,
                                    lambda_val=lv, trial_id=tid,
                                    accuracy=acc, f1=f1,
                                    attention_flatness=flatness,
                                    latency_ms=lat_per, memory_mb=mem,
                                    timestamp=datetime.now(timezone.utc).isoformat()))
                        except Exception:
                            pbar.update(len(lvs_todo))
                            print(f"\\n  ❌ batch ctx={ctx_len} pos={position:.1f} "
                                  f"t={tid}:\\n{traceback.format_exc()}")

                    # ── Write cached context_reorder result ───────────────────
                    if ro_todo:
                        pbar.update(1)
                        cached = _ro_cache.get(tid)
                        if cached is not None:
                            acc, f1, flatness, lat, mem = cached
                            results.write(TrialResult(
                                model=model_name, task="needle",
                                context_length=ctx_len, needle_position=position,
                                lambda_val=-2.0, trial_id=tid,
                                accuracy=acc, f1=f1,
                                attention_flatness=flatness,
                                latency_ms=lat, memory_mb=mem,
                                timestamp=datetime.now(timezone.utc).isoformat()))

                    # ── Already-done lambdas still need a pbar tick ───────────
                    n_already_done = len(config.lambdas) - len(lvs_todo) - (1 if ro_todo else 0)
                    if n_already_done > 0:
                        pbar.update(n_already_done)

                    # Live ETA
                    _el   = time.perf_counter() - _t0
                    _rate = _n / max(_el, 1e-3)
                    _rem  = (total_pbar - pbar.n) / max(_rate, 1e-6)
                    pbar.set_postfix({"ctx": f"{ctx_len//1024}K",
                                      "ETA": _fmt_eta(_rem)}, refresh=False)

print("✅  Task 1 (NIH) defined — batched-λ loop.")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 14  TASK 2 — MULTI-NEEDLE
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("## 14 · Task 2 — Multi-Needle"))
cells.append(code("""\
# @title 🪡🪡🪡 Task 2: Multi-Needle (batched λ, partial credit)
def run_multi_needle_task(model, tokenizer, config, results, model_name, pool):
    n           = config.multi_needle_count
    labels      = MULTI_NEEDLE_LABELS[:n]
    base_pos    = [i / (n + 1) for i in range(1, n + 1)]
    MAX_TOK     = getattr(config, "mn_max_new_tokens", 32)
    SUB         = getattr(config, "attn_layer_subsample", 4)
    non_ro_lvs  = [lv for lv in config.lambdas if lv != -2.0]
    has_reorder = -2.0 in config.lambdas
    total       = (len(config.nih_context_lengths) * len(config.lambdas)
                   * config.nih_trials)

    with tqdm(total=total, desc=f"Multi-Needle · {model_name.split('/')[-1]}") as pbar:
        for ctx_len in config.nih_context_lengths:
            for tid in range(config.nih_trials):
                seed_everything(config.seed + tid + 10_000)
                codes    = [_random_code() for _ in labels]
                needles  = list(zip(labels, codes, base_pos))
                question = ("What are the passwords for "
                            + ", ".join(labels[:-1]) + f", and {labels[-1]}?")

                # ── Non-reorder λ: ONE batched forward pass ───────────────────
                lvs_todo = [lv for lv in non_ro_lvs
                            if not results.is_done(
                                model_name,"multi_needle",ctx_len,-1.0,lv,tid)]
                if lvs_todo:
                    try:
                        ids_normal = build_multi_needle_context(
                            tokenizer, needles, ctx_len, pool, question)
                        eff_lvs   = [max(lv, 0.0) for lv in lvs_todo]
                        t0        = time.perf_counter()
                        batch_res = _batched_generate(
                            model, tokenizer, ids_normal, eff_lvs, MAX_TOK,
                            config.do_sample, SUB)
                        lat_total = (time.perf_counter() - t0) * 1000
                        lat_per   = lat_total / max(len(eff_lvs), 1)
                        for lv, (pred, mem, flatness) in zip(lvs_todo, batch_res):
                            pbar.update(1)
                            if pred is None: continue
                            found = sum(1 for c in codes if c.lower() in pred.lower())
                            acc   = found / n
                            f1    = float(np.mean([token_f1(pred, c) for c in codes]))
                            results.write(TrialResult(
                                model=model_name, task="multi_needle",
                                context_length=ctx_len, needle_position=-1.0,
                                lambda_val=lv, trial_id=tid,
                                accuracy=acc, f1=f1,
                                attention_flatness=flatness,
                                latency_ms=lat_per, memory_mb=mem,
                                timestamp=datetime.now(timezone.utc).isoformat()))
                    except Exception:
                        pbar.update(len(lvs_todo))
                        print(f"\\n  ❌ multi-batch ctx={ctx_len} t={tid}:\\n"
                              f"{traceback.format_exc()}")

                # ── context_reorder: separate context, single vanilla pass ────
                if has_reorder and not results.is_done(
                        model_name,"multi_needle",ctx_len,-1.0,-2.0,tid):
                    try:
                        reord    = [(l, c, i * 0.03) for i,(l,c,_) in enumerate(needles)]
                        ids_ro   = build_multi_needle_context(
                            tokenizer, reord, ctx_len, pool, question)
                        t0       = time.perf_counter()
                        res_ro   = _batched_generate(
                            model, tokenizer, ids_ro, [0.0], MAX_TOK,
                            config.do_sample, SUB)
                        lat      = (time.perf_counter() - t0) * 1000
                        pred, mem, flatness = res_ro[0]
                        if pred is not None:
                            found = sum(1 for c in codes if c.lower() in pred.lower())
                            acc   = found / n
                            f1    = float(np.mean([token_f1(pred, c) for c in codes]))
                            results.write(TrialResult(
                                model=model_name, task="multi_needle",
                                context_length=ctx_len, needle_position=-1.0,
                                lambda_val=-2.0, trial_id=tid,
                                accuracy=acc, f1=f1,
                                attention_flatness=flatness,
                                latency_ms=lat, memory_mb=mem,
                                timestamp=datetime.now(timezone.utc).isoformat()))
                    except Exception:
                        print(f"\\n  ❌ multi-reorder ctx={ctx_len} t={tid}:\\n"
                              f"{traceback.format_exc()}")
                    finally:
                        pbar.update(1)

                # ── Already-done ticks ────────────────────────────────────────
                n_skip = (len(non_ro_lvs) - len(lvs_todo)) + (
                    1 if (has_reorder and results.is_done(
                        model_name,"multi_needle",ctx_len,-1.0,-2.0,tid)
                        and -2.0 in config.lambdas) else 0)
                if n_skip > 0:
                    pbar.update(n_skip)

print("✅  Task 2 (Multi-Needle) defined — batched-λ loop.")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 15  TASK 3 — NQ-RAG
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("## 15 · Task 3 — NQ-RAG"))
cells.append(code("""\
# @title 📚 Task 3: NQ-RAG (batched λ, FITM-compatible)
def run_nq_rag_task(model, tokenizer, config, results, model_name, nq_data):
    num_docs    = config.nq_num_docs
    positions   = [i / (num_docs - 1) for i in range(num_docs)]
    ctx_proxy   = 4096
    NQ_TOK      = getattr(config, "nq_max_new_tokens", 48)
    SUB         = getattr(config, "attn_layer_subsample", 4)
    non_ro_lvs  = [lv for lv in config.lambdas if lv != -2.0]
    has_reorder = -2.0 in config.lambdas
    total       = len(nq_data) * num_docs * len(config.lambdas)

    with tqdm(total=total, desc=f"NQ-RAG · {model_name.split('/')[-1]}") as pbar:
        for tid, ex in enumerate(nq_data):
            q, ans = ex["question"], ex["answer"]
            gold   = ex["gold_doc"]
            dists  = ex["distractors"][:num_docs - 1]
            while len(dists) < num_docs - 1:
                dists.append(PAUL_GRAHAM_PARAGRAPHS[len(dists) % len(PAUL_GRAHAM_PARAGRAPHS)])

            for gidx in range(num_docs):
                gpos = positions[gidx]

                # ── Non-reorder λ: batch all in ONE forward pass ──────────────
                lvs_todo = [lv for lv in non_ro_lvs
                            if not results.is_done(
                                model_name,"nq_rag",ctx_proxy,gpos,lv,tid)]
                if lvs_todo:
                    try:
                        docs_normal = list(dists)
                        docs_normal.insert(gidx, gold)
                        ids_normal  = build_nq_rag_context(tokenizer, q, docs_normal)
                        eff_lvs     = [max(lv, 0.0) for lv in lvs_todo]
                        t0          = time.perf_counter()
                        batch_res   = _batched_generate(
                            model, tokenizer, ids_normal, eff_lvs, NQ_TOK,
                            config.do_sample, SUB)
                        lat_total   = (time.perf_counter() - t0) * 1000
                        lat_per     = lat_total / max(len(eff_lvs), 1)
                        for lv, (pred, mem, flatness) in zip(lvs_todo, batch_res):
                            pbar.update(1)
                            if pred is None: continue
                            acc = score_accuracy(pred, ans)
                            f1  = token_f1(pred, ans)
                            results.write(TrialResult(
                                model=model_name, task="nq_rag",
                                context_length=ctx_proxy, needle_position=gpos,
                                lambda_val=lv, trial_id=tid,
                                accuracy=acc, f1=f1,
                                attention_flatness=flatness,
                                latency_ms=lat_per, memory_mb=mem,
                                timestamp=datetime.now(timezone.utc).isoformat()))
                    except Exception:
                        pbar.update(len(lvs_todo))
                        print(f"\\n  ❌ nq-batch q={q[:30]}… pos={gidx}:\\n"
                              f"{traceback.format_exc()}")

                # ── context_reorder: gold always first, vanilla pass ───────────
                if has_reorder and not results.is_done(
                        model_name,"nq_rag",ctx_proxy,gpos,-2.0,tid):
                    try:
                        docs_ro  = [gold] + [d for d in (list(dists[:gidx]) +
                                    list(dists[gidx:])) if d != gold]
                        ids_ro   = build_nq_rag_context(tokenizer, q, docs_ro)
                        t0       = time.perf_counter()
                        res_ro   = _batched_generate(
                            model, tokenizer, ids_ro, [0.0], NQ_TOK,
                            config.do_sample, SUB)
                        lat      = (time.perf_counter() - t0) * 1000
                        pred, mem, flatness = res_ro[0]
                        if pred is not None:
                            results.write(TrialResult(
                                model=model_name, task="nq_rag",
                                context_length=ctx_proxy, needle_position=gpos,
                                lambda_val=-2.0, trial_id=tid,
                                accuracy=score_accuracy(pred, ans),
                                f1=token_f1(pred, ans),
                                attention_flatness=flatness,
                                latency_ms=lat, memory_mb=mem,
                                timestamp=datetime.now(timezone.utc).isoformat()))
                    except Exception:
                        print(f"\\n  ❌ nq-reorder q={q[:30]}… pos={gidx}:\\n"
                              f"{traceback.format_exc()}")
                    finally:
                        pbar.update(1)

                # ── Already-done ticks ────────────────────────────────────────
                n_skip = (len(non_ro_lvs) - len(lvs_todo)) + (
                    1 if (has_reorder and results.is_done(
                        model_name,"nq_rag",ctx_proxy,gpos,-2.0,tid)
                        and -2.0 in config.lambdas) else 0)
                if n_skip > 0:
                    pbar.update(n_skip)

print("✅  Task 3 (NQ-RAG) defined — batched-λ loop.")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 16  RUN EXPERIMENTS
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("""\
## 16 · ▶ Run Experiments
Ana yürütme hücresi. Her model bir kez yüklenir, seçili tasklar çalıştırılır, VRAM serbest bırakılır.
Her trial sonrası `results.jsonl`'a yazılır — yarıda kesilse bile **resume** ile devam eder.

> **Süre tahmini** Config hücresinde gösterilir.
> Drive mount aktifse sonuçlar oturumdan bağımsız korunur.
"""))
cells.append(code("""\
# @title ▶️ Run All Experiments
import datetime as _dt

# ── Pre-load NQ data (cheap — runs even if NQ task is disabled) ───────────────
nq_data = load_nq_rag_data(cfg) if RUN_NQ_RAG else []
if RUN_NQ_RAG:
    print(f"NQ-RAG examples loaded: {len(nq_data)}")

# ── Upfront time estimate ──────────────────────────────────────────────────────
# Batched-λ: all N lambdas run in ~1 forward pass (≈ 1.3× single pass at B=5).
# _SEC = seconds per forward pass at that context length (T4 bfloat16 reference).
_SEC     = {2048: 0.6, 4096: 1.2, 8192: 2.5, 16384: 5.5, 32768: 12.0}
_non_ro  = [lv for lv in cfg.lambdas if lv != -2.0]
_has_ro  = -2.0 in cfg.lambdas
# Each (ctx, tid) needs: 1 batch pass for all non-ro lambdas + 1 reorder pass
_passes_per_trial = 1 + (1 if _has_ro else 0)   # non-ro batch + optional reorder
_est = (sum(_SEC.get(c, 2.5) * _passes_per_trial * cfg.nih_trials
            for c in cfg.nih_context_lengths)
        * len(cfg.nih_positions) * len(cfg.models))
print(f"Estimated total time (NIH only, T4, batched λ): {_fmt_eta(int(_est))}")
print(f"Start time: {_dt.datetime.now().strftime('%H:%M:%S')}")
_wall_start = time.perf_counter()

# ── Main loop ──────────────────────────────────────────────────────────────────
with ResultsManager(cfg.results_path) as results:
    for model_name in cfg.models:
        print(f"\\n{'='*60}")
        print(f"  Model: {model_name}")
        print(f"{'='*60}")

        try:
            model, tokenizer = load_model(model_name, cfg)
        except GatedRepoError as e:
            print(f"\\n{'!'*60}")
            print(f"  ACCESS DENIED: {model_name}")
            print(f"{'!'*60}")
            print("  This model requires you to accept its licence on HuggingFace.")
            print("  Steps to fix:")
            print(f"  1. Go to  https://huggingface.co/{model_name}")
            print("  2. Click  'Expand to review and access'  and accept the licence.")
            print("  3. Make sure your HF token (Section 4) belongs to that account.")
            print("  4. Re-run this cell.")
            print("\\n  Skipping this model and continuing with the next one.")
            print(f"{'!'*60}\\n")
            continue
        pool = _filler_pool(tokenizer)

        # ── Latency benchmark ──────────────────────────────────────────────────
        if RUN_LATENCY:
            print("\\n⏱️  Running latency benchmark …")
            lat_rows = []
            for ctx_len in cfg.nih_context_lengths:
                seed_everything(cfg.seed)
                c   = _random_code()
                ids, _ = build_nih_context(tokenizer,
                             f"The secret code is {c}.", 0.5,
                             ctx_len, pool, "What is the secret code?")
                for lv_label, eff_lv in [("vanilla", 0.0), ("uab_0.10", 0.10)]:
                    try:
                        with apply_uab(eff_lv):
                            lat = measure_latency(model, tokenizer, ids,
                                                  cfg.nih_max_new_tokens, cfg.latency_runs)
                        mem = (torch.cuda.max_memory_allocated() / 1024**2
                               if torch.cuda.is_available() else 0.0)
                        lat_rows.append({"model": model_name, "context_length": ctx_len,
                                         "method": lv_label, "latency_ms": lat,
                                         "memory_mb": mem})
                        print(f"  {model_name.split('/')[-1]} | ctx={ctx_len:>6} | "
                              f"{lv_label:10s} | {lat:7.1f} ms | {mem:6.0f} MB")
                    except Exception as e:
                        print(f"  ⚠️  Latency failed: {e}")
            with open(cfg.latency_path, "w") as f:
                json.dump(lat_rows, f, indent=2)
            print(f"  Saved to {cfg.latency_path}")

        if RUN_NEEDLE:
            run_needle_task(model, tokenizer, cfg, results, model_name, pool)

        if RUN_MULTI_NEEDLE:
            run_multi_needle_task(model, tokenizer, cfg, results, model_name, pool)

        if RUN_NQ_RAG:
            run_nq_rag_task(model, tokenizer, cfg, results, model_name, nq_data)

        # Free VRAM
        del model
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        elapsed = time.perf_counter() - _wall_start
        print(f"\\n✅  {model_name.split('/')[-1]} done | "
              f"elapsed so far: {_fmt_eta(elapsed)}")

_total_elapsed = time.perf_counter() - _wall_start
print(f"\\n{'='*60}")
print(f"  All experiments complete!")
print(f"  Total wall time : {_fmt_eta(_total_elapsed)}")
print(f"  Finish time     : {_dt.datetime.now().strftime('%H:%M:%S')}")
print(f"  Results         : {cfg.results_path}")
print(f"{'='*60}")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 17  LOAD RESULTS
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("## 17–22 · Analysis & Visualisation"))
cells.append(code("""\
# @title 📂 Load Results & Summary
_VANILLA = -1.0; _REORDER = -2.0

def lambda_to_method(lv):
    if lv == _VANILLA:  return "vanilla"
    if lv == _REORDER:  return "context_reorder"
    return f"uab_{lv:.2f}"

def load_results(path=None):
    path = path or cfg.results_path
    recs = []
    with open(path) as f:
        for line in f:
            if line.strip():
                try: recs.append(json.loads(line))
                except: pass
    df = pd.DataFrame(recs)
    df["method"]      = df["lambda_val"].apply(lambda_to_method)
    df["model_short"] = df["model"].apply(lambda m: m.split("/")[-1])
    for c in ["accuracy","f1","attention_flatness","latency_ms",
              "memory_mb","needle_position","lambda_val","context_length"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def print_summary(df):
    for task in ["needle","multi_needle","nq_rag"]:
        sub = df[df["task"] == task]
        if sub.empty: continue
        print(f"\\n{'─'*50}\\nTask: {task}  ({len(sub)} trials)")
        piv = sub.groupby(["model_short","method"])["accuracy"].mean().unstack()
        print(piv.to_string(float_format=lambda x: f"{x:.3f}"))

df = load_results()
print(f"Total records loaded: {len(df):,}")
print_summary(df)
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 18  FIGURE 1
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code("""\
# @title Figure 1 — U-Shape Accuracy Curve
def _best_uab_lv(df, model, ctx):
    sub = df[(df["model"]==model)&(df["context_length"]==ctx)&(df["lambda_val"]>=0)]
    if sub.empty: return 1.0
    return sub.groupby("lambda_val")["accuracy"].mean().idxmax()

def fig1_u_shape(df, task="needle"):
    data   = df[df["task"]==task]
    if data.empty: print("No data for Figure 1."); return
    models = sorted(data["model"].unique())
    ctxs   = sorted(data["context_length"].unique())
    fig, axes = plt.subplots(len(models), len(ctxs),
                              figsize=(3.5*len(ctxs), 3*len(models)),
                              sharey=False, sharex=True, squeeze=False)
    fig.suptitle("Needle-in-Haystack Accuracy vs. Position", fontsize=13, y=1.01)

    for r, model in enumerate(models):
        for c, ctx in enumerate(ctxs):
            ax  = axes[r][c]
            sub = data[(data["model"]==model)&(data["context_length"]==ctx)]
            blv = _best_uab_lv(df, model, ctx)
            for label, lv in [("vanilla", _VANILLA),
                               (f"uab_{blv:.2f}", blv),
                               ("context_reorder", _REORDER)]:
                m = sub[sub["lambda_val"]==lv]
                if m.empty: continue
                g = m.groupby("needle_position")["accuracy"].agg(["mean","sem"]).sort_index()
                color = PALETTE.get(label, "#999")
                ax.plot(g.index, g["mean"], label=label, color=color,
                        marker="o", ms=3, lw=1.6)
                ax.fill_between(g.index, g["mean"]-g["sem"], g["mean"]+g["sem"],
                                alpha=0.15, color=color)
            ax.set_title(f"{model.split('/')[-1]}\\n{ctx//1024}K", fontsize=8)
            ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.05)
            ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
            ax.xaxis.set_major_locator(mticker.MultipleLocator(0.2))
            if c == 0:         ax.set_ylabel("Accuracy")
            if r == len(models)-1: ax.set_xlabel("Needle position")

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    out = f"{cfg.figures_dir}/figure1_u_shape.pdf"
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.show()
    print(f"Saved → {out}")

fig1_u_shape(df, task="needle")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 19  FIGURE 2
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code("""\
# @title Figure 2 — λ Ablation Heatmap
def fig2_lambda_heatmap(df, task="needle"):
    data = df[(df["task"]==task)&(df["lambda_val"]>=0)]
    if data.empty: print("No UAB data for Figure 2."); return
    models = sorted(data["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(5*len(models), 4), squeeze=False)
    fig.suptitle("UAB λ Ablation: Accuracy Gain over Vanilla", fontsize=12)

    for ci, model in enumerate(models):
        ax    = axes[0][ci]
        msub  = data[data["model"]==model]
        van   = (df[(df["task"]==task)&(df["model"]==model)&(df["lambda_val"]==_VANILLA)]
                 .groupby("context_length")["accuracy"].mean().to_dict())
        ctxs  = sorted(msub["context_length"].unique())
        lvs   = sorted(msub["lambda_val"].unique())
        mat   = np.full((len(ctxs), len(lvs)), np.nan)
        for i, ctx in enumerate(ctxs):
            for j, lv in enumerate(lvs):
                s = msub[(msub["context_length"]==ctx)&(msub["lambda_val"]==lv)]
                if not s.empty and ctx in van:
                    mat[i,j] = s["accuracy"].mean() - van[ctx]
        sns.heatmap(mat, ax=ax,
                    xticklabels=[f"{v:.2f}" for v in lvs],
                    yticklabels=[f"{c//1024}K" for c in ctxs],
                    cmap="RdYlGn", center=0, vmin=-0.10, vmax=0.25,
                    annot=True, fmt=".2f", linewidths=0.3,
                    cbar_kws={"label": "Accuracy gain"})
        ax.set_title(model.split("/")[-1], fontsize=9)
        ax.set_xlabel("λ"); ax.set_ylabel("Context length")

    fig.tight_layout()
    out = f"{cfg.figures_dir}/figure2_lambda_heatmap.pdf"
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.show()
    print(f"Saved → {out}")

fig2_lambda_heatmap(df, task="needle")
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 20  FIGURE 3
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code("""\
# @title Figure 3 — Attention Flatness (1 − Gini)
def fig3_flatness(df):
    models = sorted(df["model"].unique())
    ctxs   = sorted(df["context_length"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(5.5*len(models), 4), squeeze=False)
    fig.suptitle("Attention Flatness: Vanilla vs UAB (λ=0.10)", fontsize=12)
    bw = 0.35; x = np.arange(len(ctxs))

    for ci, model in enumerate(models):
        ax = axes[0][ci]
        for off, (method, lv) in enumerate([("vanilla", _VANILLA), ("uab_0.10", 0.10)]):
            sub = df[(df["model"]==model)&(df["lambda_val"]==lv)]
            means, errs = [], []
            for ctx in ctxs:
                vals = sub[sub["context_length"]==ctx]["attention_flatness"].dropna()
                means.append(vals.mean() if len(vals) else np.nan)
                errs.append(vals.sem()   if len(vals) else 0.0)
            ax.bar(x + off*bw, means, bw, label=method,
                   color=PALETTE.get(method, "#888"), alpha=0.85,
                   yerr=errs, capsize=3)
        ax.set_xticks(x + bw/2)
        ax.set_xticklabels([f"{c//1024}K" for c in ctxs], fontsize=8)
        ax.set_title(model.split("/")[-1], fontsize=9)
        if ci == 0: ax.set_ylabel("1 − Gini  (↑ more uniform)")
        ax.set_ylim(0, 1.1)
        ax.axhline(1.0, ls="--", color="gray", lw=0.7, label="Perfect uniform")
        ax.legend(fontsize=8)

    fig.tight_layout()
    out = f"{cfg.figures_dir}/figure3_attention_flatness.pdf"
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.show()
    print(f"Saved → {out}")

fig3_flatness(df)
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 21  FIGURE 4
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code("""\
# @title Figure 4 — Latency Overhead
import os as _os
def fig4_latency(lat_path=None):
    lat_path = lat_path or cfg.latency_path
    if not _os.path.exists(lat_path):
        print(f"⚠️  {lat_path} not found — run the latency benchmark first."); return
    with open(lat_path) as f:
        lat_data = json.load(f)
    dl = pd.DataFrame(lat_data)
    if dl.empty: return

    models = sorted(dl["model"].unique())
    ctxs   = sorted(dl["context_length"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(5.5*len(models), 4), squeeze=False)
    fig.suptitle("Inference Latency: Vanilla vs. UAB (λ=0.10)", fontsize=12)
    bh = 0.35; y = np.arange(len(ctxs))

    for ci, model in enumerate(models):
        ax   = axes[0][ci]
        msub = dl[dl["model"]==model]
        for off, method in enumerate(["vanilla", "uab_0.10"]):
            vals = [msub[(msub["context_length"]==c)&(msub["method"]==method)]
                    ["latency_ms"].mean() for c in ctxs]
            ax.barh(y + off*bh, vals, bh, label=method,
                    color=PALETTE.get(method, "#888"), alpha=0.85)
        ax.set_title(model.split("/")[-1], fontsize=9)
        ax.set_yticks(y + bh/2)
        ax.set_yticklabels([f"{c//1024}K tokens" for c in ctxs], fontsize=8)
        ax.set_xlabel("Latency (ms)")
        ax.legend(fontsize=8); ax.invert_yaxis()

    fig.tight_layout()
    out = f"{cfg.figures_dir}/figure4_latency.pdf"
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.show()
    print(f"Saved → {out}")

fig4_latency()
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 22  TABLE 1
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code("""\
# @title Table 1 — NQ-RAG LaTeX
_METHOD_DISPLAY = {
    "vanilla":         "Vanilla",
    "uab_0.01":        r"UAB ($\\lambda$=0.01)",
    "uab_0.03":        r"UAB ($\\lambda$=0.03)",
    "uab_0.05":        r"UAB ($\\lambda$=0.05)",
    "uab_0.08":        r"UAB ($\\lambda$=0.08)",
    "uab_0.10":        r"UAB ($\\lambda$=0.10)",
    "uab_0.15":        r"UAB ($\\lambda$=0.15)",
    "uab_0.20":        r"UAB ($\\lambda$=0.20)",
    "context_reorder": "Ctx-Reorder",
}

def table1_nq_rag(df):
    data = df[df["task"]=="nq_rag"]
    if data.empty: print("No NQ-RAG data."); return
    models  = sorted(data["model"].unique())
    # Auto-detect available methods (works across all run modes)
    methods = [m for m in ["vanilla"] + [f"uab_{lv:.2f}"
               for lv in sorted(data[data["lambda_val"]>0]["lambda_val"].unique())]
               + ["context_reorder"]
               if m in data["method"].values]
    shorts  = [m.split("/")[-1] for m in models]

    rows = []
    for method in methods:
        row = {"Method": _METHOD_DISPLAY.get(method, method)}
        for model, short in zip(models, shorts):
            sub = data[(data["method"]==method)&(data["model"]==model)]
            row[f"{short}_R1"] = sub["accuracy"].mean() if not sub.empty else float("nan")
            row[f"{short}_F1"] = sub["f1"].mean()       if not sub.empty else float("nan")
        rows.append(row)

    # Maxima for bold
    mr1 = {s: max((r[f"{s}_R1"] for r in rows if not math.isnan(r.get(f"{s}_R1",float("nan")))), default=0) for s in shorts}
    mf1 = {s: max((r[f"{s}_F1"] for r in rows if not math.isnan(r.get(f"{s}_F1",float("nan")))), default=0) for s in shorts}

    def fc(v, mx):
        if math.isnan(v): return "—"
        s = f"{v:.3f}"
        return f"\\\\textbf{{{s}}}" if abs(v-mx)<1e-4 else s

    hdr_top = " & ".join(f"\\\\multicolumn{{2}}{{c}}{{{s}}}" for s in shorts)
    hdr_sub = " & ".join(["Recall@1 & F1"] * len(shorts))
    col_spec = "l" + "cc" * len(shorts)
    lines = [
        "\\\\begin{table}[ht]\\\\centering",
        "\\\\caption{NQ-RAG evaluation. Best per column in \\\\textbf{bold}.}",
        "\\\\label{tab:nq_rag}",
        f"\\\\begin{{tabular}}{{{col_spec}}}",
        "\\\\toprule",
        f"Method & {hdr_top} \\\\\\\\",
        f" & {hdr_sub} \\\\\\\\",
        "\\\\midrule",
    ]
    for row in rows:
        cells_row = [row["Method"]]
        for s in shorts:
            cells_row += [fc(row.get(f"{s}_R1", float("nan")), mr1[s]),
                           fc(row.get(f"{s}_F1", float("nan")), mf1[s])]
        lines.append(" & ".join(cells_row) + " \\\\\\\\")
    lines += ["\\\\bottomrule","\\\\end{tabular}","\\\\end{table}"]

    tex = "\\n".join(lines)
    out = f"{cfg.tables_dir}/table1_nq_rag.tex"
    with open(out,"w") as f: f.write(tex)
    print(tex)
    print(f"\\nSaved → {out}")

table1_nq_rag(df)
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 23  TABLE 2
# ─────────────────────────────────────────────────────────────────────────────
cells.append(code("""\
# @title Table 2 — Best-λ Ablation LaTeX
def table2_lambda_ablation(df):
    data = df[(df["task"]=="needle")&(df["lambda_val"]>=0)]
    if data.empty: print("No NIH data."); return
    models = sorted(data["model"].unique())
    ctxs   = sorted(data["context_length"].unique())
    col_spec = "l" + "c"*len(ctxs)
    ctx_hdrs = " & ".join(f"{c//1024}K" for c in ctxs)
    lines = [
        "\\\\begin{table}[ht]\\\\centering",
        "\\\\caption{Best UAB $\\\\lambda$ per model and context length (NIH task). "
        "$\\\\pm$~std.~err.}",
        "\\\\label{tab:lambda_abl}",
        f"\\\\begin{{tabular}}{{{col_spec}}}",
        "\\\\toprule",
        f"Model & {ctx_hdrs} \\\\\\\\",
        "\\\\midrule",
    ]
    for model in models:
        row = [model.split("/")[-1]]
        for ctx in ctxs:
            sub = data[(data["model"]==model)&(data["context_length"]==ctx)]
            if sub.empty: row.append("—"); continue
            agg = sub.groupby("lambda_val")["accuracy"].agg(["mean","sem"])
            blv = agg["mean"].idxmax()
            m, s = agg.loc[blv,"mean"], agg.loc[blv,"sem"]
            row.append(f"${m:.2f}{{\\\\pm{s:.2f}}}$ ($\\\\lambda$={blv:.2f})")
        lines.append(" & ".join(row) + " \\\\\\\\")

    # Vanilla row
    van = df[(df["task"]=="needle")&(df["lambda_val"]==_VANILLA)]
    row = ["Vanilla (no UAB)"]
    for ctx in ctxs:
        sub = van[van["context_length"]==ctx]
        if sub.empty: row.append("—"); continue
        m, s = sub["accuracy"].mean(), sub["accuracy"].sem()
        row.append(f"${m:.2f}{{\\\\pm{s:.2f}}}$ (—)")
    lines.append(" & ".join(row) + " \\\\\\\\")

    lines += ["\\\\bottomrule","\\\\end{tabular}","\\\\end{table}"]
    tex = "\\n".join(lines)
    out = f"{cfg.tables_dir}/table2_lambda_ablation.tex"
    with open(out,"w") as f: f.write(tex)
    print(tex)
    print(f"\\nSaved → {out}")

table2_lambda_ablation(df)
"""))

# ─────────────────────────────────────────────────────────────────────────────
# 24  EXPORT
# ─────────────────────────────────────────────────────────────────────────────
cells.append(md("## 23 · Export & Download"))
cells.append(code("""\
# @title 📦 Download Results
import shutil, os

# Create a zip of everything in SAVE_DIR
zip_path = "/content/uab_results_export"
shutil.make_archive(zip_path, "zip", SAVE_DIR)
print(f"Archive created: {zip_path}.zip")

try:
    from google.colab import files
    files.download(f"{zip_path}.zip")
    print("✅  Download started.")
except Exception:
    print(f"Manual download: open the file browser and fetch {zip_path}.zip")
""", form=True))

cells.append(md("""\
---
*Generated by the UAB Experimental Framework.*
*Paper: "Uniform Attention Bias: Training-Free Elimination of Lost-in-the-Middle Positional Bias"*
"""))

# ══════════════════════════════════════════════════════════════════════════════
#  ASSEMBLE NOTEBOOK
# ══════════════════════════════════════════════════════════════════════════════
notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.10.12",
        },
        "colab": {
            "provenance": [],
            "gpuType": "T4",
            "toc_visible": True,
            "collapsed_sections": [],
        },
        "accelerator": "GPU",
    },
    "cells": cells,
}

with open("UAB_Experiments.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

print(f"✅  UAB_Experiments.ipynb written  ({len(cells)} cells)")
