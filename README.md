# Stay in the Middle

**Training-Free Mitigation of Lost-in-the-Middle via Uniform Attention Bias**

Ahmet Yigit Sertel
Independent Researcher
[ORCID: 0009-0003-4959-7004](https://orcid.org/0009-0003-4959-7004)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AhmetYSertel/stay-in-the-middle/blob/main/UAB_Experiments.ipynb)

## Abstract

Large language models exhibit a positional attention bias where tokens at the beginning and end of long sequences receive disproportionate attention while middle tokens are systematically under-attended (the *lost-in-the-middle* problem). We propose **Uniform Attention Bias (UAB)**, a training-free, single-pass, zero-data method that corrects this bias at inference time by adding a position-dependent bias to raw attention scores before softmax.

With **lambda=0.01** on Qwen2.5-7B-Instruct:
- **NIH middle-position recall**: 0.450 -> 0.652 (**+44.9%**)
- **NQ-RAG accuracy**: 0.726 -> 0.810 (**+11.6%**)
- **Multi-needle recall**: 0.278 -> 0.633 (**+127.7%**)

## Formula

```
B_ij = lambda * (max_k S_ik - S_ij) * 1[S_ij > tau]

Attention_UAB(Q,K,V) = softmax(S + M + B) V
where S = QK^T / sqrt(d_k)
```

Every score gets pulled toward the row maximum by a fraction lambda. Tokens that were already near the top barely move. Tokens that were far below -- the under-attended middle positions -- get lifted the most.

## Key Results

### Needle-in-Haystack

| Method | 2K | 4K | 8K |
|--------|-----|-----|-----|
| Vanilla | 0.447 | 0.430 | 0.600 |
| Context-Reorder | 0.600 | 0.700 | 0.700 |
| **UAB (lambda=0.01)** | **0.573** | **0.700** | **0.727** |

### Multi-Needle

| Method | 2K | 4K | 8K |
|--------|-----|-----|-----|
| Vanilla | 0.300 | 0.200 | 0.333 |
| Context-Reorder | 0.500 | 0.467 | 0.467 |
| **UAB (lambda=0.01)** | **0.633** | **0.567** | **0.700** |

### NQ-RAG (200 examples, 20 documents)

| Method | Accuracy | F1 |
|--------|----------|-----|
| Vanilla | 0.726 | 0.207 |
| Context-Reorder | 0.707 | 0.136 |
| **UAB (lambda=0.01)** | **0.810** | **0.226** |

## Lambda Sensitivity

lambda=0.01 is optimal. The effective range is [0.01, 0.20]. Values >= 0.50 cause complete generation failure.

| lambda | Score gap preserved | Effect |
|--------|-------------------|--------|
| 0.00 (vanilla) | 100% | Baseline -- position bias present |
| 0.01 | 99% | Optimal -- biggest accuracy gains |
| 0.05 | 95% | Near-optimal |
| 0.10 | 90% | Moderate, still effective |
| 0.20 | 80% | Edge of useful range |
| >= 0.50 | <= 50% | Generation failure |

## Latency

Measured at lambda=0.10 on H100 80GB:

| Context | Vanilla | UAB | Overhead |
|---------|---------|-----|----------|
| 2K | 421.7 ms | 519.5 ms | +23.2% |
| 4K | 739.5 ms | 1132.6 ms | +53.2% |
| 8K | 1938.6 ms | 3511.5 ms | +81.2% |

## Quick Start

### Google Colab (Recommended)

Upload `UAB_Experiments.ipynb` to Colab and run. Everything is self-contained.

### Local (Standalone)

```bash
pip install -r requirements.txt

# Full run (all tasks, Qwen2.5-7B)
bash run_experiments.sh

# Single task
python experiment.py --task needle --model Qwen/Qwen2.5-7B-Instruct

# Analysis only
python analyze.py --results results.jsonl
```

## Run Modes

| Mode | Trials | Context | Lambda sweep | Time estimate |
|------|--------|---------|-------------|---------------|
| `QUICK_TEST` | 2 | 2K-4K | 0.01, 0.05 | ~2 min |
| `COLAB_MODE` | 10 | 2K-8K | 0.01-0.20 | ~8-12 min |
| `PAPER_MODE` | 10 | 2K-8K | 0.01-1.00 (full ablation) | ~15-20 min |

## How It Works

UAB monkey-patches `torch.nn.functional.softmax` with a version that:

1. Checks thread-local state to see if UAB is active
2. For 4-D attention tensors (`[B, H, L_q, L_k]`) during prefill (`L_q > 1`):
   - Computes `bias = lambda * (max_score - score)` per position
   - Adds bias before softmax (masked positions excluded)
3. Supports **batched lambda inference** -- all lambda values in one forward pass

Requires `attn_implementation="eager"` (not flash attention).

## API Inaccessibility

UAB intervenes between QK^T and softmax -- inside the forward pass. This is not accessible through prompting, system instructions, or API parameters. Inference-time positional debiasing requires open-weight access. It is not achievable in API-only deployments.

## Project Structure

```
.
├── UAB_Experiments.ipynb   # Self-contained Colab notebook
├── generate_notebook.py    # Notebook generator (canonical source)
├── config.py               # Standalone configuration
├── experiment.py           # Standalone experiment runner
├── analyze.py              # Figures & LaTeX tables
├── requirements.txt        # Python dependencies
└── run_experiments.sh      # Shell orchestrator
```

## Citation

```bibtex
@article{sertel2026uab,
  title={Stay in the Middle: Training-Free Mitigation of Lost-in-the-Middle via Uniform Attention Bias},
  author={Sertel, Ahmet Yi\u{g}it},
  year={2026},
  note={Draft -- April 2026}
}
```

## Limitations

- **Model scope**: All experiments use Qwen2.5-7B-Instruct. The effective lambda range is likely model-dependent.
- **Lambda sensitivity**: Narrow effective window (0.01-0.20). An adaptive lambda derived from score variance would be cleaner.
- **Latency**: Up to +81% at 8K tokens. Kernel fusion would help but was not done here.
- **Context length**: Experiments stop at 8K tokens. Behavior at 32K+ is untested.
- **Open-weight only**: Requires access to the softmax operation inside the forward pass.

## License

MIT
