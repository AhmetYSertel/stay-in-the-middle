# Uniform Attention Bias (UAB)

**Training-free single-pass attention mask intervention that eliminates lost-in-the-middle positional bias in LLMs.**

## Formula

```
Attention(Q,K,V) = softmax(S + M + lambda(max_k S_ik - S_ij)) V
where S = QK^T / sqrt(d_k)
```

Applied per-head, before softmax, no weight modification. Works with any model using eager attention (Llama, Qwen, etc.).

## Key Finding

Lambda values in **[0.01, 0.20]** are the effective range. Higher values (>= 0.5) make attention too uniform and destroy model output.

| lambda | Score gap preserved | Effect |
|--------|-------------------|--------|
| 0.0 (vanilla) | 100% | Baseline -- position bias present |
| 0.05 | 95% | Gentle bias reduction |
| 0.10 | 90% | Moderate flattening |
| 0.20 | 80% | Strong -- more risks diminishing returns |

## Quick Start

### Google Colab (Recommended)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AhmetYSertel/stay-in-the-middle/blob/main/UAB_Experiments.ipynb)

Upload `UAB_Experiments.ipynb` to Colab and run. Everything is self-contained.

### Local (Standalone)

```bash
pip install -r requirements.txt

# Full run (all tasks, all models)
bash run_experiments.sh

# Single task
python experiment.py --task needle --model Qwen/Qwen2.5-7B-Instruct

# Analysis only
python analyze.py --results results.jsonl
```

## Run Modes

| Mode | Trials | Context | Lambda sweep | Time estimate |
|------|--------|---------|-------------|---------------|
| `QUICK_TEST` | 2 | 2K-4K | 0.05, 0.10 | ~2 min |
| `COLAB_MODE` | 10 | 2K-8K | 0.01-0.20 | ~8-12 min |
| `PAPER_MODE` | 50 | 2K-32K | 0.01-0.20 dense | ~1-1.5h (A100) |

## Benchmarks

Three evaluation tasks:

1. **Needle-in-Haystack (NIH)** -- Find a 5-char code buried in filler text at varying positions and context lengths
2. **Multi-Needle** -- Find 3 simultaneous codes (partial credit scoring)
3. **NQ-RAG** -- Natural Questions with 10-20 distractor documents, gold doc rotated through all positions

## Project Structure

```
.
├── UAB_Experiments.ipynb   # Self-contained Colab notebook
���── generate_notebook.py    # Notebook generator (canonical source)
├── config.py               # Standalone configuration
├── experiment.py           # Standalone experiment runner
├── analyze.py              # Figures & LaTeX tables
├── requirements.txt        # Python dependencies
└── run_experiments.sh      # Shell orchestrator
```

## How It Works

UAB monkey-patches `torch.nn.functional.softmax` with a version that:

1. Checks thread-local state to see if UAB is active
2. For 4-D attention tensors (shape `[B, H, L_q, L_k]`) during prefill (`L_q > 1`):
   - Computes `bias = lambda * (max_score - score)` per position
   - Adds bias to scores before softmax (masked positions excluded)
3. Supports **batched lambda inference** -- all lambda values in one forward pass

This requires `attn_implementation="eager"` (not flash attention).

## Metrics

- **Accuracy**: Lenient scoring with answer extraction, substring matching, and token-set reordering
- **Token F1**: Token-level overlap between prediction and gold answer
- **Attention Flatness**: 1 - Gini coefficient of mean attention distribution (1 = uniform, 0 = concentrated)

## Outputs

- `results.jsonl` -- Streaming trial results (crash-safe, resumable)
- `figures/` -- 4 publication-quality PDF figures
- `tables/` -- 2 LaTeX tables for paper submission

## Models Tested

- `meta-llama/Llama-3.1-8B-Instruct`
- `Qwen/Qwen2.5-7B-Instruct`

Both use eager attention. Gated models (Llama) require HuggingFace licence acceptance.

## Citation

```bibtex
@article{uab2025,
  title={Uniform Attention Bias: Training-Free Positional Bias Elimination in Large Language Models},
  year={2025}
}
```

## License

MIT
