#!/usr/bin/env bash
# run_experiments.sh — Sequential experiment runner with per-task checkpointing.
# Synced with generate_notebook.py — keep both in lockstep.
#
# Each task x model combination has its own results shard, then merged at the end.
# Re-run at any point; already-completed trials are skipped via --resume.
# Lambda range: 0.01-0.20 (effective UAB range; 0.50+ destroys model output).
#
# Usage:
#   bash run_experiments.sh                   # full run
#   bash run_experiments.sh needle            # single task
#   bash run_experiments.sh needle llama      # single task + single model
#   SKIP_LATENCY=1 bash run_experiments.sh    # skip latency benchmark
#
# Environment variables:
#   RESULTS_DIR    — where to write output (default: ./results)
#   HF_TOKEN       — HuggingFace token if models require authentication
#   CUDA_VISIBLE_DEVICES — GPU(s) to use (default: 0)

set -euo pipefail

# ── Configuration ─────────────────────────────────────────────────────────────
RESULTS_DIR="${RESULTS_DIR:-./results}"
LOG_DIR="${RESULTS_DIR}/logs"
MERGED_RESULTS="${RESULTS_DIR}/results.jsonl"
FIGURES_DIR="${RESULTS_DIR}/figures"
TABLES_DIR="${RESULTS_DIR}/tables"

LLAMA_MODEL="meta-llama/Llama-3.1-8B-Instruct"
QWEN_MODEL="Qwen/Qwen2.5-7B-Instruct"

# Which models to run (space-separated, checked against first arg if given)
ALL_MODELS=("${LLAMA_MODEL}" "${QWEN_MODEL}")
ALL_TASKS=("needle" "multi_needle" "nq_rag")

# Filter by CLI args
TASK_FILTER="${1:-all}"
MODEL_FILTER="${2:-all}"

# ── Setup ──────────────────────────────────────────────────────────────────────
mkdir -p "${RESULTS_DIR}" "${LOG_DIR}" "${FIGURES_DIR}" "${TABLES_DIR}" data

if [[ -n "${HF_TOKEN:-}" ]]; then
    echo "[setup] Logging into HuggingFace Hub …"
    huggingface-cli login --token "${HF_TOKEN}" --add-to-git-credential 2>/dev/null || true
fi

timestamp() { date '+%Y-%m-%d %H:%M:%S'; }

run_task() {
    local model="$1"
    local task="$2"
    local short_model
    short_model=$(echo "${model}" | sed 's|.*/||' | tr '[:upper:]' '[:lower:]' | tr '-' '_')
    local shard="${RESULTS_DIR}/${short_model}_${task}.jsonl"
    local log="${LOG_DIR}/${short_model}_${task}.log"

    echo ""
    echo "════════════════════════════════════════════════════════════"
    echo "  $(timestamp) | Task: ${task} | Model: ${model}"
    echo "════════════════════════════════════════════════════════════"

    python experiment.py \
        --task     "${task}"   \
        --model    "${model}"  \
        --results  "${shard}"  \
        --resume               \
        2>&1 | tee "${log}"

    echo "[$(timestamp)] Done: ${task} / ${model}"
}

run_latency() {
    local model="$1"
    local short_model
    short_model=$(echo "${model}" | sed 's|.*/||' | tr '[:upper:]' '[:lower:]' | tr '-' '_')
    local log="${LOG_DIR}/${short_model}_latency.log"

    echo ""
    echo "────────────────────────────────────────────────────────────"
    echo "  $(timestamp) | Latency benchmark | ${model}"
    echo "────────────────────────────────────────────────────────────"

    python experiment.py \
        --model        "${model}"           \
        --results      "${RESULTS_DIR}/latency_tmp.jsonl" \
        --latency_only                      \
        2>&1 | tee "${log}"

    # latency_results.json is written to the same dir as --results
    cp -f "${RESULTS_DIR}/latency_results.json" \
          "${RESULTS_DIR}/${short_model}_latency_results.json" 2>/dev/null || true
}

# ── Main Loop ──────────────────────────────────────────────────────────────────
for MODEL in "${ALL_MODELS[@]}"; do
    # Model filter
    if [[ "${MODEL_FILTER}" != "all" ]]; then
        echo "${MODEL}" | grep -qi "${MODEL_FILTER}" || continue
    fi

    # Latency benchmark
    if [[ "${SKIP_LATENCY:-0}" != "1" ]]; then
        run_latency "${MODEL}"
    fi

    # Task loop
    for TASK in "${ALL_TASKS[@]}"; do
        if [[ "${TASK_FILTER}" != "all" && "${TASK_FILTER}" != "${TASK}" ]]; then
            continue
        fi
        run_task "${MODEL}" "${TASK}"
    done
done

# ── Merge shards into single results.jsonl ────────────────────────────────────
echo ""
echo "[$(timestamp)] Merging result shards → ${MERGED_RESULTS}"
: > "${MERGED_RESULTS}"   # truncate / create
for shard in "${RESULTS_DIR}"/*_needle.jsonl \
             "${RESULTS_DIR}"/*_multi_needle.jsonl \
             "${RESULTS_DIR}"/*_nq_rag.jsonl; do
    [[ -f "${shard}" ]] && cat "${shard}" >> "${MERGED_RESULTS}"
done
wc -l "${MERGED_RESULTS}" | awk '{print "[merge] " $1 " trial records total."}'

# ── Analysis ──────────────────────────────────────────────────────────────────
echo ""
echo "[$(timestamp)] Running analysis …"

python analyze.py \
    --results  "${MERGED_RESULTS}" \
    --out      "${FIGURES_DIR}"    \
    --tables   "${TABLES_DIR}"     \
    --task     needle              \
    2>&1 | tee "${LOG_DIR}/analyze.log"

echo ""
echo "════════════════════════════════════════════════════════════"
echo "  $(timestamp) | ALL DONE"
echo "  Results  : ${MERGED_RESULTS}"
echo "  Figures  : ${FIGURES_DIR}/"
echo "  Tables   : ${TABLES_DIR}/"
echo "  Logs     : ${LOG_DIR}/"
echo "════════════════════════════════════════════════════════════"
