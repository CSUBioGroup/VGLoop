#!/usr/bin/env bash
set -euo pipefail

RUN_TIME="${1:-0}"
K="${2:-3}"
ABLATION="${3:-seq_kmer_motif}"

GPU="${GPU:-1}"
GRAPH_DIR="${GRAPH_DIR:-/home1/liyiting/VGNAE/tmp1/graph_data}"
LIMIT_BYTES="${LIMIT_BYTES:-1100000000000}"
MIN_FREE_BYTES="${MIN_FREE_BYTES:-80000000000}"
CHECK_INTERVAL="${CHECK_INTERVAL:-300}"
LOG_DIR="${LOG_DIR:-/home/liyiting/VGloop_CNN_Dcon/NOHUP/0713}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "$GRAPH_DIR" "$LOG_DIR"

STAMP="$(date +%Y%m%d_%H%M%S)"
TRAIN_LOG="${TRAIN_LOG:-${LOG_DIR}/pipsmk_k${K}_${RUN_TIME}_${ABLATION}_guarded_${STAMP}.log}"
MONITOR_LOG="${MONITOR_LOG:-${LOG_DIR}/disk_guard_k${K}_${RUN_TIME}_${ABLATION}_${STAMP}.log}"

log() {
    echo "[$(date '+%F %T')] $*" | tee -a "$MONITOR_LOG"
}

graph_bytes() {
    du -sb "$GRAPH_DIR" 2>/dev/null | awk '{print $1}'
}

free_bytes() {
    df -B1 --output=avail "$GRAPH_DIR" | tail -n 1 | tr -d ' '
}

stop_training() {
    local reason="$1"
    log "STOP: ${reason}"
    log "Sending TERM to training process ${TRAIN_PID}"
    kill -TERM "$TRAIN_PID" 2>/dev/null || true

    for _ in $(seq 1 30); do
        if ! kill -0 "$TRAIN_PID" 2>/dev/null; then
            log "Training process exited after TERM."
            return
        fi
        sleep 2
    done

    log "Training process still running; sending KILL to ${TRAIN_PID}"
    kill -KILL "$TRAIN_PID" 2>/dev/null || true
}

log "Starting guarded VGloop training"
log "Command: ${PYTHON_BIN} train_hpfc_raw.py ${RUN_TIME} ${K} ${ABLATION}"
log "GPU=${GPU}"
log "GRAPH_DIR=${GRAPH_DIR}"
log "LIMIT_BYTES=${LIMIT_BYTES}"
log "MIN_FREE_BYTES=${MIN_FREE_BYTES}"
log "CHECK_INTERVAL=${CHECK_INTERVAL}"
log "TRAIN_LOG=${TRAIN_LOG}"

(
    export CUDA_VISIBLE_DEVICES="$GPU"
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128}"
    exec "$PYTHON_BIN" train_hpfc_raw.py "$RUN_TIME" "$K" "$ABLATION"
) >"$TRAIN_LOG" 2>&1 &

TRAIN_PID=$!
log "Training PID=${TRAIN_PID}"

while kill -0 "$TRAIN_PID" 2>/dev/null; do
    USED="$(graph_bytes || echo 0)"
    FREE="$(free_bytes || echo 0)"
    log "graph_used_bytes=${USED}; home1_free_bytes=${FREE}"

    if [ "$USED" -ge "$LIMIT_BYTES" ]; then
        stop_training "graph directory exceeded limit: ${USED} >= ${LIMIT_BYTES}"
        break
    fi

    if [ "$FREE" -le "$MIN_FREE_BYTES" ]; then
        stop_training "filesystem free space below limit: ${FREE} <= ${MIN_FREE_BYTES}"
        break
    fi

    sleep "$CHECK_INTERVAL"
done

wait "$TRAIN_PID" || EXIT_CODE=$?
EXIT_CODE="${EXIT_CODE:-0}"
log "Guarded training finished with exit code ${EXIT_CODE}"
exit "$EXIT_CODE"
