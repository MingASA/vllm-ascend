#!/usr/bin/env bash
set -euo pipefail

# Run inside the pinned vLLM Ascend image using allocated 910C dies.
# The baseline and candidate must use the same build and differ only by source.
stage=${1:-/evidence}
model=${2:-/models/Qwen3-30B-A3B}
layout=${3:-2}
rounds=${4:-"baseline candidate candidate baseline"}
port=${PORT:-18765}
compilation_config='{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,32]}'
compilation_config=${BENCH_COMPILATION_CONFIG:-$compilation_config}
model_id=$(basename "$model" | tr '[:upper:]' '[:lower:]')
model_args=()
if [[ $model_id == qwen3.5-* ]]; then
    model_args+=(--language-model-only)
fi
results="$stage/results${BENCH_RESULT_SUFFIX:-}"
mkdir -p "$results"
if [[ -f /usr/local/Ascend/cann/set_env.sh ]]; then
    source /usr/local/Ascend/cann/set_env.sh
fi

server_pid=
stop_server() {
    if [[ -n $server_pid ]]; then
        kill -TERM -- "-$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
        server_pid=
    fi
}
trap stop_server EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
python3 -m pip show torch torch-npu vllm vllm-ascend > "$results/runtime.txt"
test -f "$model/config.json"
cp "$model/config.json" "$results/model-config.json"

index=0
for arm in $rounds; do
    index=$((index + 1))
    run="$results/$index-$arm-nz$layout"
    mkdir -p "$run"
    export PYTHONPATH="$stage/$arm${PYTHONPATH:+:$PYTHONPATH}"
    python3 -c 'import vllm, vllm_ascend; print(vllm.__file__, vllm_ascend.__file__)' > "$run/source.txt"
    setsid vllm serve "$model" --served-model-name "$model_id" \
        "${model_args[@]}" --host 127.0.0.1 --port "$port" --tensor-parallel-size "${BENCH_TP:-2}" --dtype bfloat16 \
        --max-model-len 4096 --max-num-seqs 32 --max-num-batched-tokens 2048 \
        --gpu-memory-utilization 0.83 --no-enable-prefix-caching \
        --additional-config "{\"weight_nz_mode\":$layout}" \
        --compilation-config "$compilation_config" \
        > "$run/server.log" 2>&1 &
    server_pid=$!
    for ((attempt = 0; attempt < 180; attempt++)); do
        if curl -fsS "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
            break
        fi
        kill -0 "$server_pid" || { tail -80 "$run/server.log"; exit 1; }
        sleep 3
    done
    curl -fsS "http://127.0.0.1:$port/health" >/dev/null
    for concurrency in ${BENCH_CONCURRENCY:-1 2 4 8 16 32}; do
        prompts=$((concurrency * 4))
        if ((prompts < 12)); then prompts=12; fi
        timeout --kill-after=10s 180s vllm bench serve --backend vllm --model "$model_id" --tokenizer "$model" \
            --base-url "http://127.0.0.1:$port" --dataset-name random \
            --random-input-len 512 --random-output-len 128 --random-range-ratio 0 \
            --request-rate inf --max-concurrency "$concurrency" --num-prompts "$prompts" \
            --num-warmups "$concurrency" --seed 419 --ignore-eos --temperature 0 \
            --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95 \
            --save-result --save-detailed --result-dir "$run" --result-filename "c$concurrency.json" \
            > "$run/c$concurrency.log" 2>&1 || { tail -60 "$run/c$concurrency.log"; exit 1; }
        python3 - "$run/c$concurrency.json" "$prompts" <<'PY'
import json
import sys
from pathlib import Path

result = json.loads(Path(sys.argv[1]).read_text())
expected = int(sys.argv[2])
if result["completed"] != expected or result["total_output_tokens"] != 128 * expected:
    raise SystemExit(f"{sys.argv[1]} did not return 128 tokens for all {expected} requests")
PY
    done
    PYTHONPATH=${PYTHONPATH#"$stage/$arm"}
    PYTHONPATH=${PYTHONPATH#:}
    stop_server
done
