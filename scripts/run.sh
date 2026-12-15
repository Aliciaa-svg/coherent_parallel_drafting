#!/usr/bin/env bash
# Modified from Floodgates (https://github.com/MisakiTaro0414/floodgates), licensed under the Apache License 2.0.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
MODEL="${MODEL:?set MODEL to rl32, tl32, olmo32 or huginn}"
METHOD="${METHOD:?set METHOD to ar, das-wave, das-wave-cpd, floodgates or floodgates-cpd}"
DRAFTERS_DIR="${DRAFTERS_DIR:-drafters}"
export TASK="${TASK:-gsm8k}" OUT="${OUT:-results}"
case "$MODEL" in
  rl32) NAME=Recurrent-Llama-3.2-train-recurrence-32; LPP=1 ;;
  tl32) NAME=Recurrent-TinyLlama-3T-train-recurrence-32; LPP=1 ;;
  olmo32) NAME=Recurrent-OLMo-2-0425-train-recurrence-32; LPP=1 ;;
  huginn) NAME=huginn-0125; LPP=2 ;;
  *) echo "MODEL must be one of rl32, tl32, olmo32, huginn"; exit 1 ;;
esac
if [ "$MODEL" = olmo32 ] && [[ "$METHOD" == floodgates* ]]; then
  echo "no Floodgates drafter is released for Recurrent OLMo-2"; exit 1
fi
WAVE="wave:24,$LPP,32:$MODEL"
FG="hybrid:24,$LPP,32:$DRAFTERS_DIR/floodgates-$NAME"
case "$METHOD" in
  ar)             export BENCH_MODE=plain;              SPEC="$WAVE" ;;
  das-wave)       export BENCH_MODE=spec DAS_Q=sample;  SPEC="$WAVE" ;;
  das-wave-cpd)   export BENCH_MODE=spec DAS_Q=frozen;  SPEC="$WAVE" ;;
  floodgates)     export BENCH_MODE=spec DAS_Q=sample;  SPEC="$FG" ;;
  floodgates-cpd) export BENCH_MODE=spec DAS_Q=frozen;  SPEC="$FG" ;;
  *) echo "METHOD must be one of ar, das-wave, das-wave-cpd, floodgates, floodgates-cpd"; exit 1 ;;
esac
exec python benchmarks/bench_raven_sample_all.py "$SPEC"
