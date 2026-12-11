#!/usr/bin/env bash
# Modified from Floodgates (https://github.com/MisakiTaro0414/floodgates), licensed under the Apache License 2.0.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
DIR="${MODELS_DIR:-models}"
ALL="smcleish/Recurrent-Llama-3.2-train-recurrence-32 smcleish/Recurrent-TinyLlama-3T-train-recurrence-32 smcleish/Recurrent-OLMo-2-0425-train-recurrence-32 tomg-group-umd/huginn-0125"
for m in ${@:-$ALL}; do
  hf download "$m" --local-dir "$DIR/${m#*/}"
done
