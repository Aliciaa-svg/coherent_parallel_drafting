#!/usr/bin/env bash
# Modified from Floodgates (https://github.com/MisakiTaro0414/floodgates), licensed under the Apache License 2.0.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
DIR="${DRAFTERS_DIR:-drafters}"
ALL="floodgates-Recurrent-Llama-3.2-train-recurrence-32 floodgates-Recurrent-TinyLlama-3T-train-recurrence-32 floodgates-huginn-0125"
for name in ${@:-$ALL}; do
  hf download MisakiTaro0414/floodgates --include "$name/*" --local-dir "$DIR"
done
