#!/bin/bash
# Builds the Core ML variants from the original models with the default recipes
# (ctk/recipes.py), then checks each one against the PyTorch reference dumps.
#
#   conversion/build_all.sh                # nano-fp32 nano-fp16 2b-fp32 2b-fp16
#   conversion/build_all.sh nano-fp16      # only the variants named
#   conversion/build_all.sh nano-fp16 nano-8bit   # a compressed variant after the float16 one it is made from
#   conversion/build_all.sh 2b-fp16-ne 2b-8bit-ne # a float16 variant with a named encoder recipe, and its 8-bit variant
#   CHECK=0 conversion/build_all.sh        # export only, no parity check
#
# <model>-fp16-<name> is the float16 variant with the named encoder recipe <name> of ctk/recipes.py
# (NAMED_ENCODER_RECIPES); its CrossKV and decoder are those of <model>-fp16. Any other name that
# does not end in -fp32 or -fp16 is a compressed variant of ctk/recipes.py (COMPRESSED_VARIANTS):
# it is made with `python -m ctk.compress` from the float16 variant folder its recipe names, which
# must exist. Its parity check passes by the float16 rule; whether
# it is good enough is decided by the evaluation (docs/compression.md).
#
# Needs the Python environment, the model snapshots and the parity dumps described in
# conversion/README.md. Runs one job at a time: a 2B export needs up to 17 GB of memory.
# Exit status 0 only if every export succeeded and every parity check passed.
set -uo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO" || exit 1
export HF_HOME="$REPO/work.nosync/hf"
PY="$REPO/work.nosync/venv/bin/python"
SCRATCH="${SCRATCH:-$HOME/Library/Caches/TranscribeKit/spm}"
CHECK="${CHECK:-1}"
VARIANTS=("$@")
[ ${#VARIANTS[@]} -gt 0 ] || VARIANTS=(nano-fp32 nano-fp16 2b-fp32 2b-fp16)
LOGS="$REPO/work.nosync/logs/build-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$LOGS"
echo "logs: $LOGS"

if [ "$CHECK" = 1 ]; then
  echo "== building ctk-parity"
  swift build -c release --scratch-path "$SCRATCH" --product ctk-parity >"$LOGS/swift-build.log" 2>&1 \
    || { echo "swift build failed: $LOGS/swift-build.log"; exit 1; }
fi

failed=0
for variant in "${VARIANTS[@]}"; do
  model="${variant%%-*}"
  precision="${variant#*-}"
  recipe=()
  case "$precision" in
    fp16-*) recipe=(--recipe "${precision#fp16-}"); precision=fp16 ;;
  esac
  if [ "$precision" = fp32 ] || [ "$precision" = fp16 ]; then
    echo "== $variant: export ($(date +%H:%M:%S))"
    if ! "$PY" -m ctk.export_encoder --model "$model" --precision "$precision" ${recipe[@]+"${recipe[@]}"} \
        --out "work.nosync/coreml/$variant" >"$LOGS/$variant-encoder.log" 2>&1; then
      echo "   encoder export FAILED: $LOGS/$variant-encoder.log"; failed=1; continue
    fi
    if ! "$PY" -m ctk.export_decoder --model "$model" --precision "$precision" --kind explicit \
        --out "work.nosync/coreml/$variant" >"$LOGS/$variant-decoder.log" 2>&1; then
      echo "   decoder export FAILED: $LOGS/$variant-decoder.log"; failed=1; continue
    fi
  else
    echo "== $variant: weight compression ($(date +%H:%M:%S))"
    if ! "$PY" -m ctk.compress --variant "$variant" >"$LOGS/$variant-compress.log" 2>&1; then
      echo "   compression FAILED: $LOGS/$variant-compress.log"; failed=1; continue
    fi
  fi
  if [ "$CHECK" = 1 ]; then
    echo "== $variant: parity ($(date +%H:%M:%S))"
    "$SCRATCH/release/ctk-parity" check --model-dir "work.nosync/coreml/$variant" \
      --parity-dir "work.nosync/parity/$model" >"$LOGS/$variant-parity.md" 2>&1
    status=$?
    grep -E '^Tokens equal|^\*\*(PASSED|FAILED)\*\*' "$LOGS/$variant-parity.md" | sed 's/^/   /'
    if [ $status -ne 0 ] || ! grep -q '^\*\*PASSED\*\*' "$LOGS/$variant-parity.md"; then
      echo "   parity FAILED: $LOGS/$variant-parity.md"; failed=1
    fi
  fi
done

"$PY" -m ctk.clean | tail -2 | sed 's/^/   /'
[ $failed -eq 0 ] && echo "all done: every variant built$([ "$CHECK" = 1 ] && echo ' and passed parity')" || echo "FAILED: see above"
exit $failed
