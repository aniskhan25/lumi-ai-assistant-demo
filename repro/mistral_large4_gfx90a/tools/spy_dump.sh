#!/bin/bash
# py-spy dump of every vLLM process of this user on this node, to $1 (one file per pid).
OUT="$1"; mkdir -p "$OUT"
for p in $(pgrep -u "$USER" -f "python|VLLM|vllm"); do
  "${PYSPY:-py-spy}" dump --native --pid "$p" > "$OUT/$(hostname)-$p.txt" 2>&1 &
done
wait
