#!/bin/bash
# In-flight GPU dispatches (kernel names) of every vLLM worker on this node, to $1, one file
# per pid: names the kernel each GCD is stuck in when the engine stalls with every worker
# idle in Python. Run inside the container (rocgdb, same library paths as the workers).
OUT="$1"; mkdir -p "$OUT"
for p in $(pgrep -u "$USER" -f "Worker_TP"); do
  timeout 300 rocgdb -p "$p" -batch -ex "info agents" -ex "info queues" \
    -ex "info dispatches" > "$OUT/$(hostname)-$p.txt" 2>&1 &
done
wait
