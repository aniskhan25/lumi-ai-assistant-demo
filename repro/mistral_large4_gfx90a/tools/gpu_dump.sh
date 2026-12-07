#!/bin/bash
# In-flight GPU dispatches (kernel names) of every vLLM worker on this node, to $1, one file
# per pid: names the kernel each GCD is stuck in when the engine stalls with every worker
# idle in Python. Run inside the container: sysroot / makes rocgdb read the libraries from
# the same image (through /proc/PID/root it gets I/O errors and, without the HSA
# runtime's debug symbols, sees no queues).
OUT="$1"; mkdir -p "$OUT"
for p in $(pgrep -u "$USER" -f "Worker_TP"); do
  timeout 300 rocgdb -iex "set sysroot /" -p "$p" -batch -ex "info agents" -ex "info queues" \
    -ex "info dispatches" -ex "info threads" > "$OUT/$(hostname)-$p.txt" 2>&1 &
done
wait
