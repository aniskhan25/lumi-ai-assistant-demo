"""lumi_ml4: upstream's package re-exports fused_q_kv_rmsnorm, which pulls in the JIT
warmup machinery; Mistral Large 4 imports only fused_allreduce_rms_norm from here."""
