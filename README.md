# Mistral Large 4 on LUMI-G

A vLLM plugin (pip wheel) that serves AMD's MXFP4 build of Mistral Large 4,
`amd/Mistral-Large-4-1T-A52B-Quark-MXFP4`, on two LUMI-G nodes (16 × MI250X GCDs). It runs
in LAIF's `lumi-multitorch` container 20261203 (vLLM 0.30.0) with the fastest settings
measured. Language model only.

(Draft: performance through the packaged image to follow.)
