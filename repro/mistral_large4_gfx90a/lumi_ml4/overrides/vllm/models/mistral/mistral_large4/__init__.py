"""Mistral Large 4 entry point (lumi_ml4): the AMD implementation only. The DSpark drafter
(amd/dspark.py) needs upstream's speculator config and is not ported yet (phase 3)."""

from .amd.model import MistralLarge4ForCausalLM

__all__ = ["MistralLarge4ForCausalLM"]
