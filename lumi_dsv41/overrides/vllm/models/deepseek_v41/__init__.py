"""DeepSeek V4.1, language model only (lumi_dsv41 override of upstream's package __init__).

Upstream's __init__ imports the vision-language wrapper and the DSpark drafter eagerly;
the plugin registers its own language model and drafter classes (lumi_dsv41.model,
lumi_dsv41.dspark) and has no vision path.
"""

from .quant_config import DeepseekV4FP8Config

__all__ = ["DeepseekV4FP8Config"]
