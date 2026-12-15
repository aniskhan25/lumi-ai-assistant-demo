"""lumi_ml4: the gfx950 monokernel decode is not ported. vLLM's own decode is always used
(upstream returns None for the default decode_backend "auto")."""

DecodeConfig = None


def specialized_decode_config(config):
    backend = (getattr(config, "additional_config", None) or {}).get("decode_backend", "auto")
    if backend != "auto":
        raise NotImplementedError(
            f"decode_backend={backend!r} needs gfx950; lumi_ml4 runs vLLM's decode only")
    return None


__all__ = ["DecodeConfig", "specialized_decode_config"]
