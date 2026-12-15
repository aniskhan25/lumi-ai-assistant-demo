"""Build the container's KV-cache specs from upstream's spec arguments.

vLLM 0.30's MLAAttentionSpec / SlidingWindowMLASpec already take upstream's per-state
arguments (tokens_per_state, state_content_bytes, cache_role, ...); three upstream fields
are newer than 0.30. On gfx90a they carry their defaults (V4.1 stores V4's 584 B records:
the MXFP8 record, which sets block_stride_alignment, is SM100 only), so they are dropped;
a non-default value raises.

The loader swaps the names in vendored modules for proxies (install_in): calling one
builds a container spec; isinstance/issubclass and attributes go to the container class.
"""

# Upstream fields 0.30 lacks: the value at which dropping one changes nothing.
_DROP_IF_DEFAULT = {
    "bounded_replay": False,
    "block_stride_alignment": None,
}
# A planner hint for TP-replicated caches (upstream sets 1); the container sizes per rank.
_DROP_ALWAYS = {"max_tp_shards"}


def _translate(cls_name: str, kwargs: dict) -> dict:
    kw = dict(kwargs)
    for name, default in _DROP_IF_DEFAULT.items():
        if name in kw and (value := kw.pop(name)) != default:
            raise NotImplementedError(f"{cls_name}({name}={value!r}) has no vLLM 0.30 equivalent")
    for name in _DROP_ALWAYS:
        kw.pop(name, None)
    return kw


class _SpecProxy(type):
    def __call__(cls, *args, **kwargs):
        return cls._real(*args, **_translate(cls._real.__name__, kwargs))

    def __instancecheck__(cls, obj):
        return isinstance(obj, cls._real)

    def __subclasscheck__(cls, sub):
        return issubclass(sub, cls._real)

    def __getattr__(cls, name):
        return getattr(cls._real, name)


def _proxy(real):
    return _SpecProxy(real.__name__, (), {"_real": real, "__module__": real.__module__})


_PROXIES = {}


def install_in(module) -> None:
    """Replace container spec classes a vendored module imported with translating proxies."""
    import vllm.v1.kv_cache_interface as kvi

    for name in ("MLAAttentionSpec", "SlidingWindowMLASpec"):
        real = getattr(kvi, name)
        if module.__dict__.get(name) is real:
            if name not in _PROXIES:
                _PROXIES[name] = _proxy(real)
            module.__dict__[name] = _PROXIES[name]
