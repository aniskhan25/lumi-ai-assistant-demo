"""Engine-side set-up that needs vLLM importable (run from register()).

Missing names in the container's engine modules are added by the loader's post-import
hooks (hooks.py, graft.py) as those modules load. vLLM 0.30 has V4.1's compressor ring
(CircularBufferSpec and its manager) natively, and its hybrid coordinator skips the ring
in prefix-cache lookups (prefix_cacheable=False), which is what the plugin's 0.26 port of
the manager did; so nothing is registered here any more.
"""

from . import loader

_installed = False


def install() -> None:
    global _installed
    if _installed:
        return
    loader.install()
    _installed = True
