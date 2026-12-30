"""Runs at every interpreter start while this directory is on PYTHONPATH.

Installs lumi_nano's module loader before anything imports vllm, so every process,
including spawned ones that unpickle the Mistral 5 Nano config before plugins load,
resolves the vendored modules. Shadows the container's sitecustomize (Ubuntu's apport
hook) and chains to it.
"""

import os
import runpy

from lumi_nano import loader

loader.install()

_SYSTEM = "/usr/lib/python3.12/sitecustomize.py"
if os.path.exists(_SYSTEM):
    runpy.run_path(_SYSTEM)

_STACKS = os.environ.get("LUMI_NANO_STACKS", "")
if _STACKS and os.path.isdir(_STACKS):
    # Debug hangs: every Python process (spawned vLLM workers included) registers here;
    # `kill -USR1 <pid>` then writes all its threads' stacks to stacks-<host>-<pid>.txt.
    import faulthandler
    import signal
    import socket

    _stacks_file = open(os.path.join(
        _STACKS, f"stacks-{socket.gethostname()}-{os.getpid()}.txt"), "w")
    faulthandler.register(signal.SIGUSR1, file=_stacks_file, all_threads=True)
