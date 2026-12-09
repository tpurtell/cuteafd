"""Authentic tensor capture from a pinned upstream backend (vLLM) inside an isolated container.

``launch.py`` runs on the host (stdlib only) and starts the digest-pinned image with no network,
a read-only root, our uid, the model snapshot read-only and one output directory. ``driver.py``,
``capture_core.py`` and the ``vllm_*`` family drivers are copied into that output directory and run
only there; they import upstream modules inside functions, so host tooling never imports upstream
code. ``compare.py`` holds the family-agnostic metrics and tolerance report used on our side.
"""
