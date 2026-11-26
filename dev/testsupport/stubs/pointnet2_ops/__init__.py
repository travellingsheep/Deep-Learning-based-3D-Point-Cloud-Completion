"""Minimal stand-ins for CUDA-only dependencies, used by the CPU smoke tests.

This directory is prepended to ``PYTHONPATH`` only while running
``dev/testsupport/*.py``; the real extensions are used on CUDA machines.
"""

from . import pointnet2_utils  # noqa: F401
