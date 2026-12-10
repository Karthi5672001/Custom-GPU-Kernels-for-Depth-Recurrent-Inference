"""Triton kernels for the Inkling 2 Mini loop path.

Each kernel here is validated against an independent PyTorch reference in
``reference`` before integration.  Currently implemented:

* ``attnres_read`` (Milestone 4): current-depth AttnRes read.
"""
