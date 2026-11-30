#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# WanGP port: only the helpers the model needs (the CLI's image / video readers, which need PyAV and
# pillow-heif, are not used by Stereo 3D Studio).

from __future__ import annotations

import torch


def default_device() -> torch.device:
    """CUDA if it is available, then MPS, then the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
