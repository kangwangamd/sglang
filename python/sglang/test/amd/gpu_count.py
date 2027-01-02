"""GPU count for the 8-GPU AMD tests, so they also run on a 4-GPU host."""

import torch

# 8 on the usual 8-GPU runners; 4 when fewer are visible (e.g. a 4-GPU MI455X host).
NODE_GPUS = 8 if torch.cuda.device_count() >= 8 else 4
