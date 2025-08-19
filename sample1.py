# Data Conversion 1: List / NumPy → Tensor (reshape + normalization)
# Given a Python list of pixel values [0..255] of length 12, convert it to a torch.float32 tensor shaped (3, 2, 2) and normalize to [0, 1]. Then also convert a NumPy array to a tensor without copying.

# Solution

import numpy as np
import torch

# From Python list -> tensor -> reshape -> normalize
pixels = [0, 64, 128, 255, 10, 20, 30, 40, 50, 60, 70, 80]
t = torch.tensor(pixels, dtype=torch.float32)        # create float tensor
t = t.view(3, 2, 2)                                  # reshape to (C,H,W) = (3,2,2)
t_norm = t / 255.0                                   # normalize to [0,1]

print(t_norm.shape, t_norm.dtype, t_norm.min().item(), t_norm.max().item())

# From NumPy -> tensor without copy (shares memory)
np_arr = np.arange(6, dtype=np.float32).reshape(2,3)
t_from_np = torch.from_numpy(np_arr)                 # zero-copy when dtypes compatible
np_arr[0, 0] = 999                                   # prove shared memory
print(t_from_np)                                     # first element reflects 999