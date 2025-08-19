# Exercise 3: CPU/GPU device and dtype conversions
# You have a tensor of shape (10, 10) of random floats (float64) created on the CPU.

# Move it to the GPU (if available) and convert it to float16.
# Multiply it by 2.5 while still on GPU.
# Bring it back to CPU as float32.

import torch
import numpy as np

t = torch.randint(0, 101, (10,10), dtype=torch.float64, device='cpu')
print('Tensor:',t, 'Device:', t.device, 'Dtype:', t.dtype)

dev = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
t_quarts = t.to(device=dev, dtype=torch.float16)
print('Device:', t_quarts.device, "Dtype:", t_quarts.dtype)

t_quarts = t_quarts * 2.5
print('Tensor:',t_quarts, 'Device:', t_quarts.device, 'Dtype:', t_quarts.dtype)

t_q_back = t_quarts.to(device='cpu', dtype=torch.float32)
print('Device:', t_q_back.device, "Dtype:", t_q_back.dtype)