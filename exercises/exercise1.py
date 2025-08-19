import torch

# generate a torch with shape (2, 3, 4) and values [-100, 100] inclusive
t = torch.randint(-100, 101, (2, 3, 4), dtype=torch.int32)

# 1. convert to torch.float32
t_32 = t.to(torch.float32)
print(t_32, t_32.max().item(), t_32.min().item())

# 2. scale values to the range [0, 1]
t_32_scaled = (t_32 + 100) / 200
print(t_32_scaled, t_32_scaled.max().item(), t_32_scaled.min().item())

# 3. flatten it to 1D tensor
t_flat = t_32_scaled.flatten()
print(t_flat)