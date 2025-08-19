# Data Conversion 3: Dtype & device conversions + Tensor ↔ NumPy
# Start with a fake 8-bit image tensor on CPU shaped (1, 3, 4, 4):

# Convert uint8 → float32 in range [0, 1].
# Move to GPU if available and to float16 (half).
# Bring back to CPU as float32 and convert to a NumPy array

import torch

# 1) uint8 -> float32 in [0,1]
img_u8 = torch.randint(0, 256, (1, 3, 4, 4), dtype=torch.uint8)  # fake image
img_f32 = img_u8.to(torch.float32) / 255.0
print(img_u8.dtype, "->", img_f32.dtype, img_f32.min().item(), img_f32.max().item())

# 2) CPU -> (optional) GPU and cast to float16
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
img_half = img_f32.to(device=device, dtype=torch.float16)
print("Device:", img_half.device, "dtype:", img_half.dtype)

# 3) Back to CPU float32 and to NumPy
img_back = img_half.to("cpu", dtype=torch.float32)
np_img = img_back.numpy()   # shares memory with CPU tensor
print(type(np_img), np_img.shape, np_img.dtype)