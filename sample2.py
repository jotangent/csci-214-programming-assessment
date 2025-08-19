# Data Conversion 2: Integer labels ↔ one-hot tensor
# Given class labels labels = [2, 0, 1, 2] with num_classes = 3:

# Convert to a one-hot tensor of shape (4, 3) and dtype torch.float32.
# Convert the one-hot tensor back to class indices.

import torch
import torch.nn.functional as F

labels = torch.tensor([2, 0, 1, 2], dtype=torch.long)
num_classes = 3

# indices -> one-hot (long -> float32)
one_hot = F.one_hot(labels, num_classes=num_classes).to(torch.float32)
print(one_hot)
print(one_hot.shape, one_hot.dtype)  # (4, 3) float32

# one-hot -> indices
recovered = one_hot.argmax(dim=1)
print(recovered)                     # tensor([2, 0, 1, 2])
assert torch.equal(recovered, labels)