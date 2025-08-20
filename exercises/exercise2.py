# You have a batch of 5 integer labels with possible values 0, 1, 2, 3.

# Convert them to a one-hot encoding.
# Convert the one-hot tensor into probabilities by applying softmax along the class dimension.
# Recover the original integer labels from the probabilities.

import torch
import torch.nn.functional as F
import numpy as np

num_classes = 4
labels = torch.tensor(np.random.randint(0, num_classes, 5), dtype=torch.long)
print(labels)

one_hot = F.one_hot(labels, num_classes=num_classes).to(torch.float32)
print(one_hot)

pd = F.softmax(one_hot, dim=1)
print(pd)

recovered = torch.argmax(pd, dim=1)
print(recovered)

assert torch.equal(labels, recovered)