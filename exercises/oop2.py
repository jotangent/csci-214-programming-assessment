import torch
import torch.nn as nn

class BaseLayer(nn.Module):
    def forward(self, x):
        raise NotImplementedError

class DoubleLayer(BaseLayer):
    # TODO: Return twice of x
    def forward(self, x):
        return 2 * x

class AddBiasLayer(BaseLayer):
    def __init__(self, size):
        super().__init__()
        # TODO: Create self.bias which is an nn.Parameter filled with zeros using torch.zeros with size as its dimensionality
        self.bias = nn.Parameter(torch.zeros(size))
    def forward(self, x):
        # TODO: Return x plus the bias
        return x + self.bias

# Example
x = torch.tensor([1.0, 2.0, 3.0])
dl = DoubleLayer()
abl = AddBiasLayer(3)
print("Double:", dl(x))
print("AddBias:", abl(x))