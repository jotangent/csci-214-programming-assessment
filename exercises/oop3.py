import torch
from torch.utils.data import Dataset

class BaseDataset(Dataset):
    def __init__(self, data, labels):
        self.data = torch.tensor(data, dtype=torch.float32) # TODO: Create a tensor self.data from data with data type torch.float32
        self.labels = torch.tensor(data, dtype=torch.int16) # TODO: Create a tensor self.labels from labels
    def __len__(self):
        # TODO: Return the length of self.data
        return self.data.shape[0]
    def __getitem__(self, idx):
        # TODO: Return an x, y representation from self.data using idx
        return self.data[idx], self.labels[idx]

class SquaredDataset(BaseDataset):
    def __getitem__(self, idx):
        x, y = super().__getitem__(idx)
        return x ** 2, y

class NormalizedDataset(BaseDataset):
    def __getitem__(self, idx):
        x, y = super().__getitem__(idx)
        return (x - x.mean()) / x.std(), y

# Example
data = [[1,2],[3,4],[5,6]]
labels = [0,1,0]
sq_ds = SquaredDataset(data, labels)
norm_ds = NormalizedDataset(data, labels)
print("Squared first item:", sq_ds[0])
print("Normalized first item:", norm_ds[0])