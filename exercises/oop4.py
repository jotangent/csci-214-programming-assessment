import torch

class BaseMetric:
    def reset(self):
        raise NotImplementedError
    def update(self, preds, targets):
        raise NotImplementedError
    def compute(self):
        raise NotImplementedError

class AccuracyMetric(BaseMetric):
    def reset(self):
        self.correct = 0
        self.total = 0
    def update(self, preds, targets):
        preds = preds.argmax(dim=1)
        self.correct += (preds == targets).sum().item()
        self.total += targets.numel()
    def compute(self):
        # TODO: Return the result of accuracy as number of correct over total. If total is 0 or less, return 0
        if self.total <= 0:
            return 0
        else:
            return self.correct / self.total

# TODO: Research on MAE and implement update and compute
class MAEMetric(BaseMetric):
    def reset(self):
        self.error_sum = 0.0
        self.total = 0
    def update(self, preds, targets):
        self.total += targets.numel()
        self.error_sum += torch.abs(preds - targets).sum().item()
    def compute(self):
        return self.error_sum / self.total

# Example
acc = AccuracyMetric()
mae = MAEMetric()

preds = torch.tensor([[0.1, 0.9], [0.8, 0.2]])
targets_cls = torch.tensor([1, 0])
targets_reg = torch.tensor([0.0, 1.0])

acc.reset(); acc.update(preds, targets_cls)
mae.reset(); mae.update(preds[:,0], targets_reg)

print("Accuracy:", acc.compute())
print("MAE:", mae.compute())