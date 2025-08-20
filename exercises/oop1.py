import torch

class Shape:
    def area(self):
        raise NotImplementedError("Subclasses must implement area")

class Square(Shape):
    def __init__(self, side_length):
        # TODO: Create a tensor called self.side with data type torch.float32
        self.side = torch.tensor(side_length, dtype=torch.float32)

    def area(self):
        # TODO: Return the square of self.side
        return self.side ** 2

class Circle(Shape):
    def __init__(self, radius):
        # TODO: Create a tensor called self.radius with data type torch.float32
        self.radius = torch.tensor(radius, dtype=torch.float32)

    def area(self):
        # TODO: Return torch.pi times square of self.radius
        return torch.pi * self.radius ** 2

# Example
sq = Square(4)
ci = Circle(3)
print("Square area:", sq.area().item())
print("Circle area:", ci.area().item())