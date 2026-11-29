from torch import nn


class SmallCNN(nn.Module):
    def __init__(self, n_classes: int = 4):
        super().__init__()

        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1),
                nn.BatchNorm2d(o),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, n_classes)

    def forward(self, x):
        return self.fc(self.pool(self.features(x)).flatten(1))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
