"""Optional compact 1-D CNN; PyTorch is required only for model use."""
try:
    import torch
    from torch import nn
except ImportError:
    torch = None
    nn = None

if nn is not None:
    class TinyActivityCNN(nn.Module):
        def __init__(self, channels=6, classes=6):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv1d(channels, 16, kernel_size=5, padding=2),
                nn.ReLU(),
                nn.Conv1d(16, 8, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1))
            self.classifier = nn.Linear(8, classes)

        def forward(self, x):
            return self.classifier(self.features(x).squeeze(-1))
else:
    class TinyActivityCNN:
        def __init__(self, *args, **kwargs):
            raise ImportError("Install torch to use TinyActivityCNN")
