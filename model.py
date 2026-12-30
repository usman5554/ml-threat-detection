"""PyTorch detector model for network-flow threat detection."""
import torch
import torch.nn as nn


class Detector(nn.Module):
    """Small MLP classifier: flow features in, normal/attack logits out."""

    def __init__(self, input_dim, hidden_dims=(32, 16)):
        super().__init__()
        layers = []
        prev = input_dim
        for hidden in hidden_dims:
            layers += [nn.Linear(prev, hidden), nn.ReLU()]
            prev = hidden
        layers.append(nn.Linear(prev, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

    def predict(self, X):
        """Predict labels (0=normal, 1=attack) for a NumPy array."""
        self.eval()
        with torch.no_grad():
            logits = self(torch.tensor(X, dtype=torch.float32))
        return logits.argmax(dim=1).numpy()


def train_detector(X_train, y_train, epochs=60, lr=0.01, seed=1):
    """Train a Detector and return it."""
    torch.manual_seed(seed)
    model = Detector(X_train.shape[1])
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    x = torch.tensor(X_train, dtype=torch.float32)
    y = torch.tensor(y_train, dtype=torch.int64)
    for _ in range(epochs):
        optimiser.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimiser.step()
    return model
