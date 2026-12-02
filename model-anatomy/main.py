import torch
import torch.nn as nn

# ---------------------------------------------------------------
# 1. MODEL ARCHITECTURE + MODEL CODE
#    The class defines the structure (layers) and the forward pass.
#    The same definition is used for both training and serving.
# ---------------------------------------------------------------
class SimpleClassifier(nn.Module):
    def __init__(self, in_features=4, hidden=16, num_classes=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------
# TRAINING: model definition + loss, optimizer, backward pass
# ---------------------------------------------------------------
def train_and_save(path="model_weights.pt"):
    model = SimpleClassifier()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    # Dummy data standing in for a real dataset
    X = torch.randn(256, 4)
    y = torch.randint(0, 3, (256,))

    model.train()
    for epoch in range(20):
        optimizer.zero_grad()
        loss = loss_fn(model(X), y)   # forward pass
        loss.backward()               # backward pass (training only)
        optimizer.step()              # update weights

    # ---------------------------------------------------------------
    # 2. MODEL WEIGHTS
    #    state_dict is the learned parameters: the artifact we store,
    #    version, and ship to the serving environment.
    # ---------------------------------------------------------------
    torch.save(model.state_dict(), path)
    print(f"Saved weights to {path}")


# ---------------------------------------------------------------
# SERVING: same architecture + load weights + forward pass only
# ---------------------------------------------------------------
def load_for_serving(path="model_weights.pt"):
    model = SimpleClassifier()                     # rebuild architecture
    model.load_state_dict(torch.load(path))        # load weights
    model.eval()                                   # inference mode
    return model


def print_model_weights(model):
    for name, tensor in model.state_dict().items():
        print(f"\n{name} (shape={tuple(tensor.shape)})")
        print(tensor)


def predict(model, features):
    with torch.no_grad():                          # no gradients, no backward pass
        logits = model(torch.tensor(features).float().unsqueeze(0))
        return logits.argmax(dim=1).item()


if __name__ == "__main__":
    train_and_save()
    model = load_for_serving()
    print_model_weights(model)
    print("Prediction:", predict(model, [0.5, -1.2, 0.3, 0.8]))