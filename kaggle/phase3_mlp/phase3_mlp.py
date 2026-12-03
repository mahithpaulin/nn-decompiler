# %% [markdown]
# Phase 3 -- train MLPs on the Kaggle T4 and save the checkpoints.
#
# The GPU does the one thing that needs a GPU: training.  The decompilation
# itself is CPU work and runs on the phone against these checkpoints, so the
# research artifacts are produced locally and can be iterated on.

# %% [code]
import json, os, random, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

print("=== environment ===")
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
GPU = torch.cuda.is_available()
if GPU:
    print("device", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
    print("vram_gib", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2))
    x = torch.randn(4096, 4096, device="cuda")
    torch.cuda.synchronize()
    t0 = time.time()
    y = (x @ x).sum().item()
    torch.cuda.synchronize()
    print("matmul check", y, round(time.time() - t0, 3), "s")
else:
    # The MLP is small enough that CPU compute is the right tool: the phone
    # must not train, and a remote CPU kernel is cheaper than queueing for a
    # GPU session.
    torch.set_num_threads(4)
    print("running on CPU with", torch.get_num_threads(), "threads")
    print("NOTE: no GPU in this session -- the GPU claim is established by the")
    print("separate smoke kernel, not by this one.")

device = "cuda" if GPU else "cpu"
torch.manual_seed(0)
random.seed(0)
np.random.seed(0)


# %% [markdown]
# Datasets: MNIST for the image-free MLP, plus a small boolean task whose
# input domain is finite (so an exact truth table exists).

# %% [code]
from torchvision import datasets, transforms

OUT_DIR = "/kaggle/working"
os.makedirs(OUT_DIR, exist_ok=True)

tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
mnist_train = datasets.MNIST("/kaggle/working/data", train=True, download=True, transform=tf)
mnist_test = datasets.MNIST("/kaggle/working/data", train=False, download=True, transform=tf)
print("mnist", len(mnist_train), len(mnist_test))

# A 4-bit parity task: finite domain, exactly enumerable.
rng = np.random.default_rng(0)
X_bool = rng.integers(0, 2, size=(4096, 4)).astype(np.float32)
y_bool = (X_bool.sum(axis=1) % 2).astype(np.int64)


# %% [markdown]
# Models

# %% [code]
class MLP(nn.Module):
    def __init__(self, sizes):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.relu(x)
        return x


def train(model, x, y, epochs, batch, lr, label):
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    x = x.to(device)
    y = y.to(device)
    n = len(x)
    history = []
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        total, correct, loss_sum = 0, 0, 0.0
        for start in range(0, n, batch):
            idx = perm[start : start + batch]
            opt.zero_grad()
            out = model(x[idx])
            loss = F.cross_entropy(out, y[idx])
            loss.backward()
            opt.step()
            loss_sum += float(loss) * len(idx)
            correct += int((out.argmax(1) == y[idx]).sum())
            total += len(idx)
        model.eval()
        history.append({"epoch": epoch, "loss": loss_sum / total, "train_acc": correct / total})
        print(f"[{label}] epoch {epoch}: loss={loss_sum/total:.4f} acc={correct/total:.4f}")
    return model, history


# %% [code]
def save_npz(path, model):
    """Export weights as numpy so the phone-side analysis needs no torch."""
    arrays = {}
    for i, layer in enumerate(model.layers):
        arrays[f"w{i}"] = layer.weight.detach().cpu().numpy().astype(np.float32)
        arrays[f"b{i}"] = layer.bias.detach().cpu().numpy().astype(np.float32)
    np.savez_compressed(path, **arrays)


# %% [code]
# --- MLP A: the standard MNIST MLP -----------------------------------------
x_train = torch.from_numpy(mnist_train.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0)
x_test = torch.from_numpy(mnist_test.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0)
x_train = (x_train - 0.1307) / 0.3081
x_test = (x_test - 0.1307) / 0.3081
y_train = torch.from_numpy(mnist_train.targets.numpy().astype(np.int64))
y_test = torch.from_numpy(mnist_test.targets.numpy().astype(np.int64))

mlp = MLP([784, 256, 128, 10])
print("mlp parameters", sum(p.numel() for p in mlp.parameters()))
t0 = time.time()
EPOCHS_A = 6 if GPU else 3
mlp, hist = train(mlp, x_train, y_train, epochs=EPOCHS_A, batch=128, lr=1e-3, label="mnist-mlp")
train_seconds = time.time() - t0
with torch.no_grad():
    logits = mlp(x_test.to(device))
    acc = float((logits.argmax(1).cpu() == y_test).float().mean())
print("mnist test accuracy", acc, "train seconds", round(train_seconds, 1))
torch.save({"state_dict": mlp.state_dict(), "sizes": [784, 256, 128, 10], "test_acc": acc,
            "history": hist, "train_seconds": train_seconds}, f"{OUT_DIR}/mlp_mnist.pt")
save_npz(f"{OUT_DIR}/mlp_mnist.npz", mlp)

# %% [code]
# --- MLP B: the boolean task with a finite input domain --------------------
xb = torch.from_numpy(X_bool)
yb = torch.from_numpy(y_bool)
mlp_bool = MLP([4, 32, 16, 2])
print("bool mlp parameters", sum(p.numel() for p in mlp_bool.parameters()))
EPOCHS_B = 400 if GPU else 300
mlp_bool, hist_b = train(mlp_bool, xb, yb, epochs=EPOCHS_B, batch=64, lr=1e-2, label="bool-mlp")
with torch.no_grad():
    logits_b = mlp_bool(xb.to(device)).argmax(1).cpu().numpy()
agreement = float((logits_b == y_bool).mean())
print("boolean task accuracy on all 4096 samples", agreement)
torch.save({"state_dict": mlp_bool.state_dict(), "sizes": [4, 32, 16, 2], "accuracy": agreement,
            "history": hist_b, "domain": "all 2^4 bit patterns (sampled 4096 rows)"}, f"{OUT_DIR}/mlp_bool.pt")
save_npz(f"{OUT_DIR}/mlp_bool.npz", mlp_bool)

# %% [code]
# --- MLP C: a single hidden layer, to make the permutation argument clean --
mlp_small = MLP([784, 64, 10])
EPOCHS_C = 3 if GPU else 2
mlp_small, hist_s = train(mlp_small, x_train, y_train, epochs=EPOCHS_C, batch=128, lr=1e-3, label="mnist-mlp-small")
torch.save({"state_dict": mlp_small.state_dict(), "sizes": [784, 64, 10], "history": hist_s},
           f"{OUT_DIR}/mlp_mnist_small.pt")
save_npz(f"{OUT_DIR}/mlp_mnist_small.npz", mlp_small)

summary = {
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "device": torch.cuda.get_device_name(0) if GPU else "cpu",
    "gpu_used": GPU,
    "mnist_mlp": {"parameters": sum(p.numel() for p in mlp.parameters()), "test_acc": acc,
                  "train_seconds": train_seconds},
    "bool_mlp": {"parameters": sum(p.numel() for p in mlp_bool.parameters()), "accuracy": agreement},
    "mnist_mlp_small": {"parameters": sum(p.numel() for p in mlp_small.parameters())},
}
with open(f"{OUT_DIR}/phase3_summary.json", "w") as fh:
    json.dump(summary, fh, indent=1)
print("PHASE3_SUMMARY " + json.dumps(summary))
