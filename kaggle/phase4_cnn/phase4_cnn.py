# %% [markdown]
# Phase 4 -- train an image model (CNN) on the Kaggle T4 and save the
# checkpoint.  Training is the only step that needs the GPU; the decompilation
# runs on the phone against this checkpoint.

# %% [code]
import json, os, random, time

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
    torch.set_num_threads(4)
    print("running on CPU with", torch.get_num_threads(), "threads")
    print("NOTE: no GPU in this session -- the GPU claim is established by the")
    print("separate smoke kernel, not by this one.")

device = "cuda" if GPU else "cpu"
torch.manual_seed(0)
random.seed(0)
np.random.seed(0)
OUT_DIR = "/kaggle/working"
os.makedirs(OUT_DIR, exist_ok=True)

# %% [code]
from torchvision import datasets, transforms

tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
train_set = datasets.MNIST("/kaggle/working/data", train=True, download=True, transform=tf)
test_set = datasets.MNIST("/kaggle/working/data", train=False, download=True, transform=tf)
print("mnist", len(train_set), len(test_set))


# %% [code]
class CNN(nn.Module):
    """A small LeNet-style image model.

    The layer layout is deliberately the kind that a decompiler has to reason
    about: two convolutional blocks with stride, max pooling, a wide dense
    layer, and a linear head.
    """

    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def run_epoch(model, loader, opt=None, label=""):
    model.train() if opt is not None else model.eval()
    total = correct = 0
    loss_sum = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        if opt is not None:
            opt.zero_grad()
            out = model(xb)
            loss = F.cross_entropy(out, yb)
            loss.backward()
            opt.step()
        else:
            with torch.no_grad():
                out = model(xb)
                loss = F.cross_entropy(out, yb)
        loss_sum += float(loss) * len(xb)
        correct += int((out.argmax(1) == yb).sum())
        total += len(xb)
    return loss_sum / total, correct / total


# %% [code]
def save_npz(path, model):
    """Export weights as numpy so the phone-side analysis needs no torch."""
    arrays = {}
    for name, param in model.state_dict().items():
        arrays[name.replace(".", "_")] = param.detach().cpu().numpy().astype(np.float32)
    np.savez_compressed(path, **arrays)


# %% [code]
from torch.utils.data import DataLoader

train_loader = DataLoader(train_set, batch_size=256, shuffle=True, num_workers=2, pin_memory=True)
test_loader = DataLoader(test_set, batch_size=512, shuffle=False, num_workers=2, pin_memory=True)

model = CNN().to(device)
print("cnn parameters", sum(p.numel() for p in model.parameters()))
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
history = []
t0 = time.time()
EPOCHS = 5 if GPU else 3
for epoch in range(EPOCHS):
    tr_loss, tr_acc = run_epoch(model, train_loader, opt, f"epoch{epoch}")
    te_loss, te_acc = run_epoch(model, test_loader, None, f"epoch{epoch}")
    history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc, "test_loss": te_loss, "test_acc": te_acc})
    print(f"epoch {epoch}: train loss={tr_loss:.4f} acc={tr_acc:.4f} | test loss={te_loss:.4f} acc={te_acc:.4f}")
train_seconds = time.time() - t0
print("training seconds", round(train_seconds, 1))

torch.save({"state_dict": model.state_dict(), "history": history, "train_seconds": train_seconds,
            "classes": 10}, f"{OUT_DIR}/cnn_mnist.pt")
save_npz(f"{OUT_DIR}/cnn_mnist.npz", model)

# A labelled sample of the test set, so the phone can check that the
# *decompiled program* (not just the torch model) predicts the right labels.
sample_x, sample_y = [], []
for i, (xb, yb) in enumerate(test_loader):
    sample_x.append(xb.numpy())
    sample_y.append(yb.numpy())
    if i >= 1:
        break
np.savez_compressed(f"{OUT_DIR}/mnist_test_sample.npz",
                    x=np.concatenate(sample_x)[:512].astype(np.float32),
                    y=np.concatenate(sample_y)[:512].astype(np.int64))
print("saved mnist test sample")

# A second, deliberately wider model: the point of phase 4 is scale.
class WideCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, 3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        self.conv3 = nn.Conv2d(128, 256, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(256 * 3 * 3, 512)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = F.relu(self.conv3(x))
        x = self.pool(x)
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


wide = WideCNN().to(device)
print("wide cnn parameters", sum(p.numel() for p in wide.parameters()))
opt2 = torch.optim.AdamW(wide.parameters(), lr=1e-3, weight_decay=1e-4)
t0 = time.time()
WIDE_EPOCHS = 3 if GPU else 1
for epoch in range(WIDE_EPOCHS):
    tr_loss, tr_acc = run_epoch(wide, train_loader, opt2, f"wide{epoch}")
    te_loss, te_acc = run_epoch(wide, test_loader, None, f"wide{epoch}")
    print(f"wide epoch {epoch}: train acc={tr_acc:.4f} | test acc={te_acc:.4f}")
torch.save({"state_dict": wide.state_dict(), "train_seconds": time.time() - t0},
           f"{OUT_DIR}/cnn_mnist_wide.pt")
save_npz(f"{OUT_DIR}/cnn_mnist_wide.npz", wide)

# %% [code]
# --- A model with room for oriented structure ------------------------------
# A 3x3 first layer cannot express an oriented band-limited pattern: there are
# not enough taps.  A 7x7 first layer can, which is what the semantic
# decompile in phase 4 needs in order to be tested rather than assumed.


class BigKernelCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 7, padding=3)
        self.conv2 = nn.Conv2d(32, 64, 5, padding=2)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


big = BigKernelCNN().to(device)
print("big-kernel cnn parameters", sum(p.numel() for p in big.parameters()))
opt3 = torch.optim.AdamW(big.parameters(), lr=1e-3, weight_decay=1e-4)
BIG_EPOCHS = 4 if GPU else 3
for epoch in range(BIG_EPOCHS):
    tr_loss, tr_acc = run_epoch(big, train_loader, opt3, f"big{epoch}")
    te_loss, te_acc = run_epoch(big, test_loader, None, f"big{epoch}")
    print(f"big-kernel epoch {epoch}: train acc={tr_acc:.4f} | test acc={te_acc:.4f}")
torch.save({"state_dict": big.state_dict(), "train_seconds": time.time() - t0}, f"{OUT_DIR}/cnn_mnist_bigkernel.pt")
save_npz(f"{OUT_DIR}/cnn_mnist_bigkernel.npz", big)

# %% [code]
# --- A natural-image model --------------------------------------------------
# MNIST digits are strokes on a flat field; a CIFAR-10 first layer is a much
# fairer test of the "first layer learns oriented band-pass filters"
# hypothesis, because natural images have oriented texture everywhere.

from torchvision import datasets as tvdatasets
from torchvision import transforms as tvtransforms

cifar_tf = tvtransforms.Compose([tvtransforms.ToTensor(), tvtransforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))])
cifar_train = tvdatasets.CIFAR10("/kaggle/working/data", train=True, download=True, transform=cifar_tf)
cifar_test = tvdatasets.CIFAR10("/kaggle/working/data", train=False, download=True, transform=cifar_tf)
cifar_train_loader = DataLoader(cifar_train, batch_size=256, shuffle=True, num_workers=2)
cifar_test_loader = DataLoader(cifar_test, batch_size=512, shuffle=False, num_workers=2)
print("cifar10", len(cifar_train), len(cifar_test))


class ColorCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 7, padding=3)
        self.conv2 = nn.Conv2d(16, 32, 5, padding=2)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


color = ColorCNN().to(device)
print("color cnn parameters", sum(p.numel() for p in color.parameters()))
opt4 = torch.optim.AdamW(color.parameters(), lr=1e-3, weight_decay=1e-4)
CIFAR_EPOCHS = 3 if GPU else 2
for epoch in range(CIFAR_EPOCHS):
    tr_loss, tr_acc = run_epoch(color, cifar_train_loader, opt4, f"cifar{epoch}")
    te_loss, te_acc = run_epoch(color, cifar_test_loader, None, f"cifar{epoch}")
    print(f"cifar epoch {epoch}: train acc={tr_acc:.4f} | test acc={te_acc:.4f}")
torch.save({"state_dict": color.state_dict()}, f"{OUT_DIR}/cnn_cifar10.pt")
save_npz(f"{OUT_DIR}/cnn_cifar10.npz", color)

summary = {
    "torch": torch.__version__,
    "device": torch.cuda.get_device_name(0) if GPU else "cpu",
    "gpu_used": GPU,
    "cnn": {"parameters": sum(p.numel() for p in model.parameters()),
            "test_acc": history[-1]["test_acc"], "train_seconds": train_seconds},
    "wide_cnn": {"parameters": sum(p.numel() for p in wide.parameters()),
                 "train_seconds": time.time() - t0},
    "big_kernel_cnn": {"parameters": sum(p.numel() for p in big.parameters())},
    "color_cnn": {"parameters": sum(p.numel() for p in color.parameters())},
}
with open(f"{OUT_DIR}/phase4_summary.json", "w") as fh:
    json.dump(summary, fh, indent=1)
print("PHASE4_SUMMARY " + json.dumps(summary))
