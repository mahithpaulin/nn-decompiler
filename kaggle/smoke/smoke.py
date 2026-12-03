# %% [markdown]
# GPU smoke run: prove a Tesla T4 is actually allocatable right now, and record
# the exact software stack so later phases cite a verified environment.

# %% [code]
import json, os, subprocess, sys, time

report = {"started": time.time()}
try:
    import torch
    report["torch"] = torch.__version__
    report["cuda_available"] = bool(torch.cuda.is_available())
    if torch.cuda.is_available():
        report["device_name"] = torch.cuda.get_device_name(0)
        report["cuda_version"] = torch.version.cuda
        report["capability"] = list(torch.cuda.get_device_capability(0))
        report["vram_gib"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
        x = torch.randn(4096, 4096, device="cuda")
        t0 = time.time()
        y = (x @ x).sum().item()
        torch.cuda.synchronize()
        report["matmul_seconds"] = round(time.time() - t0, 3)
        report["matmul_finite"] = bool(torch.isfinite(torch.tensor(y)))
except Exception as exc:
    report["torch_error"] = repr(exc)

for mod in ("numpy", "sklearn", "torchvision"):
    try:
        m = __import__(mod)
        report[mod] = getattr(m, "__version__", "unknown")
    except Exception as exc:
        report[mod] = "MISSING: " + repr(exc)

report["python"] = sys.version
report["hostname"] = os.uname().nodename
report["finished"] = time.time()
print("SMOKE_REPORT " + json.dumps(report))

with open("/kaggle/working/smoke_report.json", "w") as fh:
    json.dump(report, fh, indent=1)
