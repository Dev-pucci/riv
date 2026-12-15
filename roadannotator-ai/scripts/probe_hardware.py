#!/usr/bin/env python3
"""RoadAnnotator AI - Phase 0 hardware probe.

Read-only. Standard library only (optional packages are detected, never installed).
Prints a JSON report and writes it to hardware_probe.json next to where you run it.
Hostname, username and file paths are not collected.

Usage:  python probe_hardware.py
"""
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time


def run(cmd, timeout=15):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


def memory_gb():
    try:
        import psutil  # optional
        return round(psutil.virtual_memory().total / 1e9, 1)
    except Exception:
        pass
    if os.path.exists("/proc/meminfo"):
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    return round(int(line.split()[1]) * 1024 / 1e9, 1)
    if platform.system() == "Windows":
        out = run(["powershell", "-NoProfile", "-Command",
                   "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"])
        if out and out.isdigit():
            return round(int(out) / 1e9, 1)
    if platform.system() == "Darwin":
        out = run(["sysctl", "-n", "hw.memsize"])
        if out and out.isdigit():
            return round(int(out) / 1e9, 1)
    return None


def cpu_model():
    system = platform.system()
    if system == "Linux" and os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    if system == "Windows":
        return run(["powershell", "-NoProfile", "-Command",
                    "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"])
    if system == "Darwin":
        return run(["sysctl", "-n", "machdep.cpu.brand_string"])
    return platform.processor() or None


def graphics_adapters():
    system = platform.system()
    if system == "Windows":
        out = run(["powershell", "-NoProfile", "-Command",
                   "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name"])
        return out.splitlines() if out else None
    if system == "Linux" and shutil.which("lspci"):
        out = run(["lspci"])
        if out:
            return [l for l in out.splitlines() if "VGA" in l or "3D" in l or "Display" in l]
    if system == "Darwin":
        out = run(["system_profiler", "SPDisplaysDataType"])
        if out:
            return [l.strip() for l in out.splitlines() if "Chipset Model" in l]
    return None


def package_versions(names):
    found = {}
    for name in names:
        try:
            mod = importlib.import_module(name)
            found[name] = getattr(mod, "__version__", "installed (version unknown)")
        except Exception:
            found[name] = None
    return found


def torch_info():
    try:
        import torch
        return {"cuda_available": bool(torch.cuda.is_available()),
                "threads": torch.get_num_threads()}
    except Exception:
        return None


def onnx_info():
    try:
        import onnxruntime as ort
        return {"providers": ort.get_available_providers()}
    except Exception:
        return None


def matmul_benchmark():
    """Indicative single-number CPU throughput. Not a model benchmark."""
    try:
        import numpy as np
    except Exception:
        return None
    n = 1024
    a = np.random.rand(n, n).astype("float32")
    b = np.random.rand(n, n).astype("float32")
    a @ b  # warm-up
    runs = 5
    start = time.perf_counter()
    for _ in range(runs):
        a @ b
    secs = (time.perf_counter() - start) / runs
    return {"matrix": n, "seconds_per_matmul": round(secs, 4),
            "approx_gflops": round(2 * n ** 3 / secs / 1e9, 1),
            "note": "indicative only; real model latency must be benchmarked in Phase 5"}


def main():
    report = {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "cpu_model": cpu_model(),
        "logical_cores": os.cpu_count(),
        "ram_gb": memory_gb(),
        "disk_free_gb": round(shutil.disk_usage(os.getcwd()).free / 1e9, 1),
        "graphics_adapters": graphics_adapters(),
        "nvidia_smi_found": shutil.which("nvidia-smi") is not None,
        "ffmpeg_found": shutil.which("ffmpeg") is not None,
        "git_found": shutil.which("git") is not None,
        "node_found": shutil.which("node") is not None,
        "packages": package_versions(["numpy", "cv2", "torch", "onnxruntime", "segments", "psutil"]),
        "torch": torch_info(),
        "onnxruntime": onnx_info(),
        "cpu_matmul_benchmark": matmul_benchmark(),
    }
    text = json.dumps(report, indent=2)
    print(text)
    with open("hardware_probe.json", "w", encoding="utf-8") as f:
        f.write(text)
    print("\nWrote hardware_probe.json", file=sys.stderr)


if __name__ == "__main__":
    main()
