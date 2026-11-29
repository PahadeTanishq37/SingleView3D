"""Environment diagnostic script for SingleView3D Phase 1."""

from __future__ import annotations

import ctypes
import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from singleview3d.utils.config import load_config  # noqa: E402
from singleview3d.utils.logger import get_logger, setup_logging  # noqa: E402


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def get_ram_gb() -> tuple[float | None, float | None]:
    """Return (total_ram_gb, available_ram_gb) using OS-native APIs."""
    if platform.system() == "Windows":
        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            total = round(status.ullTotalPhys / (1024**3), 2)
            avail = round(status.ullAvailPhys / (1024**3), 2)
            return total, avail
    return None, None


def get_cpu_name() -> str:
    """Return a human-readable CPU model string."""
    if platform.system() == "Windows":
        try:
            result = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            name = result.stdout.strip()
            if name:
                return name
        except OSError:
            pass
    return platform.processor() or "Unknown CPU"


def get_gpu_names() -> list[str]:
    """Return detected GPU adapter names."""
    if platform.system() == "Windows":
        try:
            result = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name }",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            gpus = [line.strip() for line in result.stdout.splitlines() if line.strip()]
            if gpus:
                return gpus
        except OSError:
            pass
    return ["Unknown GPU"]


def get_package_version(package_name: str) -> str:
    """Return installed package version or 'not installed'."""
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def main() -> int:
    """Run environment diagnostics and log system capabilities."""
    config = load_config()
    setup_logging(config.logging, project_root=PROJECT_ROOT)
    logger = get_logger("diagnostics")

    total_ram, avail_ram = get_ram_gb()
    disk = shutil.disk_usage(PROJECT_ROOT)
    free_disk_gb = round(disk.free / (1024**3), 2)
    total_disk_gb = round(disk.total / (1024**3), 2)
    venv_path = os.environ.get("VIRTUAL_ENV") or "None active"

    logger.info("=== SingleView3D Environment Diagnostic ===")
    logger.info("OS: %s %s (%s)", platform.system(), platform.release(), platform.version())
    logger.info("Architecture: %s", platform.machine())
    logger.info("Python Version: %s", sys.version.split()[0])
    logger.info("Python Executable: %s", sys.executable)
    logger.info("Active VirtualEnv: %s", venv_path)
    logger.info("CPU: %s", get_cpu_name())
    logger.info("Logical CPU Cores: %s", os.cpu_count())
    if total_ram is not None and avail_ram is not None:
        logger.info("RAM: %.2f GB total (%.2f GB available)", total_ram, avail_ram)
    else:
        logger.info("RAM: unavailable")
    logger.info("GPUs: %s", ", ".join(get_gpu_names()))
    logger.info("Disk (%s): %.2f GB free / %.2f GB total", PROJECT_ROOT.drive or "/", free_disk_gb, total_disk_gb)
    logger.info("Phase 1 Dependencies: PyYAML=%s, pytest=%s", get_package_version("PyYAML"), get_package_version("pytest"))
    logger.info("Configured Execution Device: %s (threads=%d)", config.cpu.device, config.cpu.num_threads)
    logger.info("Configured Camera: %s (%dx%d @ %d FPS)", config.camera.model, config.camera.rgb_width, config.camera.rgb_height, config.camera.fps)
    logger.info("Diagnostic check completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
