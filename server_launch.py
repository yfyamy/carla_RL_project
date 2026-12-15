"""Start and diagnose the CARLA process owned by Studio."""

import ctypes
import os
import subprocess


def default_server_folder(project):
    local = project / "WindowsNoEditor"
    if server_executable(local).is_file():
        return local
    return project.parent / local.name


def server_executable(folder):
    shipping = folder / "CarlaUE4/Binaries/Win64/CarlaUE4-Win64-Shipping.exe"
    return shipping if shipping.is_file() else folder / "CarlaUE4.exe"


def launch_server(arguments, **kwargs):
    arguments = [*arguments, "-RenderOffScreen", "-unattended", "-nosound"]
    if os.name != "nt":
        return subprocess.Popen(arguments, **kwargs)
    # The child inherits this error mode so a loader failure can be reported in Studio.
    kernel = ctypes.windll.kernel32
    previous = kernel.GetErrorMode()
    kernel.SetErrorMode(previous | 0x8003)
    try:
        return subprocess.Popen(arguments, **kwargs)
    finally:
        kernel.SetErrorMode(previous)


def server_exit_message(label, returncode):
    status = returncode & 0xffffffff
    if status == 0xC0E90002:
        return (f"Windows App Control blocked a DLL needed by {label} (0x{status:08X}). "
                "Use a trusted, signed CARLA build or connect to an approved CARLA server.")
    if status in {0x887A0005, 0x887A0006, 0x887A0007, 0x887A0020}:
        return (f"{label} lost its Direct3D device (0x{status:08X}). "
                "To train without rendering, choose CARLA Oracle and turn off Visual training.")
    if status == 0x887A000A:
        return f"{label} could not finish a Direct3D operation (0x{status:08X})."
    return f"{label} exited with status 0x{status:08X}."
