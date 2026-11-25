"""Portable identity, device checks, and terminal audits for Plus evaluation."""
from __future__ import annotations

import ctypes as ct
import json
import os
from pathlib import Path


def atomic_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _egl_functions():
    lib = ct.CDLL("libEGL.so.1")
    lib.eglGetProcAddress.argtypes = [ct.c_char_p]
    lib.eglGetProcAddress.restype = ct.c_void_p
    def function(name, result, *arguments):
        address = lib.eglGetProcAddress(name.encode())
        if not address:
            raise RuntimeError(f"Missing EGL extension: {name}")
        return ct.CFUNCTYPE(result, *arguments)(address)
    return function


def _cuda_pci(ordinal):
    lib = ct.CDLL("libcuda.so.1")
    if lib.cuInit(0):
        raise RuntimeError("cuInit failed during device audit")
    address = ct.create_string_buffer(64)
    if lib.cuDeviceGetPCIBusId(address, len(address), int(ordinal)):
        raise RuntimeError(f"Cannot query CUDA PCI address for ordinal {ordinal}")
    return address.value.decode().lower()[-12:]


def discover_egl_devices():
    function = _egl_functions()
    query = function("eglQueryDevicesEXT", ct.c_uint, ct.c_int,
                     ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_int))
    attribute = function("eglQueryDeviceAttribEXT", ct.c_uint, ct.c_void_p,
                         ct.c_int, ct.POINTER(ct.c_ssize_t))
    devices, count = (ct.c_void_p * 64)(), ct.c_int()
    if not query(64, devices, ct.byref(count)):
        raise RuntimeError("eglQueryDevicesEXT failed")
    found = {}
    for index in range(count.value):
        ordinal = ct.c_ssize_t(-1)
        if attribute(devices[index], 0x323A, ct.byref(ordinal)) and ordinal.value >= 0:
            found[_cuda_pci(ordinal.value)] = index
    return found


def configure_renderer(device):
    """Match the policy's logical CUDA device to its EGL display by PCI address."""
    pci = _cuda_pci(device)
    devices = discover_egl_devices()
    if pci not in devices:
        raise RuntimeError(f"No EGL display for CUDA device {device} ({pci})")
    os.environ.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
                      MUJOCO_EGL_DEVICE_ID=str(devices[pci]), VITA_WAM_GPU_PCI=pci,
                      VITA_WAM_CUDA_DEVICE=str(device))


def verify_active_renderer():
    """Query the real EGL display, rather than trusting environment variables."""
    from robosuite.renderers.context import egl_context
    function = _egl_functions()
    query_display = function("eglQueryDisplayAttribEXT", ct.c_uint, ct.c_void_p,
                             ct.c_int, ct.POINTER(ct.c_ssize_t))
    query_device = function("eglQueryDeviceAttribEXT", ct.c_uint, ct.c_void_p,
                            ct.c_int, ct.POINTER(ct.c_ssize_t))
    device, ordinal = ct.c_ssize_t(), ct.c_ssize_t(-1)
    if not query_display(ct.cast(egl_context.EGL_DISPLAY, ct.c_void_p), 0x322C, ct.byref(device)):
        raise RuntimeError("Cannot query actual EGL display device")
    if not query_device(ct.c_void_p(device.value), 0x323A, ct.byref(ordinal)):
        raise RuntimeError("Cannot query actual EGL CUDA device")
    policy, renderer = _cuda_pci(int(os.environ["VITA_WAM_CUDA_DEVICE"])), _cuda_pci(ordinal.value)
    expected = os.environ["VITA_WAM_GPU_PCI"]
    if policy != expected or renderer != expected:
        raise RuntimeError(f"Policy/EGL physical GPU mismatch: {policy=}, {renderer=}, {expected=}")
    return {"passed": True, "policy_pci_bus_id": policy, "renderer_pci_bus_id": renderer,
            "logical_gpu": int(os.environ["VITA_WAM_CUDA_DEVICE"]),
            "egl_ordinal": int(os.environ["MUJOCO_EGL_DEVICE_ID"])}


def initialize_episode(env):
    make_context_current(env)
    env._vita_renderer_audit = verify_active_renderer()


def make_context_current(env):
    context = getattr(env.sim, "_render_context_offscreen", None)
    if context is None:
        raise RuntimeError("LIBERO offscreen render context is unavailable")
    context.gl_ctx.make_current()
