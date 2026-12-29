"""Non-root probe for MacBook Air M4 AppleSPUHIDDevice (IMU/ALS) & AppleLMUController."""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import subprocess
import sys
from typing import Any


def probe_ioreg(class_name: str) -> dict[str, Any]:
    try:
        out = subprocess.check_output(["ioreg", "-l", "-w0", "-c", class_name], text=True, timeout=5)
    except Exception as exc:
        return {"found": False, "error": repr(exc), "devices": []}

    devices: list[dict[str, Any]] = []
    cur: dict[str, Any] = {}
    for line in out.splitlines():
        if f"class {class_name}" in line:
            if cur:
                devices.append(cur)
            cur = {"header": line.strip()}
            continue
        if not cur:
            continue
        for key in ("PrimaryUsagePage", "PrimaryUsage", "Product", "Manufacturer", "LocationID"):
            if f'"{key}" =' in line:
                cur[key] = line.split("=", 1)[1].strip()
    if cur:
        devices.append(cur)
    return {"found": len(devices) > 0, "count": len(devices), "devices": devices}


def probe_hid_non_root_open() -> dict[str, Any]:
    """Tests whether IOHIDManager can enumerate & open AppleSPUHIDDevice without sudo."""
    if sys.platform != "darwin":
        return {"supported": False, "reason": "not macOS"}
    try:
        iokit_path = ctypes.util.find_library("IOKit")
        cf_path = ctypes.util.find_library("CoreFoundation")
        if not iokit_path or not cf_path:
            return {"supported": False, "reason": "IOKit/CoreFoundation not found"}
        iokit = ctypes.cdll.LoadLibrary(iokit_path)
        cf = ctypes.cdll.LoadLibrary(cf_path)

        iokit.IOHIDManagerCreate.restype = ctypes.c_void_p
        iokit.IOHIDManagerCreate.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        iokit.IOHIDManagerOpen.restype = ctypes.c_int32
        iokit.IOHIDManagerOpen.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        iokit.IOHIDManagerSetDeviceMatching.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        iokit.IOHIDManagerCopyDevices.restype = ctypes.c_void_p
        iokit.IOHIDManagerCopyDevices.argtypes = [ctypes.c_void_p]
        iokit.IOHIDManagerClose.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        cf.CFSetGetCount.restype = ctypes.c_long
        cf.CFSetGetCount.argtypes = [ctypes.c_void_p]
        cf.CFRelease.argtypes = [ctypes.c_void_p]

        mgr = iokit.IOHIDManagerCreate(None, 0)
        if not mgr:
            return {"supported": False, "reason": "IOHIDManagerCreate returned NULL"}
        iokit.IOHIDManagerSetDeviceMatching(mgr, None)
        kr = iokit.IOHIDManagerOpen(mgr, 0)
        if kr != 0:
            cf.CFRelease(mgr)
            return {
                "supported": True,
                "open_status": f"0x{kr & 0xFFFFFFFF:08x}",
                "non_root_open_ok": False,
                "note": "kIOReturnNotPermitted / requires root or Input Monitoring",
            }
        dev_set = iokit.IOHIDManagerCopyDevices(mgr)
        count = int(cf.CFSetGetCount(dev_set)) if dev_set else 0
        if dev_set:
            cf.CFRelease(dev_set)
        iokit.IOHIDManagerClose(mgr, 0)
        cf.CFRelease(mgr)
        return {
            "supported": True,
            "open_status": "0x00000000",
            "non_root_open_ok": True,
            "visible_hid_devices": count,
        }
    except Exception as exc:
        return {"supported": False, "error": repr(exc)}


def main() -> None:
    spu = probe_ioreg("AppleSPUHIDDevice")
    lmu = probe_ioreg("AppleLMUController")
    hid_open = probe_hid_non_root_open()

    usages = set()
    for d in spu.get("devices", []):
        up = d.get("PrimaryUsagePage")
        u = d.get("PrimaryUsage")
        if up and u:
            usages.add((up, u, d.get("Product", "")))

    report = {
        "AppleSPUHIDDevice": spu,
        "AppleLMUController": lmu,
        "unique_spu_usages": sorted(list(usages)),
        "has_accel_0xFF00_3": any("65280" in p and u == "3" for p, u, _ in usages),
        "has_gyro_0xFF00_9": any("65280" in p and u == "9" for p, u, _ in usages),
        "has_als_0xFF00_4": any("65280" in p and u == "4" for p, u, _ in usages),
        "non_root_hid_open": hid_open,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
