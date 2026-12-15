import importlib.util
import os
import sys

# Windows 11 ships its own onnxruntime.dll (Windows ML, 1.17) in System32, and
# the loader resolves onnxruntime's native module against that one instead of
# the copy bundled in the wheel. The import then dies with "DLL initialization
# routine failed" or a bare access violation. Loading the bundled DLL by full
# path first makes it the one already in the process. Runs here because every
# entry point - API, tests, scripts - imports `app` before any service module.
if sys.platform == "win32":
    _spec = importlib.util.find_spec("onnxruntime")
    if _spec and _spec.origin:
        _dll = os.path.join(os.path.dirname(_spec.origin), "capi", "onnxruntime.dll")
        if os.path.exists(_dll):
            import ctypes

            ctypes.WinDLL(_dll)
