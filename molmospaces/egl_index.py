"""Print the EGL device index of a CUDA device, for MUJOCO_EGL_DEVICE_ID: python molmospaces/egl_index.py <cuda index>"""
import ctypes
import sys

from mujoco.egl import egl_ext

EGL_CUDA_DEVICE_NV = 0x323A

egl = ctypes.CDLL("libEGL.so.1")
egl.eglGetProcAddress.restype = ctypes.c_void_p
query = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_long))(
    egl.eglGetProcAddress(b"eglQueryDeviceAttribEXT"))
for index, device in enumerate(egl_ext.eglQueryDevicesEXT()):
    cuda = ctypes.c_long(-1)
    if query(ctypes.cast(device, ctypes.c_void_p).value, EGL_CUDA_DEVICE_NV, ctypes.byref(cuda)) and cuda.value == int(sys.argv[1]):
        print(index)
        sys.exit()
sys.exit(f"no EGL device for CUDA device {sys.argv[1]}")
