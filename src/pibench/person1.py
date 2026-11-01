import ctypes
import os

dir_path = os.path.dirname(os.path.realpath(__file__))
lib_path = os.path.join(dir_path, "libsensors.so")

sensors_lib = ctypes.CDLL(lib_path)

class VitalsStruct(ctypes.Structure):
    _fields_ = [
        ("timestamp", ctypes.c_double),
        ("temperature_c", ctypes.c_double),
        ("voltage_v", ctypes.c_double),
        ("current_ma", ctypes.c_double),
        ("power_w", ctypes.c_double),
    ]

sensors_lib.get_vitals.restype = VitalsStruct

def get_vitals():
    c_data = sensors_lib.get_vitals()
    return {
        "timestamp": c_data.timestamp,
        "temperature_c": c_data.temperature_c,
        "voltage_v": c_data.voltage_v,
        "current_ma": c_data.current_ma,
        "power_w": c_data.power_w,
        "watts": c_data.power_w,
    }
