import time
import ctypes
import os

dir_path = os.path.dirname(os.path.realpath(__file__))
lib_path = os.path.join(dir_path, "libsensors.so")

sensors_lib = ctypes.CDLL(lib_path)

sensors_lib.sensors_init.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_double]
sensors_lib.sensors_init.restype = ctypes.c_int

sensors_lib.sensors_close.argtypes = []
sensors_lib.sensors_close.restype = None

class VitalsStruct(ctypes.Structure):
    _fields_ = [
        ("timestamp", ctypes.c_double),
        ("temperature_c", ctypes.c_double),
        ("voltage_v", ctypes.c_double),
        ("current_ma", ctypes.c_double),
        ("power_w", ctypes.c_double),
        ("sensor_ok", ctypes.c_int),
    ]
sensors_lib.get_vitals.argtypes = []
sensors_lib.get_vitals.restype = VitalsStruct

def get_vitals():
    c_data = sensors_lib.get_vitals()
    return {
        "timestamp": c_data.timestamp,
        "temperature_c": c_data.temperature_c,
        "voltage_v": c_data.voltage_v,
        "current_ma": c_data.current_ma,
        "power_w": c_data.power_w,
        "sensor_ok": bool(c_data.sensor_ok),
    }

def init_sensors(i2c_dev: str = "/dev/i2c-1", addr: int = 0x40, shunt_ohms: float = 0.1) -> bool:
    return sensors_lib.sensors_init(i2c_dev.encode("utf-8"), addr, shunt_ohms) == 0

def close_sensors() -> None:
    sensors_lib.sensors_close()

if __name__ == "__main__":
    ok = init_sensors()
    if not ok:
        print("Warning: Failed to initialise INA219")

    try:
        for i in range(10):
            vitals = get_vitals()
            print(vitals)
            time.sleep(1.0)

    finally:
        close_sensors()

