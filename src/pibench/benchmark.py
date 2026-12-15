import threading
import time
import csv
import json
import argparse
import os
from pathlib import Path
from typing import Any, Dict, List

# Fallback to mock implementations if real files are missing
try:
    from hardware.person1 import get_vitals, init_sensors, close_sensors
except ImportError:
    try:
        from person1 import get_vitals, init_sensors, close_sensors
    except ImportError:
        print("Modules person1 not found!, using mock for testing")
        def init_sensors(i2c_dev: str = "/dev/i2c-1", addr: int = 0x40, shunt_ohms: float = 0.1) -> bool:
            return True
        def get_vitals() -> Dict[str, Any]:
            return {
                'timestamp': time.perf_counter(),
                'temperature_c': 40.0,
                'voltage_v': 5.0,
                'current_ma': 1000.0,
                'power_w': 5.0,  # Simulates this power reading
                'sensor_ok': True
            }
        def close_sensors() -> None:
            pass

try:
    from pibench.workloads import BaseWorkload, create_workload

    # wrapper to call teammate create_workload function with all needed args
    def build_workload(backend, model, threads, model_name=None, precision="NA", category="baseline"):
        if backend == "idle":
            return create_workload("idle", num_threads=threads)
        if backend == "tflite":
            return create_workload(
                "tflite",
                model_path=model,
                model_name=model_name or Path(model).stem,
                precision=precision,
                category=category,
                num_threads=threads,
            )
        if backend == "ollama":
            return create_workload(
                "ollama",
                model_name=model,
                display_name=model_name or model,
                precision=precision,
                category=category,
                num_threads=threads,
            )
        raise ValueError(f"Unknown backend: {backend}")
except ImportError:
    print("Module workloads not found!, using mock for testing")
    class BaseWorkload:
        def __init__(self, backend="idle", model=None, threads=4):
            self.backend = backend
            self.model = model
            self.threads = threads
        def prepare(self):
            pass
        def run(self, duration=1):
            time.sleep(duration)
            return {'status': 'completed'}
        def cleanup(self):
            pass
        def metadata(self):
            return {"backend": self.backend, "model": self.model, "threads": self.threads}

    def build_workload(backend, model, threads, model_name=None, precision="NA", category="baseline"):
        return BaseWorkload(backend, model, threads)

try:
    from diagnostics import poll_diagnostics, prime_psutil
except ImportError:
    print("Module diagnostics not found!, using mock for testing")
    def poll_diagnostics() -> Dict[str, Any]:
        return {
            'temperature': 25.0,
            'cpu_load': 10.5
        }
    def prime_psutil() -> None:
        pass


# exact 18 columns required by contract d
CSV_COLUMNS = [
    "timestamp",
    "elapsed_s",
    "temperature_c",
    "voltage_v",
    "current_ma",
    "power_w",
    "sensor_ok",
    "throttled_now",
    "throttle_reasons",
    "historical_flags",
    "throttle_raw_hex",
    "ram_used_mb",
    "ram_percent",
    "swap_used_mb",
    "swap_percent",
    "cpu_percent",
    "avg_clock_mhz",
    "core_clocks_mhz",
]

# track if i2c sensor was opened already
sensors_ready = False


def start_hardware_sensors():
    global sensors_ready
    if not sensors_ready:
        ok = init_sensors()
        if not ok:
            print("Warning: Failed to initialise INA219")
        sensors_ready = True


# read cpu speed mode from system file
def read_cpu_governor() -> str:
    path = "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
    try:
        f = open(path, "r")
        gov = f.read().strip()
        f.close()
        return gov
    except Exception:
        return "unknown"


# loop until temp goes down or time runs out
def wait_for_cooldown(target_temp_c: float, timeout_s: float = 300.0, poll_interval_s: float = 2.0) -> float:
    start = time.perf_counter()
    data = get_vitals()
    temp = data.get('temperature_c', 0.0)

    while temp > target_temp_c:
        now = time.perf_counter()
        if (now - start) >= timeout_s:
            print("Cooldown timed out, starting anyway")
            break
        print(f"Waiting for cooldown... temp is {temp}C, target is {target_temp_c}C")
        time.sleep(poll_interval_s)
        data = get_vitals()
        temp = data.get('temperature_c', 0.0)

    return float(temp)


# calculate energy using trapezoid rule from samples
def compute_trapezoidal_energy(samples: list[dict]) -> float:
    if len(samples) < 2:
        return 0.0

    energy = 0.0
    for i in range(len(samples) - 1):
        p1 = samples[i].get('power_w', 0.0)
        p2 = samples[i + 1].get('power_w', 0.0)
        t1 = samples[i].get('timestamp', 0.0)
        t2 = samples[i + 1].get('timestamp', 0.0)

        dt = t2 - t1
        if dt > 0:
            area = ((p1 + p2) / 2.0) * dt
            energy = energy + area

    return energy


# thread function to collect sensor values
def run_sensors(stop_event, vitals_log, log_lock, t_start_mono, sample_interval_s, err_list):
    while not stop_event.is_set():
        try:
            vitals = get_vitals()
            diag = poll_diagnostics()
            if vitals is not None and diag is not None:
                now = time.perf_counter()
                merged_data = {}
                merged_data.update(vitals)
                merged_data.update(diag)
                if 'timestamp' not in merged_data:
                    merged_data['timestamp'] = now
                merged_data['elapsed_s'] = now - t_start_mono

                with log_lock:
                    vitals_log.append(merged_data) #using lock to prevent race conditions
        except Exception as e:
            err_list[0] = err_list[0] + 1
            print(f"Warning: sensor error happened: {e}")

        time.sleep(sample_interval_s)


# run one test and save csv and json
def run_single_benchmark(
    workload: BaseWorkload,
    duration_s: float,
    sample_interval_s: float,
    output_dir: Path,
    repeat_idx: int,
    tag: str,
    cooldown_temp: float,
    run_info: dict = None
) -> dict:
    if run_info is None:
        run_info = {}

    # make sure i2c sensors are initialized before reading
    start_hardware_sensors()

    # 1. local variables for this run only
    vitals_log = [] #list to keep logs
    log_lock = threading.Lock()
    stop_event = threading.Event()
    error_count = [0] #put in list so thread can change it

    # 2. cooldown check
    backend_name = run_info.get("backend", "unknown")
    curr_vitals = get_vitals()
    curr_temp = curr_vitals.get('temperature_c', 0.0)

    if backend_name == "idle" and curr_temp <= cooldown_temp:
        start_temp = float(curr_temp)
    else:
        start_temp = wait_for_cooldown(cooldown_temp)

    # 3. prime diagnostics
    prime_psutil()

    # 4. setup model before timing starts
    workload.prepare()

    # 5. record start times
    t_start_mono = time.perf_counter()

    # 6. start background thread
    bg_thread = threading.Thread(
        target=run_sensors,
        args=(stop_event, vitals_log, log_lock, t_start_mono, sample_interval_s, error_count),
        name="Sensors"
    )
    bg_thread.start()

    # 7. run workload, re-raise if it crashes, and always clean up in finally
    stats = {}
    try:
        stats = workload.run(duration_s)
    except Exception as e:
        print(f"Workload failed: {e}")
        raise
    finally:
        stop_event.set()
        bg_thread.join()
        workload.cleanup()

    end_time = time.perf_counter()
    total_duration = end_time - t_start_mono

    # 8. do math and write output files
    os.makedirs(str(output_dir), exist_ok=True)

    total_energy = compute_trapezoidal_energy(vitals_log)

    if len(vitals_log) > 0:
        watts_sum = 0.0
        peak_watts = 0.0
        max_temp = 0.0
        for item in vitals_log:
            w_val = item.get('power_w', 0.0)
            watts_sum = watts_sum + w_val
            if w_val > peak_watts:
                peak_watts = w_val
            t_val = item.get('temperature_c', 0.0)
            if t_val > max_temp:
                max_temp = t_val
        avg_watts = watts_sum / len(vitals_log)
    else:
        avg_watts = 0.0
        peak_watts = 0.0
        max_temp = start_temp

    # write telemetry.csv with exact 18-column order
    csv_data = []
    for item in vitals_log:
        csv_row = {}
        for k in CSV_COLUMNS:
            csv_row[k] = item.get(k)
        csv_data.append(csv_row)

    csv_file_path = os.path.join(str(output_dir), "telemetry.csv")
    try:
        with open(csv_file_path, 'w', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(csv_data)
    except IOError as e:
        print(f"Failed to write CSV: {e}")

    # get metadata from workload if available
    if hasattr(workload, "metadata"):
        w_meta = workload.metadata()
    else:
        w_meta = run_info

    # write summary.json matching contract d schema
    telemetry_summary = {
        "run_id": os.path.basename(str(output_dir)),
        "tag": tag,
        "repeat_index": repeat_idx,
        "host_info": {
            "cpu_governor": read_cpu_governor(),
            "start_temp_c": round(start_temp, 2),
            "cooldown_target_c": float(cooldown_temp),
        },
        "workload_meta": w_meta,
        "workload_stats": stats,
        "telemetry_summary": {
            "sample_count": len(vitals_log),
            "sensor_errors": error_count[0],
            "wall_duration_s": round(total_duration, 4),
            "avg_power_w": round(avg_watts, 4),
            "peak_power_w": round(peak_watts, 4),
            "total_energy_j": round(total_energy, 4),
            "peak_temp_c": round(max_temp, 2),
        },
    }

    json_file_path = os.path.join(str(output_dir), "summary.json")
    try:
        with open(json_file_path, 'w') as jf:
            json.dump(telemetry_summary, jf, indent=2)
    except IOError as e:
        print(f"Failed to write JSON: {e}")

    print(f"Benchmark Complete! Run {repeat_idx}")
    print(f"Total Duration: {total_duration:.2f} seconds")
    print(f"Average Watts: {avg_watts:.2f}")
    print(f"Total Energy: {total_energy:.2f} Joules")
    print(f"Samples Collected: {len(vitals_log)}")

    return telemetry_summary


#Main thread function
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["idle", "tflite", "ollama"], required=True)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--precision", type=str, default="NA")
    parser.add_argument("--category", type=str, default="baseline")
    parser.add_argument("--duration", type=float, default=120.0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--sample-interval", type=float, default=0.1)
    parser.add_argument("--cooldown-temp", type=float, default=48.0)
    parser.add_argument("--tag", type=str, default="active_cooler")
    parser.add_argument("--output-root", type=str, default="results")
    args = parser.parse_args()

    # pick a folder name for the model
    if args.model_name is not None:
        clean_name = args.model_name
    elif args.model is not None:
        base = os.path.basename(args.model)
        clean_name = os.path.splitext(base)[0].replace(":", "_")
    else:
        clean_name = args.backend

    run_info = {
        "backend": args.backend,
        "model": args.model if args.model else "",
        "model_name": clean_name,
        "precision": args.precision,
        "category": args.category,
        "threads": args.threads
    }

    start_hardware_sensors()
    try:
        for i in range(1, args.runs + 1):
            print(f"\n--- Running {clean_name} run {i} of {args.runs} ---")
            workload = build_workload(
                args.backend,
                args.model,
                args.threads,
                model_name=clean_name,
                precision=args.precision,
                category=args.category,
            )
            ts_str = time.strftime("%Y%m%d_%H%M%S")
            folder_name = f"{ts_str}_{args.backend}_{clean_name}_{args.precision}_t{args.threads}_run{i}"
            out_path = Path(os.path.join(args.output_root, folder_name))

            run_single_benchmark(
                workload=workload,
                duration_s=args.duration,
                sample_interval_s=args.sample_interval,
                output_dir=out_path,
                repeat_idx=i,
                tag=args.tag,
                cooldown_temp=args.cooldown_temp,
                run_info=run_info
            )
    finally:
        close_sensors()


if __name__ == "__main__":
    main()