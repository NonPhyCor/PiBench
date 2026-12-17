import threading
import time
import csv
import json
import argparse
import os
import re
import hashlib
import platform
import subprocess
import importlib.metadata
from pathlib import Path
from typing import Any, Dict, List

# Mocks are opt-in only so missing modules never silently fake real Pi data
ALLOW_MOCK = os.environ.get("PIBENCH_ALLOW_MOCK", "0") == "1"

try:
    from hardware.person1 import get_vitals, init_sensors, close_sensors
except ImportError:
    try:
        from person1 import get_vitals, init_sensors, close_sensors
    except ImportError as e:
        if not ALLOW_MOCK:
            raise ImportError(
                "hardware.person1 not found. Set PIBENCH_ALLOW_MOCK=1 to run with mock sensors."
            ) from e
        print("WARNING: person1 not found, using MOCK sensors (PIBENCH_ALLOW_MOCK=1)")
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
    from workloads import BaseWorkload, create_workload

    # wrapper to call teammate create_workload function with all needed args
    def build_workload(backend, model, threads, model_name=None, precision="NA", category="baseline", group=None, think=None):
        if backend == "idle":
            return create_workload("idle", num_threads=threads)
        if backend == "tflite":
            kwargs = {
                "model_path": model,
                "model_name": model_name or Path(model).stem,
                "precision": precision,
                "category": category,
                "num_threads": threads,
            }
            if group is not None:
                kwargs["group"] = group
            return create_workload("tflite", **kwargs)
        if backend == "ollama":
            kwargs = {
                "model_name": model,
                "display_name": model_name or model,
                "precision": precision,
                "category": category,
                "num_threads": threads,
            }
            if think is not None:
                kwargs["think"] = think
            return create_workload("ollama", **kwargs)
        raise ValueError(f"Unknown backend: {backend}")
except ImportError as e:
    if not ALLOW_MOCK:
        raise ImportError(
            "workloads package not found. Set PIBENCH_ALLOW_MOCK=1 to run with mock workloads."
        ) from e
    print("WARNING: workloads not found, using MOCK workloads (PIBENCH_ALLOW_MOCK=1)")
    class BaseWorkload:
        def __init__(self, backend="idle", model=None, threads=4):
            self.backend = backend
            self.model = model
            self.threads = threads
        def prepare(self):
            pass
        def check_group(self):
            return True, ""
        def run(self, duration=1):
            time.sleep(duration)
            return {'status': 'completed'}
        def cleanup(self):
            pass
        def metadata(self):
            return {"backend": self.backend, "model": self.model, "threads": self.threads}

    def build_workload(backend, model, threads, model_name=None, precision="NA", category="baseline", group=None, think=None):
        return BaseWorkload(backend, model, threads)

try:
    from diagnostics import poll_diagnostics, prime_psutil
except ImportError as e:
    if not ALLOW_MOCK:
        raise ImportError(
            "diagnostics module not found. Set PIBENCH_ALLOW_MOCK=1 to run with mock diagnostics."
        ) from e
    print("WARNING: diagnostics not found, using MOCK diagnostics (PIBENCH_ALLOW_MOCK=1)")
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

# save fingerprint after reading it once
cached_env_fingerprint = None


def start_hardware_sensors():
    global sensors_ready
    if not sensors_ready:
        ok = init_sensors()
        if not ok:
            print("Warning: Failed to initialise INA219")
        sensors_ready = True


# load default duration_s / repeats for a group from models/groups.json
def load_group_config(group_name: str) -> dict:
    if not group_name:
        return {}
    candidates = [
        Path("models/groups.json"),
        Path(__file__).resolve().parent / "models" / "groups.json",
    ]
    for p in candidates:
        if p.exists():
            with open(p, "r") as f:
                data = json.load(f)
            return data.get(group_name, {})
    return {}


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


# make short hash from input shapes and dtypes
def make_input_signature(w_meta: dict) -> str:
    shapes = w_meta.get("input_shapes")
    dtypes = w_meta.get("input_dtypes")
    text = json.dumps([shapes, dtypes])
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]


# collect pi hardware and software info once per session
def get_env_fingerprint() -> dict:
    global cached_env_fingerprint
    if cached_env_fingerprint is not None:
        return cached_env_fingerprint

    board_model = "unknown"
    try:
        f = open("/proc/device-tree/model", "r")
        board_model = f.read().replace("\x00", "").strip()
        f.close()
    except Exception:
        pass

    ram_total_mb = 0
    try:
        f = open("/proc/meminfo", "r")
        for line in f:
            if line.startswith("MemTotal:"):
                parts = line.split()
                ram_total_mb = int(int(parts[1]) / 1024)
                break
        f.close()
    except Exception:
        pass

    os_release = platform.platform()
    try:
        f = open("/etc/os-release", "r")
        for line in f:
            if line.startswith("PRETTY_NAME="):
                os_release = line.split("=", 1)[1].strip().strip('"')
                break
        f.close()
    except Exception:
        pass

    firmware = "unknown"
    try:
        out = subprocess.run(["vcgencmd", "version"], capture_output=True, text=True, timeout=5)
        if out.returncode == 0:
            firmware = hashlib.sha1(out.stdout.strip().encode("utf-8")).hexdigest()[:8]
    except Exception:
        pass

    litert_ver = "not_installed"
    for pkg in ["ai-edge-litert", "tflite-runtime", "tensorflow"]:
        try:
            litert_ver = importlib.metadata.version(pkg)
            break
        except Exception:
            pass

    ollama_ver = "not_installed"
    try:
        out = subprocess.run(["ollama", "--version"], capture_output=True, text=True, timeout=5)
        if out.returncode == 0:
            raw_ver = (out.stdout or "") + "\n" + (out.stderr or "")
            # keep only the version number so stopped-server warnings don't change the hash
            match = re.search(r"version\s+(?:is\s+)?v?(\d+\.\d+(?:\.\d+)*)", raw_ver, re.IGNORECASE)
            if match:
                ollama_ver = match.group(1)
            else:
                lines = [ln.strip() for ln in raw_ver.splitlines() if ln.strip() and "could not connect" not in ln.lower()]
                ollama_ver = lines[0] if lines else "unknown"
    except Exception:
        pass

    fp = {
        "board_model": board_model,
        "ram_total_mb": ram_total_mb,
        "kernel": platform.release(),
        "os_release": os_release,
        "firmware": firmware,
        "cpu_governor": read_cpu_governor(),
        "python_version": platform.python_version(),
        "litert_version": litert_ver,
        "ollama_version": ollama_ver,
    }
    raw = json.dumps(fp, sort_keys=True)
    fp["hash"] = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]

    cached_env_fingerprint = fp
    return fp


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
    run_info: dict = None,
    group: str = None
) -> dict:
    if run_info is None:
        run_info = {}

    if group is None:
        group = run_info.get("group")

    # make sure i2c sensors are initialized before reading
    start_hardware_sensors()

    # local variables for this run only
    vitals_log = [] #list to keep logs
    log_lock = threading.Lock()
    stop_event = threading.Event()
    error_count = [0] #put in list so thread can change it
    backend_name = run_info.get("backend", "unknown")

    bg_thread = None
    stats = {}
    cooldown_timed_out = False
    start_temp = 0.0
    w_meta = run_info
    input_sig = ""
    env_fp = {}
    t_start_mono = 0.0

    # wrap prepare() onwards so cleanup() runs even if prepare() or check_group() fails
    try:
        # 1. setup model and warmup before cooldown so start_temp_c reflects actual run start
        workload.prepare()

        # stop right away if tflite model does not fit the group shape
        if group is not None and backend_name == "tflite" and hasattr(workload, "check_group"):
            ok, reason = workload.check_group()
            if not ok:
                raise RuntimeError("Model not compatible with group: " + str(reason))

        # grab metadata and input signature right after prepare
        if hasattr(workload, "metadata"):
            w_meta = workload.metadata()
        else:
            w_meta = run_info
        input_sig = make_input_signature(w_meta)
        env_fp = get_env_fingerprint()

        # 2. cooldown check (after prepare/warmup)
        curr_vitals = get_vitals()
        curr_temp = curr_vitals.get('temperature_c', 0.0)

        if backend_name == "idle" and curr_temp <= cooldown_temp:
            start_temp = float(curr_temp)
            cooldown_timed_out = False
        else:
            start_temp = wait_for_cooldown(cooldown_temp)
            cooldown_timed_out = start_temp > cooldown_temp

        # 3. prime diagnostics
        prime_psutil()

        # 4. record start time and start background thread
        t_start_mono = time.perf_counter()
        bg_thread = threading.Thread(
            target=run_sensors,
            args=(stop_event, vitals_log, log_lock, t_start_mono, sample_interval_s, error_count),
            name="Sensors"
        )
        bg_thread.start()

        # 5. run workload
        stats = workload.run(duration_s)
    except Exception as e:
        print(f"Workload failed: {e}")
        raise
    finally:
        stop_event.set()
        if bg_thread is not None:
            bg_thread.join()
        workload.cleanup()

    end_time = time.perf_counter()
    total_duration = end_time - t_start_mono

    # 6. do math and write output files
    os.makedirs(str(output_dir), exist_ok=True)

    total_energy = compute_trapezoidal_energy(vitals_log)

    saw_throttle = False
    saw_under_voltage = False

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

            # check if board throttled or dropped voltage during run
            th_val = item.get("throttled_now")
            if th_val is True or th_val == 1 or str(th_val).strip().lower() == "true":
                saw_throttle = True

            raw_hex = item.get("throttle_raw_hex")
            if raw_hex is not None and str(raw_hex).strip() != "":
                try:
                    raw_val = int(str(raw_hex).strip(), 16)
                    if (raw_val & 0x1) != 0:
                        saw_under_voltage = True
                except ValueError:
                    pass

        avg_watts = watts_sum / len(vitals_log)
    else:
        avg_watts = 0.0
        peak_watts = 0.0
        max_temp = start_temp

    is_valid = True
    invalid_reason = ""
    if saw_throttle and saw_under_voltage:
        is_valid = False
        invalid_reason = "throttled_now and under_voltage (0x1) detected"
    elif saw_throttle:
        is_valid = False
        invalid_reason = "throttled_now detected during run"
    elif saw_under_voltage:
        is_valid = False
        invalid_reason = "under_voltage (0x1) detected during run"

    if is_valid and stats.get("requests_failed", 0) > 0:
        is_valid = False
        invalid_reason = "requests_failed=" + str(stats["requests_failed"])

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

    # write summary.json matching contract d schema plus new group fields
    telemetry_summary = {
        "run_id": os.path.basename(str(output_dir)),
        "tag": tag,
        "repeat_index": repeat_idx,
        "group": group,
        "input_signature": input_sig,
        "env_fingerprint": env_fp,
        "valid": is_valid,
        "invalid_reason": invalid_reason,
        "host_info": {
            "cpu_governor": env_fp.get("cpu_governor", read_cpu_governor()),
            "start_temp_c": round(start_temp, 2),
            "cooldown_target_c": float(cooldown_temp),
            "cooldown_timed_out": cooldown_timed_out,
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

    print(f"Benchmark Complete! Run {repeat_idx} (valid={is_valid})")
    print(f"Total Duration: {total_duration:.2f} seconds")
    print(f"Average Watts: {avg_watts:.2f}")
    print(f"Total Energy: {total_energy:.2f} Joules")
    print(f"Samples Collected: {len(vitals_log)}")
    if cooldown_timed_out:
        print(f"Warning: cooldown timed out (started at {start_temp:.2f}C > {cooldown_temp:.2f}C)")
    if not is_valid:
        print(f"Warning: run marked invalid -> {invalid_reason}")

    return telemetry_summary


#Main thread function
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["idle", "tflite", "ollama"], required=True)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--precision", type=str, default="NA")
    parser.add_argument("--category", type=str, default="baseline")
    parser.add_argument("--group", type=str, default=None)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--runs", type=int, default=None)
    parser.add_argument("--sample-interval", type=float, default=0.1)
    parser.add_argument("--cooldown-temp", type=float, default=48.0)
    parser.add_argument("--tag", type=str, default="active_cooler")
    parser.add_argument("--output-root", type=str, default="results")
    args = parser.parse_args()

    # fall back to groups.json defaults when --duration or --runs is omitted
    group_cfg = load_group_config(args.group) if args.group else {}
    duration_s = args.duration if args.duration is not None else float(group_cfg.get("duration_s", 120.0))
    runs = args.runs if args.runs is not None else int(group_cfg.get("repeats", 3))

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
        "threads": args.threads,
        "group": args.group
    }

    start_hardware_sensors()
    try:
        for i in range(1, runs + 1):
            print(f"\n--- Running {clean_name} run {i} of {runs} (duration={duration_s}s) ---")
            # try up to 3 times total (2 retries if throttled, under-voltage, or requests failed)
            for attempt in range(1, 4):
                workload = build_workload(
                    args.backend,
                    args.model,
                    args.threads,
                    model_name=clean_name,
                    precision=args.precision,
                    category=args.category,
                    group=args.group,
                )
                ts_str = time.strftime("%Y%m%d_%H%M%S")
                folder_name = f"{ts_str}_{args.backend}_{clean_name}_{args.precision}_t{args.threads}_run{i}"
                out_path = Path(os.path.join(args.output_root, folder_name))

                result = run_single_benchmark(
                    workload=workload,
                    duration_s=duration_s,
                    sample_interval_s=args.sample_interval,
                    output_dir=out_path,
                    repeat_idx=i,
                    tag=args.tag,
                    cooldown_temp=args.cooldown_temp,
                    run_info=run_info,
                    group=args.group,
                )
                if result.get("valid", True):
                    break
                if attempt < 3:
                    print(f"Run invalid ({result.get('invalid_reason')}), retrying {attempt}/2...")
                    time.sleep(1)
                else:
                    print("Run still invalid after 2 retries, moving on.")
    finally:
        close_sensors()


if __name__ == "__main__":
    main()