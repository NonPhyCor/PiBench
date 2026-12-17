import json
import argparse
import os
import time
from pathlib import Path
from benchmark import build_workload, run_single_benchmark, close_sensors


# read models from json file
def load_manifest(path):
    if not os.path.exists(path):
        print(f"Manifest not found: {path}")
        return []
    with open(path, "r") as f:
        data = json.load(f)
    if isinstance(data, dict):
        return data.get("models", [])
    return data


# read group defaults (duration_s, repeats) from groups.json
def load_groups(path):
    if not os.path.exists(path):
        print(f"Groups file not found: {path}")
        return {}
    with open(path, "r") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, default="models/manifest.json")
    parser.add_argument("--group", type=str, default=None)
    parser.add_argument("--filter", type=str, default=None)
    parser.add_argument("--ablation", choices=["threads", "cooling"], default=None)
    parser.add_argument("--runs", type=int, default=None)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--sample-interval", type=float, default=0.1)
    parser.add_argument("--cooldown-temp", type=float, default=48.0)
    parser.add_argument("--tag", type=str, default="active_cooler")
    parser.add_argument("--output-root", type=str, default="results")
    args = parser.parse_args()

    all_models = load_manifest(args.manifest)
    groups_path = os.path.join(os.path.dirname(args.manifest) or ".", "groups.json")
    groups_data = load_groups(groups_path)

    # filter by group first if user gave --group
    if args.group is not None:
        grp = args.group.strip().lower()
        models = []
        for m in all_models:
            if m.get("group", "").strip().lower() == grp:
                models.append(m)
    else:
        models = all_models

    # filter models if user typed a filter word
    if args.filter is not None:
        word = args.filter.lower()
        filtered = []
        for m in models:
            name_str = m.get("model_name", "").lower()
            model_str = m.get("model", "").lower()
            cat_str = m.get("category", "").lower()
            if (word in name_str) or (word in model_str) or (word in cat_str):
                filtered.append(m)
        models = filtered

    if len(models) == 0:
        print("Warning: no models matched the given group/filter.")
        return

    # check if doing ablation tests
    if args.ablation == "threads":
        thread_list = [1, 2, 4]
    else:
        thread_list = [None]

    if args.ablation == "cooling":
        tag_list = ["passive_cooler", "active_cooler"]
    else:
        tag_list = [args.tag]

    try:
        # outer loop over cooling tag so physical cooler only swaps once
        for idx, cur_tag in enumerate(tag_list):
            if args.ablation == "cooling":
                if idx == 0:
                    print(f"Make sure '{cur_tag}' is installed before starting.")
                else:
                    input(f"\nSwap cooler to '{cur_tag}', then press Enter to continue...")

            # 1. run 60s idle baseline for this cooling tag
            print(f"=== Starting 60s Idle Baseline ({cur_tag}) ===")
            for attempt in range(1, 4):
                idle_w = build_workload(
                    "idle",
                    None,
                    4,
                    model_name="idle_baseline",
                    precision="NA",
                    category="baseline",
                )
                idle_info = {
                    "backend": "idle",
                    "model": "",
                    "model_name": "idle_baseline",
                    "precision": "NA",
                    "category": "baseline",
                    "threads": 4,
                    "group": None
                }
                ts_str = time.strftime("%Y%m%d_%H%M%S")
                idle_folder = f"{ts_str}_idle_idle_baseline_NA_t4_run1"
                idle_out = Path(os.path.join(args.output_root, idle_folder))

                result = run_single_benchmark(
                    workload=idle_w,
                    duration_s=60.0,
                    sample_interval_s=args.sample_interval,
                    output_dir=idle_out,
                    repeat_idx=1,
                    tag=cur_tag,
                    cooldown_temp=args.cooldown_temp,
                    run_info=idle_info,
                    group=None
                )
                if result.get("valid", True):
                    break
                if attempt < 3:
                    print(f"Idle run invalid ({result.get('invalid_reason')}), retrying {attempt}/2...")
                    time.sleep(1)
                else:
                    print("Idle baseline still invalid after 2 retries, moving on.")

            # 2. loop through all models and repeats
            for m in models:
                backend = m["backend"]
                model_id = m["model"]
                default_name = os.path.splitext(os.path.basename(model_id))[0].replace(":", "_")
                model_name = m.get("model_name", default_name)
                precision = m.get("precision", "NA")
                category = m.get("category", "unknown")
                base_threads = m.get("threads", 4)
                entry_group = m.get("group") or args.group
                entry_think = m.get("think")

                # use CLI args if passed, else manifest duration / groups.json defaults
                g_cfg = groups_data.get(entry_group, {}) if entry_group else {}
                dur = args.duration if args.duration is not None else float(m.get("duration", g_cfg.get("duration_s", 120.0)))
                num_runs = args.runs if args.runs is not None else int(g_cfg.get("repeats", 3))

                if backend == "tflite" and not os.path.exists(model_id):
                    print(f"Skipping {model_name}: file not found ({model_id})")
                    continue

                # skip individual failing models without killing the rest of the suite
                try:
                    for t_val in thread_list:
                        if t_val is not None:
                            threads = t_val
                        else:
                            threads = base_threads

                        for r in range(1, num_runs + 1):
                            print(f"\n=== Running {model_name} | tag={cur_tag} | threads={threads} | run {r}/{num_runs} (duration={dur}s) ===")
                            # try up to 3 times total (2 retries if throttled, under-voltage, or requests failed)
                            for attempt in range(1, 4):
                                w = build_workload(
                                    backend,
                                    model_id,
                                    threads,
                                    model_name=model_name,
                                    precision=precision,
                                    category=category,
                                    group=entry_group,
                                    think=entry_think,
                                )
                                info = {
                                    "backend": backend,
                                    "model": model_id,
                                    "model_name": model_name,
                                    "precision": precision,
                                    "category": category,
                                    "threads": threads,
                                    "group": entry_group
                                }
                                ts_str = time.strftime("%Y%m%d_%H%M%S")
                                folder = f"{ts_str}_{backend}_{model_name}_{precision}_t{threads}_run{r}"
                                out_dir = Path(os.path.join(args.output_root, folder))

                                result = run_single_benchmark(
                                    workload=w,
                                    duration_s=dur,
                                    sample_interval_s=args.sample_interval,
                                    output_dir=out_dir,
                                    repeat_idx=r,
                                    tag=cur_tag,
                                    cooldown_temp=args.cooldown_temp,
                                    run_info=info,
                                    group=entry_group
                                )
                                if result.get("valid", True):
                                    break
                                if attempt < 3:
                                    print(f"Run invalid ({result.get('invalid_reason')}), retrying {attempt}/2...")
                                    time.sleep(1)
                                else:
                                    print(f"{model_name} run {r} failed after 2 retries, moving on.")
                except Exception as e:
                    print(f"{model_name} skipped: {e}")
                    continue

    except KeyboardInterrupt:
        print("\nStopped by user! Keeping finished runs.")
    finally:
        print("Closing sensors...")
        close_sensors()


if __name__ == "__main__":
    main()