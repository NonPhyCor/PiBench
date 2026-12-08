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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, default="models/manifest.json")
    parser.add_argument("--filter", type=str, default=None)
    parser.add_argument("--ablation", choices=["threads", "cooling"], default=None)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--duration", type=float, default=120.0)
    parser.add_argument("--sample-interval", type=float, default=0.1)
    parser.add_argument("--cooldown-temp", type=float, default=48.0)
    parser.add_argument("--tag", type=str, default="active_cooler")
    parser.add_argument("--output-root", type=str, default="results")
    args = parser.parse_args()

    all_models = load_manifest(args.manifest)

    # filter models if user typed a filter word
    models = []
    if args.filter is not None:
        word = args.filter.lower()
        for m in all_models:
            name_str = m.get("model_name", "").lower()
            model_str = m.get("model", "").lower()
            cat_str = m.get("category", "").lower()
            if (word in name_str) or (word in model_str) or (word in cat_str):
                models.append(m)
    else:
        models = all_models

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
        # 1. run 60s idle baseline for each cooling tag in tag_list
        for idle_tag in tag_list:
            print(f"=== Starting 60s Idle Baseline ({idle_tag}) ===")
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
                "threads": 4
            }
            ts_str = time.strftime("%Y%m%d_%H%M%S")
            idle_folder = f"{ts_str}_idle_idle_baseline_NA_t4_run1"
            idle_out = Path(os.path.join(args.output_root, idle_folder))

            run_single_benchmark(
                workload=idle_w,
                duration_s=60.0,
                sample_interval_s=args.sample_interval,
                output_dir=idle_out,
                repeat_idx=1,
                tag=idle_tag,
                cooldown_temp=args.cooldown_temp,
                run_info=idle_info
            )

        # 2. loop through all models and repeats
        for m in models:
            backend = m["backend"]
            model_id = m["model"]
            default_name = os.path.splitext(os.path.basename(model_id))[0].replace(":", "_")
            model_name = m.get("model_name", default_name)
            precision = m.get("precision", "NA")
            category = m.get("category", "unknown")
            base_threads = m.get("threads", 4)
            dur = m.get("duration", args.duration)

            for cur_tag in tag_list:
                for t_val in thread_list:
                    if t_val is not None:
                        threads = t_val
                    else:
                        threads = base_threads

                    for r in range(1, args.runs + 1):
                        print(f"\n=== Running {model_name} | tag={cur_tag} | threads={threads} | run {r}/{args.runs} ===")
                        w = build_workload(
                            backend,
                            model_id,
                            threads,
                            model_name=model_name,
                            precision=precision,
                            category=category,
                        )
                        info = {
                            "backend": backend,
                            "model": model_id,
                            "model_name": model_name,
                            "precision": precision,
                            "category": category,
                            "threads": threads
                        }
                        ts_str = time.strftime("%Y%m%d_%H%M%S")
                        folder = f"{ts_str}_{backend}_{model_name}_{precision}_t{threads}_run{r}"
                        out_dir = Path(os.path.join(args.output_root, folder))

                        run_single_benchmark(
                            workload=w,
                            duration_s=dur,
                            sample_interval_s=args.sample_interval,
                            output_dir=out_dir,
                            repeat_idx=r,
                            tag=cur_tag,
                            cooldown_temp=args.cooldown_temp,
                            run_info=info
                        )

    except KeyboardInterrupt:
        print("\nStopped by user! Keeping finished runs.")
    finally:
        print("Closing sensors...")
        close_sensors()


if __name__ == "__main__":
    main()