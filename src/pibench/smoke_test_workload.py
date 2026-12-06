import json
import argparse
from workloads import create_workload

CONTRACT_C=[
    "work_unit_name","work_units_completed","measured_duration_s","throughput_per_sec",
    "latency_mean_ms","latency_std_ms","latency_p50_ms","latency_p95_ms","latency_p99_ms",
    "ttft_mean_ms","requests_failed",
]
META_KEYS=[
    "backend","model_name","model_path","category","precision",
    "model_size_mb","input_shapes","input_dtypes","num_threads",
]


def check_model(entry,duration):
    if entry["backend"]=="tflite":
        w=create_workload("tflite",model_path=entry["model"],model_name=entry["model_name"],precision=entry["precision"],category=entry["category"],num_threads=4)
    else:
        w=create_workload("ollama",model_name=entry["model"],display_name=entry["model_name"],precision=entry["precision"],category=entry["category"],num_threads=4)

    try:
        w.prepare()
        stats=w.run(duration)
        meta=w.metadata()
    finally:
        w.cleanup()

    missing=[k for k in CONTRACT_C if k not in stats]+[k for k in META_KEYS if k not in meta]
    if missing:
        raise RuntimeError("missing keys: "+str(missing))
    if stats["requests_failed"]!=0:
        raise RuntimeError("requests_failed="+str(stats["requests_failed"]))
    return stats


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--manifest",default="models/manifest.json")
    parser.add_argument("--duration",type=float,default=5.0)
    args=parser.parse_args()

    with open(args.manifest) as f:
        entries=json.load(f)["models"]

    failed=0
    for entry in entries:
        try:
            stats=check_model(entry,args.duration)
            print("PASS",entry["model_name"],stats["work_units_completed"],stats["throughput_per_sec"])
        except Exception as e:
            failed+=1
            print("FAIL",entry["model_name"],str(e))

    print(len(entries)-failed,"passed,",failed,"failed")
    raise SystemExit(1 if failed else 0)
