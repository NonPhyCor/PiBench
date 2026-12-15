import os
import sys
import json
import time
import argparse
import requests

ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0,ROOT)

from pibench.workloads import create_workload
from pibench.scripts.pull_models import sha256_of,ollama_tags,OLLAMA


def check_tflite(entry,threads):
    path=entry["model"]

    if not os.path.exists(path):
        return False,"file not found"
    want=entry.get("sha256","")
    if want and sha256_of(path)!=want:
        return False,"checksum mismatch"

    w=create_workload("tflite",model_path=path,model_name=entry["model_name"],precision=entry["precision"],category=entry["category"],num_threads=threads,warmup_runs=1,group=entry.get("group"))
    try:
        w.prepare()
        stats=w.run(1.0)
        meta=w.metadata()
    except Exception as e:
        return False,str(e)[:200]
    finally:
        w.cleanup()

    ok,why=w.check_group()
    if not ok:
        return False,why
    if stats["work_units_completed"]<1:
        return False,"no inference completed"

    return True,str(meta["model_size_mb"])+" MB, "+str(stats["work_units_completed"])+" inferences in 1 s"


def check_ollama(entry,threads):
    tag=entry["model"]

    try:
        tags=ollama_tags()
    except Exception as e:
        return False,"Ollama not reachable: "+str(e)
    if tag not in tags:
        return False,"tag not installed"

    w=create_workload("ollama",model_name=tag,display_name=entry["model_name"],precision=entry["precision"],category=entry["category"],num_predict=8,num_threads=threads,think=entry.get("think"))
    try:
        w.prepare()
    except Exception as e:
        return False,str(e)[:200]
    finally:
        try:
            requests.post(OLLAMA+"/api/generate",json={"model":tag,"keep_alive":0},timeout=30)
        except Exception:
            pass

    return True,str(w.model_size_mb)+" MB, generated 8 tokens"


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--manifest",default="models/manifest.json")
    parser.add_argument("--group",default=None)
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--skip-tflite",action="store_true")
    parser.add_argument("--skip-ollama",action="store_true")
    args=parser.parse_args()

    os.chdir(ROOT)
    with open(args.manifest) as f:
        entries=json.load(f)["models"]
    if args.group:
        entries=[e for e in entries if e.get("group")==args.group]

    status={}
    for i,entry in enumerate(entries):
        name=entry["model_name"]
        if entry["backend"]=="tflite" and args.skip_tflite:
            continue
        if entry["backend"]=="ollama" and args.skip_ollama:
            continue

        print("["+str(i+1)+"/"+str(len(entries))+"] "+name+" ...")
        t0=time.time()
        if entry["backend"]=="tflite":
            ok,msg=check_tflite(entry,args.threads)
        else:
            ok,msg=check_ollama(entry,args.threads)
        status[name]=(ok,msg)
        print("  "+("PASS" if ok else "FAIL")+" ("+str(round(time.time()-t0,1))+" s) "+msg)

    checked=[e for e in entries if e["model_name"] in status]

    base_ok={}
    for e in checked:
        base_ok[e["base_model"]]=base_ok.get(e["base_model"],True) and status[e["model_name"]][0]

    errors=[]
    warnings=[]
    for e in checked:
        name=e["model_name"]
        base=e["base_model"]
        if status[name][0]:
            continue

        fallbacks=sorted(set(x["base_model"] for x in checked if x.get("fallback_for")==base))
        if e.get("optional"):
            warnings.append((name,status[name][1]+" (optional model)"))
        elif e.get("fallback_for") and base_ok.get(e["fallback_for"]):
            warnings.append((name,status[name][1]+" (fallback, not needed)"))
        elif fallbacks and all(base_ok.get(b) for b in fallbacks):
            warnings.append((name,status[name][1]+" (covered by fallback "+", ".join(fallbacks)+")"))
        else:
            errors.append((name,status[name][1]))

    passed=sum(1 for v in status.values() if v[0])
    print("")
    print("passed "+str(passed)+" of "+str(len(status)))
    for name,msg in warnings:
        print("  WARN "+name+": "+msg)
    for name,msg in errors:
        print("  FAIL "+name+": "+msg)

    if errors:
        print("NOT READY: "+str(len(errors))+" required model(s) unusable")
    else:
        print("READY: all required models are present and usable")

    raise SystemExit(1 if errors else 0)
