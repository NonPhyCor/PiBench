import json
import requests
import time
import os
import argparse

URL = "http://127.0.0.1:11434/api/generate"
TAGS_URL = "http://127.0.0.1:11434/api/tags"
MODEL="qwen2.5:0.5b-instruct-q8_0"
PROMPT="Explain the entire working of a tinyml like i am a 5 year old child"

body_dict={
    "model":MODEL,
    "prompt":PROMPT,
    "stream":True,
    "options":{
        "num_thread":4,
        "num_predict":100,
        "temperature":0,
        "seed":42,
    },
}


def check_ready():
    try:
        r=requests.get(TAGS_URL,timeout=10)
        r.raise_for_status()
    except Exception as e:
        raise RuntimeError("Cannot reach Ollama: "+str(e))

    names=[m.get("name") for m in r.json().get("models",[])]
    if MODEL not in names:
        raise RuntimeError(MODEL+" not found, installed models: "+str(names))


def run(request_id,warmup):
    result={
        "request_id":request_id,
        "warmup":warmup,
        "start_epoch":None,
        "end_epoch":None,
        "ttft_ms":None,
        "tokens_generated":None,
        "tokens_every_sec":None,
        "error":None,
    }

    result["start_epoch"]=time.time()
    t_start=time.perf_counter()
    t_first=None
    final=None

    try:
        with requests.post(URL,json=body_dict,stream=True,timeout=120) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                piece=json.loads(line)
                if piece.get("error"):
                    raise RuntimeError(piece["error"])
                if t_first is None and piece.get("response"):
                    t_first=time.perf_counter()
                if piece.get("done"):
                    final=piece
                    break

    except Exception as e:
        result["end_epoch"]=time.time()
        result["error"]=str(e)
        return result

    result["end_epoch"]=time.time()

    if final is None:
        result["error"]="incomplete"
        return result

    result["tokens_generated"]=final["eval_count"]
    
    if t_first:
        result["ttft_ms"]=round((t_first-t_start)*1000,2)
    if final.get("eval_duration"):
        result["tokens_every_sec"]=round(final["eval_count"]/(final["eval_duration"]/1e9),3)

    return result


def summarize(results,total_time):
    measured=[r for r in results if not r["warmup"] and r["error"] is None and r["tokens_generated"] and r["tokens_every_sec"]]

    tokens=sum(r["tokens_generated"] for r in measured)
    gen_time=sum(r["tokens_generated"]/r["tokens_every_sec"] for r in measured)
    ttfts=[r["ttft_ms"] for r in measured if r["ttft_ms"] is not None]

    summary={
        "total_duration":round(total_time,3),
        "total_tokens":sum(r["tokens_generated"] or 0 for r in results),
        "measured_tokens":tokens,
        "avg_tokens_per_sec":round(tokens/gen_time,3) if gen_time else None,
        "avg_ttft_ms":round(sum(ttfts)/len(ttfts),2) if ttfts else None,
        "requests_completed":len(measured),
        "requests_failed":sum(1 for r in results if r["error"] is not None),
        "warmup_discarded":True,
    }
    return summary


def run_workload(duration=60):
    check_ready()

    results=[]
    start=time.time()
    failures=0
    i=0

    try:
        while True:
            if i>0 and time.time()-start>=duration:
                break

            res=run(i,i==0)
            results.append(res)

            if res["error"] is not None:
                failures+=1
                if failures>=3:
                    print("Stopping: 3 failures in a row")
                    break
            else:
                failures=0

            i+=1
    except KeyboardInterrupt:
        print("Keyboard Interrupt Raised, Returning partial results")

    total=time.time()-start
    return {"summary":summarize(results,total),"requests":results}


def save_results(out,path):
    folder=os.path.dirname(os.path.abspath(path))
    os.makedirs(folder,exist_ok=True)
    with open(path,"w") as f:
        json.dump(out,f,indent=2)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--duration",type=float,default=60)
    parser.add_argument("--out",default=None)
    parser.add_argument("--num-predict",type=int,default=None)
    parser.add_argument("--num-thread",type=int,default=None)
    args=parser.parse_args()

    if args.num_predict is not None:
        body_dict["options"]["num_predict"]=args.num_predict
    if args.num_thread is not None:
        body_dict["options"]["num_thread"]=args.num_thread

    try:
        out=run_workload(args.duration)
    except RuntimeError as e:
        print("ERROR:",e)
        raise SystemExit(1)

    print(json.dumps(out["summary"],indent=2))

    if args.out:
        save_results(out,args.out)
        print("Saved to ",args.out)