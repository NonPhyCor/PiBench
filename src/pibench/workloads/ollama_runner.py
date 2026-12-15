import json
import time
import requests
import numpy as np
from .base import BaseWorkload

PROMPTS=(
    "Summarize the main idea of photosynthesis in three short sentences for a middle school student.",
    "Explain why the sky looks blue during the day but turns orange and red at sunset.",
    "Write a Python function that checks whether a string is a palindrome and explain how it works.",
    "A train travels 120 kilometres in two hours. Explain step by step how to find its average speed.",
    "Describe the difference between a process and a thread in an operating system with a simple example.",
    "Explain how a neural network learns from data as if you are talking to a complete beginner.",
    "Summarize the main causes of the French Revolution in a few clear sentences.",
    "Write a SQL query that returns the top five customers by total order amount and explain each clause.",
    "Explain what quantization does to a machine learning model and why it helps on small devices.",
    "If all bloops are razzies and all razzies are lazzies, are all bloops lazzies? Explain your reasoning.",
    "Describe how a hash table stores and looks up values and what happens when two keys collide.",
    "Explain the difference between latency and throughput using an everyday example like a water pipe.",
)


class OllamaWorkload(BaseWorkload):
    def __init__(self,model_name,precision,prompts=PROMPTS,num_predict=128,num_thread=4,temperature=0.0,seed=42,base_url="http://127.0.0.1:11434",category="slm",display_name=None,think=None,**kwargs):
        super().__init__(model_name,num_thread)
        self.precision=precision
        self.prompts=prompts
        self.req_idx=0
        self.num_predict=num_predict
        self.num_thread=num_thread
        self.temperature=temperature
        self.seed=seed
        self.url=base_url+"/api/generate"
        self.tags_url=base_url+"/api/tags"
        self.category=category
        self.display_name=display_name or model_name
        self.think=think
        self.model_size_mb=None

    def single_request(self):
        body={
            "model":self.model_name,
            "prompt":self.prompts[self.req_idx%len(self.prompts)],
            "stream":True,
            "keep_alive":"10m",
            "options":{
                "num_thread":self.num_thread,
                "num_predict":self.num_predict,
                "temperature":self.temperature,
                "seed":self.seed,
            },
        }

        self.req_idx+=1

        if self.think is not None:
            body["think"]=self.think

        result={
            "ttft_ms":None,
            "tokens_generated":None,
            "token_latency_ms":None,
            "error":None,
        }

        t_start=time.perf_counter()
        t_first=None
        final=None

        try:
            with requests.post(self.url,json=body,stream=True,timeout=120) as resp:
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
            result["error"]=str(e)
            return result

        if final is None:
            result["error"]="incomplete"
            return result

        result["tokens_generated"]=final["eval_count"]

        if t_first:
            result["ttft_ms"]=round((t_first-t_start)*1000,2)
        if final.get("eval_duration") and final["eval_count"]:
            result["token_latency_ms"]=final["eval_duration"]/1e6/final["eval_count"]

        return result

    def prepare(self):
        try:
            r=requests.get(self.tags_url,timeout=10)
            r.raise_for_status()
        except Exception as e:
            raise RuntimeError("Cannot reach Ollama: "+str(e))

        models=r.json().get("models",[])
        names=[m.get("name") for m in models]
        if self.model_name not in names:
            raise RuntimeError(self.model_name+" not found, installed models: "+str(names))

        for m in models:
            if m.get("name")==self.model_name and m.get("size"):
                self.model_size_mb=round(m["size"]/(1024*1024),2)

        res=self.single_request()
        if res["error"] is not None:
            raise RuntimeError("Warmup request failed: "+res["error"])

    def run(self,duration_s):
        total_tokens=0
        latencies_ms=[]
        ttfts=[]
        self.req_idx=0
        failed=0
        consecutive=0

        t_loop_start=time.perf_counter()

        while time.perf_counter()-t_loop_start<duration_s:
            res=self.single_request()

            if res["error"] is not None:
                failed+=1
                consecutive+=1
                if consecutive>=3:
                    print("Stopping: 3 failures in a row")
                    break
                continue

            consecutive=0
            total_tokens+=res["tokens_generated"]
            if res["token_latency_ms"] is not None:
                latencies_ms.append(res["token_latency_ms"])
            if res["ttft_ms"] is not None:
                ttfts.append(res["ttft_ms"])

        measured=time.perf_counter()-t_loop_start

        mean=std=p50=p95=p99=ttft_mean=None
        if latencies_ms:
            lat=np.array(latencies_ms)
            mean=round(float(lat.mean()),3)
            std=round(float(lat.std()),3)
            p50=round(float(np.percentile(lat,50)),3)
            p95=round(float(np.percentile(lat,95)),3)
            p99=round(float(np.percentile(lat,99)),3)
        if ttfts:
            ttft_mean=round(sum(ttfts)/len(ttfts),2)

        return {
            "work_unit_name":"token",
            "work_units_completed":total_tokens,
            "measured_duration_s":round(measured,3),
            "throughput_per_sec":round(total_tokens/measured,3),
            "latency_mean_ms":mean,
            "latency_std_ms":std,
            "latency_p50_ms":p50,
            "latency_p95_ms":p95,
            "latency_p99_ms":p99,
            "ttft_mean_ms":ttft_mean,
            "requests_failed":failed,
        }

    def metadata(self):
        return {
            "backend":"ollama",
            "model_name":self.display_name,
            "model_path":self.model_name,
            "category":self.category,
            "precision":self.precision,
            "model_size_mb":self.model_size_mb,
            "input_shapes":[],
            "input_dtypes":[],
            "num_threads":self.num_thread,
        }
