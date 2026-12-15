import os
import json
import time
import numpy as np
from ai_edge_litert.interpreter import Interpreter
from .base import BaseWorkload

GROUPS_PATH=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"models","groups.json")


class TFLiteWorkload(BaseWorkload):
    def __init__(self,model_path,model_name,precision,category,num_threads=4,warmup_runs=15,seed=42,config_path=None,group=None,**kwargs):
        super().__init__(model_name,num_threads)
        self.precision=precision
        self.category=category
        self.warmup_runs=warmup_runs
        self.seed=seed
        self.stages=[]
        self.input_shapes=[]
        self.input_dtypes=[]

        self.group=group
        self.rules=[]
        self.std_shape=None
        if group:
            with open(GROUPS_PATH) as f:
                groups=json.load(f)
            if group not in groups:
                raise RuntimeError("Unknown group: "+group+", known groups: "+str(list(groups)))
            spec=groups[group]["input"]
            self.rules=spec.get("value_rules",[])
            self.seed=spec.get("seed",seed)
            if "shapes" in spec:
                self.std_shape=list(spec["shapes"].values())[0]
            elif "seq_len" in spec:
                self.std_shape=[1,spec["seq_len"]]

        if isinstance(model_path,str) and model_path.endswith(".json"):
            config_path=model_path

        self.config={}
        self.base_dir=""
        if config_path:
            with open(config_path) as f:
                self.config=json.load(f)
            self.base_dir=os.path.dirname(os.path.abspath(config_path))

        if "stages" in self.config:
            self.stage_paths=[os.path.join(self.base_dir,p) for p in self.config["stages"]]
        elif isinstance(model_path,list):
            self.stage_paths=model_path
        else:
            self.stage_paths=model_path.split(",")

        if isinstance(model_path,list):
            model_path=",".join(model_path)
        self.model_path=model_path

    def make_input(self,name,shape,dtype,rng):
        samples=self.config.get("sample_inputs",{})
        if name in samples:
            return np.load(os.path.join(self.base_dir,samples[name])).astype(dtype)

        if self.group:
            rng=np.random.default_rng(self.seed)

        spec=self.config.get("input_specs",{}).get(name)
        if spec is None:
            spec={}
            if dtype!=np.uint8 and dtype!=np.int8:
                for rule in self.rules:
                    if rule["match"]=="*" or rule["match"] in name.lower():
                        spec=rule
                        break
        is_mask=any(w in name.lower() for w in ("mask","segment","type"))

        if dtype==np.float32:
            return rng.uniform(spec.get("min",0.0),spec.get("max",1.0),size=shape).astype(np.float32)
        elif dtype==np.uint8:
            low,high=0,255
        elif dtype==np.int8:
            low,high=-128,127
        elif dtype==np.int32 or dtype==np.int64:
            low,high=1,999
        else:
            return np.zeros(shape,dtype=dtype)

        if is_mask:
            low,high=0,1
        low=spec.get("min",low)
        high=spec.get("max",high)
        return rng.integers(low,high+1,size=shape).astype(dtype)

    def prepare(self):
        rng=np.random.default_rng(self.seed)
        self.stages=[]
        self.input_shapes=[]
        self.input_dtypes=[]
        all_names=[]

        for path in self.stage_paths:
            if not os.path.exists(path):
                raise RuntimeError("Model file not found: "+path)

            try:
                interp=Interpreter(model_path=path,num_threads=self.num_threads)
                interp.allocate_tensors()
            except Exception as e:
                raise RuntimeError(path+" failed to load. A common cause is Flex/custom ops, re-export the model with TFLITE_BUILTINS only. Original error: "+str(e))

            quant=any(t["dtype"] in (np.int8,np.uint8) and len(t["quantization_parameters"]["scales"])>0 for t in interp.get_tensor_details())
            if self.precision.upper()=="INT8" and not quant:
                print("WARNING: "+path+" is labelled INT8 but has no quantized tensors")
            if self.precision.upper()=="FP32" and quant:
                print("WARNING: "+path+" is labelled FP32 but has quantized tensors")

            keys=self.config.get("signatures",list(interp.get_signature_list()))
            if len(keys)<=1:
                keys=[None]

            for key in keys:
                if key is None:
                    runner=None
                    in_d={d["name"]:d for d in interp.get_input_details()}
                else:
                    runner=interp.get_signature_runner(key)
                    in_d=runner.get_input_details()
                all_names+=list(in_d)

                wires={}
                if self.stages:
                    prev_out=self.stages[-1]["out_d"]
                    explicit=self.config.get("wiring",[])
                    k=len(self.stages)-1
                    if k<len(explicit):
                        wires=explicit[k]
                    else:
                        for n,d in in_d.items():
                            for on,od in prev_out.items():
                                if on in wires.values() or od["dtype"]!=d["dtype"]:
                                    continue
                                if len(od["shape"])==len(d["shape"]) and all(s==o or s<=0 for s,o in zip(d["shape_signature"],od["shape"])):
                                    wires[n]=on
                                    break

                inputs={}
                resized=False
                for n,d in in_d.items():
                    if n in wires:
                        shape=[int(s) for s in prev_out[wires[n]]["shape"]]
                    else:
                        shape=[int(s) for s in d["shape_signature"]]
                        given=self.config.get("input_shapes",{}).get(n)
                        if given:
                            shape=given
                        if n in self.config.get("sample_inputs",{}):
                            shape=list(np.load(os.path.join(self.base_dir,self.config["sample_inputs"][n]),mmap_mode="r").shape)
                        for a in range(len(shape)):
                            if shape[a]<=0:
                                if a==0:
                                    shape[a]=1
                                elif self.std_shape and len(self.std_shape)==len(shape):
                                    shape[a]=self.std_shape[a]
                                elif len(shape)<4:
                                    shape[a]=128
                                else:
                                    shape[a]=224

                    if runner is None and shape!=[int(s) for s in d["shape"]]:
                        interp.resize_tensor_input(d["index"],shape)
                        resized=True

                    if n not in wires:
                        dtype=np.dtype(d["dtype"])
                        inputs[n]=self.make_input(n,shape,dtype,rng)
                        self.input_shapes.append(shape)
                        self.input_dtypes.append(dtype.name)

                if resized:
                    interp.allocate_tensors()

                if runner is None:
                    for n,arr in inputs.items():
                        interp.set_tensor(in_d[n]["index"],arr)
                    out_d={d["name"]:d for d in interp.get_output_details()}
                else:
                    out_d=runner.get_output_details()

                self.stages.append({
                    "interp":interp,
                    "runner":runner,
                    "in_d":in_d,
                    "out_d":out_d,
                    "wires":wires,
                    "inputs":inputs,
                })

        for section in ("input_shapes","input_specs","sample_inputs"):
            for n in self.config.get(section,{}):
                if n not in all_names:
                    raise RuntimeError(n+" in "+section+" is not a model input, valid names: "+str(all_names))

        for _ in range(self.warmup_runs):
            self.invoke_all()

    def invoke_all(self):
        outs={}
        last=len(self.stages)-1

        for k,s in enumerate(self.stages):
            if s["runner"] is None:
                for n,src in s["wires"].items():
                    s["interp"].set_tensor(s["in_d"][n]["index"],outs[src])
                s["interp"].invoke()
                if k<last:
                    outs={n:s["interp"].get_tensor(d["index"]) for n,d in s["out_d"].items()}
            else:
                feed=dict(s["inputs"])
                for n,src in s["wires"].items():
                    feed[n]=outs[src]
                outs=s["runner"](**feed)

    def run(self,duration_s):
        if not self.stages:
            raise RuntimeError("prepare() must be called before run()")

        latencies_ms=[]
        t_loop_start=time.perf_counter()

        while time.perf_counter()-t_loop_start<duration_s:
            t0=time.perf_counter()
            self.invoke_all()
            t1=time.perf_counter()
            latencies_ms.append((t1-t0)*1000.0)

        measured=time.perf_counter()-t_loop_start

        if not latencies_ms:
            raise RuntimeError("No inferences completed in "+str(duration_s)+"s")

        lat=np.array(latencies_ms)
        n=len(latencies_ms)

        return {
            "work_unit_name":"inference",
            "work_units_completed":n,
            "measured_duration_s":round(measured,3),
            "throughput_per_sec":round(n/measured,3),
            "latency_mean_ms":round(float(lat.mean()),3),
            "latency_std_ms":round(float(lat.std()),3),
            "latency_p50_ms":round(float(np.percentile(lat,50)),3),
            "latency_p95_ms":round(float(np.percentile(lat,95)),3),
            "latency_p99_ms":round(float(np.percentile(lat,99)),3),
            "ttft_mean_ms":None,
            "requests_failed":0,
        }

    def metadata(self):
        size=sum(os.path.getsize(p) for p in self.stage_paths if os.path.exists(p))

        return {
            "backend":"tflite",
            "model_name":self.model_name,
            "model_path":self.model_path,
            "category":self.category,
            "precision":self.precision,
            "model_size_mb":round(size/(1024*1024),2),
            "input_shapes":self.input_shapes,
            "input_dtypes":self.input_dtypes,
            "num_threads":self.num_threads,
        }

    def check_group(self):
        if self.std_shape is None:
            return False,"no group with a standard input shape was set"

        bad=[sh for sh in self.input_shapes if sh!=self.std_shape]
        if bad:
            return False,"input shapes "+str(bad)+" differ from the "+self.group+" standard "+str(self.std_shape)
        return True,""

    def cleanup(self):
        self.stages=[]
        super().cleanup()
