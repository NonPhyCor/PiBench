import time
from .base import BaseWorkload


class IdleWorkload(BaseWorkload):
    def __init__(self,model_name="idle",num_threads=4,**kwargs):
        super().__init__(model_name,num_threads)

    def prepare(self):
        pass

    def run(self,duration_s):
        t_start=time.perf_counter()
        time.sleep(duration_s)
        measured=time.perf_counter()-t_start

        return {
            "work_unit_name":"idle_second",
            "work_units_completed":round(measured,3),
            "measured_duration_s":round(measured,3),
            "throughput_per_sec":1.0,
            "latency_mean_ms":None,
            "latency_std_ms":None,
            "latency_p50_ms":None,
            "latency_p95_ms":None,
            "latency_p99_ms":None,
            "ttft_mean_ms":None,
            "requests_failed":0,
        }

    def metadata(self):
        return {
            "backend":"idle",
            "model_name":self.model_name,
            "model_path":None,
            "category":"baseline",
            "precision":"NA",
            "model_size_mb":None,
            "input_shapes":[],
            "input_dtypes":[],
            "num_threads":self.num_threads,
        }
