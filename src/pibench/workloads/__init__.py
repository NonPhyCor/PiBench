from .base import BaseWorkload


def create_workload(backend,**kwargs):
    if backend=="idle":
        from .idle_runner import IdleWorkload
        return IdleWorkload(**kwargs)

    if backend=="tflite":
        from .tflite_runner import TFLiteWorkload
        return TFLiteWorkload(**kwargs)

    if backend=="ollama":
        from .ollama_runner import OllamaWorkload
        if "num_threads" in kwargs:
            kwargs["num_thread"]=kwargs.pop("num_threads")
        return OllamaWorkload(**kwargs)

    raise ValueError("Unknown backend: "+str(backend))
