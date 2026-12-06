import gc
from abc import ABC,abstractmethod


class BaseWorkload(ABC):
    def __init__(self,model_name,num_threads=4,**kwargs):
        self.model_name=model_name
        self.num_threads=num_threads

    @abstractmethod
    def prepare(self):
        pass

    @abstractmethod
    def run(self,duration_s):
        pass

    @abstractmethod
    def metadata(self):
        pass

    def cleanup(self):
        gc.collect()
