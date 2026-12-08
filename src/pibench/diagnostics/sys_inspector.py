import psutil
UNIT_MB=1024*1024


def prime_inspector() -> None:
    """Prime psutil CPU percentage baseline so the first sample is non-zero."""
    psutil.cpu_percent(interval=None)


def get_system_vitals():
    mem=psutil.virtual_memory()
    swap=psutil.swap_memory()
    cpuutil=psutil.cpu_percent(interval=None)
    freqs=psutil.cpu_freq(percpu=True)
    percore=[round(core.current,2) for core in freqs] if freqs else []

    return {
        # RAM Metrics
        "ram_used_mb":round((mem.total-mem.available)/UNIT_MB,2),#float:Actual RAM used by OS + Model in Megabytes
        "ram_total_mb":round(mem.total/UNIT_MB,2),#float:Total physical memory installed
        "ram_percent":mem.percent,#float:Overall RAM utilization percentage
        # Swap/Thrashing Metrics
        "swap_used_mb":round(swap.used/UNIT_MB,2),#float:Swap space consumed in Megabytes (should ideally be 0.0)
        "swap_percent":swap.percent,#float:Swap usage percentage
        # Compute Load & Clocks
        "cpu_percent":cpuutil,#float:Non-blocking total CPU load percentage
        "core_freqs_mhz":percore,#List[Float]:Current clock for each of the 4 cores
        "avg_clock_mhz":sum(percore)/len(percore) if percore else 0.0#float:Average frequency across all active cores (convenient for single-line charts)
    }

if __name__=='__main__':
    print(get_system_vitals())