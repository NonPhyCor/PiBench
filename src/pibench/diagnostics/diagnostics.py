try:
    from .throttling import get_throttled_status
    from .sys_inspector import get_system_vitals
except ImportError:
    from throttling import get_throttled_status
    from sys_inspector import get_system_vitals
import psutil

def poll_diagnostics():
    vitals=get_system_vitals()
    throttle=get_throttled_status()
    raw_hex = 'NA' if throttle.get('hex') is None else f"0x{throttle['hex']:x}"
    return{
        'throttled_now':throttle['is_throttled_now'],
        'throttle_reasons':'; '.join(throttle['active_issues']) or 'Nominal',
        'historical_flags':'; '.join(throttle['historical_issues']) or 'None',
        'throttle_raw_hex':raw_hex,
        'ram_used_mb':vitals['ram_used_mb'],
        'ram_percent':vitals['ram_percent'],
        'swap_used_mb':vitals['swap_used_mb'],
        'swap_percent':vitals['swap_percent'],
        'cpu_percent':vitals['cpu_percent'],
        'avg_clock_mhz':vitals['avg_clock_mhz'],
        'core_clocks_mhz':','.join(str(i) for i in vitals['core_freqs_mhz'])
    }

#Priming required to set baseline for cpu, so first row in csv doesnt show 0
def prime_psutil():
    psutil.cpu_percent(interval=None)

if __name__=='__main__':
    print(poll_diagnostics())