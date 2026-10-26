from throttling import get_throttled_status
from sys_inspector import get_system_vitals

def poll_diagnostics():
    vitals=get_system_vitals()
    throttle=get_throttled_status()

    return{
        'throttled_now':throttle['is_throttled_now'],
        'throttle_reasons':'; '.join(throttle['active_issues']) or 'Nominal',
        'historical_flags':'; '.join(throttle['historical_issues']) or 'None',
        'throttle_raw_hex':str(throttle.get('hex', 0)),
        'ram_used_mb':vitals['ram_used_mb'],
        'ram_percent':vitals['ram_percent'],
        'swap_used_mb':vitals['swap_used_mb'],
        'swap_percent':vitals['swap_percent'],
        'cpu_percent':vitals['cpu_percent'],
        'avg_clock_mhz':vitals['avg_clock_mhz'],
        'core_clocks_mhz':','.join(str(i) for i in vitals['core_freqs_mhz'])
    }

if __name__=='__main__':
    print(poll_diagnostics())