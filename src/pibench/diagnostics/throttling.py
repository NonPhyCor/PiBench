import subprocess
import time

#bit 0-3 represent what is happening and 16-19 represent what has happened since boot(atleast once)
THROTTLE_FLAGS = {
    0b00000000000000000001: 'Under-voltage detected',
    0b00000000000000000010: 'ARM frequency capped',
    0b00000000000000000100: 'Currently throttled (thermal)',
    0b00000000000000001000: 'Soft temperature limit active',
    0b00010000000000000000: 'Under-voltage occurred previously',
    0b00100000000000000000: 'ARM frequency capping occurred previously',
    0b01000000000000000000: 'Throttling occurred previously',
    0b10000000000000000000: 'Soft temperature limit occurred previously',
}

_last_poll_ts = 0.0
_last_result = None


def reset_throttle_cache() -> None:
    """Clear the cached vcgencmd result so the next poll queries hardware."""
    global _last_poll_ts, _last_result
    _last_poll_ts = 0.0
    _last_result = None


def get_throttled_status(min_interval_s: float = 1.0) -> dict:
    global _last_poll_ts, _last_result
    if _last_result is not None and (time.monotonic() - _last_poll_ts) < min_interval_s:
        return dict(_last_result)

    #try except requirement: running on pi works, else raises error
    try:
        raw_output=subprocess.check_output(['vcgencmd','get_throttled']).decode('utf-8').strip() #output format: throttled=0x0....
        hex_val=int(raw_output.split('=')[1],16)
        active_issues=[]
        historical_issues=[]

        for mask,desc in THROTTLE_FLAGS.items():
            #check with each bitmask which issues are happening and have happened
            if mask&hex_val:
                if mask<0x10000:    active_issues+=[desc]
                else:   historical_issues+=[desc]
        _last_result = {
            'hex':hex_val,#hexnumber:Raw flags hex value
            'is_throttled_now':bool(hex_val&0b1111),#bool:Currently throttled or not
            'active_issues':active_issues,#List[String]:List of active issues
            'historical_issues':historical_issues#List[String]:List of previous issues
        }
        _last_poll_ts = time.monotonic()
        return dict(_last_result)
    except Exception as e:
        _last_poll_ts = time.monotonic()
        _last_result = {
            'error':str(e),
            'hex':None,
            'is_throttled_now':False,
            'active_issues':[],
            'historical_issues':[]
        }
        return dict(_last_result)

if __name__=='__main__':
    print(get_throttled_status())