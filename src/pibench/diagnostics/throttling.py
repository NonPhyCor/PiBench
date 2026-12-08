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

CACHE_INTERVAL=1
cache_dict=None
last_record=time.monotonic()

def get_throttled_status():
    global cache_dict,last_record
    if cache_dict is not None and time.monotonic()-last_record<CACHE_INTERVAL:
        return cache_dict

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
        cache_dict= {
            'hex':hex_val,#hexnumber:Raw flags hex value
            'is_throttled_now':bool(hex_val&0b1111),#bool:Currently throttled or not
            'active_issues':active_issues,#List[String]:List of active issues
            'historical_issues':historical_issues#List[String]:List of previous issues
        }
        last_record=time.monotonic()
        return dict(cache_dict)
    except Exception as e:
        last_record=time.monotonic()
        cache_dict= {
            'error':str(e),
            'hex':None,
            'is_throttled_now':False,
            'active_issues':[],
            'historical_issues':[]
        }
        return dict(cache_dict)

if __name__=='__main__':
    print(get_throttled_status())