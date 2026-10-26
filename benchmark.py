import threading
import time
import csv
from typing import Any, Dict, List

# Fallback to mock implementations if real files are missing
try:
    from person1 import get_vitals
except ImportError:
    print("Modules person1 and person2 not found!, using mock for testing")
    def get_vitals() -> Dict[str, Any]:
        return {
            'timestamp': time.perf_counter(),
            'watts': 5.0  # Simulates this power reading
        }

try:
    from person2 import run_workload
except ImportError:
    # Fallback implementation if person2.py is missing
    def run_workload():
        time.sleep(10)  # This simulates a 10 second workload


vitals_log = [] #list to keep logs 
log_lock = threading.Lock()
stop_event = threading.Event()

# Function to run Person1 

def run_sensors(stop_event):
    while not stop_event.is_set():
        vitals = get_vitals()
        try:
            if vitals is not None:
                with log_lock:
                    vitals_log.append(vitals) #using lock to prevent race conditions

        except Exception as e:
            pass
            
        time.sleep(0.1) #sleep for 100ms

#Main thread function 

def run_benchmark():
    bg_thread = threading.Thread(target=run_sensors, args=(stop_event,), name="Sensors")

    start_time = time.perf_counter()  # Record start time

    bg_thread.start()  # Starting thread

    try:
        run_workload()  # Running person2 workload
    except Exception as e:
        print(f"Workload failed: {e}")
        stop_event.set()  # Signal thread to stop on error

    stop_event.set()  # Stop event for race conditions
    bg_thread.join()  # Wait for sensor thread to finish

    end_time = time.perf_counter()  # Record end time

    total_duration = end_time - start_time

    # Calculate average watts
    if vitals_log:
        avg_watts = sum(item['watts'] for item in vitals_log) / len(vitals_log)
    else:
        avg_watts = 0

    total_energy = avg_watts * total_duration  # Total energy consumption

    # Prepare CSV data
    csv_data = []
    for item in vitals_log:
        csv_row = {
            'timestamp': item['timestamp'],
            'watts': item['watts']
        }
        csv_data.append(csv_row)

    # Write to CSV file and handle exception if unable to write
    try:
        with open('results.csv', 'w', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=['timestamp', 'watts'])
            writer.writeheader()
            writer.writerows(csv_data)
    except IOError as e:
        print(f"Failed to write CSV: {e}")

    # Print benchmark results
    print(f"Benchmark Complete!")
    print(f"Total Duration: {total_duration:.2f} seconds")
    print(f"Average Watts: {avg_watts:.2f}")
    print(f"Total Energy: {total_energy:.2f} Watt-seconds")
    print(f"Samples Collected: {len(vitals_log)}")


if __name__ == "__main__":
    run_benchmark()