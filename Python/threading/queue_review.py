from threading import Thread
import queue
from queue import Queue
import time

g_done = False

def producer(jobs: Queue, N_JOBS: int, N_CONSUMERS: int):
  for i in range(N_JOBS):
    jobs.put(i)
  
  # Stop signal
  jobs.put(None)

def consumer(jobs: Queue):
  global g_done
  while True:
    try:
      job_id = jobs.get(timeout=0.1)
      if not job_id:
        g_done = True
        return
      time.sleep(0.1) # Simulate job processing time
      print(f"Processed job {job_id}")
    except queue.Empty:
      if g_done:
        return

def main():
  N_JOBS: int = 1024
  N_CONSUMERS: int = 32
  jobs = Queue()
  producer_thread = Thread(target=producer, args=(jobs, N_JOBS, N_CONSUMERS))
  producer_thread.start()

  consumer_threads = [
    Thread(target=consumer, args=(jobs, )) for _ in range(N_CONSUMERS)
  ]

  for c in consumer_threads:
    c.start()
  for c in consumer_threads:
    c.join()
  producer_thread.join()

if __name__ == "__main__":
  main()
