import multiprocessing as mp
from multiprocessing.sharedctypes import Synchronized

def worker(counter):
  with counter.get_lock():
    counter.value += 1

def main():
  NPROCS = 10
  counter: Synchronized = mp.Value('i', 0)
  procs = [mp.Process(target=worker, args=(counter, )) for i in range(NPROCS)]
  for p in procs:
    p.start()
  for p in procs:
    p.join()

  print(f"Counter value: {counter.value}")

if __name__ == "__main__":
  mp.set_start_method("spawn")
  main()
