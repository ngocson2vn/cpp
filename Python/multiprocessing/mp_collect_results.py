import time
import multiprocessing as mp

STATS = {
  0: "SUCCESS",
  1: "FAILURE"
}

def slow_compute(i):
  time.sleep(3)
  return STATS[0]

results = mp.Queue()
def collect_results(args):
  res = slow_compute(args)
  results.put(res)


def main():
  NPROCS = 10
  procs = [mp.Process(target=collect_results, args=(i,)) for i in range(NPROCS)]
  for p in procs:
    p.start()

  for _ in range(NPROCS):
    print(results.get())  

  for p in procs:
    p.join()

if __name__ == "__main__":
  main()
