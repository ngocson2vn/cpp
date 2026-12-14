import math
from concurrent.futures import ProcessPoolExecutor

def worker(x, y):
  return x**y

def main():
  NPROCS = 10
  ppool = ProcessPoolExecutor(NPROCS)
  results = [ppool.submit(worker, 2, i).result() for i in range(NPROCS)]
  print(f"results = {results}")

if __name__ == "__main__":
  main()
