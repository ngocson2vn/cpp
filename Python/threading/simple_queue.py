import threading
from collections import deque

class SimpleQueue(object):
  def __init__(self):
    self.items = deque()
    self.lock = threading.Lock()
    self.cond = threading.Condition(self.lock)

  def put(self, item):
    with self.lock:
      self.items.append(item)
      self.cond.notify()

  def get(self):
    with self.lock:
      while not self.items:
        print("[getter] release lock and wait")
        self.cond.wait()
        print("[getter] resume")

      print("[getter] got an item")
      return self.items.popleft()


def consumer(q: SimpleQueue):
  data = q.get()
  print(f"Consumed {data}")

def producer(q: SimpleQueue):
  q.put("item0")

q = SimpleQueue()
ct = threading.Thread(target=consumer, args=(q,))
ct.start()

pt = threading.Thread(target=producer, args=(q,))
pt.start()

ct.join()
pt.join()
print("DONE")
