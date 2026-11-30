def f(n):
  print(f"Start f({n})")
  for i in range(n):
    yield i
    print(f"Resume after yielding {i}")

def main1():
  g = f(10)
  print(f"g: {g}\n")

  print(f"Received {g.send(None)}\n")
  print(f"Received {g.send(None)}\n")
  print(f"Received {g.send(None)}\n")

print("==================")
print("main1")
print("==================")
main1()


class Future:
  def __init__(self, n):
    self._n = n
    print(f"Created Future({n})")

  def __await__(self):
    print(f"Start Future.__await__(fut)")
    for i in range(self._n):
      yield i
      print(f"Resume after yielding {i}")

async def main2():
  fut = Future(10)
  await fut

print("==================")
print("main2")
print("==================")
m = main2()
print(f"Received {m.send(None)}\n")
print(f"Received {m.send(None)}\n")
print(f"Received {m.send(None)}\n")