import asyncio

async def producer(q, n_jobs, n_consumers):
    for i in range(1, n_jobs + 1):
        await q.put(i)                 # pauses if the queue is full
        # print(f"Created job {i}")
    for _ in range(n_consumers):
        await q.put(None)              # one "stop" signal per consumer


async def consumer(q):
    while True:
        job = await q.get()            # pauses if the queue is empty
        if job is None:
            break
        await asyncio.sleep(1.0)       # pretend to do I/O work
        print(f"Processed job {job}")


async def main():
    q = asyncio.Queue()
    N_JOBS = 32
    N_CONSUMERS = 8
    async with asyncio.TaskGroup() as tg:
        for _ in range(N_CONSUMERS):
            tg.create_task(consumer(q))
        tg.create_task(producer(q, n_jobs=N_JOBS, n_consumers=N_CONSUMERS))

asyncio.run(main())