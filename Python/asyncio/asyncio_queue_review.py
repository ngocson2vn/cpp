import asyncio

async def producer(jobs, N_JOBS, N_CONSUMERS):
    for i in range(N_JOBS):
        await jobs.put(i)
    for i in range(N_CONSUMERS):
        await jobs.put(None)

async def consumer(jobs):
    while True:
        job = await jobs.get()
        if not job:
            break
        await asyncio.sleep(1.0)
        print(f"Processed job {job}")

async def main():
    N_JOBS = 32
    N_CONSUMERS = 8
    jobs = asyncio.Queue()
    async with asyncio.TaskGroup() as tg:
        for _ in range(N_CONSUMERS):
            tg.create_task(consumer(jobs))
        tg.create_task(producer(jobs, N_JOBS, N_CONSUMERS))

if __name__ == "__main__":
    asyncio.run(main())
