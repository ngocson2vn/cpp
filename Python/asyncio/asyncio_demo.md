# asyncio_demo.py
Source: [./asyncio_demo.py](./asyncio_demo.py)

### At t = 0s

1. `asyncio.run(main())` creates the event loop, wraps `main()` in Task M, and puts Task M's first step on the ready queue. The loop starts and runs Task M, which calls `send(None)` into `main()`.
2. `fetch_data(id=1, timeout=30)` only **creates** a coroutine. None of its lines run.
3. `asyncio.create_task(...)` wraps that coroutine in task1 and puts task1's first step on the ready queue. **task1 doesn't run yet**, because Task M still has control.
4. `print("Created task1\n")`, then `print("await fetch_data(2)")`.
5. `fetch_data(id=2, timeout=3)` creates a coroutine, and `await` **runs it immediately**: `print("Executing fetch_data(2)")`, then `print("Pausing fetch_data(2)\n")`.
6. `await asyncio.sleep(3)`: `sleep` creates **Future F2**, sets an alarm for t = 3, and awaits F2. F2's `__await__` runs `yield self`.
7. F2 floats up: through `sleep`, through `fetch_data(2)`, through `res2 = await fetch_data(...)` in `main`, and comes out of `send(None)` in **Task M**. Task M registers "wake me" on F2 and ends its turn.
8. The loop takes the next item on the ready queue, task1's step, and calls `send(None)` into `fetch_data(1)`: `print("Executing fetch_data(1)")`, then `print("Pausing fetch_data(1)\n")`.
9. `await asyncio.sleep(30)` creates **Future F1** with an alarm for t = 30. F1 floats up through `sleep` and `fetch_data(1)`, and stops at **task1**, not at Task M. task1 registers "wake me" on F1 and ends its turn.
10. The ready queue is empty. The earliest alarm is t = 3, so the loop sleeps in the OS for about 3 seconds.

### At t = 3s

11. The alarm fills F2, which puts Task M's "wake up" on the ready queue.
12. The loop runs it, and `send(None)` goes **down** the chain:
    - `main` resumes at `res2 = await fetch_data(...)`,
    - which resumes `fetch_data(2)` at `await asyncio.sleep(timeout)`,
    - which resumes `sleep`,
    - which resumes F2's `__await__`. That returns `None`, and `sleep` returns `None`.
13. `fetch_data(2)` continues: `print("Resuming fetch_data(2)")`, then `return "Data 2"`.
14. That return goes **one** level up: `res2 = "Data 2"`. `main` continues with `print("res2 = Data 2\n")`, then `print("Waiting task1")`.
15. `await task1`: task1 is a Task, not a coroutine, so Python calls its `__await__` (the Future one). task1 isn't done, so it runs `yield self`. **task1 itself** floats up through `main` to Task M. Task M registers "wake me" on task1 and ends its turn.
16. The ready queue is empty. The next alarm is t = 30, so the loop sleeps for about 27 seconds.

### At t = 30s

17. The alarm fills F1, which puts task1's "wake up" on the ready queue.
18. The loop runs it, and `send(None)` goes down into `fetch_data(1)`, `sleep` and F1's `__await__`. `fetch_data(1)` continues: `print("Resuming fetch_data(1)")`, then `return "Data 1"`.
19. That return reaches **task1**, which stores `"Data 1"` as its result. task1 is now **done**, and that puts Task M's "wake up" on the ready queue.
20. The loop runs Task M, and `send(None)` goes down into `main` at `res1 = await task1`. task1's `__await__` continues after `yield self` and runs `return self.result()`, which gives `"Data 1"`.
21. `res1 = "Data 1"`, then `print("res1 = Data 1")`. `main` returns, Task M is done, and `asyncio.run` closes the loop.

The total is about **30s, not 33s**, because the two sleeps overlap.

---

### NOTE

1. **On `create_task`:** the task *is* put on the ready queue immediately, but it's **not** executed right away. It runs only when Task M pauses and the loop gets control back (step 8). Until then, `main` keeps running.
2. **On `fetch_data`:** the Future floats up to **the Task running that chain**, which isn't always the main Task. For `fetch_data(2)` it's Task M. For `fetch_data(1)` it's **task1** (step 9).
3. **On `res2 = await fetch_data(...)`:** before anything pauses, `await` **runs `fetch_data(2)`'s lines immediately**. That's why "Executing fetch_data(2)" is printed *before* "Executing fetch_data(1)", even though task1 was created first.

One small wording point: calling `asyncio.sleep(timeout)` doesn't yield by itself. It only creates a coroutine. The yield happens inside it, at `yield self` in the Future's `__await__`, once it's being awaited.
