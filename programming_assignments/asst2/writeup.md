# CS149 Assignment 2 — Building a Task Execution Library

## 1. How does the task system work?

**Thread management.** In Part A, Serial calls `runTask` for every task ID on the calling thread. Always Spawn creates up to `min(num_threads, num_total_tasks)` workers for each call to `run()` and joins them before returning. Both thread pools create their workers once in the constructor and join them in the destructor. In the spinning pool, each worker polls an atomic launch ID for new work, and the caller polls a counter until all workers finish. In the sleeping pool, workers wait on a condition variable. A new launch wakes them, and the last worker to finish signals the caller. Sleeping lets an idle worker give up the CPU between launches.

**Task assignment.** All three parallel implementations in Part A use static assignment. For a launch with `N` tasks and `W` workers, each worker gets a contiguous block of at most `ceil(N / W)` task IDs. The last block ends at `N` (exclusive). A worker that finishes early must wait for the next launch, even if another worker has a more expensive block. Part B uses dynamic assignment in the sleeping pool. When a launch becomes ready, the scheduler puts up to `min(N, W)` pointers to its record in a shared queue. A worker takes a pointer under the queue mutex, releases the mutex, and claims successive task IDs with `next_task.fetch_add(1)`. This lets a worker that finishes a task early pick up more work from the same launch.

**Dependencies in Part B.** Each bulk launch has a `TaskID`, a count of unfinished predecessors, and a list of launches that depend on it. Under one mutex, `runAsyncWithDeps()` counts unfinished predecessors and adds the new launch to each of their dependent lists. Holding the mutex across both steps prevents a predecessor from finishing between the count and registration. A launch with zero unfinished predecessors is ready immediately. After each `runTask` returns, the worker decrements the launch's atomic remaining-task count. The worker that takes it from one to zero marks the launch complete under the mutex and decrements each dependent's predecessor count.

For example, if D depends on both B and C, its count starts at two when both are unfinished. Finishing B leaves D waiting at one. Finishing C takes the count to zero and puts D in the ready queue. The supplied `strict_diamond_deps_async` test passed this ordering check. `sync()` waits until the number of completed launches equals the number submitted. Synchronous `run()` submits a launch with an empty dependency list and then calls `sync()`.

## 2. When do the simpler Part A systems perform well?

I ran the synchronous Part A tests on the shared Linux host `lulab`, with two Intel Xeon Gold 6330 processors (56 physical cores, 112 hardware threads in total). I compiled with GCC 13.3.0, C++11, and `-O3`, and ran each test with `-n 4 -i 3`. The table gives the minimum of three runs in milliseconds. The harness constructs each task system before the timed section, so pool creation is outside the measurement. Threads created inside `run()` are included.

| Part A test | Serial (ms) | Always Spawn (ms) | Pool + Spin (ms) | Pool + Sleep (ms) |
| --- | ---: | ---: | ---: | ---: |
| `simple_test_sync` | 0.000 | 0.442 | 0.015 | 0.183 |
| `mandelbrot_chunked` | 912.362 | 232.976 | 230.817 | 231.749 |
| `super_light` | 118.610 | 163.608 | 33.625 | 106.595 |

**Serial wins on very small launches.** In `simple_test_sync`, each of the two launches has just three tasks, and each task processes two integers. The caller can finish that work in a short loop. Even a prebuilt pool has to publish the launch and wait for workers to report completion. Serial had the lowest measured time. Its displayed 0.000 ms is a rounded reading, so this correctness test illustrates the cost of dispatch but cannot give a meaningful serial speedup ratio.

**Spawn matches the pools when one launch contains enough work.** In `mandelbrot_chunked`, one launch divides a 1600 × 1200 image among 128 tasks. All three parallel systems use the same static partition. Spawn creates and joins four threads just once for the entire image. It finished in 232.976 ms, within 1% of both pools and about 3.9 times faster than Serial. Reusing workers had little effect on the total time for this image.

**Spawn falls behind on frequent, short launches.** In `super_light`, each launch divides 32,768 elements among 64 tasks, or 512 elements per task. This repeats 400 times. Spawn therefore creates and joins 1,600 worker threads over the test. Its 163.608 ms exceeded even the serial time of 118.610 ms.

**Why can Sleep tie or lose to Spin?** Both pools give the same four workers the same blocks. In `mandelbrot_chunked`, one expensive launch keeps the workers computing for most of the run. There is little idle time to save, and the elapsed times differed by only 0.4% (231.749 ms for Sleep and 230.817 ms for Spin). In `super_light`, the caller and workers coordinate 400 times. A spinning worker can see the next launch ID as soon as it polls again. A blocked worker must be woken, scheduled, and reacquire the mutex. The caller may also block until the last worker signals completion. With work arriving back to back, those delays accumulate. Sleep took 106.595 ms, or 3.17 times as long as Spin at 33.625 ms.

**What does sleeping save?** In a separate four-worker run of `spin_between_run_calls`, the middle launch has just two Fibonacci tasks. I measured elapsed time and total process CPU time (the caller and all workers combined) around the test. Across three runs per pool, median elapsed time was 312 ms for Spin and 300 ms for Sleep. Median CPU time was 1,557 ms for Spin and 598 ms for Sleep. While two workers computed, Spin kept the caller and the other two workers polling. Sleep let those three threads block, freeing CPU time even though the two Fibonacci tasks still determined when the launch could finish.

## 3. What does the custom test verify, and did it change the implementation?

I added `custom_coverage` to catch missing task IDs, especially at the end of an uneven partition. It fills 37 output slots with `-1`, submits 37 tasks through synchronous `run()`, and makes task `i` write `i * i` to slot `i`. With four workers, Part A's static block sizes are 10, 10, 10, and 7. If the scheduler drops the tail, slot 36 still contains `-1` when the test expects 1296.

Immediately after `run()` returns, the test compares **every** slot with its expected square and reports the first mismatch. I ran `./runtasks -n 4 -i 3 custom_coverage` in both Part A and Part B. All four Part A implementations and the Part B sleeping scheduler passed all three repetitions. **The test required no change to the scheduler.** It remains a regression check for skipped work. Repeating an ID writes the same square, so a passing result establishes coverage but cannot detect duplicate executions.
