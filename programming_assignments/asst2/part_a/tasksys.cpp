#include "tasksys.h"

//needed library
#include <algorithm>
#include <thread>
#include <vector>

IRunnable::~IRunnable() {}

ITaskSystem::ITaskSystem(int num_threads) {}
ITaskSystem::~ITaskSystem() {}

/*
 * ================================================================
 * Serial task system implementation
 * ================================================================
 */

const char* TaskSystemSerial::name() {
    return "Serial";
}

TaskSystemSerial::TaskSystemSerial(int num_threads): ITaskSystem(num_threads) {
}

TaskSystemSerial::~TaskSystemSerial() {}

void TaskSystemSerial::run(IRunnable* runnable, int num_total_tasks) {
    for (int i = 0; i < num_total_tasks; i++) {
        runnable->runTask(i, num_total_tasks);
    }
}

TaskID TaskSystemSerial::runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                          const std::vector<TaskID>& deps) {
    // You do not need to implement this method.
    return 0;
}

void TaskSystemSerial::sync() {
    // You do not need to implement this method.
    return;
}

/*
 * ================================================================
 * Parallel Task System Implementation
 * ================================================================
 */

const char* TaskSystemParallelSpawn::name() {
    return "Parallel + Always Spawn";
}

TaskSystemParallelSpawn::TaskSystemParallelSpawn(int num_threads): ITaskSystem(num_threads),num_threads_(num_threads) {
    //
    // TODO: CS149 student implementations may decide to perform setup
    // operations (such as thread pool construction) here.
    // Implementations are free to add new class member variables
    // (requiring changes to tasksys.h).
    //

}

TaskSystemParallelSpawn::~TaskSystemParallelSpawn() {}

void TaskSystemParallelSpawn::run(IRunnable* runnable, int num_total_tasks) {


    //
    // TODO: CS149 students will modify the implementation of this
    // method in Part A.  The implementation provided below runs all
    // tasks sequentially on the calling thread.
    //

    if (num_total_tasks == 0) {
        return;
    }

    const int worker_count = std::min(num_threads_, num_total_tasks);
    const int tasks_per_worker = (num_total_tasks + worker_count - 1) / worker_count;

    std::vector<std::thread> workers;
    workers.reserve(worker_count);

    for(int worker_id = 0;worker_id < worker_count; worker_id++)
    {
        const int start_task = worker_id * tasks_per_worker;
        const int end_task = std::min(start_task + tasks_per_worker, num_total_tasks);

        workers.emplace_back([runnable,num_total_tasks,start_task,end_task]()
        {
            for(int task_id = start_task; task_id < end_task; task_id++)
            {
                runnable->runTask(task_id, num_total_tasks);
            }
        });
    }

    for (std::thread &worker : workers) {
        worker.join();
    }
}


TaskID TaskSystemParallelSpawn::runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                                 const std::vector<TaskID>& deps) {
    // You do not need to implement this method.
    return 0;
}

void TaskSystemParallelSpawn::sync() {
    // You do not need to implement this method.
    return;
}

/*
 * ================================================================
 * Parallel Thread Pool Spinning Task System Implementation
 * ================================================================
 */

const char* TaskSystemParallelThreadPoolSpinning::name() {
    return "Parallel + Thread Pool + Spin";
}

TaskSystemParallelThreadPoolSpinning::TaskSystemParallelThreadPoolSpinning(int num_threads)
    :   ITaskSystem(num_threads),
        num_threads_(num_threads),
        run_id_(0),
        completed_workers_(0),
        shutdown_(false),
        runnable_(nullptr),
        num_total_tasks_(0)
{
    //
    // TODO: CS149 student implementations may decide to perform setup
    // operations (such as thread pool construction) here.
    // Implementations are free to add new class member variables
    // (requiring changes to tasksys.h).
    //
    for(int worker_id = 0; worker_id < num_threads_; worker_id++)
    {
        workers_.emplace_back(&TaskSystemParallelThreadPoolSpinning::workerLoop, this, worker_id);
    }

}

TaskSystemParallelThreadPoolSpinning::~TaskSystemParallelThreadPoolSpinning() 
{
    shutdown_.store(true);

    for (std::thread &worker : workers_) {
        worker.join();
    }
}

void TaskSystemParallelThreadPoolSpinning::workerLoop(int worker_id) {
    int seen_run_id = 0;
    while (!shutdown_.load())
    {
        while(seen_run_id == run_id_.load() && !shutdown_.load())
        {
            // spin
        }

        if (shutdown_.load())
        {
            return;
        }

        seen_run_id = run_id_.load();

        IRunnable* current_runnable = runnable_;
        const int total_tasks = num_total_tasks_;

        const int tasks_per_worker = (total_tasks + num_threads_ - 1) / num_threads_;
        const int start_task = worker_id * tasks_per_worker;
        const int end_task = std::min(start_task + tasks_per_worker, total_tasks);

        for (int task_id = start_task; task_id < end_task; task_id++)
        {
            current_runnable->runTask(task_id, total_tasks);
        }

        completed_workers_.fetch_add(1);
    }
}
void TaskSystemParallelThreadPoolSpinning::run(IRunnable* runnable, int num_total_tasks) {


    //
    // TODO: CS149 students will modify the implementation of this
    // method in Part A.  The implementation provided below runs all
    // tasks sequentially on the calling thread.
    //

    if (num_total_tasks == 0) 
    {
        return;
    }

    runnable_ = runnable;
    num_total_tasks_ = num_total_tasks;
    completed_workers_.store(0);

    run_id_.fetch_add(1);

    while (completed_workers_.load() < num_threads_)
    {
        // spin
    }


}

TaskID TaskSystemParallelThreadPoolSpinning::runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                                              const std::vector<TaskID>& deps) {
    // You do not need to implement this method.
    return 0;
}

void TaskSystemParallelThreadPoolSpinning::sync() {
    // You do not need to implement this method.
    return;
}

/*
 * ================================================================
 * Parallel Thread Pool Sleeping Task System Implementation
 * ================================================================
 */

const char* TaskSystemParallelThreadPoolSleeping::name() {
    return "Parallel + Thread Pool + Sleep";
}

TaskSystemParallelThreadPoolSleeping::TaskSystemParallelThreadPoolSleeping(int num_threads)
: 
    ITaskSystem(num_threads),
    num_threads_(num_threads),
    run_id_(0),
    completed_workers_(0),
    shutdown_(false),
    runnable_(nullptr),
    num_total_tasks_(0)
{
    for(int worker_id = 0; worker_id < num_threads_; worker_id++)
    {
        workers_.emplace_back(&TaskSystemParallelThreadPoolSleeping::workerLoop, this, worker_id);
    }

    //
    // TODO: CS149 student implementations may decide to perform setup
    // operations (such as thread pool construction) here.
    // Implementations are free to add new class member variables
    // (requiring changes to tasksys.h).
    //
}

TaskSystemParallelThreadPoolSleeping::~TaskSystemParallelThreadPoolSleeping() {
    //
    // TODO: CS149 student implementations may decide to perform cleanup
    // operations (such as thread pool shutdown construction) here.
    // Implementations are free to add new class member variables
    // (requiring changes to tasksys.h).
    //
    {
        std::lock_guard<std::mutex> lock(mutex_);
        shutdown_ = true;
    }

    work_cv_.notify_all();

    for (std::thread &worker : workers_) {
        worker.join();
    }
}

void TaskSystemParallelThreadPoolSleeping::workerLoop(int worker_id)
{
    int seen_run_id = 0;
    while(true)
    {
        IRunnable* current_runnable;
        int total_tasks;
        int start_task;
        int end_task;

        {
            std::unique_lock<std::mutex> lock(mutex_);
            work_cv_.wait(lock, [this, &seen_run_id] { return shutdown_ || run_id_ != seen_run_id; });

            if (shutdown_)
            {
                return;
            }

            seen_run_id = run_id_;
            current_runnable = runnable_;
            total_tasks = num_total_tasks_;

            const int tasks_per_worker = (total_tasks + num_threads_ - 1) / num_threads_;
            start_task = worker_id * tasks_per_worker;
            end_task = std::min(start_task + tasks_per_worker, total_tasks);
        }

        for (int task_id = start_task; task_id < end_task; task_id++)
        {
            current_runnable->runTask(task_id, total_tasks);
        }

        {
            std::lock_guard<std::mutex> lock(mutex_);

            completed_workers_++;

            if (completed_workers_ == num_threads_)
            {
                done_cv_.notify_all();
            }
        }
    }
}
    //
void TaskSystemParallelThreadPoolSleeping::run(IRunnable* runnable, int num_total_tasks) {


    //
    // TODO: CS149 students will modify the implementation of this
    // method in Parts A and B.  The implementation provided below runs all
    // tasks sequentially on the calling thread.
    //

    if (num_total_tasks == 0)
    {
        return;
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        runnable_ = runnable;
        num_total_tasks_ = num_total_tasks;
        completed_workers_ = 0;
        run_id_++;
    }

    work_cv_.notify_all();

    std::unique_lock<std::mutex> lock(mutex_);
    done_cv_.wait(lock, [this] { return completed_workers_ == num_threads_; });
}

TaskID TaskSystemParallelThreadPoolSleeping::runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                                    const std::vector<TaskID>& deps) {


    //
    // TODO: CS149 students will implement this method in Part B.
    //

    return 0;
}

void TaskSystemParallelThreadPoolSleeping::sync() {

    //
    // TODO: CS149 students will modify the implementation of this method in Part B.
    //

    return;
}
