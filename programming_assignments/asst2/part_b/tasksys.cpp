#include "tasksys.h"
//needed library
#include <algorithm>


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
    for (int i = 0; i < num_total_tasks; i++) {
        runnable->runTask(i, num_total_tasks);
    }

    return 0;
}

void TaskSystemSerial::sync() {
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

TaskSystemParallelSpawn::TaskSystemParallelSpawn(int num_threads): ITaskSystem(num_threads) {
    // NOTE: CS149 students are not expected to implement TaskSystemParallelSpawn in Part B.
}

TaskSystemParallelSpawn::~TaskSystemParallelSpawn() {}

void TaskSystemParallelSpawn::run(IRunnable* runnable, int num_total_tasks) {
    // NOTE: CS149 students are not expected to implement TaskSystemParallelSpawn in Part B.
    for (int i = 0; i < num_total_tasks; i++) {
        runnable->runTask(i, num_total_tasks);
    }
}

TaskID TaskSystemParallelSpawn::runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                                 const std::vector<TaskID>& deps) {
    // NOTE: CS149 students are not expected to implement TaskSystemParallelSpawn in Part B.
    for (int i = 0; i < num_total_tasks; i++) {
        runnable->runTask(i, num_total_tasks);
    }

    return 0;
}

void TaskSystemParallelSpawn::sync() {
    // NOTE: CS149 students are not expected to implement TaskSystemParallelSpawn in Part B.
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

TaskSystemParallelThreadPoolSpinning::TaskSystemParallelThreadPoolSpinning(int num_threads): ITaskSystem(num_threads) {
    // NOTE: CS149 students are not expected to implement TaskSystemParallelThreadPoolSpinning in Part B.
}

TaskSystemParallelThreadPoolSpinning::~TaskSystemParallelThreadPoolSpinning() {}

void TaskSystemParallelThreadPoolSpinning::run(IRunnable* runnable, int num_total_tasks) {
    // NOTE: CS149 students are not expected to implement TaskSystemParallelThreadPoolSpinning in Part B.
    for (int i = 0; i < num_total_tasks; i++) {
        runnable->runTask(i, num_total_tasks);
    }
}

TaskID TaskSystemParallelThreadPoolSpinning::runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                                              const std::vector<TaskID>& deps) {
    // NOTE: CS149 students are not expected to implement TaskSystemParallelThreadPoolSpinning in Part B.
    for (int i = 0; i < num_total_tasks; i++) {
        runnable->runTask(i, num_total_tasks);
    }

    return 0;
}

void TaskSystemParallelThreadPoolSpinning::sync() {
    // NOTE: CS149 students are not expected to implement TaskSystemParallelThreadPoolSpinning in Part B.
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
    : ITaskSystem(num_threads) ,
      num_threads_(num_threads),
      next_launch_id_(0),
      completed_launches_(0),
      shutdown_(false)
    {
    //
    // TODO: CS149 student implementations may decide to perform setup
    // operations (such as thread pool construction) here.
    // Implementations are free to add new class member variables
    // (requiring changes to tasksys.h).
    //
    
        for (int i = 0; i < num_threads_; ++i) {
            workers_.emplace_back(&TaskSystemParallelThreadPoolSleeping::workerLoop, this);

        }
    }
TaskSystemParallelThreadPoolSleeping::~TaskSystemParallelThreadPoolSleeping() 
{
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

    for (std::thread& worker : workers_)
    {
            worker.join();
    }
}

void TaskSystemParallelThreadPoolSleeping::workerLoop() 
{
    while (true) 
    {
        TaskLaunch* launch;

        {
            std::unique_lock<std::mutex> lock(mutex_);

            work_cv_.wait(lock, [this](){ return !ready_queue_.empty() || shutdown_; });

            if (shutdown_) {
                return;
            }

            launch = ready_queue_.front();
            ready_queue_.pop_front();
        }

        int task_id = launch->next_task.fetch_add(1);

        while(task_id < launch->num_total_tasks)
        {
            launch->runnable->runTask(task_id, launch->num_total_tasks);

            if (launch->remaining_tasks.fetch_sub(1) == 1)
            {
                std::lock_guard<std::mutex> lock(mutex_);
                finishLaunchLocked(launch);
            }

            task_id = launch->next_task.fetch_add(1);
        }
    }
}

void TaskSystemParallelThreadPoolSleeping::enqueueReadyLocked(TaskLaunch* launch) 
{
    if (launch->num_total_tasks == 0)
    {
        finishLaunchLocked(launch);
        return;
    }

    const int token_count = std::min(launch->num_total_tasks, num_threads_);

    for (int i = 0; i < token_count; i++)
    {
        ready_queue_.push_back(launch);
    }

    work_cv_.notify_all();
}

void TaskSystemParallelThreadPoolSleeping::finishLaunchLocked(TaskLaunch* launch) 
{
    if (launch->completed) 
    {
        return;
    }

    launch->completed = true;
    completed_launches_++;

    for (TaskLaunch* dependent : launch->dependents) 
    {
        dependent->remaining_dependencies--;

        if (dependent->remaining_dependencies == 0) 
        {
            enqueueReadyLocked(dependent);
        }
    }

    done_cv_.notify_all();
}

void TaskSystemParallelThreadPoolSleeping::run(IRunnable* runnable, int num_total_tasks) 
{


    //
    // TODO: CS149 students will modify the implementation of this
    // method in Parts A and B.  The implementation provided below runs all
    // tasks sequentially on the calling thread.
    //

    const std::vector<TaskID> no_deps;

    runAsyncWithDeps(
        runnable,
        num_total_tasks,
        no_deps);

    sync();
}

TaskID TaskSystemParallelThreadPoolSleeping::runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                                    const std::vector<TaskID>& deps) 
{


    //
    // TODO: CS149 students will implement this method in Part B.
    //

    std::lock_guard<std::mutex> lock(mutex_);

    const TaskID id = next_launch_id_++;

    int remaining_dependencies = 0;

    for (TaskID dep_id : deps) 
    {
        TaskLaunch* dependency = launches_[dep_id].get();
        
        if (!dependency->completed)
        {
            remaining_dependencies++;
        }
    }

    std::unique_ptr<TaskLaunch> launch(
        new TaskLaunch(id, runnable, num_total_tasks, remaining_dependencies)
    );

    TaskLaunch* current = launch.get();

    launches_.push_back(std::move(launch));

    for (TaskID dep_id : deps) 
    {
        TaskLaunch* dependency = launches_[dep_id].get();
        
        if (!dependency->completed)
        {
            dependency->dependents.push_back(current);
        }
    }

    if (current->remaining_dependencies == 0) 
    {
        enqueueReadyLocked(current);
    }

    return id;
}

void TaskSystemParallelThreadPoolSleeping::sync() 
{

    //
    // TODO: CS149 students will modify the implementation of this method in Part B.
    //

    std::unique_lock<std::mutex> lock(mutex_);

    done_cv_.wait(lock, [this](){ return completed_launches_ == static_cast<int>(launches_.size()); });
    
}
