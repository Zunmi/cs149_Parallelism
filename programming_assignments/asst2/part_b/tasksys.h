#ifndef _TASKSYS_H
#define _TASKSYS_H

#include "itasksys.h"
// needed library
#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

/*
 * TaskSystemSerial: This class is the student's implementation of a
 * serial task execution engine.  See definition of ITaskSystem in
 * itasksys.h for documentation of the ITaskSystem interface.
 */
class TaskSystemSerial: public ITaskSystem {
    public:
        TaskSystemSerial(int num_threads);
        ~TaskSystemSerial();
        const char* name();
        void run(IRunnable* runnable, int num_total_tasks);
        TaskID runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                const std::vector<TaskID>& deps);
        void sync();
};

/*
 * TaskSystemParallelSpawn: This class is the student's implementation of a
 * parallel task execution engine that spawns threads in every run()
 * call.  See definition of ITaskSystem in itasksys.h for documentation
 * of the ITaskSystem interface.
 */
class TaskSystemParallelSpawn: public ITaskSystem {
    public:
        TaskSystemParallelSpawn(int num_threads);
        ~TaskSystemParallelSpawn();
        const char* name();
        void run(IRunnable* runnable, int num_total_tasks);
        TaskID runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                const std::vector<TaskID>& deps);
        void sync();
};

/*
 * TaskSystemParallelThreadPoolSpinning: This class is the student's
 * implementation of a parallel task execution engine that uses a
 * thread pool. See definition of ITaskSystem in itasksys.h for
 * documentation of the ITaskSystem interface.
 */
class TaskSystemParallelThreadPoolSpinning: public ITaskSystem {
    public:
        TaskSystemParallelThreadPoolSpinning(int num_threads);
        ~TaskSystemParallelThreadPoolSpinning();
        const char* name();
        void run(IRunnable* runnable, int num_total_tasks);
        TaskID runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                const std::vector<TaskID>& deps);
        void sync();
};

/*
 * TaskSystemParallelThreadPoolSleeping: This class is the student's
 * optimized implementation of a parallel task execution engine that uses
 * a thread pool. See definition of ITaskSystem in
 * itasksys.h for documentation of the ITaskSystem interface.
 */
class TaskSystemParallelThreadPoolSleeping: public ITaskSystem 
{
    public:
        TaskSystemParallelThreadPoolSleeping(int num_threads);
        ~TaskSystemParallelThreadPoolSleeping();
        const char* name();
        void run(IRunnable* runnable, int num_total_tasks);
        TaskID runAsyncWithDeps(IRunnable* runnable, int num_total_tasks,
                                const std::vector<TaskID>& deps);
        void sync();
    
    private:
        struct TaskLaunch
        {
            TaskID id;
            IRunnable* runnable;
            int num_total_tasks;

            std::atomic<int> next_task;
            std::atomic<int> remaining_tasks;

            int remaining_dependencies;
            bool completed;
            std::vector<TaskLaunch*> dependents;

            TaskLaunch(TaskID id, IRunnable* runnable, int num_total_tasks, int remaining_dependencies)
                : id(id), runnable(runnable), num_total_tasks(num_total_tasks), next_task(0), remaining_tasks(num_total_tasks),
                  remaining_dependencies(remaining_dependencies), completed(false) {}
            
        };

        int num_threads_;
        std::vector<std::thread> workers_;

        std::mutex mutex_;
        std::condition_variable work_cv_;
        std::condition_variable done_cv_;

        std::deque<TaskLaunch*> ready_queue_;
        std::vector<std::unique_ptr<TaskLaunch>> launches_;
        
        TaskID next_launch_id_;
        int completed_launches_;
        bool shutdown_;

        void workerLoop();
        void enqueueReadyLocked(TaskLaunch* launch);
        void finishLaunchLocked(TaskLaunch* launch);

};

#endif
