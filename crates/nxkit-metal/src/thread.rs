//! The QoS class of host threads that encode for the GPU, their CPU clock, and a pool of encode threads.

/// Puts the calling thread in the user-interactive QoS class, so that the system runs it on a performance core. Threads
/// that encode a frame are on the frame's critical path. At the default class the system often put them on the
/// efficiency cores, and the caller waited for the slowest of them.
pub fn set_user_interactive() {
    #[cfg(target_vendor = "apple")]
    {
        const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(qos: u32, relative_priority: i32) -> i32;
        }
        // SAFETY: the call changes only the class of the calling thread and takes plain values.
        let _ = unsafe { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) };
    }
}

/// Puts the calling thread in the utility QoS class, for work that may wait behind the frame: the compile of a
/// pipeline that a draw waits for anyway. The class carries over to the system's shader compiler service, so it does
/// not take the cores of the threads that encode the frame.
pub fn set_utility() {
    #[cfg(target_vendor = "apple")]
    {
        const QOS_CLASS_UTILITY: u32 = 0x11;
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(qos: u32, relative_priority: i32) -> i32;
        }
        // SAFETY: the call changes only the class of the calling thread and takes plain values.
        let _ = unsafe { pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0) };
    }
}

/// Puts the calling thread in the user-initiated QoS class: below the threads that encode a frame, above background
/// work. Use it for the compile of a pipeline that a draw of the frame on screen waits for. The class carries over
/// to the system's shader compiler service. At the utility class, that service runs on the efficiency cores.
pub fn set_user_initiated() {
    #[cfg(target_vendor = "apple")]
    {
        const QOS_CLASS_USER_INITIATED: u32 = 0x19;
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(qos: u32, relative_priority: i32) -> i32;
        }
        // SAFETY: the call changes only the class of the calling thread and takes plain values.
        let _ = unsafe { pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0) };
    }
}

/// The CPU time of the calling thread in nanoseconds, 0 where the platform has no clock for it. With the wall time it
/// tells whether a thread computed or waited (for a core or a lock).
pub fn cpu_time_ns() -> u64 {
    #[cfg(target_vendor = "apple")]
    {
        const CLOCK_THREAD_CPUTIME_ID: u32 = 16;
        unsafe extern "C" {
            fn clock_gettime_nsec_np(clock: u32) -> u64;
        }
        // SAFETY: the call reads a clock of the calling thread and takes a plain value.
        unsafe { clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) }
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        0
    }
}

/// A task of [`Pool::run`], as the helper threads see it. The pointer is valid while `Shared::task` holds it: `run` clears
/// it and waits until no helper runs it before the borrow ends.
#[derive(Clone, Copy)]
struct TaskPtr(*const (dyn Fn() + Sync));

// SAFETY: the task is `Sync`, and the pointer is used only while `Pool::run` keeps the task alive.
unsafe impl Send for TaskPtr {}

struct Shared {
    /// The task of the call in progress and how many helpers may still take it.
    task: Option<(TaskPtr, usize)>,
    /// Helpers that run the task now.
    running: usize,
    /// A helper's task panicked.
    panicked: bool,
}

/// Threads that live for the whole process and run a borrowed task on request. Threads made for one call started late
/// under load: in Breath of the Wild the chunks of a frame ran one after the other on the caller while the new threads
/// were still starting.
pub struct Pool {
    /// The name of its threads, before their number.
    name: &'static str,
    state: std::sync::Mutex<Shared>,
    work: std::sync::Condvar,
    done: std::sync::Condvar,
    started: std::sync::Mutex<usize>,
}

fn lock<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Takes the job when nobody took it yet. The lock is free again when this returns: a thread that runs the job must not
/// hold it, or the thread that looks for the next job waits until this job is done.
fn take_job<F>(job: &std::sync::Mutex<Option<F>>) -> Option<F> {
    lock(job).take()
}

/// Runs the job on the calling thread when nobody took it yet. A panic of the job is kept for [`result_of`].
fn run_untaken<T>(
    job: &std::sync::Mutex<Option<impl FnOnce() -> T>>,
) -> Option<std::thread::Result<T>> {
    let f = take_job(job)?;
    Some(std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)))
}

/// The result of a job: from the caller when it ran the job (a panic goes on), else from the helper that ran it.
fn result_of<T>(
    mine: Option<std::thread::Result<T>>,
    helper: &std::sync::Mutex<Option<T>>,
) -> Option<T> {
    match mine {
        Some(Ok(v)) => Some(v),
        Some(Err(p)) => std::panic::resume_unwind(p),
        None => lock(helper).take(),
    }
}

impl Pool {
    fn new(name: &'static str) -> Pool {
        Pool {
            name,
            state: std::sync::Mutex::new(Shared {
                task: None,
                running: 0,
                panicked: false,
            }),
            work: std::sync::Condvar::new(),
            done: std::sync::Condvar::new(),
            started: std::sync::Mutex::new(0),
        }
    }

    /// The pool of the process. Its threads start on first use and run at the user-interactive QoS class.
    pub fn global() -> &'static Pool {
        static POOL: std::sync::OnceLock<Pool> = std::sync::OnceLock::new();
        POOL.get_or_init(|| Pool::new("nxkit-encode"))
    }

    /// A second pool, for one job that runs beside a call of [`Pool::global`]: a pool runs one call at a time, so a
    /// job on the same pool would wait for that call. Its threads start on first use, live for the whole process and
    /// run at the user-interactive QoS class. Use it in place of a thread made for one job: such a thread starts late,
    /// and its end and its join take time after the work is done.
    pub fn side() -> &'static Pool {
        // A static like the pool above (W26): a job borrows from the stack of its caller, and `join` erases that
        // lifetime only because the pool and its threads outlive every caller.
        static SIDE: std::sync::OnceLock<Pool> = std::sync::OnceLock::new();
        SIDE.get_or_init(|| Pool::new("nxkit-side"))
    }

    /// A third pool for parallel work nested inside [`Pool::side`] (`upload || plan` in prefix), forming a strict DAG.
    pub fn aux() -> &'static Pool {
        // W26: process-wide secondary worker pool; shared across instances to avoid thread proliferation.
        static AUX: std::sync::OnceLock<Pool> = std::sync::OnceLock::new();
        AUX.get_or_init(|| Pool::new("nxkit-aux"))
    }

    /// Runs `task` on the calling thread and on up to `helpers` pool threads at the same time, and returns when every
    /// one of them is done. The task decides itself how to share the work, for example through a queue. A panic of
    /// the task on any thread reaches the caller.
    pub fn run(&'static self, helpers: usize, task: &(dyn Fn() + Sync)) {
        if helpers == 0 {
            task();
            return;
        }
        self.grow(helpers);
        // SAFETY: only the lifetime is erased. `run` clears the task and waits until no helper runs it before it
        // returns, so no helper uses the pointer after the borrow of `task` ends.
        let ptr = TaskPtr(unsafe {
            std::mem::transmute::<*const (dyn Fn() + Sync + '_), *const (dyn Fn() + Sync + 'static)>(
                task,
            )
        });
        {
            let mut st = lock(&self.state);
            while st.task.is_some() || st.running > 0 {
                st = self
                    .done
                    .wait(st)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            st.task = Some((ptr, helpers));
        }
        self.work.notify_all();
        let mine = std::panic::catch_unwind(std::panic::AssertUnwindSafe(task));
        let mut st = lock(&self.state);
        st.task = None;
        while st.running > 0 {
            st = self
                .done
                .wait(st)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        let helper_panicked = std::mem::take(&mut st.panicked);
        drop(st);
        self.done.notify_all();
        if let Err(p) = mine {
            std::panic::resume_unwind(p);
        }
        if helper_panicked {
            std::panic::resume_unwind(Box::new("a task of the pool panicked on a helper thread"));
        }
    }

    /// Runs `a` on the calling thread and `b` in parallel on one pool helper thread, returning both results.
    pub fn join<A, B: Send>(
        &'static self,
        a: impl FnOnce() -> A,
        b: impl FnOnce() -> B + Send,
    ) -> (A, B) {
        self.grow(1);
        let job_b = std::sync::Mutex::new(Some(b));
        let out_b: std::sync::Mutex<Option<B>> = std::sync::Mutex::new(None);
        let helper_task = || {
            if let Some(f) = take_job(&job_b) {
                let res = f();
                *lock(&out_b) = Some(res);
            }
        };
        let task_ref: &(dyn Fn() + Sync) = &helper_task;
        // SAFETY: only the lifetime is erased. `join` clears `st.task` and waits until `st.running == 0` before
        // returning, so the helper never accesses `helper_task` after its stack frame ends.
        let ptr = TaskPtr(unsafe {
            std::mem::transmute::<*const (dyn Fn() + Sync + '_), *const (dyn Fn() + Sync + 'static)>(
                task_ref,
            )
        });
        {
            let mut st = lock(&self.state);
            while st.task.is_some() || st.running > 0 {
                st = self
                    .done
                    .wait(st)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            st.task = Some((ptr, 1));
        }
        self.work.notify_one();
        let mine = std::panic::catch_unwind(std::panic::AssertUnwindSafe(a));
        // The caller is free now. It runs `b` when no helper took it yet, so it never waits for a helper to wake up.
        let mine_b = run_untaken(&job_b);
        let mut st = lock(&self.state);
        st.task = None;
        while st.running > 0 {
            st = self
                .done
                .wait(st)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        let helper_panicked = std::mem::take(&mut st.panicked);
        drop(st);
        self.done.notify_all();
        let res_a = match mine {
            Ok(v) => v,
            Err(p) => std::panic::resume_unwind(p),
        };
        if helper_panicked {
            std::panic::resume_unwind(Box::new("a task of the pool panicked on a helper thread"));
        }
        let res_b = match result_of(mine_b, &out_b) {
            Some(v) => v,
            None => std::panic::resume_unwind(Box::new("join helper did not produce a result")),
        };
        (res_a, res_b)
    }

    /// Runs `a` on the calling thread while two pool helpers execute `b` and `c` in parallel, returning `(a, b, c)`.
    pub fn join3<A, B: Send, C: Send>(
        &'static self,
        a: impl FnOnce() -> A,
        b: impl FnOnce() -> B + Send,
        c: impl FnOnce() -> C + Send,
    ) -> (A, B, C) {
        self.grow(2);
        let job_b = std::sync::Mutex::new(Some(b));
        let job_c = std::sync::Mutex::new(Some(c));
        let out_b: std::sync::Mutex<Option<B>> = std::sync::Mutex::new(None);
        let out_c: std::sync::Mutex<Option<C>> = std::sync::Mutex::new(None);
        let helper_task = || {
            if let Some(f) = take_job(&job_b) {
                let res = f();
                *lock(&out_b) = Some(res);
                return;
            }
            if let Some(f) = take_job(&job_c) {
                let res = f();
                *lock(&out_c) = Some(res);
            }
        };
        let task_ref: &(dyn Fn() + Sync) = &helper_task;
        // SAFETY: only the lifetime is erased. `join3` clears `st.task` and waits until `st.running == 0` before
        // returning, so helpers never access `helper_task` after its stack frame ends.
        let ptr = TaskPtr(unsafe {
            std::mem::transmute::<*const (dyn Fn() + Sync + '_), *const (dyn Fn() + Sync + 'static)>(
                task_ref,
            )
        });
        {
            let mut st = lock(&self.state);
            while st.task.is_some() || st.running > 0 {
                st = self
                    .done
                    .wait(st)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            st.task = Some((ptr, 2));
        }
        self.work.notify_all();
        let mine = std::panic::catch_unwind(std::panic::AssertUnwindSafe(a));
        // The caller is free now. It runs what no helper took yet, so it never waits for a helper to wake up. A helper
        // takes `b` first, so the caller looks at `c` first.
        let mine_c = run_untaken(&job_c);
        let mine_b = run_untaken(&job_b);
        let mut st = lock(&self.state);
        st.task = None;
        while st.running > 0 {
            st = self
                .done
                .wait(st)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        let helper_panicked = std::mem::take(&mut st.panicked);
        drop(st);
        self.done.notify_all();
        let res_a = match mine {
            Ok(v) => v,
            Err(p) => std::panic::resume_unwind(p),
        };
        if helper_panicked {
            std::panic::resume_unwind(Box::new("a task of the pool panicked on a helper thread"));
        }
        let res_b = match result_of(mine_b, &out_b) {
            Some(v) => v,
            None => std::panic::resume_unwind(Box::new("join3 helper b did not produce a result")),
        };
        let res_c = match result_of(mine_c, &out_c) {
            Some(v) => v,
            None => std::panic::resume_unwind(Box::new("join3 helper c did not produce a result")),
        };
        (res_a, res_b, res_c)
    }

    fn grow(&'static self, n: usize) {
        let mut started = lock(&self.started);
        while *started < n {
            let name = format!("{}-{}", self.name, *started + 1);
            if std::thread::Builder::new()
                .name(name)
                .spawn(move || self.helper())
                .is_err()
            {
                return;
            }
            *started += 1;
        }
    }

    fn helper(&'static self) {
        set_user_interactive();
        loop {
            let ptr = {
                let mut st = lock(&self.state);
                loop {
                    if let Some((ptr, left)) = st.task.as_mut()
                        && *left > 0
                    {
                        *left -= 1;
                        let ptr = *ptr;
                        st.running += 1;
                        break ptr;
                    }
                    st = self
                        .work
                        .wait(st)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
            };
            // SAFETY: `run` keeps the task alive until `running` is back to zero.
            let ok =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*ptr.0)() }))
                    .is_ok();
            let mut st = lock(&self.state);
            st.running -= 1;
            st.panicked |= !ok;
            drop(st);
            self.done.notify_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Pool;

    #[test]
    fn each_job_of_a_join_runs_once_on_the_caller_or_on_a_helper() {
        use std::sync::atomic::{AtomicU32, Ordering};
        // The jobs take different times, so some are taken by a helper and some are left for the caller.
        for round in 0..300u32 {
            let (a, b, c) = (AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0));
            let spin =
                |n: u32| (0..n * 50).fold(0u32, |x, i| x.wrapping_add(std::hint::black_box(i)));
            let (ra, rb, rc) = Pool::global().join3(
                || {
                    a.fetch_add(1, Ordering::SeqCst);
                    spin(round % 7)
                },
                || {
                    b.fetch_add(1, Ordering::SeqCst);
                    spin(round % 5)
                },
                || {
                    c.fetch_add(1, Ordering::SeqCst);
                    spin(round % 3)
                },
            );
            assert_eq!(
                (ra, rb, rc),
                (spin(round % 7), spin(round % 5), spin(round % 3))
            );
            let counts = [&a, &b, &c].map(|x| x.load(Ordering::SeqCst));
            assert_eq!(counts, [1, 1, 1], "round {round}");
            let (ra, rb) = Pool::global().join(
                || {
                    a.fetch_add(1, Ordering::SeqCst);
                    spin(round % 3)
                },
                || {
                    b.fetch_add(1, Ordering::SeqCst);
                    spin(round % 7)
                },
            );
            assert_eq!((ra, rb), (spin(round % 3), spin(round % 7)));
            assert_eq!(a.load(Ordering::SeqCst) + b.load(Ordering::SeqCst), 4);
        }
    }

    #[test]
    fn a_job_that_the_caller_runs_gives_its_result_or_its_panic_to_the_caller() {
        use super::{result_of, run_untaken};
        use std::sync::Mutex;
        let helper: Mutex<Option<u32>> = Mutex::new(None);
        // Nobody took the job: the caller runs it, and the job is gone.
        let job = Mutex::new(Some(|| 5u32));
        let mine = run_untaken(&job);
        assert!(job.lock().unwrap().is_none());
        assert_eq!(result_of(mine, &helper), Some(5));
        // A helper took the job: the caller runs nothing and reads the result of the helper.
        let job: Mutex<Option<fn() -> u32>> = Mutex::new(None);
        let mine = run_untaken(&job);
        assert!(mine.is_none());
        *helper.lock().unwrap() = Some(9);
        assert_eq!(result_of(mine, &helper), Some(9));
        // The job panics on the caller: the panic comes when the result is read, after the helpers are done.
        let job = Mutex::new(Some(|| -> u32 { panic!("the job") }));
        let mine = run_untaken(&job);
        assert!(matches!(mine, Some(Err(_))));
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| result_of(mine, &helper)));
        assert!(r.is_err());
    }

    #[test]
    fn the_side_pool_runs_a_job_beside_a_call_of_the_global_pool() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::{Duration, Instant};
        // The job of the side pool and a job of the global pool wait for each other: both pools work at the same time.
        let started = [const { AtomicBool::new(false) }; 2];
        let job = |me: usize| {
            started[me].store(true, Ordering::SeqCst);
            let t = Instant::now();
            while !started[1 - me].load(Ordering::SeqCst) {
                if t.elapsed() > Duration::from_secs(10) {
                    return false;
                }
                std::thread::yield_now();
            }
            true
        };
        let (inner, side) = Pool::side().join(|| Pool::global().join(|| 7, || job(0)), || job(1));
        assert_eq!((inner, side), ((7, true), true));
    }

    #[test]
    fn join_runs_both_closures_with_borrows() {
        for round in 0..100u32 {
            let local_a = round * 3;
            let shared_b = [round, round + 1];
            let (a, b) = Pool::global().join(|| local_a + 7, || shared_b[0] + shared_b[1]);
            assert_eq!(a, round * 3 + 7);
            assert_eq!(b, round * 2 + 1);
        }
    }

    #[test]
    fn join3_runs_all_three_closures_with_borrows() {
        for round in 0..100u32 {
            let local_a = round * 3;
            let shared_b = [round, round + 1];
            let local_c = round + 11;
            let (a, b, c) =
                Pool::global().join3(|| local_a + 7, || shared_b[0] + shared_b[1], || local_c * 2);
            assert_eq!(a, round * 3 + 7);
            assert_eq!(b, round * 2 + 1);
            assert_eq!(c, (round + 11) * 2);
        }
    }

    #[test]
    fn the_jobs_of_a_join3_run_at_the_same_time() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::{Duration, Instant};
        // Each job waits until the other two started. That ends only when three threads run the three jobs at the same
        // time: a helper that holds a lock of the join while it runs its job would keep the other helper out.
        let started = [const { AtomicBool::new(false) }; 3];
        let job = |me: usize| {
            started[me].store(true, Ordering::SeqCst);
            let t = Instant::now();
            while !started.iter().all(|s| s.load(Ordering::SeqCst)) {
                if t.elapsed() > Duration::from_secs(10) {
                    return false;
                }
                std::thread::yield_now();
            }
            true
        };
        let together = Pool::global().join3(|| job(0), || job(1), || job(2));
        assert_eq!(together, (true, true, true));
    }
}
