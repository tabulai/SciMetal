#pragma once
// Threads that stay between parallel regions.
//
// dispatch_apply draws on the kernel's workqueue, which counts a worker as
// busy until 200 us after it has blocked and admits no more workers than there
// are cores. On a 20-core machine a region of 16 lanes that follows another one
// therefore gets about five workers, and the rest up to 700 us later: longer
// than most regions take. Threads of our own are not subject to that limit, and
// they can watch for the next region briefly before going to sleep.
#ifdef __APPLE__
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <dispatch/dispatch.h>
#include <new>
#include <os/os_sync_wait_on_address.h>
#include <pthread.h>
#include <signal.h>
#include <time.h>
#include <unistd.h>

namespace sm::detail::parallel {

class LanePool {
public:
    using Step = void (*)(void*, size_t) noexcept;

    // Calls step(context, i) once for every i in [0, lanes) on the calling
    // thread and up to `workers` performance-core workers, returning when all
    // have finished. Returns false without calling step when the pool already
    // serves another region, has no threads, or the caller has low QoS.
    static bool run(unsigned lanes, unsigned workers, void* context, Step step) noexcept {
        return run_impl(lanes, workers, workers, context, step);
    }

    // Same as run(), but may also wake extra (efficiency-core) workers up to
    // `all_workers` (with `p_workers` performance-core workers) for long
    // work-stealing regions where all physical cores add throughput.
    static bool run_all(unsigned lanes, unsigned p_workers, unsigned all_workers, void* context, Step step) noexcept {
        return run_impl(lanes, p_workers, all_workers, context, step);
    }

    static void stop_lingering() noexcept {
        linger_exiting().store(true, std::memory_order_release);
        cpu_linger_ns().store(0, std::memory_order_relaxed);
    }

private:
    using Clock = std::chrono::steady_clock;

    // How long an idle P-core worker watches in low-power WFE after a real
    // region before entering kernel sleep. Spans gaps between passes/calls
    // while still sleeping promptly when idle.
    static constexpr uint64_t patience_us = 400;
    // Periodic zero-WFE cluster keep-warm pulse interval during the linger
    // window after a region, keeping Apple Silicon P-clusters from dropping
    // from 3.2 GHz to 600 MHz between interleaved CPU calls (~0.8% machine CPU
    // during linger, 0% once the linger window expires).
    static constexpr uint64_t linger_tick_ns = 2'000'000;

    static constexpr uint64_t pulse_bit = 256u;
    static constexpr uint64_t gen_shift = 9u;
    static constexpr uint64_t active_mask = 511u;

    static uint64_t uptime_ns() noexcept { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

    static pid_t initial_pid() noexcept {
        static const pid_t pid = getpid();
        return pid;
    }

    static uint64_t ticks_now() noexcept {
#if defined(__aarch64__)
        uint64_t v;
        __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v));
        return v;
#else
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            Clock::now().time_since_epoch()).count());
#endif
    }

    static uint64_t patience_ticks() noexcept {
#if defined(__aarch64__)
        static const uint64_t cached = []() noexcept {
            uint64_t freq = 0;
            __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(freq));
            const uint64_t per_us = freq / 1'000'000u;
            return (per_us ? per_us : uint64_t{24}) * patience_us;
        }();
        return cached;
#else
        return patience_us * 1000u;
#endif
    }

    static constexpr unsigned max_workers = 31;

    struct alignas(128) WorkerSlot {
        // Nonzero generation while this worker is inside a region; 0 when idle.
        std::atomic<uint64_t> active{0};
    };

    struct LaunchArg {
        LanePool* pool = nullptr;
        unsigned id = 0;
        bool is_extra = false;
    };

    static bool run_impl(unsigned lanes, unsigned p_workers, unsigned requested_workers, void* context, Step step) noexcept {
        if (lanes == 0) return true;
        if (lanes == 1) {
            step(context, 0);
            return true;
        }
        if (const qos_class_t own = qos_class_self(); own == QOS_CLASS_UTILITY || own == QOS_CLASS_BACKGROUND) return false;
        LanePool* const pool = instance(p_workers);
        if (!pool) return false;
        // 3-state occupied_: 0 = idle, 1 = real work, 2 = ~10ns keep-warm pulse gate update.
        uint8_t cur = 0;
        while (!pool->occupied_.compare_exchange_weak(cur, 1, std::memory_order_acquire, std::memory_order_relaxed)) {
            if (cur == 1) return false;
            cur = 0;
#if defined(__aarch64__)
            __builtin_arm_yield();
#endif
        }
        const bool use_extra = requested_workers > pool->p_workers_ && lanes - 1 > pool->p_workers_;
        if (use_extra && pool->total_workers_ < std::min(requested_workers, max_workers)) {
            pool->start_extra(requested_workers);
        }
        const bool able = pool->p_workers_ != 0;
        if (able) pool->work(lanes, use_extra, context, step);
        pool->occupied_.store(0, std::memory_order_release);
        if (able) pool->start_lingering();
        return able;
    }

    // Zero-contention dispatch using a Dekker handshake on per-worker 128-byte
    // aligned slots:
    //   - Caller publishes region `next_gen` in `gate_` (one store, read-only
    //     for workers — no CAS storm) and immediately starts lane 0.
    //   - Worker `id` announces `next_gen` in its private `slots_[id].active`
    //     (seq_cst), re-checks that `gate_` still holds `next_gen` with open
    //     seats (seq_cst), takes lanes, then clears `slots_[id].active` to 0.
    //   - Caller closes `gate_` (seats = 0, seq_cst) and waits only on workers
    //     whose `slots_[w].active == next_gen`. Sleeping or preempted workers
    //     never hold up a short region.
    void work(unsigned lanes, bool use_extra, void* context, Step step) noexcept {
        context_ = context;
        step_ = step;
        lanes_ = lanes;
        next_.store(1, std::memory_order_relaxed);
        const uint64_t next_gen = (gate_.load(std::memory_order_relaxed) >> gen_shift) + 1;
        const uint64_t region = next_gen << gen_shift;
        const unsigned p_seats = lanes - 1 < p_workers_ ? lanes - 1 : p_workers_;
        const unsigned active_workers = use_extra ? total_workers_ : p_workers_;
        gate_.store(region | p_seats, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst)) {
            if (p_seats == p_workers_) {
                os_sync_wake_by_address_all(&gate_, sizeof(gate_), OS_SYNC_WAKE_BY_ADDRESS_NONE);
            } else {
                for (unsigned i = 0; i < p_seats; ++i)
                    if (os_sync_wake_by_address_any(&gate_, sizeof(gate_), OS_SYNC_WAKE_BY_ADDRESS_NONE)) break;
            }
        }
        if (use_extra && total_workers_ > p_workers_) {
            const unsigned e_seats = std::min(lanes - 1 - p_workers_, total_workers_ - p_workers_);
            e_gate_.store(region | e_seats, std::memory_order_seq_cst);
            if (e_sleeping_.load(std::memory_order_seq_cst)) {
                os_sync_wake_by_address_all(&e_gate_, sizeof(e_gate_), OS_SYNC_WAKE_BY_ADDRESS_NONE);
            }
        }
        step_(context_, 0);
        take_lanes();
        gate_.store(region, std::memory_order_seq_cst);
        if (use_extra && total_workers_ > p_workers_) e_gate_.store(region, std::memory_order_seq_cst);
        const uint64_t limit = patience_ticks();
        const uint64_t since = ticks_now();
        for (unsigned w = 0; w < active_workers; ++w) {
            uint64_t a = slots_[w].active.load(std::memory_order_seq_cst);
            while (a == next_gen) {
                if (ticks_now() - since < limit) {
                    a = watch(slots_[w].active, next_gen);
                    continue;
                }
                waiting_.store(true, std::memory_order_seq_cst);
                a = slots_[w].active.load(std::memory_order_seq_cst);
                if (a == next_gen) {
                    os_sync_wait_on_address(&slots_[w].active, next_gen, sizeof(slots_[w].active),
                                            OS_SYNC_WAIT_ON_ADDRESS_NONE);
                    a = slots_[w].active.load(std::memory_order_acquire);
                }
                waiting_.store(false, std::memory_order_relaxed);
            }
        }
    }

    // Brief ~10ns gate bump that wakes sleeping P-core workers for a ~0.2us
    // keep-warm touch with zero WFE spin afterwards, preventing Apple Silicon
    // P-clusters from downclocking to 600 MHz between interleaved calls.
    // Never disturbs awake/WFE workers or recently active regions.
    void pulse() noexcept {
        if (getpid() != process_ || linger_exiting().load(std::memory_order_acquire)) return;
        const uint64_t last = last_work_ns_.load(std::memory_order_relaxed);
        if (last && uptime_ns() - last < linger_tick_ns / 2) return;
        if (sleeping_.load(std::memory_order_acquire) == 0) return;
        uint8_t expect = 0;
        if (!occupied_.compare_exchange_strong(expect, 2, std::memory_order_acq_rel, std::memory_order_relaxed)) return;
        if (sleeping_.load(std::memory_order_relaxed) == 0) {
            occupied_.store(0, std::memory_order_release);
            return;
        }
        const uint64_t next_gen = (gate_.load(std::memory_order_relaxed) >> gen_shift) + 1;
        gate_.store((next_gen << gen_shift) | pulse_bit, std::memory_order_seq_cst);
        occupied_.store(0, std::memory_order_release);
        if (sleeping_.load(std::memory_order_seq_cst))
            os_sync_wake_by_address_all(&gate_, sizeof(gate_), OS_SYNC_WAKE_BY_ADDRESS_NONE);
    }

    void start_lingering() noexcept {
        // Never touch GCD in a forked child or during process teardown.
        if (process_ != initial_pid() || linger_exiting().load(std::memory_order_acquire)) return;
        const uint64_t now = uptime_ns();
        last_work_ns_.store(now, std::memory_order_relaxed);
        const uint64_t span = cpu_linger_ns().load(std::memory_order_relaxed);
        if (!span) return;
        linger_until_ns_.store(now + span, std::memory_order_relaxed);
        if (lingering_.exchange(true, std::memory_order_acq_rel)) return;
        static const bool registered_atexit = []() noexcept {
            std::atexit([]() noexcept { LanePool::stop_lingering(); });
            return true;
        }();
        (void)registered_atexit;
        struct TimerCtx {
            LanePool* pool;
            dispatch_source_t source;
        };
        auto* ctx = new (std::nothrow) TimerCtx{this, nullptr};
        if (!ctx) {
            lingering_.store(false, std::memory_order_release);
            return;
        }
        dispatch_source_t timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, DISPATCH_TIMER_STRICT,
                                                         dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0));
        if (!timer) {
            delete ctx;
            lingering_.store(false, std::memory_order_release);
            return;
        }
        ctx->source = timer;
        dispatch_set_context(timer, ctx);
        dispatch_source_set_event_handler_f(timer, [](void* raw) {
            auto* c = static_cast<TimerCtx*>(raw);
            LanePool* p = c->pool;
            if (!linger_exiting().load(std::memory_order_acquire) && getpid() == p->process_ &&
                uptime_ns() < p->linger_until_ns_.load(std::memory_order_relaxed)) {
                p->pulse();
                return;
            }
            p->lingering_.store(false, std::memory_order_release);
            dispatch_source_cancel(c->source);
        });
        dispatch_source_set_cancel_handler_f(timer, [](void* raw) {
            auto* c = static_cast<TimerCtx*>(raw);
            dispatch_source_t src = c->source;
            delete c;
            dispatch_release(src);
        });
        dispatch_source_set_timer(timer, dispatch_time(DISPATCH_TIME_NOW, linger_tick_ns), linger_tick_ns, 0);
        dispatch_resume(timer);
    }

    void take_lanes() noexcept {
        if (next_.load(std::memory_order_relaxed) >= lanes_) return;
        for (uint32_t i; (i = next_.fetch_add(1, std::memory_order_relaxed)) < lanes_;) step_(context_, i);
    }

    [[noreturn]] void serve(unsigned id, bool is_extra) noexcept {
        std::atomic<uint64_t>& my_gate = is_extra ? e_gate_ : gate_;
        std::atomic<uint32_t>& my_sleeping = is_extra ? e_sleeping_ : sleeping_;
        const unsigned local_id = is_extra ? (id - p_workers_) : id;
        const uint64_t real_spin = is_extra ? uint64_t{0} : patience_ticks();
        uint64_t spin_ticks = real_spin;
        for (uint64_t seen = 0;;) {
            uint64_t gate = my_gate.load(std::memory_order_acquire);
            uint64_t gen = gate >> gen_shift;
            const bool is_pulse = (gate & pulse_bit) != 0;
            const uint32_t seats = static_cast<uint32_t>(gate & 255u);
            if (gen == seen || (!seats && !is_pulse)) {
                await(my_gate, my_sleeping, gate, seen, spin_ticks);
                continue;
            }
            seen = gen;
            if (is_pulse) {
                // Tiny ~0.2us ALU touch keeps the P-cluster DVFS clock warm;
                // return to kernel sleep immediately with zero WFE spin.
                uint64_t x = id + 1;
                for (int k = 0; k < 300; ++k) x = x * 6364136223846793005ULL + 1;
                if (x == 0) pulse_sink().store(x, std::memory_order_relaxed);
                spin_ticks = 0;
                continue;
            }
            spin_ticks = real_spin;
            if (local_id >= seats && my_sleeping.load(std::memory_order_relaxed) == 0) continue;
            slots_[id].active.store(gen, std::memory_order_seq_cst);
            const uint64_t check = my_gate.load(std::memory_order_seq_cst);
            if ((check & 255u) != 0 && (check >> gen_shift) == gen) {
                take_lanes();
            }
            slots_[id].active.store(0, std::memory_order_seq_cst);
            if (waiting_.load(std::memory_order_seq_cst))
                os_sync_wake_by_address_all(&slots_[id].active, sizeof(slots_[id].active),
                                            OS_SYNC_WAKE_BY_ADDRESS_NONE);
        }
    }

    // Watches the gate in low-power WFE for `spin_ticks`, then sleeps until it changes.
    static void await(std::atomic<uint64_t>& gate_word, std::atomic<uint32_t>& sleeping_word,
                      uint64_t gate, uint64_t seen, uint64_t spin_ticks) noexcept {
        if (spin_ticks > 0) {
            for (const uint64_t since = ticks_now(); ticks_now() - since < spin_ticks;) {
                gate = watch(gate_word, gate);
                if ((gate >> gen_shift) != seen && (gate & active_mask)) return;
            }
        }
        sleeping_word.fetch_add(1, std::memory_order_seq_cst);
        if (gate_word.load(std::memory_order_seq_cst) == gate)
            os_sync_wait_on_address(&gate_word, gate, sizeof(gate_word), OS_SYNC_WAIT_ON_ADDRESS_NONE);
        sleeping_word.fetch_sub(1, std::memory_order_relaxed);
    }

    // Waits a little for `word` to change from `value` and returns what it holds.
    // The processor idles meanwhile: another core's write to the watched line
    // ends WFE at once, and the kernel's timer events end it after about 1 us.
    template<class T>
    static T watch(std::atomic<T>& word, T value) noexcept {
#if defined(__aarch64__)
        if (__builtin_arm_ldaex(reinterpret_cast<volatile T*>(&word)) == value) __builtin_arm_wfe();
        else __builtin_arm_clrex();
#endif
        return word.load(std::memory_order_acquire);
    }

    // The pool of this process. It is never destroyed: its threads live as long
    // as the process. They do not survive a fork, so a child starts its own.
    static LanePool* instance(unsigned p_workers) noexcept {
        (void)initial_pid();
        static std::atomic<LanePool*> current{nullptr};
        LanePool* pool = current.load(std::memory_order_acquire);
        if (pool && pool->process_ == getpid()) return pool;
        auto* const fresh = new (std::nothrow) LanePool;
        if (!fresh) return nullptr;
        if (!current.compare_exchange_strong(pool, fresh)) {
            delete fresh;
            return pool;
        }
        fresh->start(p_workers);
        fresh->occupied_.store(0, std::memory_order_release);
        return fresh;
    }

    // The threads block every signal, like libdispatch's, so that handlers keep
    // running on the threads of the host program. USER_INTERACTIVE QoS keeps
    // P-core lanes pinned to Apple Silicon performance cores without E-core stragglers.
    void start(unsigned p_workers) noexcept {
        sigset_t all, before;
        pthread_attr_t attributes;
        if (pthread_attr_init(&attributes)) return;
        pthread_attr_setdetachstate(&attributes, PTHREAD_CREATE_DETACHED);
        pthread_attr_set_qos_class_np(&attributes, QOS_CLASS_USER_INTERACTIVE, 0);
        sigfillset(&all);
        pthread_sigmask(SIG_SETMASK, &all, &before);
        const auto serve_entry = [](void* raw) -> void* {
            const auto* arg = static_cast<const LaunchArg*>(raw);
            pthread_setname_np("scimetal lane");
            arg->pool->serve(arg->id, arg->is_extra);
        };
        const unsigned limit = p_workers < max_workers ? p_workers : max_workers;
        for (pthread_t thread; p_workers_ < limit; ++p_workers_) {
            launch_args_[p_workers_] = {this, p_workers_, false};
            if (pthread_create(&thread, &attributes, serve_entry, &launch_args_[p_workers_])) break;
        }
        total_workers_ = p_workers_;
        pthread_sigmask(SIG_SETMASK, &before, nullptr);
        pthread_attr_destroy(&attributes);
    }

    // Lazily spawns extra (efficiency-core) workers on first run_all() call.
    // Caller owns occupied_ == 1, so no concurrent mutation is possible.
    void start_extra(unsigned requested_workers) noexcept {
        const unsigned limit = requested_workers < max_workers ? requested_workers : max_workers;
        if (total_workers_ >= limit) return;
        sigset_t all, before;
        pthread_attr_t attributes;
        if (pthread_attr_init(&attributes)) return;
        pthread_attr_setdetachstate(&attributes, PTHREAD_CREATE_DETACHED);
        pthread_attr_set_qos_class_np(&attributes, QOS_CLASS_USER_INITIATED, 0);
        sigfillset(&all);
        pthread_sigmask(SIG_SETMASK, &all, &before);
        const auto serve_entry = [](void* raw) -> void* {
            const auto* arg = static_cast<const LaunchArg*>(raw);
            pthread_setname_np("scimetal extra lane");
            arg->pool->serve(arg->id, arg->is_extra);
        };
        for (pthread_t thread; total_workers_ < limit; ++total_workers_) {
            launch_args_[total_workers_] = {this, total_workers_, true};
            if (pthread_create(&thread, &attributes, serve_entry, &launch_args_[total_workers_])) break;
        }
        pthread_sigmask(SIG_SETMASK, &before, nullptr);
        pthread_attr_destroy(&attributes);
    }

    static std::atomic<uint64_t>& cpu_linger_ns() noexcept {
        static std::atomic<uint64_t> value{[]() noexcept -> uint64_t {
            const char* env = std::getenv("SCIMETAL_CPU_LINGER_MS");
            if (env) {
                const double ms = std::atof(env);
                return ms > 0.0 ? static_cast<uint64_t>(std::min(ms, 10'000.0) * 1e6) : uint64_t{0};
            }
            return uint64_t{1'000'000'000ULL};
        }()};
        return value;
    }
    static std::atomic<bool>& linger_exiting() noexcept {
        static std::atomic<bool> value{false};
        return value;
    }
    static std::atomic<uint64_t>& pulse_sink() noexcept {
        static std::atomic<uint64_t> value{0};
        return value;
    }

    alignas(128) std::atomic<uint64_t> gate_{0};
    alignas(128) std::atomic<uint32_t> sleeping_{0};
    alignas(128) std::atomic<uint64_t> e_gate_{0};
    alignas(128) std::atomic<uint32_t> e_sleeping_{0};
    alignas(128) std::atomic<uint32_t> next_{0};
    alignas(128) std::atomic<bool> waiting_{false};
    alignas(128) std::atomic<uint8_t> occupied_{1}; // until its threads have started
    alignas(128) std::atomic<uint64_t> linger_until_ns_{0};
    std::atomic<uint64_t> last_work_ns_{0};
    std::atomic<bool> lingering_{false};
    WorkerSlot slots_[max_workers]{};
    LaunchArg launch_args_[max_workers]{};
    void* context_ = nullptr;
    Step step_ = nullptr;
    uint32_t lanes_ = 0;
    unsigned p_workers_ = 0;
    unsigned total_workers_ = 0;
    const pid_t process_ = getpid();
};

} // namespace sm::detail::parallel
#endif
