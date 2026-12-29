#include "sm/detail/storage.hpp"
#include "sm/detail/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iterator>
#include <limits>
#include <list>
#include <map>
#include <mutex>
#include <new>
#include <time.h>
#include <unordered_map>
#include <vector>
#include <dispatch/dispatch.h>
#include <malloc/malloc.h>
#include <unistd.h>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace {
using sm::detail::AsyncSync;
using sm::detail::Error;
using sm::detail::RawAllocation;

constexpr uint64_t arena_slab_bytes = 256u << 10;
constexpr uint64_t arena_slice_alignment = 256;
constexpr uint64_t arena_max_slice_bytes = 32u << 10;
constexpr uint64_t arena_max_logical = arena_max_slice_bytes - 64;
constexpr uint64_t arena_min_headroom_bytes = 4u << 20;
constexpr uint64_t overfit_min_capacity = 1u << 20;
constexpr uint64_t parallel_zero_threshold = uint64_t{512} << 10;

inline long host_page_size() noexcept {
    static const long page_size = sysconf(_SC_PAGESIZE);
    return page_size;
}

inline uint64_t uptime_ns() noexcept {
#ifdef __APPLE__
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
#else
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
#endif
}

inline void zero_bytes_slice(uint8_t* dst, uint64_t bytes, bool stream) noexcept {
#if defined(__ARM_NEON)
    if (stream && bytes >= 64) {
        uint64_t i = 0;
        const uintptr_t mis = reinterpret_cast<uintptr_t>(dst) & 31u;
        if (mis) {
            const uint64_t head = 32u - mis;
            std::memset(dst, 0, static_cast<size_t>(head));
            i = head;
        }
        const uint64x2_t z = vdupq_n_u64(0);
        for (; i + 64 <= bytes; i += 64) {
            __asm__ volatile("stnp %q1, %q2, [%0]\n\tstnp %q1, %q2, [%0, #32]"
                             :
                             : "r"(dst + i), "w"(z), "w"(z)
                             : "memory");
        }
        if (i < bytes) std::memset(dst + i, 0, static_cast<size_t>(bytes - i));
        return;
    }
#else
    (void)stream;
#endif
    std::memset(dst, 0, static_cast<size_t>(bytes));
}

inline void zero_bytes(uint8_t* dst, uint64_t bytes) noexcept {
    if (!bytes) return;
    if (bytes < parallel_zero_threshold) {
        std::memset(dst, 0, static_cast<size_t>(bytes));
        return;
    }
    constexpr uint64_t grain = uint64_t{64} << 10;
    sm::detail::parallel::parallel_ranges(bytes, grain, 64, [&](unsigned, uint64_t begin, uint64_t end) {
        zero_bytes_slice(dst + begin, end - begin, true);
    });
}

struct Key {
    uint32_t kind;
    uint64_t device, id;
    bool operator==(const Key&) const = default;
};
struct KeyHash {
    size_t operator()(const Key& key) const noexcept {
        return std::hash<uint64_t>{}(key.id) ^
               (std::hash<uint64_t>{}(key.device) << 1) ^ key.kind;
    }
};
struct Allocation;
struct ArenaSlab;
struct CacheEntry {
    RawAllocation raw;
    std::shared_ptr<ArenaSlab> slab;
    bool spare = false;
    uint64_t capacity() const noexcept;
};
// Fresh pages cost more than most calls take, so once results of some size are
// evidently being kept rather than released, spares are prepared in advance.
constexpr uint64_t spare_min_capacity = uint64_t{1} << 20;
constexpr uint32_t max_spares = 2;
// Each spare adds to the storage in circulation, so none are made while much of it lies
// idle: with arrays of ever new sizes they would pile up.
constexpr uint64_t most_idle(uint64_t capacity) { return std::max(5 * capacity, uint64_t{256} << 20); }
struct Demand {
    uint32_t misses = 0;    // recent checkouts that found nothing idle
    uint32_t spares = 0;    // in the cache or being prepared
    uint32_t preparing = 0;
    uint64_t last_miss_ns = 0;
};
struct ArenaSlab {
    RawAllocation raw;
    uint64_t bump = 0;
    uint64_t active_slices = 0;
    void* prior_event = nullptr;
    uint64_t prior_value = 0;
    bool in_active_list = false;
    bool in_idle_cache = false;
    std::atomic<bool> has_in_flight{false};
    std::list<CacheEntry>::iterator cache_it;
};
uint64_t CacheEntry::capacity() const noexcept {
    return slab ? slab->raw.capacity : raw.capacity;
}

struct Entry { std::weak_ptr<Allocation> allocation; uint64_t generation; };
struct State {
    pid_t pid = getpid();
    uint32_t kind;
    bool poison, open = true; // open: a context handle can still reuse cached storage
    uint64_t limit, external, owned = 0, borrowed = 0, pending = 0, cached = 0, peak, count = 0;
    uint64_t cache_limit;
    bool explicit_cache_limit = false;
    std::mutex mutex;
    char error[256]{};
    std::atomic<bool> has_error{false};
    std::unordered_map<Key, Entry, KeyHash> allocations;
    std::unordered_multimap<void*, Allocation*> live_metal;
    std::map<uintptr_t, Allocation*> owned_hosts; // whole owned Metal allocations by their first host byte
    std::atomic<uint64_t> owned_hosts_count{0};
    // Idle owned Metal storage, least recently cached first, indexed by
    // capacity. It stays charged as cached bytes until reused or evicted.
    std::list<CacheEntry> cache;
    std::multimap<uint64_t, std::list<CacheEntry>::iterator> cache_index;
    std::map<uint64_t, Demand> demand; // by capacity
    uint64_t preparing = 0; // bytes of the spares on their way, part of `pending`
    std::atomic<uint64_t> spare_generation{0}; // invalidate queued work on trim, pressure, or a smaller cache
    std::condition_variable spare_ready;
    std::vector<std::shared_ptr<ArenaSlab>> active_slabs;
    std::vector<std::shared_ptr<ArenaSlab>> idle_slabs;
    std::mutex async_mutex;
    std::vector<std::shared_ptr<AsyncSync>> async_submissions;
    std::atomic<uint64_t> gpu_operations{0}, gpu_command_buffers{0}, gpu_dispatches{0}, gpu_ns{0};
    std::atomic<uint64_t> native_allocations{0}, cached_reuses{0};
    std::atomic<uint64_t> host_wait_ns{0}, host_fill_bytes{0};
    explicit State(const sm_context_options& options)
        : kind(options.storage_kind), poison((options.flags & SM_CONTEXT_POISON_UNWRITTEN) != 0),
          limit(options.memory_limit_bytes), external(options.external_reservation_bytes), peak(external),
          cache_limit(kind == SM_BUFFER_METAL ? (limit - external) / 4 : 0) {}
    uint64_t total() const noexcept { return external + owned + borrowed + pending + cached; }
    // Learn the actual owned-storage footprint, including idle scratch from an
    // earlier phase of a synchronous operation. Pending reservations can count
    // cached storage a second time, and borrowed storage cannot be reused here.
    // An explicit caller limit always wins, including a limit of zero.
    void observe_owned_storage() noexcept {
        if (kind == SM_BUFFER_METAL && !explicit_cache_limit)
            cache_limit = std::max(cache_limit, std::min(owned + cached, (limit - external) / 2));
    }
    // The caller holds mutex. Explicit cache controls can defer destruction
    // until they release the lock; admission frees the storage immediately.
    void evict_oldest(std::list<CacheEntry>* evicted = nullptr) noexcept {
        const auto oldest = cache.begin();
        const uint64_t capacity = oldest->capacity();
        if (oldest->slab) {
            oldest->slab->in_idle_cache = false;
            auto it = std::find(idle_slabs.begin(), idle_slabs.end(), oldest->slab);
            if (it != idle_slabs.end()) idle_slabs.erase(it);
        } else {
            const auto range = cache_index.equal_range(capacity);
            for (auto entry = range.first; entry != range.second; ++entry)
                if (entry->second == oldest) {
                    cache_index.erase(entry);
                    break;
                }
            if (oldest->spare) --demand[capacity].spares;
        }
        if (evicted) evicted->splice(evicted->end(), cache, oldest);
        else cache.erase(oldest);
        cached -= capacity;
    }
    void clear_cache(std::list<CacheEntry>& evicted) noexcept {
        ++spare_generation;
        for (auto& entry : cache) {
            if (entry.slab) entry.slab->in_idle_cache = false;
            if (entry.spare) --demand[entry.capacity()].spares;
        }
        evicted.splice(evicted.end(), cache);
        cached = 0;
        cache_index.clear();
        idle_slabs.clear();
    }
    void shrink_cache(uint64_t bytes) noexcept {
        while (cached > bytes) evict_oldest();
    }
    // Speculative work must yield to an otherwise affordable request. Keep
    // its reservation charged until the worker has disposed of the storage.
    void yield_spares(std::unique_lock<std::mutex>& lock, uint64_t bytes) {
        const auto available = [&] { return limit - (total() - cached); };
        if (!preparing || bytes <= available() || bytes - available() > preparing) return;
        ++spare_generation;
        spare_ready.wait_for(lock, std::chrono::milliseconds(200), [&] {
            return !preparing || bytes <= available();
        });
    }
    // Idle cached storage gives way before admission fails.
    void admit(uint64_t bytes) {
        while (bytes > limit - total() && !cache.empty()) evict_oldest();
        if (bytes > limit - total()) throw Error(SM_EOOM, "context memory limit exceeded");
    }
    void mark_peak() noexcept { peak = std::max(peak, total()); }
};

void insert_live_metal(State& state, void* metal, Allocation* allocation) {
    if (metal) state.live_metal.emplace(metal, allocation);
}
void erase_live_metal(State& state, void* metal, Allocation* allocation) noexcept {
    if (!metal) return;
    const auto range = state.live_metal.equal_range(metal);
    for (auto it = range.first; it != range.second; ++it) {
        if (it->second == allocation) {
            state.live_metal.erase(it);
            break;
        }
    }
}

// An identity also includes the producer owner/callback convention. Equal IDs
// with different backing or owners are rejected, rather than treated as aliases.
struct Identity {
    void* owner;
    sm_owner_callback retain, release;
    bool operator==(const Identity&) const = default;
};
std::atomic<uint64_t> next_id{1}, next_generation{1};

struct ForeignHold {
    sm_buffer_view view{};
    bool active = false;
    explicit ForeignHold(const sm_buffer_view& source) : view(source) {
        view.retain(view.owner);
        active = true;
    }
    ~ForeignHold() noexcept {
        if (active) {
            // C owner callbacks must not throw. Contain a misbehaving callback
            // at the ABI boundary; there is no recoverable ownership protocol.
            try { view.release(view.owner); } catch (...) {}
        }
    }
};
struct PendingFill {
    bool active = false;
    bool zero_logical = false;
    bool poison_logical = false;
    uint64_t offset = 0;
    uint64_t logical = 0;
    uint64_t capacity = 0;
};
struct Allocation {
    std::shared_ptr<State> state;
    Key key{};
    uint64_t generation = next_generation.fetch_add(1, std::memory_order_relaxed);
    uint64_t capacity = 0, logical_capacity = 0, owned_logical_bytes = 0;
    void* host = nullptr;
    void* metal = nullptr;
    Identity identity{};
    // Foreign Arrow releases can re-enter the context. Destroy this hold after
    // the MTLBuffer, and outside the state lock held by the destructor body.
    std::shared_ptr<void> producer;
    RawAllocation raw;
    std::shared_ptr<ArenaSlab> arena_slab;
    uint64_t arena_offset = 0, arena_slice_bytes = 0;
    std::unique_ptr<ForeignHold> foreign;
    bool owned = false, adopted = false, charged = false, host_readable = true;

    mutable std::mutex sync_mutex;
    std::atomic<bool> host_ready{true};
    std::atomic<bool> has_sync_state{false};
    std::atomic<bool> has_in_flight{false};
    PendingFill pending_fill{};
    void* prior_event = nullptr;
    uint64_t prior_value = 0;
    void* producer_event = nullptr;
    uint64_t producer_value = 0;
    std::shared_ptr<AsyncSync> producer_sync;

    ~Allocation() noexcept {
        // Handles and descriptor owners prevent destruction in inherited
        // processes. Uncharged storage was never published: free it directly.
        foreign.reset();
        if (!charged) return;
        std::shared_ptr<ArenaSlab> dead_slab;
        std::shared_ptr<void> dead_owner;
        {
            std::lock_guard lock(state->mutex);
            --state->count;
            auto entry = state->allocations.find(key);
            if (entry != state->allocations.end() && entry->second.generation == generation)
                state->allocations.erase(entry);
            erase_live_metal(*state, metal, this);
            if ((owned || adopted) && metal && !arena_slab) {
                const auto entry = state->owned_hosts.find(reinterpret_cast<uintptr_t>(host));
                if (entry != state->owned_hosts.end() && entry->second == this) {
                    state->owned_hosts.erase(entry);
                    state->owned_hosts_count.fetch_sub(1, std::memory_order_release);
                }
            }
            if (arena_slab) {
                if (--arena_slab->active_slices == 0) {
                    state->owned -= arena_slab->raw.capacity;
                    auto active_it = std::find(state->active_slabs.begin(), state->active_slabs.end(), arena_slab);
                    if (active_it != state->active_slabs.end()) state->active_slabs.erase(active_it);
                    arena_slab->in_active_list = false;
                    if (state->open && arena_slab->raw.capacity <= state->cache_limit) {
                        state->shrink_cache(state->cache_limit - arena_slab->raw.capacity);
                        try {
                            CacheEntry item{};
                            item.slab = arena_slab;
                            state->cache.push_back(std::move(item));
                            try {
                                state->idle_slabs.push_back(arena_slab);
                            } catch (...) {
                                state->cache.pop_back();
                                throw;
                            }
                            arena_slab->cache_it = std::prev(state->cache.end());
                            arena_slab->in_idle_cache = true;
                            state->cached += arena_slab->raw.capacity;
                            arena_slab.reset();
                            return;
                        } catch (...) {}
                    }
                }
                dead_slab = std::move(arena_slab);
                return;
            }
            if (owned) state->owned -= capacity;
            else state->borrowed -= capacity;
            // Owned Metal storage returns to an open context's cache when it fits.
            // Anything else is freed before its bytes leave the budget.
            if (owned && raw.metal && state->open && capacity <= state->cache_limit) {
                state->shrink_cache(state->cache_limit - capacity);
                try {
                    CacheEntry item{};
                    item.raw = std::move(raw);
                    item.raw.cached_at_ns = uptime_ns();
                    state->cache.push_back(std::move(item));
                    try {
                        state->cache_index.emplace(capacity, std::prev(state->cache.end()));
                    } catch (...) {
                        raw = std::move(state->cache.back().raw);
                        state->cache.pop_back();
                        throw;
                    }
                    state->cached += capacity;
                    return;
                } catch (...) {} // no memory for bookkeeping: free instead
            }
            dead_owner = std::move(raw.owner);
        }
    }
};

struct ThreadDiagnostic {
    std::weak_ptr<State> state;
    pid_t pid = 0;
    char error[256]{};
};
thread_local ThreadDiagnostic tls_diagnostic;

void state_error(const std::shared_ptr<State>& state, const char* message) noexcept {
    if (!state || state->pid != getpid()) return;
    const char* text = message ? message : "";
    size_t length = 0;
    while (length + 1 < sizeof(state->error) && text[length]) ++length;
    try {
        tls_diagnostic.state = state;
        tls_diagnostic.pid = state->pid;
        std::memcpy(tls_diagnostic.error, text, length);
        tls_diagnostic.error[length] = '\0';
    } catch (...) {}
    if (length == 0 && !state->has_error.load(std::memory_order_acquire)) return;
    try {
        std::lock_guard lock(state->mutex);
        std::memcpy(state->error, text, length);
        state->error[length] = '\0';
        state->has_error.store(length != 0, std::memory_order_release);
    } catch (...) {}
}

uint64_t checked_add(uint64_t left, uint64_t right) {
    uint64_t result;
    if (sm_checked_add(left, right, &result) != SM_OK)
        throw Error(SM_EOVERFLOW, "buffer size arithmetic overflow");
    return result;
}
} // namespace

struct sm_context {
    std::atomic<uint64_t> refs{1};
    pid_t pid = getpid();
    std::shared_ptr<State> state;
    explicit sm_context(std::shared_ptr<State> value) : state(std::move(value)) {}
    ~sm_context() {
        // Without a handle nothing can reuse cached storage: free it, and let
        // surviving buffers free their storage directly.
        if (pid != getpid()) return;
        std::list<CacheEntry> evicted;
        {
            std::lock_guard lock(state->mutex);
            state->open = false;
            state->clear_cache(evicted);
        }
    }
};
struct sm_buffer {
    std::atomic<uint64_t> refs{1};
    pid_t pid = getpid();
    std::shared_ptr<Allocation> allocation;
    uint64_t offset, size;
    sm_buffer(std::shared_ptr<Allocation> value, uint64_t start, uint64_t length)
        : allocation(std::move(value)), offset(start), size(length) {}
};

namespace {
void check_buffer(const sm_buffer* buffer) {
    if (!buffer) throw Error(SM_EINVAL, "null buffer");
    if (buffer->pid != getpid()) throw Error(SM_ESTATE, "inherited buffer is unusable after fork");
}
void check_buffer_context(const sm_buffer* buffer, sm_context* expected) {
    check_buffer(buffer);
    if (expected) {
        sm::detail::check_context(expected);
        if (buffer->allocation->state != expected->state)
            throw Error(SM_EINVAL, "buffer must first be admitted to operation context");
    }
}
// Zeroed storage, or for complete producers only zeroed padding. Returns the
// bytes zero-filled (test-only poisoning is not counted).
uint64_t initialize(uint8_t* host, uint64_t logical, uint64_t capacity, sm::detail::Fill fill, bool poison) {
    if (fill == sm::detail::Fill::zero || fill == sm::detail::Fill::device_zero) {
        zero_bytes(host, capacity);
        return capacity;
    }
    if (poison && logical) std::memset(host, 0xa5, static_cast<size_t>(logical));
    if (fill == sm::detail::Fill::scratch) return 0;
    zero_bytes(host + logical, capacity - logical);
    return capacity - logical;
}

void wait_raw_in_flight(RawAllocation& raw, sm_context* waiter) {
    if (raw.in_flight_sync) {
        raw.in_flight_sync->wait(waiter);
        raw.in_flight_sync.reset();
        raw.in_flight_event = nullptr;
        raw.in_flight_value = 0;
    } else if (raw.in_flight_event && raw.in_flight_value) {
        const uint64_t ns = sm::detail::wait_metal_event(raw.in_flight_event, raw.in_flight_value);
        if (waiter && ns) sm::detail::record_host_wait(waiter, ns);
        raw.in_flight_event = nullptr;
        raw.in_flight_value = 0;
    }
}

void ensure_host_ready(Allocation& allocation, sm_context* waiter) {
    if (allocation.host_ready.load(std::memory_order_acquire)) return;
    std::lock_guard lock(allocation.sync_mutex);
    if (allocation.host_ready.load(std::memory_order_relaxed)) return;
    if (allocation.producer_sync) {
        allocation.producer_sync->wait(waiter);
        allocation.producer_sync.reset();
        allocation.producer_event = nullptr;
        allocation.producer_value = 0;
    } else if (allocation.producer_event && allocation.producer_value) {
        const uint64_t ns = sm::detail::wait_metal_event(allocation.producer_event, allocation.producer_value);
        if (waiter && ns) sm::detail::record_host_wait(waiter, ns);
        allocation.producer_event = nullptr;
        allocation.producer_value = 0;
    }
    if (allocation.prior_event && allocation.prior_value) {
        const uint64_t ns = sm::detail::wait_metal_event(allocation.prior_event, allocation.prior_value);
        if (waiter && ns) sm::detail::record_host_wait(waiter, ns);
        allocation.prior_event = nullptr;
        allocation.prior_value = 0;
    }
    if (allocation.pending_fill.active) {
        auto* base = static_cast<uint8_t*>(allocation.host) + allocation.pending_fill.offset;
        const auto fill = allocation.pending_fill.zero_logical ? sm::detail::Fill::zero : sm::detail::Fill::unfilled;
        const uint64_t zeroed = initialize(base, allocation.pending_fill.logical, allocation.pending_fill.capacity,
                                           fill, allocation.pending_fill.poison_logical);
        allocation.state->host_fill_bytes.fetch_add(zeroed, std::memory_order_relaxed);
        allocation.pending_fill.active = false;
    }
    allocation.has_sync_state.store(false, std::memory_order_release);
    allocation.host_ready.store(true, std::memory_order_release);
}

template<class Function> sm_status buffer_api(const sm_buffer* buffer, Function&& function) noexcept {
    try {
        check_buffer(buffer);
        function();
        state_error(buffer->allocation->state, "");
        return SM_OK;
    } catch (const Error& error) {
        if (buffer && buffer->pid == getpid()) state_error(buffer->allocation->state, error.what());
        return error.status;
    } catch (const std::bad_alloc&) {
        if (buffer && buffer->pid == getpid()) state_error(buffer->allocation->state, "native allocation failed");
        return SM_EOOM;
    } catch (...) {
        if (buffer && buffer->pid == getpid()) state_error(buffer->allocation->state, "native buffer operation failed");
        return SM_EBACKEND;
    }
}
struct ExportOwner {
    std::atomic<uint64_t> refs{1};
    pid_t pid = getpid();
    std::shared_ptr<Allocation> allocation;
    explicit ExportOwner(std::shared_ptr<Allocation> value) : allocation(std::move(value)) {}
};
void export_retain(void* pointer) noexcept {
    auto* owner = static_cast<ExportOwner*>(pointer);
    if (owner && owner->pid == getpid()) owner->refs.fetch_add(1, std::memory_order_relaxed);
}
void export_release(void* pointer) noexcept {
    auto* owner = static_cast<ExportOwner*>(pointer);
    if (owner && owner->pid == getpid() && owner->refs.fetch_sub(1, std::memory_order_acq_rel) == 1)
        delete owner;
}

Identity source_identity(const sm_buffer_view& source) {
    if (source.retain == export_retain && source.release == export_release) {
        const auto* owner = static_cast<const ExportOwner*>(source.owner);
        if (owner->pid != getpid()) throw Error(SM_ESTATE, "inherited export is unusable after fork");
        const auto& allocation = owner->allocation;
        if (allocation->key != Key{source.kind, source.device_id, source.allocation_id} ||
            allocation->host != source.host_base || allocation->metal != source.metal_buffer ||
            allocation->capacity != source.capacity)
            throw Error(SM_EINVAL, "native export backing metadata changed");
        return allocation->identity;
    }
    return {source.owner, source.retain, source.release};
}
bool same_backing(const Allocation& allocation, const sm_buffer_view& source, Identity identity) {
    return allocation.host == source.host_base && allocation.metal == source.metal_buffer &&
           allocation.capacity == source.capacity && allocation.identity == identity;
}

std::shared_ptr<Allocation> admitted_source(sm_context* context, const sm_buffer_view& source) {
    const Identity identity = source_identity(source);
    const Key key{source.kind, source.device_id, source.allocation_id};
    const auto state = context->state;
    const bool need_producer = source.kind == SM_BUFFER_METAL && !(source.flags & SM_BUFFER_PRODUCER_COMPLETE);
    std::shared_ptr<AsyncSync> exported_sync;
    if (need_producer && source.retain == export_retain && source.release == export_release) {
        const auto& src_alloc = static_cast<const ExportOwner*>(source.owner)->allocation;
        std::lock_guard src_lock(src_alloc->sync_mutex);
        exported_sync = src_alloc->producer_sync;
    }
    std::shared_ptr<Allocation> existing;
    {
        std::lock_guard lock(state->mutex);
        auto entry = state->allocations.find(key);
        if (entry != state->allocations.end()) existing = entry->second.allocation.lock();
    }
    if (existing) {
        if (!same_backing(*existing, source, identity))
            throw Error(SM_EINVAL, "allocation identity collides with different backing");
        if (need_producer) {
            std::lock_guard sync_lock(existing->sync_mutex);
            if (!sm::detail::metal_event_complete(source.completion_event, source.completion_value)) {
                existing->producer_event = source.completion_event;
                existing->producer_value = source.completion_value;
                if (exported_sync) existing->producer_sync = std::move(exported_sync);
                existing->has_sync_state.store(true, std::memory_order_release);
                existing->host_ready.store(false, std::memory_order_release);
            }
        }
        return existing;
    }
    // Retain/release may reenter this context; neither runs under its mutex.
    auto candidate = std::make_shared<Allocation>();
    candidate->state = state;
    candidate->key = key;
    candidate->capacity = source.capacity;
    candidate->host = source.host_base;
    candidate->metal = source.metal_buffer;
    candidate->identity = identity;
    candidate->host_readable = (source.flags & SM_BUFFER_HOST_READABLE) != 0;
    candidate->foreign = std::make_unique<ForeignHold>(source);
    if (need_producer) {
        if (!sm::detail::metal_event_complete(source.completion_event, source.completion_value)) {
            candidate->producer_event = source.completion_event;
            candidate->producer_value = source.completion_value;
            if (exported_sync) candidate->producer_sync = std::move(exported_sync);
            candidate->has_sync_state.store(true, std::memory_order_release);
            candidate->host_ready.store(false, std::memory_order_release);
        }
    }
    std::shared_ptr<Allocation> result;
    {
        std::unique_lock lock(state->mutex);
        state->yield_spares(lock, source.capacity);
        auto entry = state->allocations.find(key);
        if (entry != state->allocations.end()) result = entry->second.allocation.lock();
        if (result) {
            if (!same_backing(*result, source, identity))
                throw Error(SM_EINVAL, "allocation identity collides with different backing");
        } else {
            state->admit(source.capacity);
            state->allocations.insert_or_assign(key, Entry{candidate, candidate->generation});
            insert_live_metal(*state, candidate->metal, candidate.get());
            state->borrowed += source.capacity;
            ++state->count;
            candidate->charged = true;
            state->mark_peak();
            result = candidate;
        }
    }
    if (result != candidate && need_producer) {
        std::lock_guard sync_lock(result->sync_mutex);
        if (!sm::detail::metal_event_complete(source.completion_event, source.completion_value)) {
            result->producer_event = source.completion_event;
            result->producer_value = source.completion_value;
            if (exported_sync) result->producer_sync = std::move(exported_sync);
            result->has_sync_state.store(true, std::memory_order_release);
            result->host_ready.store(false, std::memory_order_release);
        }
    }
    return result;
}
} // namespace

namespace sm::detail {
struct Reservation::Impl {
    std::shared_ptr<State> state;
    uint64_t remaining;
    pid_t pid = getpid();
    Impl(std::shared_ptr<State> value, uint64_t bytes) : state(std::move(value)), remaining(bytes) {}
};
namespace {
void dispose_reservation(Reservation::Impl* reservation) noexcept {
    if (!reservation || reservation->pid != getpid()) return;
    if (reservation->remaining != 0) {
        std::lock_guard lock(reservation->state->mutex);
        reservation->state->pending -= reservation->remaining;
    }
    delete reservation;
}
}
Reservation::~Reservation() { dispose_reservation(impl_); }
Reservation& Reservation::operator=(Reservation&& other) noexcept {
    if (this != &other) {
        dispose_reservation(impl_);
        impl_ = std::exchange(other.impl_, nullptr);
    }
    return *this;
}
void check_context(sm_context* context) {
    if (!context) throw Error(SM_EINVAL, "null context");
    if (context->pid != getpid()) throw Error(SM_ESTATE, "inherited context is unusable after fork");
}
void set_error(sm_context* context, sm_status, const char* message) noexcept {
    if (context && context->pid == getpid()) state_error(context->state, message);
}
uint64_t padded_capacity(uint64_t logical, sm_context* context) {
    uint64_t alignment = 64;
    if (context) {
        check_context(context);
        if (context->state->kind == SM_BUFFER_METAL) {
            const long page_size = host_page_size();
            if (page_size < 64 || (page_size & (page_size - 1)))
                throw Error(SM_EBACKEND, "unsupported host page size for Metal admission");
            alignment = static_cast<uint64_t>(page_size);
        }
    }
    const uint64_t size = checked_add(logical, 64);
    const uint64_t capacity = checked_add(size, alignment - 1) & ~(alignment - 1);
    if (capacity > std::numeric_limits<size_t>::max())
        throw Error(SM_EOVERFLOW, "buffer exceeds host address range");
    return capacity;
}
Reservation reserve(sm_context* context, uint64_t bytes) {
    check_context(context);
    auto reservation = std::make_unique<Reservation::Impl>(context->state, bytes);
    {
        std::unique_lock lock(context->state->mutex);
        context->state->yield_spares(lock, bytes);
        context->state->admit(bytes);
        context->state->pending += bytes;
        context->state->mark_peak();
    }
    return Reservation(reservation.release());
}
namespace {
// Pending bytes that keep a reused buffer charged between leaving the cache and
// registration; released if allocation fails in between.
struct Held {
    std::shared_ptr<State> state;
    uint64_t bytes = 0;
    ~Held() {
        if (!bytes) return;
        std::lock_guard lock(state->mutex);
        state->pending -= bytes;
    }
};
RawAllocation native_allocation(State&, uint64_t);
// The caller holds state->mutex.
void prepare_spares(const std::shared_ptr<State>& state, uint64_t capacity) {
    static const bool enabled = [] { const char* v = std::getenv("SCIMETAL_SPARES"); return !v || std::atoi(v) != 0; }();
    Demand& demand = state->demand[capacity];
    const uint64_t idle_limit = std::min(state->cache_limit, most_idle(capacity));
    while (enabled && demand.spares < max_spares && state->open &&
           state->cached + state->preparing <= idle_limit &&
           capacity <= idle_limit - state->cached - state->preparing && state->total() <= state->limit / 2 &&
           capacity <= state->limit / 2 - state->total()) {
        struct Task { std::shared_ptr<State> state; uint64_t capacity, generation; };
        auto* task = new (std::nothrow) Task{state, capacity, state->spare_generation.load()};
        if (!task) break;
        state->pending += capacity, state->preparing += capacity;
        state->mark_peak();
        ++demand.spares, ++demand.preparing;
        dispatch_async_f(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), task, [](void* context) {
            const std::unique_ptr<Task> task(static_cast<Task*>(context));
            State& state = *task->state;
            CacheEntry item{};
            item.spare = true;
            // Check before touching the device too, in case this job was
            // still on the dispatch queue when the caller trimmed the cache.
            if (task->generation == state.spare_generation.load()) {
                try {
                    item.raw = allocate_ready_metal(task->capacity);
                    state.native_allocations.fetch_add(1, std::memory_order_relaxed);
                } catch (...) {}
            }
            std::unique_lock lock(state.mutex);
            Demand& demand = state.demand[task->capacity];
            // Normal releases may have used up the cache room while we
            // worked. Never evict a useful buffer to keep a speculative one.
            bool kept = false;
            if (item.raw.metal && state.open && task->generation == state.spare_generation.load() &&
                task->capacity <= state.cache_limit - state.cached) {
                try {
                    item.raw.cached_at_ns = uptime_ns();
                    state.cache.push_back(std::move(item));
                    try {
                        state.cache_index.emplace(task->capacity, std::prev(state.cache.end()));
                        state.cached += task->capacity;
                        kept = true;
                    } catch (...) { state.cache.pop_back(); }
                } catch (...) {}
            }
            if (!kept) {
                if (item.raw.owner) {
                    lock.unlock();
                    item.raw.owner.reset();
                    lock.lock();
                }
                --demand.spares;
            }
            state.pending -= task->capacity, state.preparing -= task->capacity;
            --demand.preparing;
            state.spare_ready.notify_all();
        });
    }
}
uint64_t steady_ns() noexcept {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}
RawAllocation native_allocation(State& state, uint64_t capacity) {
    if (state.kind == SM_BUFFER_CPU) {
        void* pointer = nullptr;
        if (posix_memalign(&pointer, 64, static_cast<size_t>(capacity)))
            throw Error(SM_EOOM, "aligned CPU allocation failed");
        RawAllocation raw;
        raw.owner = std::shared_ptr<void>(pointer, std::free);
        raw.host = pointer;
        raw.capacity = capacity;
        return raw;
    }
    try {
        return allocate_metal(capacity);
    } catch (const Error& error) {
        if (error.status != SM_EOOM) throw;
        // The device, not the budget, refused: free idle storage and retry once.
        std::list<CacheEntry> evicted;
        {
            std::lock_guard lock(state.mutex);
            state.clear_cache(evicted);
            if (evicted.empty()) throw;
        }
        evicted.clear();
        return allocate_metal(capacity);
    }
}

// Caller holds state.mutex. Foreign IDs come from producers, so skip any
// live conflicting IDs before publishing this allocation.
void register_native(State& state, const std::shared_ptr<Allocation>& allocation, uint64_t device_id) {
    for (;;) {
        const uint64_t id = next_id.fetch_add(1, std::memory_order_relaxed);
        if (!id) throw Error(SM_EOVERFLOW, "allocation ID space exhausted");
        allocation->key = {state.kind, device_id, id};
        auto entry = state.allocations.find(allocation->key);
        if (entry == state.allocations.end() || entry->second.allocation.expired()) break;
    }
    state.allocations.insert_or_assign(allocation->key, Entry{allocation, allocation->generation});
    insert_live_metal(state, allocation->metal, allocation.get());
    if ((allocation->owned || allocation->adopted) && allocation->metal && !allocation->arena_slab) {
        if (state.owned_hosts.insert_or_assign(reinterpret_cast<uintptr_t>(allocation->host), allocation.get()).second)
            state.owned_hosts_count.fetch_add(1, std::memory_order_release);
    }
}

void setup_allocation_fill(State& state, sm_context* context, Allocation& allocation, uint64_t offset,
                           uint64_t logical, uint64_t fill_capacity, Fill fill) {
    const bool defer = state.kind == SM_BUFFER_METAL &&
                       (fill == Fill::device_zero || fill == Fill::device_unfilled);
    if (defer) {
        if (!allocation.arena_slab && allocation.raw.in_flight_event && allocation.raw.in_flight_value &&
            !metal_event_complete(allocation.raw.in_flight_event, allocation.raw.in_flight_value)) {
            allocation.prior_event = allocation.raw.in_flight_event;
            allocation.prior_value = allocation.raw.in_flight_value;
        }
        allocation.pending_fill.active = true;
        allocation.pending_fill.zero_logical = (fill == Fill::device_zero);
        allocation.pending_fill.poison_logical = (fill == Fill::device_unfilled && state.poison);
        allocation.pending_fill.offset = offset;
        allocation.pending_fill.logical = logical;
        allocation.pending_fill.capacity = fill_capacity;
        allocation.has_sync_state.store(true, std::memory_order_release);
        allocation.host_ready.store(false, std::memory_order_release);
        return;
    }
    if (!allocation.arena_slab) {
        wait_raw_in_flight(allocation.raw, context);
        allocation.has_in_flight.store(false, std::memory_order_release);
    }
    state.host_fill_bytes.fetch_add(
        initialize(static_cast<uint8_t*>(allocation.host) + offset, logical, fill_capacity, fill, state.poison),
        std::memory_order_relaxed);
}
} // namespace

namespace {
BufferPtr allocate_owned_impl(sm_context* context, Reservation::Impl* reservation, uint64_t logical, Fill fill) {
    check_context(context);
    if (reservation) {
        if (reservation->pid != getpid())
            throw Error(SM_ESTATE, "missing or inherited reservation");
        if (reservation->state != context->state)
            throw Error(SM_EINVAL, "reservation belongs to another context");
    }
    const uint64_t capacity = padded_capacity(logical, context);
    if (reservation && capacity > reservation->remaining)
        throw Error(SM_EINVAL, "allocation exceeds reservation");
    auto& state = *context->state;
    Held held{context->state}; // declared first: storage is freed before its bytes are released
    auto allocation = std::make_shared<Allocation>();
    allocation->state = context->state;
    allocation->owned = true;
    allocation->owned_logical_bytes = logical;
    allocation->logical_capacity = capacity;
    allocation->capacity = capacity;
    bool reused = false;
    {
        // Combined single-lock admission (when unreserved) and Metal cache checkout.
        // Admission intentionally precedes cache reuse (preserving the exact
        // reserve()+allocate_reserved() eviction contract tested by
        // buffer_cache_test.cpp::eviction_under_budget_pressure).
        const bool need_lock = (reservation == nullptr) || (state.kind == SM_BUFFER_METAL);
        if (need_lock) {
            std::unique_lock lock(state.mutex);
            if (!reservation) {
                state.yield_spares(lock, capacity);
                state.admit(capacity);
            }
            if (state.kind == SM_BUFFER_METAL) {
                // Reuse the most recently cached buffer of this capacity, or for >= 1 MiB
                // allocations fall back to a bounded over-fit cached buffer up to 1.5x.
                const bool large = capacity >= spare_min_capacity;
                auto range = state.cache_index.equal_range(capacity);
                bool waited_for_spare = false;
                if (large && range.first == range.second && state.demand.contains(capacity) &&
                    state.demand[capacity].preparing) {
                    // One is nearly ready: starting over would take longer than the rest of it.
                    state.spare_ready.wait_for(lock, std::chrono::milliseconds(200), [&] {
                        return state.cache_index.contains(capacity) || !state.demand[capacity].preparing;
                    });
                    range = state.cache_index.equal_range(capacity);
                    waited_for_spare = true;
                }
                if (range.first == range.second && capacity >= overfit_min_capacity) {
                    const uint64_t max_overfit = capacity + (capacity >> 1);
                    const auto lower = state.cache_index.lower_bound(capacity);
                    if (lower != state.cache_index.end() && lower->first <= max_overfit)
                        range = state.cache_index.equal_range(lower->first);
                }
                if (range.first != range.second) {
                    const auto entry = std::prev(range.second);
                    const uint64_t matched = entry->first;
                    const bool spare = entry->second->spare;
                    allocation->raw = std::move(entry->second->raw);
                    allocation->capacity = matched;
                    state.cache.erase(entry->second);
                    state.cache_index.erase(entry);
                    state.cached -= matched;
                    state.pending += matched;
                    held.bytes = matched;
                    reused = true;
                    if (allocation->raw.in_flight_event && allocation->raw.in_flight_value)
                        allocation->has_in_flight.store(true, std::memory_order_release);
                    if (spare) {
                        --state.demand[matched].spares;
                        if (matched == capacity) prepare_spares(context->state, matched);
                    }
                } else {
                    if (!reservation) {
                        if (waited_for_spare) {
                            state.yield_spares(lock, capacity);
                            state.admit(capacity);
                        }
                        state.pending += capacity;
                        held.bytes = capacity;
                        state.mark_peak();
                    }
                    if (large) {
                        Demand& demand = state.demand[capacity];
                        const uint64_t now = steady_ns();
                        demand.misses = now - demand.last_miss_ns < 2'000'000'000 ? demand.misses + 1 : 1;
                        demand.last_miss_ns = now;
                        if (demand.misses >= 2) prepare_spares(context->state, capacity);
                    }
                }
            } else if (!reservation) {
                state.pending += capacity;
                held.bytes = capacity;
                state.mark_peak();
            }
        }
    }
    if (!reused) allocation->raw = native_allocation(state, capacity);
    const uint64_t physical = allocation->capacity;
    // Checkout has exclusive storage and has released state.mutex. Any failure
    // frees the uncharged raw allocation before Held releases its pending charge.
    // Initialization below restores the same fill and padding contract as new storage.
    if (reused) {
        const bool defer = state.kind == SM_BUFFER_METAL &&
                           (fill == Fill::device_zero || fill == Fill::device_unfilled);
        if (!defer) {
            wait_raw_in_flight(allocation->raw, context);
            allocation->has_in_flight.store(false, std::memory_order_release);
        }
        prepare_cached_metal(allocation->raw);
        if (!allocation->raw.in_flight_event || !allocation->raw.in_flight_value)
            allocation->has_in_flight.store(false, std::memory_order_release);
    }
    if (!allocation->raw.owner || !allocation->raw.host || allocation->raw.capacity != physical ||
        (reinterpret_cast<uintptr_t>(allocation->raw.host) & 63u) ||
        (state.kind == SM_BUFFER_METAL && (!allocation->raw.metal || !allocation->raw.device_id)))
        throw Error(SM_EBACKEND, "storage backend returned invalid allocation");
    allocation->host = allocation->raw.host;
    allocation->metal = allocation->raw.metal;
    allocation->identity = {allocation.get(), export_retain, export_release};
    setup_allocation_fill(state, context, *allocation, 0, logical, physical, fill);
    BufferPtr buffer(new sm_buffer(allocation, 0, logical));
    {
        std::lock_guard lock(state.mutex);
        register_native(state, allocation, allocation->raw.device_id);
        if (reservation) {
            // A reused buffer consumes the reservation without new storage.
            state.pending -= capacity + held.bytes;
            reservation->remaining -= capacity;
        } else {
            state.pending -= held.bytes;
        }
        held.bytes = 0;
        state.owned += physical;
        ++state.count;
        allocation->charged = true;
        state.observe_owned_storage();
    }
    (reused ? state.cached_reuses : state.native_allocations).fetch_add(1, std::memory_order_relaxed);
    return buffer;
}
} // namespace

BufferPtr allocate_reserved(sm_context* context, Reservation& reservation, uint64_t logical, Fill fill) {
    if (!reservation.impl_) throw Error(SM_ESTATE, "missing or inherited reservation");
    return allocate_owned_impl(context, reservation.impl_, logical, fill);
}

BufferPtr allocate_owned(sm_context* context, uint64_t logical, Fill fill) {
    return allocate_owned_impl(context, nullptr, logical, fill);
}

BufferPtr allocate_scratch(sm_context* context, uint64_t logical, Fill fill) {
    check_context(context);
    auto& state = *context->state;
    const uint64_t padded = checked_add(logical, 64);
    const uint64_t slice_bytes = checked_add(padded, arena_slice_alignment - 1) & ~(arena_slice_alignment - 1);
    if (state.kind != SM_BUFFER_METAL || logical > arena_max_logical || slice_bytes > arena_slab_bytes) {
        return allocate_owned(context, logical, fill);
    }

    auto allocation = std::make_shared<Allocation>();
    allocation->state = context->state;
    allocation->owned = true;
    allocation->owned_logical_bytes = logical;
    allocation->logical_capacity = slice_bytes;

    const bool defer_fill = (fill == Fill::device_zero || fill == Fill::device_unfilled);
    std::shared_ptr<ArenaSlab> chosen;
    uint64_t slice_offset = 0;
    bool reused_slab = false;
    void* slice_prior_event = nullptr;
    uint64_t slice_prior_value = 0;
    void* waited_prior_event = nullptr;
    uint64_t waited_prior_value = 0;
    RawAllocation wrap_wait;

    struct SlabSliceGuard {
        State* state = nullptr;
        std::shared_ptr<ArenaSlab>* slab = nullptr;
        bool active = false;
        ~SlabSliceGuard() noexcept {
            if (!active || !state || !slab || !*slab) return;
            std::shared_ptr<ArenaSlab> dead_slab;
            {
                std::lock_guard lock(state->mutex);
                auto& s = *slab;
                if (--s->active_slices == 0) {
                    state->owned -= s->raw.capacity;
                    auto active_it = std::find(state->active_slabs.begin(), state->active_slabs.end(), s);
                    if (active_it != state->active_slabs.end()) state->active_slabs.erase(active_it);
                    s->in_active_list = false;
                    dead_slab = std::move(s);
                }
            }
        }
    } slice_guard{&state, &chosen, false};

    {
        std::unique_lock lock(state.mutex);
        if (state.cache_limit < arena_slab_bytes) {
            lock.unlock();
            return allocate_owned(context, logical, fill);
        }
        auto claim_slab_prior = [&](ArenaSlab& slab) {
            if (!slab.prior_event || !slab.prior_value) return;
            if (metal_event_complete(slab.prior_event, slab.prior_value)) {
                slab.prior_event = nullptr;
                slab.prior_value = 0;
            } else if (defer_fill) {
                slice_prior_event = slab.prior_event;
                slice_prior_value = slab.prior_value;
            } else {
                // Keep slab.prior_event intact until our wait completes outside
                // the mutex so concurrent suballocators also synchronize.
                wrap_wait.in_flight_event = slab.prior_event;
                wrap_wait.in_flight_value = slab.prior_value;
                waited_prior_event = slab.prior_event;
                waited_prior_value = slab.prior_value;
            }
        };
        // 1. Suballocate from an already-active ArenaSlab if room remains.
        for (auto it = state.active_slabs.rbegin(); it != state.active_slabs.rend(); ++it) {
            auto& slab = *it;
            if (slab->bump + slice_bytes <= slab->raw.capacity) {
                chosen = slab;
                slice_offset = slab->bump;
                slab->bump += slice_bytes;
                ++slab->active_slices;
                slice_guard.active = true;
                claim_slab_prior(*slab);
                reused_slab = true;
                break;
            }
        }
        // 2. Otherwise check out the most recently cached idle ArenaSlab.
        if (!chosen && !state.idle_slabs.empty()) {
            // Reserve before mutating idle_slabs / cache so push_back cannot throw.
            state.active_slabs.reserve(state.active_slabs.size() + 1);
            chosen = state.idle_slabs.back();
            state.idle_slabs.pop_back();
            if (chosen->in_idle_cache) {
                state.cache.erase(chosen->cache_it);
                chosen->in_idle_cache = false;
                state.cached -= chosen->raw.capacity;
            }
            if (metal_event_complete(chosen->raw.in_flight_event, chosen->raw.in_flight_value)) {
                chosen->raw.in_flight_event = nullptr;
                chosen->raw.in_flight_value = 0;
                chosen->raw.in_flight_sync.reset();
                chosen->has_in_flight.store(false, std::memory_order_release);
                chosen->prior_event = nullptr;
                chosen->prior_value = 0;
                chosen->bump = 0;
            } else if (chosen->bump + slice_bytes <= chosen->raw.capacity &&
                       chosen->raw.capacity - chosen->bump >= (arena_slab_bytes / 2)) {
                claim_slab_prior(*chosen);
            } else if (defer_fill) {
                chosen->prior_event = chosen->raw.in_flight_event;
                chosen->prior_value = chosen->raw.in_flight_value;
                slice_prior_event = chosen->prior_event;
                slice_prior_value = chosen->prior_value;
                chosen->raw.in_flight_event = nullptr;
                chosen->raw.in_flight_value = 0;
                chosen->raw.in_flight_sync.reset();
                chosen->has_in_flight.store(false, std::memory_order_release);
                chosen->bump = 0;
            } else {
                // Keep prior_event published on the slab until wait_raw_in_flight
                // finishes so concurrent suballocators cannot race ahead of it.
                chosen->prior_event = chosen->raw.in_flight_event;
                chosen->prior_value = chosen->raw.in_flight_value;
                wrap_wait.in_flight_event = chosen->raw.in_flight_event;
                wrap_wait.in_flight_value = chosen->raw.in_flight_value;
                wrap_wait.in_flight_sync = std::move(chosen->raw.in_flight_sync);
                waited_prior_event = chosen->prior_event;
                waited_prior_value = chosen->prior_value;
                chosen->raw.in_flight_event = nullptr;
                chosen->raw.in_flight_value = 0;
                chosen->has_in_flight.store(false, std::memory_order_release);
                chosen->bump = 0;
            }
            slice_offset = chosen->bump;
            chosen->bump += slice_bytes;
            chosen->active_slices = 1;
            chosen->in_active_list = true;
            state.active_slabs.push_back(chosen);
            state.owned += chosen->raw.capacity;
            slice_guard.active = true;
            state.mark_peak();
            reused_slab = true;
        }
        // 3. Otherwise allocate a new 256 KiB ArenaSlab if ample budget headroom exists.
        if (!chosen) {
            const uint64_t non_cached = state.total() - state.cached;
            if (state.limit - non_cached < arena_min_headroom_bytes) {
                lock.unlock();
                return allocate_owned(context, logical, fill);
            }
            state.admit(arena_slab_bytes);
            state.pending += arena_slab_bytes;
            state.mark_peak();
            Held held{context->state, arena_slab_bytes};
            lock.unlock();

            RawAllocation raw = native_allocation(state, arena_slab_bytes);
            if (!raw.owner || !raw.host || raw.capacity != arena_slab_bytes ||
                (reinterpret_cast<uintptr_t>(raw.host) & 63u) || !raw.metal || !raw.device_id)
                throw Error(SM_EBACKEND, "storage backend returned invalid arena slab");
            auto fresh = std::make_shared<ArenaSlab>();
            fresh->raw = std::move(raw);
            fresh->bump = slice_bytes;
            fresh->active_slices = 1;
            fresh->in_active_list = true;

            lock.lock();
            state.active_slabs.reserve(state.active_slabs.size() + 1);
            state.pending -= held.bytes;
            held.bytes = 0;
            state.owned += arena_slab_bytes;
            state.active_slabs.push_back(fresh);
            state.observe_owned_storage();
            state.mark_peak();
            chosen = std::move(fresh);
            slice_guard.active = true;
            slice_offset = 0;
            reused_slab = false;
        }
    }

    wait_raw_in_flight(wrap_wait, context);

    allocation->arena_slab = chosen;
    allocation->arena_offset = slice_offset;
    allocation->arena_slice_bytes = slice_bytes;
    allocation->capacity = chosen->raw.capacity;
    allocation->host = chosen->raw.host;
    allocation->metal = chosen->raw.metal;
    allocation->identity = {allocation.get(), export_retain, export_release};
    if (slice_prior_event && slice_prior_value) {
        allocation->prior_event = slice_prior_event;
        allocation->prior_value = slice_prior_value;
        allocation->has_sync_state.store(true, std::memory_order_release);
    }
    setup_allocation_fill(state, context, *allocation, slice_offset, logical, slice_bytes, fill);
    BufferPtr buffer(new sm_buffer(allocation, slice_offset, logical));
    {
        std::lock_guard lock(state.mutex);
        if (waited_prior_event && chosen->prior_event == waited_prior_event &&
            chosen->prior_value == waited_prior_value) {
            chosen->prior_event = nullptr;
            chosen->prior_value = 0;
        }
        register_native(state, allocation, chosen->raw.device_id);
        ++state.count;
        allocation->charged = true;
        slice_guard.active = false;
    }
    (reused_slab ? state.cached_reuses : state.native_allocations).fetch_add(1, std::memory_order_relaxed);
    return buffer;
}

bool is_scratch_slice(const sm_buffer* buffer) {
    check_buffer(buffer);
    return buffer->allocation->arena_slab != nullptr;
}
bool binds_at_offset(const sm_buffer* buffer) {
    check_buffer(buffer);
    return buffer->allocation->owned || buffer->allocation->adopted;
}

BufferPtr wrap_immutable(sm_context* context, const void* bytes, uint64_t length, const void* owner_base,
                         uint64_t owner_size, std::shared_ptr<void> producer, bool adopt) {
    if (storage_kind(context) != SM_BUFFER_METAL || !bytes || !length || !owner_base || !producer)
        throw Error(SM_ENOTSUP, "no-copy import requires Metal and an immutable buffer owner");
    const auto page_size = host_page_size();
    if (page_size < 64 || (page_size & (page_size - 1)))
        throw Error(SM_EBACKEND, "unsupported host page size for Metal import");
    const auto mask = static_cast<uint64_t>(page_size - 1);
    const auto first = reinterpret_cast<uintptr_t>(bytes);
    const auto base = first & ~mask;
    const auto end = checked_add(checked_add(first, length), mask) & ~mask;
    const auto capacity = end - base;
    const auto witness = reinterpret_cast<uintptr_t>(owner_base);
    if (base < witness || end > checked_add(witness, owner_size))
        throw Error(SM_ENOTSUP, "page-rounded buffer lies outside its immutable owner");

    auto reservation = reserve(context, capacity);
    auto allocation = std::make_shared<Allocation>();
    allocation->state = context->state;
    allocation->producer = std::move(producer);
    allocation->capacity = capacity;
    allocation->raw = wrap_metal_pages(reinterpret_cast<const void*>(base), capacity, allocation->producer);
    allocation->host = allocation->raw.host;
    allocation->metal = allocation->raw.metal;
    allocation->identity = {allocation.get(), export_retain, export_release};
    if (adopt) {
        allocation->adopted = true;
        allocation->owned_logical_bytes = first - base + length;
        map_for_gpu(allocation->metal);
    }
    BufferPtr buffer(new sm_buffer(allocation, first - base, length));
    auto& state = *context->state;
    {
        std::lock_guard lock(state.mutex);
        register_native(state, allocation, allocation->raw.device_id);
        state.pending -= capacity;
        reservation.impl_->remaining -= capacity;
        state.borrowed += capacity;
        ++state.count;
        allocation->charged = true;
    }
    return buffer;
}
BufferPtr adopt_host(sm_context* context, const void* data, uint64_t bytes) {
    check_context(context);
    // What lies between the array's end and the page's belongs to its block too.
    const uint64_t block = data ? malloc_size(data) : 0;
    if (!bytes || block < bytes) throw Error(SM_ENOTSUP, "only whole malloc blocks can be adopted");
    return wrap_immutable(context, data, bytes, data, block, std::make_shared<char>(), true);
}

BufferPtr find_owned(sm_context* context, const void* data, uint64_t bytes) {
    check_context(context);
    const auto first = reinterpret_cast<uintptr_t>(data);
    if (!data || !bytes || first % 16) return {};
    auto& state = *context->state;
    if (state.owned_hosts_count.load(std::memory_order_acquire) == 0) return {};
    std::shared_ptr<Allocation> found;
    uint64_t offset = 0;
    {
        std::lock_guard lock(state.mutex);
        auto it = state.owned_hosts.upper_bound(first);
        if (it == state.owned_hosts.begin()) return {};
        const Allocation& candidate = *(--it)->second;
        offset = first - it->first;
        if (offset > candidate.owned_logical_bytes || candidate.owned_logical_bytes - offset < bytes) return {};
        auto entry = state.allocations.find(candidate.key);
        if (entry != state.allocations.end()) found = entry->second.allocation.lock();
    }
    if (!found || !found->host_ready.load(std::memory_order_acquire)) return {};
    return BufferPtr(new sm_buffer(std::move(found), offset, bytes));
}
ReadView read(const sm_buffer* buffer, sm_context* expected) {
    check_buffer_context(buffer, expected);
    if (!buffer->allocation->host_readable)
        throw Error(SM_ENOTSUP, "buffer is not host-readable");
    ensure_host_ready(*buffer->allocation, expected);
    const auto* base = static_cast<const uint8_t*>(buffer->allocation->host);
    if (!base && buffer->size)
        throw Error(SM_ENOTSUP, "buffer has no host-readable mapping");
    return {base ? base + buffer->offset : nullptr, buffer->size};
}
uint64_t buffer_size(const sm_buffer* buffer, sm_context* expected) {
    check_buffer_context(buffer, expected);
    return buffer->size;
}
uint64_t owned_capacity(const sm_buffer* buffer) {
    check_buffer(buffer);
    return buffer->allocation->owned ? buffer->allocation->logical_capacity : 0;
}
bool whole_owned_buffer(const sm_buffer* buffer, uint64_t logical_bytes) {
    check_buffer(buffer);
    return buffer->allocation->owned && !buffer->allocation->arena_slab &&
           buffer->offset == 0 && buffer->size == logical_bytes &&
           buffer->allocation->owned_logical_bytes == logical_bytes;
}
DeviceView device_view(const sm_buffer* buffer, sm_context* expected) {
    check_buffer_context(buffer, expected);
    if (!buffer->allocation->metal) throw Error(SM_ENOTSUP, "buffer has no Metal resource");
    return {buffer->allocation->metal, buffer->offset, buffer->size};
}
uint32_t storage_kind(sm_context* context) {
    check_context(context);
    return context->state->kind;
}
uint64_t available_headroom_bytes(sm_context* context) noexcept {
    if (!context || context->pid != getpid() || !context->state) return 0;
    auto& state = *context->state;
    std::lock_guard lock(state.mutex);
    const uint64_t committed = state.total() - state.cached;
    return state.limit > committed ? state.limit - committed : 0;
}
BufferResidency buffer_residency(const sm_buffer* buffer) noexcept {
    if (!buffer || buffer->pid != getpid() || !buffer->allocation) return {};
    const auto& alloc = *buffer->allocation;
    BufferResidency res;
    res.size = buffer->size;
    res.metal_owned = alloc.owned && alloc.metal != nullptr;
    if (!alloc.host_ready.load(std::memory_order_acquire)) {
        std::lock_guard sync_lock(alloc.sync_mutex);
        res.async_in_flight = alloc.producer_sync != nullptr || alloc.producer_event != nullptr;
    }
    return res;
}

void rollback_gpu_batch(const PreparedGpuBatch& prepared) noexcept {
    for (const auto& opaque : prepared.claimed) {
        auto& alloc = *static_cast<Allocation*>(opaque.get());
        std::lock_guard sync_lock(alloc.sync_mutex);
        alloc.pending_fill.active = true;
        alloc.has_sync_state.store(true, std::memory_order_release);
        alloc.host_ready.store(false, std::memory_order_release);
    }
    for (const auto& prior : prepared.cleared_priors) {
        auto& alloc = *static_cast<Allocation*>(prior.alloc.get());
        std::lock_guard sync_lock(alloc.sync_mutex);
        if (!alloc.prior_event && !metal_event_complete(prior.event, prior.value)) {
            alloc.prior_event = prior.event;
            alloc.prior_value = prior.value;
            alloc.has_sync_state.store(true, std::memory_order_release);
            alloc.host_ready.store(false, std::memory_order_release);
        }
    }
}

PreparedGpuBatch prepare_gpu_batch(sm_context* context, const sm_buffer* const* bound_buffers, size_t bound_count,
                                   void* const* indirect_metal_buffers, size_t indirect_count, bool for_async) {
    check_context(context);
    PreparedGpuBatch result;
    if (!bound_count && !indirect_count) return result;
    if (!for_async && !indirect_count) {
        bool any_async = false;
        for (size_t i = 0; i < bound_count; ++i) {
            const sm_buffer* buf = bound_buffers[i];
            if (!buf || !buf->allocation) continue;
            const Allocation& a = *buf->allocation;
            if (a.has_sync_state.load(std::memory_order_acquire) ||
                a.has_in_flight.load(std::memory_order_acquire) ||
                (a.arena_slab && a.arena_slab->has_in_flight.load(std::memory_order_acquire))) {
                any_async = true;
                break;
            }
        }
        if (!any_async) return result;
    }
    auto& state = *context->state;
    std::vector<std::shared_ptr<Allocation>> matched;
    matched.reserve(bound_count + indirect_count);
    for (size_t i = 0; i < bound_count; ++i) {
        const sm_buffer* buf = bound_buffers[i];
        if (buf && buf->allocation) matched.push_back(buf->allocation);
    }
    if (indirect_count) {
        std::lock_guard lock(state.mutex);
        for (size_t i = 0; i < indirect_count; ++i) {
            void* metal = indirect_metal_buffers[i];
            const auto range = state.live_metal.equal_range(metal);
            for (auto it = range.first; it != range.second; ++it) {
                if (it->second->arena_slab) continue;
                auto entry = state.allocations.find(it->second->key);
                if (entry != state.allocations.end()) {
                    if (auto locked = entry->second.allocation.lock()) matched.push_back(std::move(locked));
                }
            }
        }
    }
    std::sort(matched.begin(), matched.end());
    matched.erase(std::unique(matched.begin(), matched.end()), matched.end());
    result.touched.reserve(matched.size());
    try {
        for (auto& alloc : matched) {
            if (alloc->has_sync_state.load(std::memory_order_acquire)) {
                std::lock_guard sync_lock(alloc->sync_mutex);
                if (alloc->producer_event && alloc->producer_value &&
                    !metal_event_complete(alloc->producer_event, alloc->producer_value)) {
                    result.waits.push_back({alloc->producer_event, alloc->producer_value});
                }
                if (alloc->prior_event && alloc->prior_value) {
                    void* ev = alloc->prior_event;
                    const uint64_t val = alloc->prior_value;
                    if (!metal_event_complete(ev, val)) {
                        result.waits.push_back({ev, val});
                        result.cleared_priors.push_back({alloc, ev, val});
                    }
                    alloc->prior_event = nullptr;
                    alloc->prior_value = 0;
                }
                if (alloc->pending_fill.active) {
                    const auto& pf = alloc->pending_fill;
                    if (pf.zero_logical) {
                        if (pf.capacity) result.fills.push_back({alloc->metal, pf.offset, pf.capacity, 0x00});
                    } else {
                        if (pf.poison_logical && pf.logical)
                            result.fills.push_back({alloc->metal, pf.offset, pf.logical, 0xa5});
                        if (pf.capacity > pf.logical)
                            result.fills.push_back({alloc->metal, pf.offset + pf.logical, pf.capacity - pf.logical, 0x00});
                    }
                    result.claimed.push_back(alloc);
                    alloc->pending_fill.active = false;
                }
                if (!alloc->pending_fill.active && !alloc->prior_event &&
                    (!alloc->producer_event || !alloc->producer_value)) {
                    alloc->has_sync_state.store(false, std::memory_order_release);
                }
            }
            if (for_async || alloc->has_in_flight.load(std::memory_order_acquire) ||
                (alloc->arena_slab && alloc->arena_slab->has_in_flight.load(std::memory_order_acquire))) {
                result.touched.push_back(alloc);
            }
        }
    } catch (...) {
        rollback_gpu_batch(result);
        throw;
    }
    if (result.waits.size() > 1) {
        std::sort(result.waits.begin(), result.waits.end(), [](const EventWait& a, const EventWait& b) {
            return a.event != b.event ? a.event < b.event : a.value < b.value;
        });
        size_t write = 0;
        for (size_t i = 0; i < result.waits.size(); ++i) {
            if (write > 0 && result.waits[write - 1].event == result.waits[i].event)
                result.waits[write - 1].value = std::max(result.waits[write - 1].value, result.waits[i].value);
            else
                result.waits[write++] = result.waits[i];
        }
        result.waits.resize(write);
    }
    return result;
}

PreparedGpuBatch prepare_gpu_batch(sm_context* context, const std::vector<const sm_buffer*>& bound_buffers,
                                   const std::vector<void*>& indirect_metal_buffers, bool for_async) {
    return prepare_gpu_batch(context, bound_buffers.data(), bound_buffers.size(),
                             indirect_metal_buffers.data(), indirect_metal_buffers.size(), for_async);
}

void complete_sync_gpu_batch(sm_context* context, const PreparedGpuBatch& prepared) noexcept {
    for (const auto& opaque : prepared.claimed) {
        auto& alloc = *static_cast<Allocation*>(opaque.get());
        std::lock_guard sync_lock(alloc.sync_mutex);
        if (!alloc.pending_fill.active &&
            (!alloc.producer_event || metal_event_complete(alloc.producer_event, alloc.producer_value))) {
            alloc.producer_event = nullptr;
            alloc.producer_value = 0;
            alloc.producer_sync.reset();
            if (!alloc.prior_event) alloc.has_sync_state.store(false, std::memory_order_release);
            alloc.host_ready.store(true, std::memory_order_release);
        }
    }
    if (context && context->state && !prepared.touched.empty()) {
        std::vector<std::shared_ptr<AsyncSync>> cleared_syncs;
        {
            std::lock_guard lock(context->state->mutex);
            for (const auto& opaque : prepared.touched) {
                auto& alloc = *static_cast<Allocation*>(opaque.get());
                if (alloc.arena_slab) {
                    if (metal_event_complete(alloc.arena_slab->raw.in_flight_event,
                                             alloc.arena_slab->raw.in_flight_value)) {
                        alloc.arena_slab->raw.in_flight_event = nullptr;
                        alloc.arena_slab->raw.in_flight_value = 0;
                        alloc.arena_slab->has_in_flight.store(false, std::memory_order_release);
                        if (alloc.arena_slab->raw.in_flight_sync)
                            cleared_syncs.push_back(std::move(alloc.arena_slab->raw.in_flight_sync));
                    }
                } else if (metal_event_complete(alloc.raw.in_flight_event, alloc.raw.in_flight_value)) {
                    alloc.raw.in_flight_event = nullptr;
                    alloc.raw.in_flight_value = 0;
                    alloc.has_in_flight.store(false, std::memory_order_release);
                    if (alloc.raw.in_flight_sync)
                        cleared_syncs.push_back(std::move(alloc.raw.in_flight_sync));
                }
            }
        }
    }
}

std::vector<std::shared_ptr<void>> borrowed_pins_for_async(const PreparedGpuBatch& prepared,
                                                           const sm_buffer* const* outputs, size_t output_count) {
    std::vector<std::shared_ptr<void>> pins;
    for (const auto& opaque : prepared.touched) {
        const auto& alloc = *static_cast<const Allocation*>(opaque.get());
        if (alloc.owned) continue;
        bool is_output = false;
        for (size_t i = 0; i < output_count; ++i) {
            if (outputs[i] && outputs[i]->allocation.get() == &alloc) {
                is_output = true;
                break;
            }
        }
        if (is_output) continue;
        if (std::find(prepared.claimed.begin(), prepared.claimed.end(), opaque) != prepared.claimed.end())
            continue;
        pins.push_back(opaque);
    }
    return pins;
}

std::shared_ptr<void> context_state_handle(sm_context* context) {
    check_context(context);
    return context->state;
}

void attach_async_gpu_batch(sm_context* context, const PreparedGpuBatch& prepared, const sm_buffer* const* outputs,
                            size_t output_count, void* event, uint64_t ticket,
                            const std::shared_ptr<AsyncSync>& sync) {
    if (context && context->state && !prepared.touched.empty()) {
        std::vector<std::shared_ptr<AsyncSync>> replaced_syncs;
        replaced_syncs.reserve(prepared.touched.size());
        {
            std::lock_guard lock(context->state->mutex);
            for (const auto& opaque : prepared.touched) {
                auto& alloc = *static_cast<Allocation*>(opaque.get());
                if (alloc.arena_slab) {
                    if (!alloc.arena_slab->raw.in_flight_event || ticket >= alloc.arena_slab->raw.in_flight_value) {
                        if (alloc.arena_slab->raw.in_flight_sync)
                            replaced_syncs.push_back(std::move(alloc.arena_slab->raw.in_flight_sync));
                        alloc.arena_slab->raw.in_flight_event = event;
                        alloc.arena_slab->raw.in_flight_value = ticket;
                        alloc.arena_slab->raw.in_flight_sync = sync;
                        alloc.arena_slab->has_in_flight.store(true, std::memory_order_release);
                    }
                } else if (alloc.owned) {
                    if (!alloc.raw.in_flight_event || ticket >= alloc.raw.in_flight_value) {
                        if (alloc.raw.in_flight_sync)
                            replaced_syncs.push_back(std::move(alloc.raw.in_flight_sync));
                        alloc.raw.in_flight_event = event;
                        alloc.raw.in_flight_value = ticket;
                        alloc.raw.in_flight_sync = sync;
                        alloc.has_in_flight.store(true, std::memory_order_release);
                    }
                }
            }
        }
    }
    auto mark_producer = [&](Allocation& alloc) {
        std::lock_guard sync_lock(alloc.sync_mutex);
        if (!alloc.producer_event || ticket >= alloc.producer_value) {
            alloc.producer_event = event;
            alloc.producer_value = ticket;
            alloc.producer_sync = sync;
            alloc.has_sync_state.store(true, std::memory_order_release);
            alloc.host_ready.store(false, std::memory_order_release);
        }
    };
    for (const auto& opaque : prepared.claimed) mark_producer(*static_cast<Allocation*>(opaque.get()));
    for (size_t i = 0; i < output_count; ++i) {
        if (outputs[i]) mark_producer(*outputs[i]->allocation);
    }
}

void register_async_gpu_submission(sm_context* context, const std::shared_ptr<AsyncSync>& sync) {
    auto& state = *context->state;
    std::lock_guard lock(state.async_mutex);
    state.async_submissions.erase(
        std::remove_if(state.async_submissions.begin(), state.async_submissions.end(),
                       [](const std::shared_ptr<AsyncSync>& item) { return !item || item->completed(); }),
        state.async_submissions.end());
    state.async_submissions.push_back(sync);
}

void retire_async_gpu(const std::shared_ptr<void>& state_handle, sm_context* waiter,
                      uint64_t gpu_ns, uint64_t wait_ns) noexcept {
    if (state_handle) {
        auto& origin = *static_cast<State*>(state_handle.get());
        if (origin.pid == getpid()) {
            origin.gpu_ns.fetch_add(gpu_ns, std::memory_order_relaxed);
            if (!waiter || waiter->state.get() == &origin)
                origin.host_wait_ns.fetch_add(wait_ns, std::memory_order_relaxed);
        }
    }
    if (waiter && waiter->pid == getpid() && (!state_handle || waiter->state.get() != state_handle.get()))
        waiter->state->host_wait_ns.fetch_add(wait_ns, std::memory_order_relaxed);
}

void flush_async_gpu(sm_context* context) {
    check_context(context);
    std::vector<std::shared_ptr<AsyncSync>> pending;
    {
        std::lock_guard lock(context->state->async_mutex);
        pending.swap(context->state->async_submissions);
    }
    std::exception_ptr first_error;
    for (auto& item : pending) {
        if (!item) continue;
        try {
            item->wait(context);
        } catch (...) {
            if (!first_error) first_error = std::current_exception();
        }
    }
    if (first_error) std::rethrow_exception(first_error);
}

void record_host_wait(sm_context* context, uint64_t nanoseconds) noexcept {
    if (!context || context->pid != getpid()) return;
    context->state->host_wait_ns.fetch_add(nanoseconds, std::memory_order_relaxed);
}
namespace {
thread_local const sm_context* active_gpu_op_context = nullptr;
} // namespace

void record_gpu(sm_context* context, uint64_t operations, uint64_t command_buffers, uint64_t dispatches,
                uint64_t gpu_ns) noexcept {
    if (!context || context->pid != getpid()) return;
    if (active_gpu_op_context == context) operations = 0;
    auto& state = *context->state;
    state.gpu_operations.fetch_add(operations, std::memory_order_relaxed);
    state.gpu_command_buffers.fetch_add(command_buffers, std::memory_order_relaxed);
    state.gpu_dispatches.fetch_add(dispatches, std::memory_order_relaxed);
    state.gpu_ns.fetch_add(gpu_ns, std::memory_order_relaxed);
}
GpuOperationScope::GpuOperationScope(sm_context* context, bool active) noexcept {
    if (active && context && active_gpu_op_context != context) {
        context_ = context;
        outermost_ = true;
        active_gpu_op_context = context;
    }
}
GpuOperationScope::~GpuOperationScope() noexcept {
    if (outermost_) active_gpu_op_context = nullptr;
}
void GpuOperationScope::complete() noexcept {
    if (outermost_) {
        active_gpu_op_context = nullptr;
        outermost_ = false;
        record_gpu(context_, 1, 0, 0, 0);
    }
}
uint8_t* mutable_data(sm_buffer* buffer) {
    check_buffer(buffer);
    if (!buffer->allocation->owned) throw Error(SM_ESTATE, "borrowed buffers are immutable");
    ensure_host_ready(*buffer->allocation, nullptr);
    return static_cast<uint8_t*>(buffer->allocation->host) + buffer->offset;
}
} // namespace sm::detail

extern "C" {
sm_status sm_context_create(const sm_context_options* options, sm_context** out) {
    try {
        if (!options || !out || options->struct_size < sizeof(*options) ||
            options->abi_version != SM_RUNTIME_ABI_VERSION || (options->flags & ~SM_CONTEXT_POISON_UNWRITTEN) ||
            options->reserved[0] || options->reserved[1] ||
            (options->storage_kind != SM_BUFFER_CPU && options->storage_kind != SM_BUFFER_METAL) ||
            !options->memory_limit_bytes || options->external_reservation_bytes > options->memory_limit_bytes)
            return SM_EINVAL;
        auto state = std::make_shared<State>(*options);
        auto context = std::make_unique<sm_context>(std::move(state));
        *out = context.release();
        return SM_OK;
    } catch (const std::bad_alloc&) { return SM_EOOM; }
    catch (...) { return SM_EBACKEND; }
}
void sm_context_retain(sm_context* context) {
    if (context && context->pid == getpid()) context->refs.fetch_add(1, std::memory_order_relaxed);
}
void sm_context_release(sm_context* context) {
    if (context && context->pid == getpid() && context->refs.fetch_sub(1, std::memory_order_acq_rel) == 1)
        delete context;
}
sm_status sm_context_memory_info(sm_context* context, sm_memory_info* out) {
    return sm::detail::api(context, [&] {
        if (!out || out->struct_size < sizeof(*out) || out->abi_version != SM_RUNTIME_ABI_VERSION)
            throw Error(SM_EINVAL, "memory info requires initialized size and version");
        sm_memory_info result{};
        result.struct_size = sizeof(result);
        result.abi_version = SM_RUNTIME_ABI_VERSION;
        {
            std::lock_guard lock(context->state->mutex);
            result.limit_bytes = context->state->limit;
            result.owned_bytes = context->state->owned;
            result.borrowed_bytes = context->state->borrowed;
            result.reserved_bytes = context->state->pending;
            result.cached_bytes = context->state->cached;
            result.external_bytes = context->state->external;
            result.total_bytes = context->state->total();
            result.peak_bytes = context->state->peak;
            result.allocation_count = context->state->count;
        }
        *out = result;
    });
}
sm_status sm_context_execution_info(sm_context* context, sm_execution_info* out) {
    return sm::detail::api(context, [&] {
        if (!out || out->struct_size < sizeof(*out) || out->abi_version != SM_RUNTIME_ABI_VERSION)
            throw Error(SM_EINVAL, "execution info requires initialized size and version");
        sm::detail::flush_async_gpu(context);
        const auto& state = *context->state;
        sm_execution_info result{};
        result.struct_size = sizeof(result);
        result.abi_version = SM_RUNTIME_ABI_VERSION;
        result.gpu_operations = state.gpu_operations.load(std::memory_order_relaxed);
        result.gpu_command_buffers = state.gpu_command_buffers.load(std::memory_order_relaxed);
        result.gpu_dispatches = state.gpu_dispatches.load(std::memory_order_relaxed);
        result.gpu_time_ns = state.gpu_ns.load(std::memory_order_relaxed);
        result.native_allocations = state.native_allocations.load(std::memory_order_relaxed);
        result.cached_reuses = state.cached_reuses.load(std::memory_order_relaxed);
        result.host_wait_ns = state.host_wait_ns.load(std::memory_order_relaxed);
        result.host_fill_bytes = state.host_fill_bytes.load(std::memory_order_relaxed);
        *out = result;
    });
}
sm_status sm_context_cache_limit(sm_context* context, uint64_t* out) {
    return sm::detail::api(context, [&] {
        if (!out) throw Error(SM_EINVAL, "cache limit output pointer is null");
        std::lock_guard lock(context->state->mutex);
        *out = context->state->cache_limit;
    });
}
sm_status sm_context_set_cache_limit(sm_context* context, uint64_t bytes) {
    return sm::detail::api(context, [&] {
        auto& state = *context->state;
        if (bytes && state.kind != SM_BUFFER_METAL) throw Error(SM_ENOTSUP, "only Metal storage caches buffers");
        std::list<CacheEntry> evicted;
        {
            std::lock_guard lock(state.mutex);
            state.explicit_cache_limit = true;
            if (bytes < state.cache_limit) ++state.spare_generation;
            state.cache_limit = bytes;
            while (state.cached > bytes) state.evict_oldest(&evicted);
        }
    });
}
sm_status sm_context_trim(sm_context* context) {
    return sm::detail::api(context, [&] {
        std::list<CacheEntry> evicted;
        {
            std::lock_guard lock(context->state->mutex);
            context->state->clear_cache(evicted);
        }
    });
}
sm_status sm_context_error_copy(sm_context* context, char* destination, uint64_t capacity) {
    try {
        sm::detail::check_context(context);
        if (!destination) return SM_EINVAL;
        if (tls_diagnostic.pid == getpid() && tls_diagnostic.state.lock() == context->state) {
            const size_t needed = std::strlen(tls_diagnostic.error) + 1;
            if (capacity < needed) return SM_EINVAL;
            std::memcpy(destination, tls_diagnostic.error, needed);
            return SM_OK;
        }
        std::lock_guard lock(context->state->mutex);
        const size_t needed = std::strlen(context->state->error) + 1;
        if (capacity < needed) return SM_EINVAL;
        std::memcpy(destination, context->state->error, needed);
        return SM_OK;
    } catch (const Error& error) { return error.status; }
    catch (...) { return SM_EBACKEND; }
}
const char* sm_status_message(sm_status status) {
    switch (status) {
        case SM_OK: return "success";
        case SM_EINVAL: return "invalid argument";
        case SM_ENOTSUP: return "unsupported operation";
        case SM_EOVERFLOW: return "integer overflow";
        case SM_EOOM: return "memory admission or allocation failed";
        case SM_ETIMEOUT: return "operation timed out";
        case SM_EBACKEND: return "backend failure";
        case SM_ESTATE: return "invalid process or object state";
        default: return "unknown status";
    }
}
sm_status sm_buffer_zeros(sm_context* context, uint64_t bytes, sm_buffer** out) {
    return sm::detail::api(context, [&] {
        if (!out) throw Error(SM_EINVAL, "null output");
        auto buffer = sm::detail::allocate_owned(context, bytes, sm::detail::Fill::zero);
        *out = buffer.release();
    });
}
sm_status sm_buffer_copy_from_host(sm_context* context, const void* source, uint64_t bytes, sm_buffer** out) {
    return sm::detail::api(context, [&] {
        if (!out || (!source && bytes)) throw Error(SM_EINVAL, "null source or output");
        auto buffer = sm::detail::allocate_owned(context, bytes, sm::detail::Fill::unfilled);
        if (bytes) std::memcpy(sm::detail::mutable_data(buffer.get()), source, static_cast<size_t>(bytes));
        *out = buffer.release();
    });
}
void sm_buffer_retain(sm_buffer* buffer) {
    if (buffer && buffer->pid == getpid()) buffer->refs.fetch_add(1, std::memory_order_relaxed);
}
void sm_buffer_release(sm_buffer* buffer) {
    if (buffer && buffer->pid == getpid() && buffer->refs.fetch_sub(1, std::memory_order_acq_rel) == 1)
        delete buffer;
}
sm_status sm_buffer_data(const sm_buffer* buffer, const void** data, uint64_t* bytes) {
    return buffer_api(buffer, [&] {
        if (!data || !bytes) throw Error(SM_EINVAL, "null data output");
        const auto result = sm::detail::read(buffer);
        *data = result.data;
        *bytes = result.size;
    });
}
sm_status sm_buffer_slice(const sm_buffer* buffer, uint64_t offset, uint64_t length, sm_buffer** out) {
    return buffer_api(buffer, [&] {
        if (!out) throw Error(SM_EINVAL, "null slice output");
        if (checked_add(offset, length) > buffer->size) throw Error(SM_EINVAL, "slice exceeds logical bounds");
        auto result = std::make_unique<sm_buffer>(buffer->allocation, checked_add(buffer->offset, offset), length);
        *out = result.release();
    });
}
sm_status sm_buffer_adopt(sm_context* context, const void* data, uint64_t bytes, sm_buffer** out) {
    return sm::detail::api(context, [&] {
        if (!data || !bytes || !out) throw Error(SM_EINVAL, "invalid adoption arguments");
        *out = sm::detail::adopt_host(context, data, bytes).release();
    });
}
sm_status sm_buffer_import(sm_context* context, const sm_buffer_view* source, sm_copy_policy policy, sm_import_result* out) {
    return sm::detail::api(context, [&] {
        if (!source || !out || (policy != SM_COPY_AUTO && policy != SM_COPY_NEVER && policy != SM_COPY_ALWAYS))
            throw Error(SM_EINVAL, "invalid import arguments");
        const sm_status valid = sm_buffer_validate(source, 1);
        if (valid != SM_OK) throw Error(valid, "invalid import descriptor");
        const sm_buffer_view descriptor = *source;
        if (descriptor.kind != SM_BUFFER_CPU && descriptor.kind != SM_BUFFER_METAL)
            throw Error(SM_ENOTSUP, "unsupported import buffer kind");
        if (descriptor.kind == SM_BUFFER_METAL)
            sm::detail::verify_metal_import(descriptor);
        const bool eligible = (descriptor.flags & SM_BUFFER_IMMUTABLE) &&
                              descriptor.kind == context->state->kind;
        if (policy == SM_COPY_NEVER && !eligible)
            throw Error(SM_ENOTSUP, "never-copy requires immutable source matching destination storage");
        if ((!eligible || policy == SM_COPY_ALWAYS) && !(descriptor.flags & SM_BUFFER_HOST_READABLE))
            throw Error(SM_ENOTSUP, "snapshot import requires host-readable source");
        auto input = admitted_source(context, descriptor);
        sm_import_result result{};
        if (eligible && policy != SM_COPY_ALWAYS) {
            auto buffer = std::make_unique<sm_buffer>(input, descriptor.byte_offset, descriptor.byte_length);
            result.buffer = buffer.release();
            result.borrowed_bytes = descriptor.capacity;
        } else {
            ensure_host_ready(*input, context);
            auto buffer = sm::detail::allocate_owned(context, descriptor.byte_length, sm::detail::Fill::unfilled);
            if (descriptor.byte_length) {
                const auto* data = static_cast<const uint8_t*>(input->host) + descriptor.byte_offset;
                std::memcpy(sm::detail::mutable_data(buffer.get()), data, static_cast<size_t>(descriptor.byte_length));
            }
            result.buffer = buffer.release();
            result.copied_bytes = descriptor.byte_length;
        }
        *out = result;
    });
}
sm_status sm_buffer_export(const sm_buffer* buffer, sm_buffer_view* out) {
    return buffer_api(buffer, [&] {
        if (!out) throw Error(SM_EINVAL, "null export output");
        const auto& allocation = buffer->allocation;
        void* completion_event = nullptr;
        uint64_t completion_value = 0;
        bool producer_complete = true;
        std::shared_ptr<AsyncSync> completed_sync;
        {
            std::unique_lock sync_lock(allocation->sync_mutex);
            if (allocation->pending_fill.active) {
                // No GPU batch has claimed this deferred fill; materialize it on CPU before export.
                sync_lock.unlock();
                ensure_host_ready(*allocation, nullptr);
            } else if (allocation->producer_event && allocation->producer_value) {
                if (sm::detail::metal_event_complete(allocation->producer_event, allocation->producer_value)) {
                    completed_sync = std::move(allocation->producer_sync);
                    allocation->producer_event = nullptr;
                    allocation->producer_value = 0;
                    if (!allocation->prior_event)
                        allocation->has_sync_state.store(false, std::memory_order_release);
                    allocation->host_ready.store(true, std::memory_order_release);
                } else {
                    producer_complete = false;
                    completion_event = allocation->producer_event;
                    completion_value = allocation->producer_value;
                }
            }
        }
        if (completed_sync) completed_sync->wait(nullptr);
        auto owner = std::make_unique<ExportOwner>(allocation);
        sm_buffer_view result{};
        result.struct_size = sizeof(result);
        result.abi_version = SM_BUFFER_ABI_VERSION;
        result.kind = allocation->key.kind;
        result.flags = (allocation->host_readable ? SM_BUFFER_HOST_READABLE : 0u) | SM_BUFFER_IMMUTABLE |
                       (producer_complete ? SM_BUFFER_PRODUCER_COMPLETE : 0u);
        result.allocation_id = allocation->key.id;
        result.device_id = allocation->key.device;
        result.host_base = allocation->host;
        result.metal_buffer = allocation->metal;
        result.byte_offset = buffer->offset;
        result.byte_length = buffer->size;
        result.capacity = allocation->capacity;
        result.owner = owner.get();
        result.retain = export_retain;
        result.release = export_release;
        result.completion_event = completion_event;
        result.completion_value = completion_value;
        *out = result;
        owner.release();
    });
}
} // extern C
