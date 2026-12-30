#include "metal_compute.hpp"
#include "pipeline_cache.hpp"
#include "../kernels/sm_kernels.h"
#include "sm/detail/trace.hpp"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <time.h>
#include <unordered_map>

extern "C" {
extern const unsigned char sm_metallib_data[];
extern const size_t sm_metallib_size;
}

namespace sm::detail::gpu {
namespace {
std::string describe(NS::Error* error) {
    const NS::String* text = error ? error->localizedDescription() : nullptr;
    const char* bytes = text ? text->utf8String() : nullptr;
    return bytes ? bytes : "no Metal error description";
}

struct StringHash {
    using is_transparent = void;
    size_t operator()(std::string_view sv) const noexcept { return std::hash<std::string_view>{}(sv); }
    size_t operator()(const std::string& s) const noexcept { return std::hash<std::string_view>{}(s); }
    size_t operator()(const char* s) const noexcept { return std::hash<std::string_view>{}(s); }
};

constexpr size_t fast_flag_slots = 32;
constexpr uint64_t fast_flag_stride = 128;

bool validation_active() noexcept {
    static const bool active = []() noexcept {
        auto env_on = [](const char* name) {
            const char* v = std::getenv(name);
            return v && *v && std::strcmp(v, "0") != 0;
        };
        return env_on("MTL_DEBUG_LAYER") || env_on("MTL_SHADER_VALIDATION");
    }();
    return active;
}

struct Runtime {
    std::shared_ptr<DeviceOwner> device;
    MTL::CommandQueue* queue = nullptr;
    MTL::Library* library = nullptr;
    MTL::SharedEvent* event = nullptr;
    MTL::Buffer* flag_buffer = nullptr;
    uint8_t* flag_host = nullptr;
    bool fast_flag_enabled = false;
    std::atomic<uint32_t> next_flag_slot{0};
    std::atomic<uint32_t> next_flag_ticket{1};
    std::atomic<uint64_t> next_ticket{1};
    std::mutex mutex;
    std::mutex submit_mutex;
    std::unordered_map<std::string, MTL::ComputePipelineState*, StringHash, std::equal_to<>> pipelines;

    ~Runtime() {
        if (::getpid() != metal_process) return; // never enter inherited Metal state
        for (auto& entry : pipelines) entry.second->release();
        if (flag_buffer) flag_buffer->release();
        if (event) event->release();
        if (library) library->release();
        if (queue) queue->release();
    }
};

// Created on the first GPU route: CPU execution never initializes Metal.
Runtime& runtime() {
    require_original_process();
    // Never destroyed: timers and background preparation may still use it while
    // the process exits, and the system reclaims it all then anyway.
    static Runtime* const instance = [] {
        AutoreleasePool pool;
        auto result = std::make_unique<Runtime>();
        result->device = shared_device();
        result->queue = result->device->device->newCommandQueue();
        if (!result->queue) throw Error(SM_EBACKEND, "Metal command queue creation failed");
        result->event = result->device->device->newSharedEvent();
        if (!result->event) throw Error(SM_EBACKEND, "Metal shared event creation failed");
        dispatch_data_t data = dispatch_data_create(sm_metallib_data, sm_metallib_size, nullptr,
                                                    DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        NS::Error* error = nullptr;
        result->library = result->device->device->newLibrary(data, &error);
        dispatch_release(data);
        if (!result->library) throw Error(SM_EBACKEND, "embedded Metal library failed to load: " + describe(error));
        if (rendezvous_available()) {
            result->flag_buffer = result->device->device->newBuffer(
                static_cast<NS::UInteger>(fast_flag_slots * fast_flag_stride), MTL::ResourceStorageModeShared);
            if (result->flag_buffer) {
                result->flag_host = static_cast<uint8_t*>(result->flag_buffer->contents());
                std::memset(result->flag_host, 0, fast_flag_slots * fast_flag_stride);
                result->fast_flag_enabled = true;
            }
        }
        return result.release();
    }();
    return *instance;
}

struct TlsPipelineSlot {
    pid_t pid = 0;
    uint64_t hash = 0;
    size_t len = 0;
    const char* name = nullptr;
    MTL::ComputePipelineState* pso = nullptr;
};
constexpr size_t tls_pipeline_slots = 64;
thread_local std::array<TlsPipelineSlot, tls_pipeline_slots> tls_pipelines{};

inline uint64_t fnv1a_cstr(const char* s, size_t& out_len) noexcept {
    uint64_t h = 14695981039346656037ULL;
    size_t n = 0;
    for (; s[n] != '\0'; ++n) {
        h ^= static_cast<unsigned char>(s[n]);
        h *= 1099511628211ULL;
    }
    out_len = n;
    return h;
}

MTL::ComputePipelineState* pipeline(const char* kernel, const Specialization* specialization = nullptr) {
    if (!specialization) {
        size_t len = 0;
        const uint64_t hash = fnv1a_cstr(kernel, len);
        auto& slot = tls_pipelines[hash & (tls_pipeline_slots - 1)];
        const pid_t pid = ::getpid();
        if (slot.pid == pid && slot.hash == hash && slot.len == len && slot.name &&
            std::memcmp(slot.name, kernel, len) == 0) {
            return slot.pso;
        }
        auto& state = runtime();
        {
            std::lock_guard lock(state.mutex);
            const auto found = state.pipelines.find(std::string_view(kernel, len));
            if (found != state.pipelines.end()) {
                slot = {pid, hash, len, found->first.c_str(), found->second};
                return found->second;
            }
        }
        AutoreleasePool pool;
        MTL::Function* function = state.library->newFunction(NS::String::string(kernel, NS::UTF8StringEncoding));
        if (!function) throw Error(SM_EBACKEND, std::string("Metal kernel is missing: ") + kernel);
        NS::Error* error = nullptr;
        PipelinePtr<MTL::ComputePipelineState> result(state.device->device->newComputePipelineState(function, &error));
        function->release();
        if (!result)
            throw Error(SM_EBACKEND, std::string("Metal pipeline creation failed for ") + kernel + ": " + describe(error));
        MTL::ComputePipelineState* pso = cache_pipeline(state.pipelines, state.mutex, kernel, std::move(result));
        {
            std::lock_guard lock(state.mutex);
            const auto found = state.pipelines.find(std::string_view(kernel, len));
            if (found != state.pipelines.end()) slot = {pid, hash, len, found->first.c_str(), pso};
        }
        return pso;
    }
    auto& state = runtime();
    // Specializations are distinct pipelines: cache them under kernel#key.
    const std::string cache_key = std::string(kernel) + "#" + specialization->key;
    const char* name = cache_key.c_str();
    {
        std::lock_guard lock(state.mutex);
        const auto found = state.pipelines.find(cache_key);
        if (found != state.pipelines.end()) return found->second;
    }
    AutoreleasePool pool;
    NS::Error* error = nullptr;
    MTL::FunctionConstantValues* values = MTL::FunctionConstantValues::alloc()->init();
    if (!values) throw Error(SM_EOOM, "Metal function-constant allocation failed");
    for (const Constant& constant : specialization->constants) {
        static constexpr MTL::DataType types[] = {MTL::DataTypeBool, MTL::DataTypeInt, MTL::DataTypeUInt,
                                                  MTL::DataTypeFloat};
        values->setConstantValue(&constant.value, types[constant.type], constant.index);
    }
    MTL::Function* function = state.library->newFunction(NS::String::string(kernel, NS::UTF8StringEncoding), values, &error);
    values->release();
    if (!function)
        throw Error(SM_EBACKEND, std::string("Metal kernel specialization failed for ") + name + ": " + describe(error));
    error = nullptr;
    PipelinePtr<MTL::ComputePipelineState> result(state.device->device->newComputePipelineState(function, &error));
    function->release();
    if (!result) throw Error(SM_EBACKEND, std::string("Metal pipeline creation failed for ") + name + ": " + describe(error));
    // Threadgroup capacity is checked per dispatch against the grid it asks for.
    return cache_pipeline(state.pipelines, state.mutex, name, std::move(result));
}

struct BatchSubmission final : AsyncSync {
    std::shared_ptr<DeviceOwner> device;
    MTL::CommandBuffer* command = nullptr;
    MTL::SharedEvent* event = nullptr;
    uint64_t ticket = 0;
    std::shared_ptr<void> state_handle;
    std::vector<std::shared_ptr<void>> pinned_allocations;
    std::mutex mutex;
    bool retired = false;

    BatchSubmission(std::shared_ptr<DeviceOwner> dev, MTL::CommandBuffer* cmd, MTL::SharedEvent* ev,
                    uint64_t value, std::shared_ptr<void> origin, std::vector<std::shared_ptr<void>> pins)
        : device(std::move(dev)), command(cmd), event(ev), ticket(value), state_handle(std::move(origin)),
          pinned_allocations(std::move(pins)) {
        if (command) command->retain();
        if (event) event->retain();
    }
    ~BatchSubmission() override {
        if (::getpid() != metal_process) return;
        if (!retired && !pinned_allocations.empty() && command &&
            command->status() >= MTL::CommandBufferStatusCommitted) {
            AutoreleasePool pool;
            command->waitUntilCompleted();
        }
        pinned_allocations.clear();
        if (command) command->release();
        if (event) event->release();
    }
    void wait(sm_context* waiter) override {
        require_original_process();
        std::vector<std::shared_ptr<void>> release_pins;
        {
            std::lock_guard lock(mutex);
            if (retired) return;
            AutoreleasePool pool;
            const auto submitted = std::chrono::steady_clock::now();
            command->waitUntilCompleted();
            const uint64_t wait_ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - submitted).count());
            const double seconds = command->GPUEndTime() - command->GPUStartTime();
            const uint64_t gpu_ns = seconds > 0 ? static_cast<uint64_t>(seconds * 1e9) : 0;
            retire_async_gpu(state_handle, waiter, gpu_ns, wait_ns);
            retired = true;
            release_pins.swap(pinned_allocations);
            if (command->status() != MTL::CommandBufferStatusCompleted)
                throw Error(SM_EBACKEND, "Metal command buffer failed: " + describe(command->error()));
        }
    }
    bool completed() noexcept override {
        if (::getpid() != metal_process) return false;
        std::lock_guard lock(mutex);
        return retired;
    }
};

struct BatchRollbackGuard {
    PreparedGpuBatch* prepared = nullptr;
    ~BatchRollbackGuard() noexcept {
        if (prepared) rollback_gpu_batch(*prepared);
    }
};

template<class Encoder>
struct EncoderGuard {
    Encoder* enc = nullptr;
    ~EncoderGuard() noexcept {
        if (enc) enc->endEncoding();
    }
};
} // namespace

bool rendezvous_available() noexcept {
    if (::getpid() != metal_process) return false;
    static const bool available = []() noexcept {
        // A shader can publish its flag before ordinary buffer writes are
        // visible to the CPU. This was observable on virtualized Metal.
        // Use a single opt-in for implicit batch flags and explicit gates.
        const char* mode = std::getenv("SCIMETAL_GPU_SYNC");
        if (!mode || std::strcmp(mode, "gate") != 0 || validation_active() || trace_enabled())
            return false;
        try {
            return shared_device()->device->supportsFamily(MTL::GPUFamilyMetal3);
        } catch (...) {
            return false;
        }
    }();
    return available;
}

void require_runtime() { runtime(); }
void warm_pipeline(const char* kernel, const Specialization* specialization) { pipeline(kernel, specialization); }
MTL::ComputePipelineState* resolve_pipeline(const char* kernel, const Specialization* specialization) {
    return pipeline(kernel, specialization);
}
std::vector<MTL::ComputePipelineState*> compile_pipelines(const std::string& source,
                                                          std::initializer_list<const char*> kernels) {
    auto& state = runtime();
    AutoreleasePool pool;
    NS::Error* error = nullptr;
    MTL::CompileOptions* options = MTL::CompileOptions::alloc()->init();
    options->setLanguageVersion(MTL::LanguageVersion3_1);
    options->setMathMode(MTL::MathModeSafe); // as the embedded library is built
    MTL::Library* library = state.device->device->newLibrary(NS::String::string(source.c_str(), NS::UTF8StringEncoding),
                                                             options, &error);
    options->release();
    if (!library) throw Error(SM_EBACKEND, "Metal kernel compilation failed: " + describe(error));
    std::vector<PipelinePtr<MTL::ComputePipelineState>> built;
    for (const char* name : kernels) {
        MTL::Function* function = library->newFunction(NS::String::string(name, NS::UTF8StringEncoding));
        error = nullptr;
        built.emplace_back(function ? state.device->device->newComputePipelineState(function, &error) : nullptr);
        if (function) function->release();
        if (!built.back()) break;
    }
    library->release();
    if (!built.back()) throw Error(SM_EBACKEND, "Metal pipeline creation failed for a compiled kernel: " + describe(error));
    std::vector<MTL::ComputePipelineState*> out;
    for (auto& pipeline : built) out.push_back(pipeline.release());
    return out;
}
uint32_t max_threads_per_group(const char* kernel, const Specialization* specialization) {
    return static_cast<uint32_t>(pipeline(kernel, specialization)->maxTotalThreadsPerThreadgroup());
}

uint64_t address(const sm_buffer* buffer, sm_context* context) {
    const auto view = device_view(buffer, context);
    return static_cast<MTL::Buffer*>(view.resource)->gpuAddress() + view.offset;
}
MTL::Buffer* resource(const sm_buffer* buffer, sm_context* context) {
    return static_cast<MTL::Buffer*>(device_view(buffer, context).resource);
}

Binding bind(const sm_buffer* buffer, sm_context* context) {
    const auto view = device_view(buffer, context);
    return {static_cast<MTL::Buffer*>(view.resource), binds_at_offset(buffer) ? view.offset : 0, buffer};
}

Batch::Batch(sm_context* context) : context_(context) {
    require_runtime();
}
Batch::~Batch() {
    // An abandoned batch is never committed: no work is submitted.
    if (::getpid() != metal_process) return;
    if (committed_ && !waited_ && command_) { // unretained references: the GPU must be done before buffers go
        AutoreleasePool pool;
        command_->waitUntilCompleted();
    }
    if (command_) command_->release();
}
Grid Grid::linear(uint64_t threadgroups) {
    Grid grid;
    grid.groups[0] = threadgroups;
    grid.threads[0] = SM_GPU_THREADS;
    return grid;
}
void Batch::dispatch(MTL::ComputePipelineState* state, const void* params, size_t bytes, const Binding* buffers,
                     size_t count, const Grid& grid) {
    if (committed_) throw Error(SM_ESTATE, "GPU batch used after commit");
    if (!state) throw Error(SM_EBACKEND, "GPU dispatch has a null pipeline");
    if (count > max_bound_buffers) throw Error(SM_EBACKEND, "GPU dispatch binds more than 30 buffers");
    if (count && !buffers) throw Error(SM_EBACKEND, "GPU dispatch has null buffer bindings");
    if (!bytes || !params || bytes % 8 || bytes > max_params_bytes)
        throw Error(SM_EBACKEND, "GPU dispatch parameters must be a non-empty multiple of 8 bytes and at most 4 KiB");
    for (size_t i = 0; i < count; ++i) {
        if (!buffers[i].buffer) throw Error(SM_EBACKEND, "GPU dispatch binds a null Metal buffer");
    }
    if (!grid.groups[0] || !grid.groups[1] || !grid.groups[2]) return;
    for (int axis = 0; axis < 3; ++axis) {
        if (grid.groups[axis] > UINT32_MAX) throw Error(SM_ENOTSUP, "GPU dispatch exceeds the threadgroup grid limit");
        if (!grid.threads[axis]) throw Error(SM_EBACKEND, "GPU dispatch has an empty threadgroup");
    }
    if (grid.threads_per_group() > state->maxTotalThreadsPerThreadgroup())
        throw Error(SM_ENOTSUP, "this Metal device's threadgroup capacity is too small for the kernel");
    const size_t param_offset = param_storage_.size();
    param_storage_.append(static_cast<const uint8_t*>(params), bytes);
    const size_t binding_offset = binding_storage_.size();
    binding_storage_.append(buffers, count);
    commands_.push_back({state, param_offset, bytes, binding_offset, count, grid, false, 0, 0});
    ++dispatches_;
}
void Batch::dispatch(const char* kernel, const void* params, size_t bytes, const Binding* buffers, size_t count,
                     const Grid& grid) {
    dispatch(pipeline(kernel), params, bytes, buffers, count, grid);
}
void Batch::dispatch_indexed(MTL::ComputePipelineState* state,
                             const IndexedBuffer* buffers, size_t buffer_count,
                             const IndexedBytes* bytes, size_t bytes_count, const Grid& grid) {
    if (committed_) throw Error(SM_ESTATE, "GPU batch used after commit");
    if (!state) throw Error(SM_EBACKEND, "GPU dispatch has a null pipeline");
    if (buffer_count && !buffers) throw Error(SM_EBACKEND, "GPU dispatch has null indexed buffers");
    if (bytes_count && !bytes) throw Error(SM_EBACKEND, "GPU dispatch has null indexed bytes");
    uint64_t used = 0;
    const auto claim = [&](uint32_t index) {
        if (index > max_bound_buffers) throw Error(SM_EBACKEND, "GPU dispatch argument index exceeds the buffer table");
        if (used & (uint64_t{1} << index)) throw Error(SM_EBACKEND, "GPU dispatch binds one argument index twice");
        used |= uint64_t{1} << index;
    };
    for (size_t i = 0; i < buffer_count; ++i) {
        claim(buffers[i].index);
        if (!buffers[i].binding.buffer) throw Error(SM_EBACKEND, "GPU dispatch binds a null Metal buffer");
    }
    for (size_t i = 0; i < bytes_count; ++i) {
        claim(bytes[i].index);
        if (!bytes[i].size || bytes[i].size > max_params_bytes || !bytes[i].data)
            throw Error(SM_EBACKEND, "GPU dispatch by-value arguments must be 1 byte to 4 KiB");
    }
    if (!grid.groups[0] || !grid.groups[1] || !grid.groups[2]) return;
    for (int axis = 0; axis < 3; ++axis) {
        if (grid.groups[axis] > UINT32_MAX) throw Error(SM_ENOTSUP, "GPU dispatch exceeds the threadgroup grid limit");
        if (!grid.threads[axis]) throw Error(SM_EBACKEND, "GPU dispatch has an empty threadgroup");
    }
    if (grid.threads_per_group() > state->maxTotalThreadsPerThreadgroup())
        throw Error(SM_ENOTSUP, "this Metal device's threadgroup capacity is too small for the kernel");
    RecordedDispatch command;
    command.state = state;
    command.grid = grid;
    command.indexed = true;
    command.binding_offset = binding_storage_.size();
    command.binding_count = buffer_count;
    command.slot_offset = slot_storage_.size();
    command.slot_count = buffer_count + bytes_count;
    for (size_t i = 0; i < buffer_count; ++i) {
        slot_storage_.push_back({buffers[i].index, false, binding_storage_.size(), 0});
        binding_storage_.push_back(buffers[i].binding);
    }
    for (size_t i = 0; i < bytes_count; ++i) {
        const size_t offset = param_storage_.size();
        param_storage_.append(static_cast<const uint8_t*>(bytes[i].data), bytes[i].size);
        slot_storage_.push_back({bytes[i].index, true, offset, bytes[i].size});
    }
    commands_.push_back(command);
    ++dispatches_;
}
void Batch::dispatch_indexed(const char* kernel, const Specialization* specialization,
                             const IndexedBuffer* buffers, size_t buffer_count,
                             const IndexedBytes* bytes, size_t bytes_count, const Grid& grid) {
    dispatch_indexed(pipeline(kernel, specialization), buffers, buffer_count, bytes, bytes_count, grid);
}
void Batch::fill(const sm_buffer* buffer, uint64_t byte_offset, uint64_t bytes, uint8_t value) {
    if (committed_) throw Error(SM_ESTATE, "GPU batch used after commit");
    if (!bytes) return;
    const auto view = device_view(buffer, context_);
    uint64_t end = 0;
    if (sm_checked_add(byte_offset, bytes, &end) != SM_OK || end > view.size)
        throw Error(SM_EINVAL, "GPU fill exceeds logical buffer bounds");
    explicit_fills_.push_back({view.resource, view.offset + byte_offset, bytes, value});
    explicit_buffers_.push_back(buffer);
}
void Batch::use(const std::vector<MTL::Buffer*>& buffers, MTL::ResourceUsage usage) {
    if (committed_) throw Error(SM_ESTATE, "GPU batch used after commit");
    if (buffers.empty()) return;
    uses_.push_back({buffers, usage});
}
void Batch::encode_use(MTL::ComputeCommandEncoder* encoder, const std::vector<MTL::Buffer*>& buffers,
                       MTL::ResourceUsage usage) {
    // Chunks of one column often share a validity or values allocation.
    std::vector<const MTL::Resource*> resources(buffers.begin(), buffers.end());
    std::sort(resources.begin(), resources.end());
    resources.erase(std::unique(resources.begin(), resources.end()), resources.end());
    encoder->useResources(resources.data(), resources.size(), usage);
}
PreparedGpuBatch Batch::encode_batch(const sm_buffer* const* outputs, size_t output_count, bool for_async,
                                     MTL::Buffer* signal_buf, uint64_t signal_offset, uint32_t signal_ticket) {
    SmallVec<const sm_buffer*, 64> bound;
    bound.reserve(binding_storage_.size() + explicit_buffers_.size() + output_count);
    for (const auto& b : binding_storage_) {
        if (b.handle) bound.push_back(b.handle);
    }
    for (const sm_buffer* b : explicit_buffers_) {
        if (b) bound.push_back(b);
    }
    for (size_t i = 0; i < output_count; ++i) {
        if (outputs[i]) bound.push_back(outputs[i]);
    }
    SmallVec<void*, 16> indirect;
    for (const auto& u : uses_) {
        for (auto* b : u.buffers) {
            if (b) indirect.push_back(b);
        }
    }
    size_t bound_count = bound.size();
    size_t indirect_count = indirect.size();
    if (for_async || indirect_count > 0) {
        std::sort(bound.begin(), bound.end());
        bound_count = static_cast<size_t>(std::unique(bound.begin(), bound.end()) - bound.begin());
        if (indirect_count > 1) {
            std::sort(indirect.begin(), indirect.end());
            indirect_count = static_cast<size_t>(std::unique(indirect.begin(), indirect.end()) - indirect.begin());
        }
    }

    PreparedGpuBatch prepared = prepare_gpu_batch(context_, bound.data(), bound_count,
                                                  indirect.data(), indirect_count, for_async);
    BatchRollbackGuard rollback{&prepared};
    for (const auto& wait : prepared.waits)
        command_->encodeWait(static_cast<MTL::Event*>(wait.event), wait.value);

    if (!prepared.fills.empty() || !explicit_fills_.empty()) {
        MTL::BlitCommandEncoder* blit = command_->blitCommandEncoder();
        if (!blit) throw Error(SM_EBACKEND, "Metal blit encoder creation failed");
        EncoderGuard<MTL::BlitCommandEncoder> blit_guard{blit};
        for (const auto& f : prepared.fills) {
            blit->fillBuffer(static_cast<MTL::Buffer*>(f.metal_buffer),
                             NS::Range(static_cast<NS::UInteger>(f.offset), static_cast<NS::UInteger>(f.bytes)),
                             f.value);
        }
        for (const auto& f : explicit_fills_) {
            blit->fillBuffer(static_cast<MTL::Buffer*>(f.metal_buffer),
                             NS::Range(static_cast<NS::UInteger>(f.offset), static_cast<NS::UInteger>(f.bytes)),
                             f.value);
        }
        blit->endEncoding();
        blit_guard.enc = nullptr;
    }

    MTL::ComputeCommandEncoder* encoder = command_->computeCommandEncoder(); // serial dispatch: in order, earlier writes visible
    if (!encoder) throw Error(SM_EBACKEND, "Metal compute encoder creation failed");
    EncoderGuard<MTL::ComputeCommandEncoder> enc_guard{encoder};
    for (const auto& u : uses_) encode_use(encoder, u.buffers, u.usage);
    MTL::ComputePipelineState* last_state = nullptr;
    for (const auto& cmd : commands_) {
        if (cmd.state != last_state) {
            encoder->setComputePipelineState(cmd.state);
            last_state = cmd.state;
        }
        if (cmd.indexed) {
            for (size_t i = 0; i < cmd.slot_count; ++i) {
                const Slot& slot = slot_storage_[cmd.slot_offset + i];
                if (slot.is_bytes) {
                    encoder->setBytes(param_storage_.data() + slot.offset, slot.size, slot.index);
                } else {
                    const Binding& b = binding_storage_[slot.offset];
                    encoder->setBuffer(b.buffer, static_cast<NS::UInteger>(b.offset), slot.index);
                }
            }
        } else {
            encoder->setBytes(param_storage_.data() + cmd.param_offset, cmd.param_bytes, 0);
            const Binding* buffers = binding_storage_.data() + cmd.binding_offset;
            for (size_t index = 0; index < cmd.binding_count; ++index)
                encoder->setBuffer(buffers[index].buffer, static_cast<NS::UInteger>(buffers[index].offset), index + 1);
        }
        encoder->dispatchThreadgroups(
            MTL::Size(cmd.grid.groups[0], cmd.grid.groups[1], cmd.grid.groups[2]),
            MTL::Size(cmd.grid.threads[0], cmd.grid.threads[1], cmd.grid.threads[2]));
    }
    if (signal_buf && signal_ticket) {
        static MTL::ComputePipelineState* const sig_pso = pipeline("sm_gate_signal");
        const SMGateParams sig_params{signal_ticket, 0};
        encoder->setComputePipelineState(sig_pso);
        encoder->setBytes(&sig_params, sizeof(sig_params), 0);
        encoder->setBuffer(signal_buf, static_cast<NS::UInteger>(signal_offset), 1);
        encoder->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(1, 1, 1));
    }
    encoder->endEncoding();
    enc_guard.enc = nullptr;
    rollback.prepared = nullptr;
    return prepared;
}
namespace {
// CLOCK_UPTIME_RAW is the clock of GPUStartTime and GPUEndTime.
uint64_t uptime_ns() noexcept { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
std::atomic<uint64_t> gpu_last_active_ns{0};
constexpr uint64_t gpu_awake_ns = 1'000'000;

void ring(uint64_t unless_active_within) noexcept {
    try {
        if (::getpid() != metal_process) return;
        const uint64_t last = gpu_last_active_ns.load(std::memory_order_relaxed);
        if (last && uptime_ns() - last < unless_active_within) return;
        auto& state = runtime();
        static MTL::ComputePipelineState* const nop = pipeline("sm_doorbell");
        std::unique_lock submit_lock(state.submit_mutex, std::try_to_lock);
        if (!submit_lock.owns_lock()) return; // real GPU work is already submitting
        const uint64_t recheck = gpu_last_active_ns.load(std::memory_order_relaxed);
        if (recheck && uptime_ns() - recheck < unless_active_within) return;
        AutoreleasePool pool;
        MTL::CommandBuffer* command = state.queue->commandBufferWithUnretainedReferences();
        MTL::ComputeCommandEncoder* encoder = command ? command->computeCommandEncoder() : nullptr;
        if (!encoder) return;
        encoder->setComputePipelineState(nop);
        encoder->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(1, 1, 1));
        encoder->endEncoding();
        command->commit();
        gpu_last_active_ns.store(uptime_ns(), std::memory_order_relaxed);
    } catch (...) { // only a hint: the call itself reports any real failure
    }
}

// Lingering: for a set time after each call a timer keeps ringing, so the next
// call of an interactive or mixed CPU/GPU loop finds the GPU awake.
constexpr uint64_t linger_tick_ns = 800'000;
std::atomic<uint64_t> linger_ns{[] {
    const char* value = std::getenv("SCIMETAL_GPU_LINGER_MS");
    if (value) {
        const double ms = std::atof(value);
        return ms > 0.0 ? static_cast<uint64_t>(std::min(ms, 10'000.0) * 1e6) : uint64_t{0};
    }
    return validation_active() ? uint64_t{0} : uint64_t{1'000'000'000ULL};
}()};
std::atomic<uint64_t> linger_until_ns{0};
std::atomic<bool> lingering{false};
std::atomic<bool> linger_exiting{false};
struct LingerShutdown {
    ~LingerShutdown() noexcept {
        linger_exiting.store(true, std::memory_order_release);
        linger_ns.store(0, std::memory_order_relaxed);
        linger_until_ns.store(0, std::memory_order_relaxed);
    }
} linger_shutdown_guard;
void start_lingering() noexcept {
    if (linger_exiting.load(std::memory_order_acquire)) return;
    const uint64_t span = linger_ns.load(std::memory_order_relaxed);
    if (!span) return;
    linger_until_ns.store(uptime_ns() + span, std::memory_order_relaxed);
    if (lingering.exchange(true)) return;
    dispatch_source_t timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, DISPATCH_TIMER_STRICT,
                                                     dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0));
    if (!timer) { lingering.store(false); return; }
    dispatch_set_context(timer, timer);
    dispatch_source_set_event_handler_f(timer, [](void* context) {
        if (!linger_exiting.load(std::memory_order_acquire) &&
            uptime_ns() < linger_until_ns.load(std::memory_order_relaxed))
            return ring(linger_tick_ns / 2);
        auto* source = static_cast<dispatch_source_t>(context);
        lingering.store(false);
        dispatch_source_cancel(source);
    });
    dispatch_source_set_cancel_handler_f(timer, [](void* context) { dispatch_release(static_cast<dispatch_source_t>(context)); });
    dispatch_source_set_timer(timer, dispatch_time(DISPATCH_TIME_NOW, linger_tick_ns), linger_tick_ns, 0);
    dispatch_resume(timer);
}
} // namespace

void doorbell() noexcept { ring(gpu_awake_ns); }

namespace {
dispatch_group_t warm_up_group() {
    static dispatch_group_t group = dispatch_group_create();
    return group;
}
} // namespace

void warm_up() noexcept {
    static std::once_flag once;
    std::call_once(once, [] {
        dispatch_group_async_f(warm_up_group(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), nullptr,
                               [](void*) {
            // A failure is the first GPU call's to report.
            try {
                runtime();
                doorbell();
                for (const char* kernel : {"sm_gate_signal", "sm_io_peaks_f32", "sm_io_narrow", "sm_io_store_8"})
                    pipeline(kernel);
            } catch (...) {}
        });
    });
}

void warm_up_finish() noexcept {
    if (::getpid() != metal_process) return;
    set_linger(0);
    linger_until_ns.store(0, std::memory_order_relaxed);
    dispatch_group_wait(warm_up_group(), DISPATCH_TIME_FOREVER);
}
void set_linger(uint64_t nanoseconds) noexcept { linger_ns.store(nanoseconds, std::memory_order_relaxed); }

void Batch::commit(Timing* timing) {
    if (committed_) throw Error(SM_ESTATE, "GPU batch committed twice");
    auto& state = runtime();
    const uint64_t entered = timing ? uptime_ns() : 0;
    const bool use_fast_flag = !timing && !retained_ && !trace_enabled() && !commands_.empty() && state.fast_flag_enabled;
    MTL::Buffer* sig_buf = nullptr;
    uint64_t sig_offset = 0;
    uint32_t sig_ticket = 0;
    if (use_fast_flag) {
        const uint32_t slot = state.next_flag_slot.fetch_add(1, std::memory_order_relaxed) & (fast_flag_slots - 1);
        sig_ticket = state.next_flag_ticket.fetch_add(1, std::memory_order_relaxed);
        if (!sig_ticket) sig_ticket = state.next_flag_ticket.fetch_add(1, std::memory_order_relaxed);
        sig_buf = state.flag_buffer;
        sig_offset = uint64_t{slot} * fast_flag_stride;
        auto_flag_ = reinterpret_cast<const volatile uint32_t*>(state.flag_host + sig_offset);
        auto_ticket_ = sig_ticket;
    }
    AutoreleasePool pool;
    std::lock_guard submit_lock(state.submit_mutex);
    command_ = (retained_ || use_fast_flag) ? state.queue->commandBuffer()
                                            : state.queue->commandBufferWithUnretainedReferences();
    if (!command_) throw Error(SM_EBACKEND, "Metal command buffer creation failed");
    command_->retain();
    prepared_ = encode_batch(nullptr, 0, false, sig_buf, sig_offset, sig_ticket);
    committed_ = true;
    submitted_ns_ = uptime_ns();
    command_->commit();
    if (timing) timing->encode_ns = submitted_ns_ - entered;
}

void Batch::wait(Timing* timing) {
    if (!committed_) throw Error(SM_ESTATE, "GPU batch waited for before commit");
    if (waited_) return;
    // Callers that request Timing (e.g., adaptive CPU/GPU splitters and profilers)
    // rely on exact hardware GPUEndTime - GPUStartTime from waitUntilCompleted().
    if (!timing && auto_flag_ && auto_ticket_) {
        constexpr uint64_t poll_ns = 4'000'000;
        const uint64_t entered = uptime_ns();
        bool signaled = (*auto_flag_ == auto_ticket_);
        for (uint32_t spins = 0; !signaled; ++spins) {
            for (int pause = 0; pause < 8; ++pause) __builtin_arm_yield();
            if (*auto_flag_ == auto_ticket_) {
                signaled = true;
                break;
            }
            if ((spins & 1023u) == 1023u &&
                (uptime_ns() - entered > poll_ns || command_->status() >= MTL::CommandBufferStatusCompleted)) {
                break;
            }
        }
        if (signaled && !trace_enabled()) {
            waited_ = true;
#if defined(__aarch64__)
            __builtin_arm_dmb(0xF);
#endif
            const uint64_t waited = uptime_ns();
            gpu_last_active_ns.store(waited, std::memory_order_relaxed);
            start_lingering();
            record_host_wait(context_, waited - submitted_ns_);
            uint64_t gpu_ns = 0;
            if (command_->status() == MTL::CommandBufferStatusCompleted) {
                const double seconds = command_->GPUEndTime() - command_->GPUStartTime();
                if (seconds > 0) gpu_ns = static_cast<uint64_t>(seconds * 1e9);
            } else {
                gpu_ns = waited > submitted_ns_ ? waited - submitted_ns_ : 0;
            }
            record_gpu(context_, 0, 1, dispatches_, gpu_ns);
            complete_sync_gpu_batch(context_, prepared_);
            return;
        }
    }
    waited_ = true;
    AutoreleasePool wait_pool;
    command_->waitUntilCompleted();
    const uint64_t waited = uptime_ns();
#if defined(__aarch64__)
    __builtin_arm_dmb(0xF);
#endif
    gpu_last_active_ns.store(waited, std::memory_order_relaxed);
    start_lingering();
    record_host_wait(context_, waited - submitted_ns_);
    const double seconds = command_->GPUEndTime() - command_->GPUStartTime();
    const uint64_t gpu_ns = seconds > 0 ? static_cast<uint64_t>(seconds * 1e9) : 0;
    record_gpu(context_, 0, 1, dispatches_, gpu_ns);
    if (trace_enabled()) {
        std::fprintf(stderr, "GPU n=%llu commit>gpuS %.0f gpu %.0f total_wait %.0f us\n",
                     static_cast<unsigned long long>(dispatches_), command_->GPUStartTime() * 1e6 - submitted_ns_ * 1e-3,
                     seconds * 1e6, (waited - submitted_ns_) * 1e-3);
        std::fprintf(stderr, "T commit %llu\nT kernS %.0f\nT kernE %.0f\nT gpuS %.0f\nT gpuE %.0f\n", static_cast<unsigned long long>(submitted_ns_),
                     command_->kernelStartTime() * 1e9, command_->kernelEndTime() * 1e9, command_->GPUStartTime() * 1e9, command_->GPUEndTime() * 1e9);
    }
    if (command_->status() != MTL::CommandBufferStatusCompleted)
        throw Error(SM_EBACKEND, "Metal command buffer failed: " + describe(command_->error()));
    complete_sync_gpu_batch(context_, prepared_);
    if (timing) {
        timing->gpu_ns = gpu_ns;
        timing->host_wait_ns = waited - submitted_ns_;
        timing->complete_ns = uptime_ns() - waited;
    }
}

void Batch::wait_flag(const volatile uint32_t* flag, uint32_t value, Timing* timing) {
    if (!committed_) throw Error(SM_ESTATE, "GPU batch waited for before commit");
    if (waited_) return;
    if (!retained_) throw Error(SM_ESTATE, "GPU batch polled without keep_resources()");
    // Polling keeps a core busy, which is worth it for the short waits this is
    // for; and a command buffer that failed never sets its flag. So look at
    // its status now and then, and leave long waits to the system.
    constexpr uint64_t poll_ns = 4'000'000;
    const uint64_t entered = uptime_ns();
    for (uint32_t spins = 0; *flag != value; ++spins) {
        for (int pause = 0; pause < 8; ++pause) __builtin_arm_yield();
        if (spins % 1024 == 1023 &&
            (uptime_ns() - entered > poll_ns || command_->status() >= MTL::CommandBufferStatusCompleted))
            return wait(timing);
    }
    if (trace_enabled()) return wait(timing); // the trace reports the GPU's own times
    waited_ = true;
    const uint64_t waited = uptime_ns();
#if defined(__aarch64__)
    __builtin_arm_dmb(0xF);
#endif
    gpu_last_active_ns.store(waited, std::memory_order_relaxed);
    start_lingering();
    record_host_wait(context_, waited - submitted_ns_);
    // The GPU's times are not known yet; the time since commit bounds them.
    const uint64_t gpu_ns = waited - submitted_ns_;
    record_gpu(context_, 0, 1, dispatches_, gpu_ns);
    complete_sync_gpu_batch(context_, prepared_);
    if (timing) {
        timing->gpu_ns = waited - entered;
        timing->host_wait_ns = waited - entered;
        timing->complete_ns = uptime_ns() - waited;
    }
}

void Batch::commit_async(std::initializer_list<const sm_buffer*> outputs) {
    commit_async_impl(outputs.begin(), outputs.size());
}
void Batch::commit_async(const std::vector<const sm_buffer*>& outputs) {
    commit_async_impl(outputs.data(), outputs.size());
}
void Batch::commit_async_impl(const sm_buffer* const* outputs, size_t count) {
    if (committed_) throw Error(SM_ESTATE, "GPU batch committed twice");
    auto& state = runtime();
    std::shared_ptr<BatchSubmission> submission;
    {
        AutoreleasePool pool;
        std::lock_guard submit_lock(state.submit_mutex);
        const uint64_t ticket = state.next_ticket.fetch_add(1, std::memory_order_relaxed);
        if (!ticket) throw Error(SM_EOVERFLOW, "Metal shared event ticket space exhausted");
        command_ = state.queue->commandBuffer();
        if (!command_) throw Error(SM_EBACKEND, "Metal command buffer creation failed");
        command_->retain();
        PreparedGpuBatch prepared = encode_batch(outputs, count, true);
        BatchRollbackGuard rollback{&prepared};
        command_->encodeSignalEvent(state.event, ticket);
        auto pins = borrowed_pins_for_async(prepared, outputs, count);
        submission = std::make_shared<BatchSubmission>(state.device, command_, state.event, ticket,
                                                       context_state_handle(context_), std::move(pins));
        attach_async_gpu_batch(context_, prepared, outputs, count, state.event, ticket, submission);
        committed_ = true;
        waited_ = true; // the submission record owns completion
        command_->commit();
        rollback.prepared = nullptr;
    }
    record_gpu(context_, 0, 1, dispatches_, 0);
    register_async_gpu_submission(context_, submission);
}
} // namespace sm::detail::gpu
