// The streamed FFT engine (stream_plan.hpp, stream_engine.hpp) below the C ABI:
// what its plans touch, for thousands of requests up to the largest; that
// every choice the planner has computes the same transform; and its handshake
// with a running command buffer (runtime/rendezvous.hpp), also when that goes
// wrong. Under Metal API and shader validation the engine does without the
// handshake, and threadgroup memory is halved.
#include "core/array.hpp"
#include "fft/engine.hpp"
#include "fft/stream_engine.hpp"
#include "fft_reference.hpp"
#include "runtime/rendezvous.hpp"

#include <chrono>
#include <map>
#include <string>
#include <thread>

using namespace sm::detail;
namespace stream = sm::detail::fft::stream;
using fft::Transform;
using stream::Slot;

namespace {
bool validated = false; // running under shader validation
sm_context* context = nullptr;

uint64_t pick(uint64_t count) { return std::min(static_cast<uint64_t>((uniform() + 1.0) * 0.5 * static_cast<double>(count)), count - 1); }
template<class T> const T& pick_of(const std::vector<T>& values) { return values[pick(values.size())]; }

std::string text(const stream::Request& r) {
    std::string out = r.transform == Transform::c2c ? "c2c" : r.transform == Transform::r2c ? "r2c" : "c2r";
    out += r.inverse ? " inverse" : " forward";
    out += r.wide ? " wide (" : " (";
    for (size_t i = 0; i < r.outer.size(); ++i) out += std::to_string(r.outer[i]) + (r.axes >> i & 1u ? "* " : " ");
    return out + std::to_string(r.n) + (r.last ? "*)" : ")");
}

// ---- Geometry ----------------------------------------------------------------
struct Range {
    int64_t low, high;
};
void widen(Range& range, uint64_t count, uint32_t stride) {
    CHECK(count >= 1);
    const int64_t span = static_cast<int64_t>(count - 1) * static_cast<int32_t>(stride);
    (span < 0 ? range.low : range.high) += span;
}

// The elements that a form gives for all threadgroups, columns and steps of a pass.
Range touched(const stream::Pass& pass, const MSFFTForm& form, uint64_t steps, uint32_t step) {
    const MSFFTPassParams& p = pass.params;
    Range range{form.base, form.base};
    if (!pass.split) {
        if (pass.flags & SM_FFT_PASS_LIMIT) {
            CHECK(p.limit_x == pass.a && form.x == form.a * p.limit_x);
            CHECK((pass.groups[0] - 1) * uint64_t{p.limit_x} < p.limit && pass.groups[0] * uint64_t{p.limit_x} >= p.limit);
            widen(range, p.limit, form.a);
        } else {
            widen(range, pass.groups[0], form.x);
            widen(range, pass.a, form.a);
        }
        widen(range, pass.b, form.b);
    }
    widen(range, pass.groups[1], form.y);
    CHECK(p.split_z >= 1 && pass.groups[2] % p.split_z == 0);
    widen(range, p.split_z, form.z);
    widen(range, pass.groups[2] / p.split_z, form.w);
    widen(range, steps, step);
    return range;
}

void check_geometry(const stream::Plan& plan, const stream::Request& request, const fft::Limits& limits) {
    const uint64_t points[3] = {plan.staging_points, plan.scratch_points, plan.result_points};
    const auto inside = [&](Slot slot, Range range) {
        return range.low >= 0 && range.high < static_cast<int64_t>(points[static_cast<size_t>(slot)]);
    };
    // The load: every staged point once, inside the staging buffer.
    const stream::Load& load = plan.load;
    CHECK(load.outer * load.extent * load.inner == load.rows * load.row && load.run >= 1);
    uint64_t last = load.run - 1 + load.overlap, runs = 1;
    for (const stream::Level& level : load.levels) {
        last += (level.count - 1) * level.stride;
        runs *= level.count;
    }
    CHECK(runs * load.run == load.rows * load.row && last < plan.staging_points);
    CHECK(!plan.bands.empty() && plan.bands.front().begin == 0 && plan.bands.back().end == load.extent);
    for (size_t i = 0; i < plan.bands.size(); ++i) {
        CHECK(plan.bands[i].begin < plan.bands[i].end && (i == 0 || plan.bands[i].begin == plan.bands[i - 1].end));
    }
    // The passes.
    uint32_t last_passes = 0;
    const auto check = [&](const stream::Pass& pass) {
        const MSFFTPassParams& p = pass.params;
        CHECK(pass.groups[0] && pass.groups[1] && pass.groups[2] && pass.threads);
        if (pass.split) {
            // Elements 0 .. H - 1, with gaps, become 0 .. H.
            const uint64_t h = p.half_points, top = h - 1, gap = p.limit_x == UINT32_MAX ? 0 : top / p.limit_x * p.limit;
            Range in = touched(pass, p.in, 1, 0), out = touched(pass, p.out, 1, 0);
            in.high += static_cast<int64_t>(top + gap);
            out.high += static_cast<int64_t>(h);
            CHECK(inside(pass.source, in) && inside(pass.target, out));
            CHECK(uint64_t{pass.groups[0]} * SM_FFT_SPLIT_GROUP >= (h + 1) / 2); // pairs k, H - k; the first group adds H / 2
        } else {
            const uint64_t size = uint64_t{pass.radix[0]} * pass.radix[1] * pass.radix[2] * pass.radix[3];
            // One radix without a split needs no threadgroup memory.
            const bool shares = pass.radix[3] > 1 || pass.flags & SM_FFT_PASS_HALF;
            CHECK(size >= 2 && (!shares || size * pass.a * pass.b <= pass.elements) && pass.elements <= limits.group_elements);
            CHECK(inside(pass.source, touched(pass, p.in, size, p.in_step)));
            const bool half = pass.flags & SM_FFT_PASS_HALF;
            CHECK(!half || p.out_step == 1);
            CHECK(inside(pass.target, touched(pass, p.out, size + (half ? 1 : 0), p.out_step)));
            if (pass.in_kind == SM_FFT_IN_HERMITIAN) CHECK(inside(pass.source, touched(pass, p.mirror, size, 0u - p.in_step)));
        }
        CHECK(pass.last == (pass.target == Slot::result));
        CHECK((pass.out_kind == SM_FFT_OUT_C128) == (pass.last && request.wide));
        last_passes += pass.last;
    };
    for (const stream::Band& band : plan.bands) {
        for (const stream::Pass& pass : band.passes) check(pass);
    }
    for (const stream::Pass& pass : plan.rest) check(pass);
    CHECK(last_passes >= 1);
}

// A product of small primes of about 2^bits.
uint64_t smooth_length(double bits) {
    static const std::vector<uint64_t> primes = {2, 2, 2, 2, 2, 3, 3, 5, 5, 7, 11, 13};
    uint64_t n = 1;
    while (std::log2(static_cast<double>(n)) < bits - 1.0) n *= pick_of(primes);
    return n;
}

// Random digits for an axis: any factors a strided pass can take, or whole rows.
std::vector<uint32_t> random_digits(uint64_t length, bool rows, uint32_t capacity) {
    if (rows && length <= capacity && !stream::radices(static_cast<uint32_t>(length), 4).empty() && pick(2)) return {static_cast<uint32_t>(length)};
    std::vector<uint32_t> digits;
    while (length > 1) {
        std::vector<uint32_t> choices;
        for (uint32_t d = 2; d <= 256 && d <= length; ++d) {
            if (length % d == 0 && !stream::radices(d, 2).empty()) choices.push_back(d);
        }
        if (choices.empty()) return {};
        const uint32_t digit = pick(3) ? choices[choices.size() - 1 - pick(std::min<size_t>(choices.size(), 4))] : pick_of(choices);
        digits.push_back(digit);
        length /= digit;
    }
    return digits;
}

stream::Request random_request(double bits) {
    stream::Request r;
    r.transform = pick_of<Transform>({Transform::c2c, Transform::c2c, Transform::r2c, Transform::c2r});
    r.inverse = r.transform == Transform::c2r || (r.transform == Transform::c2c && pick(2));
    r.wide = pick(2);
    r.last = r.transform != Transform::c2c || pick(4);
    r.packed = r.transform != Transform::c2c || pick(4);
    const uint64_t rank = pick(4);
    double left = bits;
    for (uint64_t i = 0; i < rank; ++i) {
        const double share = (uniform() + 1.0) * 0.5 * left;
        r.outer.push_back(pick(8) ? smooth_length(share) : 1);
        if (pick(2)) r.axes |= 1u << i;
        left -= std::log2(static_cast<double>(r.outer.back()));
    }
    r.n = smooth_length(std::max(left, 1.0));
    if (r.transform != Transform::c2c) r.n = std::max<uint64_t>(2 * r.n, 4);
    return r;
}

stream::Tuning random_tuning(const stream::Request& r, uint32_t capacity) {
    stream::Tuning tuning;
    if (pick(4)) {
        for (size_t i = 0; i < r.outer.size(); ++i)
            tuning.digits.push_back(r.axes >> i & 1u && r.outer[i] > 1 ? random_digits(r.outer[i], false, capacity) : std::vector<uint32_t>{});
        const uint64_t points = r.transform == Transform::c2c ? r.n : r.n / 2;
        tuning.digits.push_back(r.last && points > 1 ? random_digits(points, true, capacity) : std::vector<uint32_t>{});
    }
    tuning.band_digit = static_cast<int32_t>(pick(9)) - 2;
    tuning.bands = pick_of<uint32_t>({0, 2, 4, 8, 16});
    tuning.pad = pick_of<uint32_t>({UINT32_MAX, 0, 1, 2, 7, 64, 129});
    return tuning;
}

void test_geometry() {
    const fft::Limits limits = fft::device_limits();
    int planned = 0, tuned = 0;
    double worst_us = 0;
    for (int i = 0; i < 3000; ++i) {
        const stream::Request request = random_request(i % 3 ? 4.0 + (uniform() + 1.0) * 8.0 : 18.0 + (uniform() + 1.0) * 6.4);
        const auto start = std::chrono::steady_clock::now();
        if (const auto plan = stream::build(request, limits)) {
            worst_us = std::max(worst_us, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
            check_geometry(*plan, request, limits);
            ++planned;
        }
        for (int j = 0; j < 4; ++j) {
            const stream::Tuning tuning = random_tuning(request, static_cast<uint32_t>(limits.group_elements));
            if (const auto plan = stream::build(request, limits, &tuning)) {
                check_geometry(*plan, request, limits);
                ++tuned;
            }
        }
    }
    CHECK(planned > 2000 && tuned > 2000);
    std::printf("geometry: %d plans, %d tuned ones, planning takes %.0f us at most\n", planned, tuned, worst_us);
}

// ---- Transforms ----------------------------------------------------------------
struct Input {
    Tensor tensor;
    uint32_t dtype = 0;
    std::vector<uint8_t> bytes;
    stream::Source source;
};
Input random_input(const stream::Request& r, uint64_t have) {
    Input input;
    std::vector<uint64_t> shape = r.outer;
    shape.push_back(have);
    const bool complex = r.transform != Transform::r2c && r.packed;
    input.tensor = random_tensor(shape, complex);
    input.dtype = complex ? (r.wide ? SM_COMPLEX128 : SM_COMPLEX64) : (r.wide ? SM_FLOAT64 : SM_FLOAT32);
    input.bytes = pack(input.tensor, input.dtype);
    const uint64_t scalars = complex ? 2 : 1, need = r.transform == Transform::c2r ? r.n / 2 + 1 : r.n;
    input.source.data = input.bytes.data();
    input.source.wide = r.wide;
    input.source.complex_points = r.packed;
    input.source.have = have * scalars;
    input.source.used = std::min(have, need) * scalars;
    return input;
}

Tensor run_program(const stream::Program& program, const stream::Request& r, const Input& input, double scale) {
    const BufferPtr result = stream::run(context, program, input.source, scale, 1e-30, 1e30);
    const ReadView view = read(result.get(), context);
    Tensor got;
    got.shape = r.outer;
    got.shape.push_back(r.transform == Transform::r2c ? r.n / 2 + 1 : r.n);
    got.data.resize(got.size());
    const bool real = r.transform == Transform::c2r;
    const size_t scalars = got.data.size() * (real ? 1 : 2);
    CHECK(view.size == scalars * (r.wide ? 8 : 4));
    const auto value = [&](size_t i) {
        return r.wide ? reinterpret_cast<const double*>(view.data)[i] : static_cast<double>(reinterpret_cast<const float*>(view.data)[i]);
    };
    for (size_t i = 0; i < got.data.size(); ++i) got.data[i] = real ? Complex(value(i), 0.0) : Complex(value(2 * i), value(2 * i + 1));
    return got;
}

Tensor expected_of(const stream::Request& r, const Input& input, double scale) {
    std::vector<uint32_t> axes;
    for (uint32_t i = 0; i < r.outer.size(); ++i) {
        if (r.axes >> i & 1u) axes.push_back(i);
    }
    if (r.last) axes.push_back(static_cast<uint32_t>(r.outer.size()));
    const uint32_t kind = r.transform == Transform::r2c ? SM_FFT_R2C : r.transform == Transform::c2r ? SM_FFT_C2R : r.inverse ? SM_FFT_INVERSE : SM_FFT_FORWARD;
    Tensor expected = reference(input.tensor, kind, r.inverse ? SM_FFT_NORM_FORWARD : SM_FFT_NORM_BACKWARD, axes, r.last ? r.n : 0);
    for (Complex& value : expected.data) value *= scale;
    return expected;
}

// Every split of the axes, every banded digit, any number of bands and any
// padding give the transform.
void test_tunings() {
    const fft::Limits limits = fft::device_limits();
    int ran = 0;
    double worst = 0;
    const int wanted = validated ? 60 : 400;
    for (int i = 0; ran < wanted; ++i) {
        CHECK(i < 20 * wanted);
        const stream::Request request = random_request(3.0 + (uniform() + 1.0) * 5.0);
        const stream::Tuning tuning = random_tuning(request, static_cast<uint32_t>(limits.group_elements));
        const auto program = stream::program(request, limits, &tuning);
        if (!program) continue;
        const uint64_t need = request.transform == Transform::c2r ? request.n / 2 + 1 : request.n;
        const uint64_t have = !request.last || pick(3) ? need : 1 + pick(need + need / 2);
        const Input input = random_input(request, have);
        const double scale = pick(2) ? 1.0 : 0.3;
        const Tensor got = run_program(*program, request, input, scale), expected = expected_of(request, input, scale);
        const double error = relative_error(got, expected);
        if (!(error < 1e-6)) {
            std::fprintf(stderr, "%s of %llu points a row, %s, pad %u: relative error %.2e\n", text(request).c_str(),
                         static_cast<unsigned long long>(have), stream::plan_of(*program)->description.c_str(), tuning.pad, error);
            std::abort();
        }
        worst = std::max(worst, error);
        ++ran;
    }
    std::printf("tunings: %d programs, worst relative error %.2e\n", ran, worst);
}

// Whole rows in and out of padded, banded layouts at the sizes where the
// planner itself pads.
void test_long_batches() {
    const fft::Limits limits = fft::device_limits();
    for (const Transform transform : {Transform::c2c, Transform::r2c, Transform::c2r}) {
        for (const auto& [outer, n] : std::map<std::vector<uint64_t>, uint64_t>{{{2}, 1 << 20}, {{3}, 3 << 18}, {{256}, 4096}, {{128, 3}, 2048}}) {
            stream::Request request;
            request.transform = transform;
            request.inverse = transform == Transform::c2r;
            request.outer = outer;
            request.axes = outer.size() == 1 && outer[0] > 100;
            request.last = true;
            request.n = n;
            const auto program = stream::program(request, limits);
            CHECK(program != nullptr);
            const Input input = random_input(request, transform == Transform::c2r ? n / 2 + 1 : n);
            const double error = relative_error(run_program(*program, request, input, 1.0), expected_of(request, input, 1.0));
            if (!(error < 1e-6)) {
                std::fprintf(stderr, "%s, %s: relative error %.2e\n", text(request).c_str(), stream::plan_of(*program)->description.c_str(), error);
                std::abort();
            }
        }
    }
}

// ---- The handshake --------------------------------------------------------------
// A transform whose input arrives in bands, however small it is.
stream::Request banded_request(bool wide) {
    stream::Request request;
    request.outer = {64};
    request.axes = 1;
    request.last = true;
    request.wide = wide;
    request.n = 4096;
    return request;
}
std::shared_ptr<const stream::Program> banded_program(const stream::Request& request) {
    stream::Tuning tuning;
    tuning.band_digit = 0;
    tuning.bands = 4;
    const auto program = stream::program(request, fft::device_limits(), &tuning);
    CHECK(program && stream::plan_of(*program)->bands.size() == 4);
    return program;
}

void test_rendezvous() {
    if (!gpu::rendezvous_available()) { // opt-in: ctest runs this once more with it
        const char* const sync = std::getenv("SCIMETAL_GPU_SYNC");
        CHECK(validated || !sync || std::strcmp(sync, "gate") != 0);
        return;
    }
    const auto start = std::chrono::steady_clock::now();
    { // opened in any order, also before the commit
        gpu::Batch batch(context);
        gpu::Rendezvous meeting(context, batch, 3);
        for (uint32_t i = 0; i < 3; ++i) meeting.encode_gate(i);
        meeting.encode_done();
        meeting.open(2);
        batch.commit();
        meeting.open(0);
        meeting.open(1);
        CHECK(meeting.finish());
    }
    { // left by an exception: the destructor opens the gates and waits
        gpu::Batch batch(context);
        gpu::Rendezvous meeting(context, batch, 2);
        meeting.encode_gate(0);
        meeting.encode_gate(1);
        meeting.encode_done();
        batch.commit();
    }
    { // never committed
        gpu::Batch batch(context);
        gpu::Rendezvous meeting(context, batch, 1);
        meeting.encode_gate(0);
    }
    { // never opened: the GPU gives up, once for all gates
        gpu::Batch batch(context);
        gpu::Rendezvous meeting(context, batch, 8);
        for (uint32_t i = 0; i < 8; ++i) meeting.encode_gate(i);
        meeting.encode_done();
        batch.commit();
        CHECK(!meeting.finish());
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("handshake: %.2f s, most of them for a gate that expired\n", seconds);
    CHECK(seconds < 5.0);

    // Gates that expire at once: the engine runs the transform again without them.
    const stream::Request request = banded_request(false);
    const auto program = banded_program(request);
    const Input input = random_input(request, request.n);
    const Tensor expected = expected_of(request, input, 1.0);
    const uint32_t spins = gpu::rendezvous_patience(1);
    for (int i = 0; i < 5; ++i) CHECK(relative_error(run_program(*program, request, input, 1.0), expected) < 1e-6);
    CHECK(gpu::rendezvous_patience(spins) == 1);
    CHECK(relative_error(run_program(*program, request, input, 1.0), expected) < 1e-6);
}

// A range check that fails while the GPU is already at work declines the call
// and leaves nothing behind.
void test_declines() {
    const stream::Request request = banded_request(true);
    const auto program = banded_program(request);
    const Input good = random_input(request, request.n);
    const Tensor expected = expected_of(request, good, 1.0);
    for (const double bad : {1e300, 1e31, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
        Input input = good;
        for (const size_t at : {size_t{0}, input.bytes.size() / 8 - 1, input.bytes.size() / 16 + 3}) {
            input.bytes = good.bytes;
            input.source.data = input.bytes.data();
            std::memcpy(input.bytes.data() + 8 * at, &bad, 8);
            bool declined = false;
            try {
                (void)stream::run(context, *program, input.source, 1.0, 1e-30, 1e30);
            } catch (const Error& error) {
                declined = error.status == SM_ENOTSUP;
            }
            CHECK(declined);
        }
        CHECK(relative_error(run_program(*program, request, good, 1.0), expected) < 1e-6);
    }
}

// Several threads at once: every call has its own command buffer and gates.
void test_threads() {
    struct Job {
        stream::Request request;
        Input input;
        std::shared_ptr<const stream::Program> program;
        std::vector<uint8_t> bytes;
    };
    std::vector<Job> jobs;
    for (const uint64_t n : {uint64_t{1000}, uint64_t{4096}, uint64_t{65536}, uint64_t{3 << 17}}) {
        for (const bool wide : {false, true}) {
            Job job;
            job.request.outer = {n > 5000 ? uint64_t{2} : uint64_t{96}};
            job.request.axes = n > 5000 ? 0 : 1;
            job.request.last = true;
            job.request.wide = wide;
            job.request.n = n;
            job.input = random_input(job.request, n);
            job.program = stream::program(job.request, fft::device_limits());
            CHECK(job.program != nullptr);
            jobs.push_back(std::move(job));
        }
    }
    const auto run = [](Job& job) {
        job.input.source.data = job.input.bytes.data();
        const BufferPtr result = stream::run(context, *job.program, job.input.source, 1.0, 1e-30, 1e30);
        const ReadView view = read(result.get(), context);
        const auto* data = static_cast<const uint8_t*>(static_cast<const void*>(view.data));
        return std::vector<uint8_t>(data, data + view.size);
    };
    for (Job& job : jobs) job.bytes = run(job);
    std::vector<std::thread> threads;
    std::atomic<int> wrong{0};
    for (size_t t = 0; t < 6; ++t) {
        threads.emplace_back([&, t] {
            for (int round = 0; round < (validated ? 1 : 12); ++round) {
                Job& job = jobs[(t + static_cast<size_t>(round) * 5) % jobs.size()];
                Job own = job;
                if (run(own) != job.bytes) ++wrong;
            }
        });
    }
    for (std::thread& thread : threads) thread.join();
    CHECK(wrong == 0); // and the same plan always gives the same bits
}
} // namespace

int main() {
    const char* validation = std::getenv("MTL_SHADER_VALIDATION");
    validated = validation && *validation && std::strcmp(validation, "0") != 0;
    sm_context_options options{};
    options.struct_size = sizeof(options);
    options.abi_version = SM_RUNTIME_ABI_VERSION;
    options.storage_kind = SM_BUFFER_METAL;
    options.flags = SM_CONTEXT_POISON_UNWRITTEN; // output a pass failed to write would not match the reference
    options.memory_limit_bytes = uint64_t{8} << 30;
    CHECK(sm_context_create(&options, &context) == SM_OK);

    test_geometry();
    test_tunings();
    if (!validated) test_long_batches();
    test_rendezvous();
    test_declines();
    test_threads();

    sm_memory_info memory{};
    memory.struct_size = sizeof(memory);
    memory.abi_version = SM_RUNTIME_ABI_VERSION;
    CHECK(sm_context_memory_info(context, &memory) == SM_OK);
    CHECK(memory.owned_bytes == 0 && memory.allocation_count == 0); // every buffer went back to the cache
    sm_context_release(context);
    std::puts("fft stream ok");
    return 0;
}
