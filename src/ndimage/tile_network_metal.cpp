// Writes the Metal kernel of a selection network: see tile_network_metal.hpp.
#include "tile_network_metal.hpp"

#include <cstdint>
#include <utility>
#include <vector>

namespace sm::detail::ndimage::tiles {
namespace {

constexpr char prelude[] = R"(#include <metal_stdlib>
using namespace metal;
struct Params {
    uint dims[3];
    uint tiles[3];
    int first[3];
    int last[3];
    int row;
    int plane;
    int base;
    uint negative_zero;
};
// Signed integers in the order of the numbers, -0 (as -1) just below +0 and any NaN last; and back.
static inline int key(int bits) {
    return select(bits ^ ((bits >> 31) & 0x7FFFFFFF), 0x7FC00000, (as_type<uint>(bits) << 1) > 0xFF000000u);
}
static inline uint bits(int v) { return as_type<uint>(v ^ ((v >> 31) & 0x7FFFFFFF)); }
static inline uint2 bits2(int2 v) { return as_type<uint2>(v ^ ((v >> 31) & 0x7FFFFFFF)); }
static inline uint4 bits4(int4 v) { return as_type<uint4>(v ^ ((v >> 31) & 0x7FFFFFFF)); }
// 64-bit unsigned order-preserving keys for non-NaN float64 (-0 just below +0); and back.
static inline ulong key64(ulong b) {
    return select(b | 0x8000000000000000ul, ~b, (b >> 63) != 0ul);
}
static inline uint key64_hi(uint hi) {
    return select(hi | 0x80000000u, ~hi, (hi >> 31) != 0u);
}
static inline uint bits64_hi(uint h) {
    return select(~h, h & 0x7FFFFFFFu, (h >> 31) != 0u);
}
static inline ulong bits64(ulong k) {
    return select(~k, k & 0x7FFFFFFFFFFFFFFFul, (k >> 63) != 0ul);
}
// The float64 with the value of a float32, as (low, high) words.
static inline uint2 widen_special(uint b) {
    const uint sign = b & 0x80000000u, e = (b >> 23) & 0xFFu;
    uint m = b & 0x007FFFFFu;
    if (e == 0xFFu) return uint2(m << 29, sign | 0x7FF00000u | (m != 0u ? 0x00080000u : 0u) | (m >> 3));
    const uint s = clz(m) - 8u;
    m = (m << s) & 0x007FFFFFu;
    return uint2(m << 29, sign | ((897u - s) << 20) | (m >> 3));
}
static inline uint4 widen2(uint2 b) {
    const uint2 a = b & 0x7FFFFFFFu, low = b << 29;
    const uint2 high = (b & 0x80000000u) | select((a >> 3) + 0x38000000u, uint2(0u), a == 0u);
    uint4 out = uint4(low.x, high.x, low.y, high.y);
    const bool2 special = a - 0x00800000u >= 0x7F000000u && a != 0u; // subnormal or not finite
    if (any(special)) {
        if (special.x) out.xy = widen_special(b.x);
        if (special.y) out.zw = widen_special(b.y);
    }
    return out;
}
)";

struct Text {
    std::string out;
    Text& operator<<(const char* text) { out += text; return *this; }
    Text& operator<<(const std::string& text) { out += text; return *this; }
    Text& operator<<(uint32_t number) { out += std::to_string(number); return *this; }
};

const char* source_type(Value value) {
    switch (value) {
    case Value::Int8: return "char";
    case Value::UInt8: return "uchar";
    case Value::Int16: return "short";
    case Value::UInt16: return "ushort";
    case Value::Float64: return "ulong";
    case Value::Float32: break;
    }
    return "int";
}
const char* register_type(Value value) { // 8-bit values run faster as 16-bit ones
    switch (value) {
    case Value::Int8:
    case Value::Int16: return "short";
    case Value::UInt8:
    case Value::UInt16: return "ushort";
    case Value::Float64: return "ulong";
    case Value::Float32: break;
    }
    return "int";
}

struct FusedOp {
    enum Kind : uint8_t { Load, Min2, Max2, Min3, Max3, Med3 } kind = Load;
    uint16_t a = 0, b = 0, c = 0;
};

// Two-pass peephole fusion of 2-op min/max DAGs into Apple AGX hardware min3/max3/median3
// plus dead-code elimination. Pass 1 matches 3-sort min3/max3/median3 against the immutable
// original DAG (so associative min3/max3 folds never disrupt downstream median3 patterns);
// Pass 2 folds associative min(min(x,y),z) / max(max(x,y),z) when the child node dies.
std::vector<FusedOp> fuse_steps(const Program& program, std::vector<uint8_t>& alive) {
    const size_t n = program.steps.size();
    const auto& steps = program.steps;
    std::vector<FusedOp> ops(n);
    const auto same_pair = [](uint16_t x0, uint16_t y0, uint16_t x1, uint16_t y1) {
        return (x0 == x1 && y0 == y1) || (x0 == y1 && y0 == x1);
    };
    for (size_t i = 0; i < n; ++i) {
        const Step& s = steps[i];
        if (s.kind == Step::Load) {
            ops[i] = {FusedOp::Load, s.a, 0, 0};
            continue;
        }
        const uint16_t a = s.a, b = s.b;
        const Step& sa = steps[a];
        const Step& sb = steps[b];
        if (s.kind == Step::Max) {
            // Form A median3: max(min(x,y), min(max(x,y), z))
            auto match_med3 = [&](const Step& p, const Step& q) -> bool {
                if (p.kind != Step::Min || q.kind != Step::Min) return false;
                if (steps[q.a].kind == Step::Max && same_pair(p.a, p.b, steps[q.a].a, steps[q.a].b)) {
                    ops[i] = {FusedOp::Med3, p.a, p.b, q.b};
                    return true;
                }
                if (steps[q.b].kind == Step::Max && same_pair(p.a, p.b, steps[q.b].a, steps[q.b].b)) {
                    ops[i] = {FusedOp::Med3, p.a, p.b, q.a};
                    return true;
                }
                return false;
            };
            // Dual 3-sort max3: max(max(x,y), max(min(x,y), z)) == max3(x, y, z)
            auto match_sort3_max = [&](const Step& p, const Step& q) -> bool {
                if (p.kind != Step::Max || q.kind != Step::Max) return false;
                if (steps[q.a].kind == Step::Min && same_pair(p.a, p.b, steps[q.a].a, steps[q.a].b)) {
                    ops[i] = {FusedOp::Max3, p.a, p.b, q.b};
                    return true;
                }
                if (steps[q.b].kind == Step::Min && same_pair(p.a, p.b, steps[q.b].a, steps[q.b].b)) {
                    ops[i] = {FusedOp::Max3, p.a, p.b, q.a};
                    return true;
                }
                return false;
            };
            if (match_med3(sa, sb) || match_med3(sb, sa)) continue;
            if (match_sort3_max(sa, sb) || match_sort3_max(sb, sa)) continue;
            ops[i] = {FusedOp::Max2, a, b, 0};
        } else {
            // Form B median3: min(max(x,y), max(min(x,y), z))
            auto match_med3 = [&](const Step& p, const Step& q) -> bool {
                if (p.kind != Step::Max || q.kind != Step::Max) return false;
                if (steps[q.a].kind == Step::Min && same_pair(p.a, p.b, steps[q.a].a, steps[q.a].b)) {
                    ops[i] = {FusedOp::Med3, p.a, p.b, q.b};
                    return true;
                }
                if (steps[q.b].kind == Step::Min && same_pair(p.a, p.b, steps[q.b].a, steps[q.b].b)) {
                    ops[i] = {FusedOp::Med3, p.a, p.b, q.a};
                    return true;
                }
                return false;
            };
            // 3-sort min3: min(min(x,y), min(max(x,y), z)) == min3(x, y, z)
            auto match_sort3_min = [&](const Step& p, const Step& q) -> bool {
                if (p.kind != Step::Min || q.kind != Step::Min) return false;
                if (steps[q.a].kind == Step::Max && same_pair(p.a, p.b, steps[q.a].a, steps[q.a].b)) {
                    ops[i] = {FusedOp::Min3, p.a, p.b, q.b};
                    return true;
                }
                if (steps[q.b].kind == Step::Max && same_pair(p.a, p.b, steps[q.b].a, steps[q.b].b)) {
                    ops[i] = {FusedOp::Min3, p.a, p.b, q.a};
                    return true;
                }
                return false;
            };
            if (match_med3(sa, sb) || match_med3(sb, sa)) continue;
            if (match_sort3_min(sa, sb) || match_sort3_min(sb, sa)) continue;
            ops[i] = {FusedOp::Min2, a, b, 0};
        }
    }
    auto mark_alive = [&]() {
        alive.assign(n, 0);
        for (uint16_t out : program.outputs) alive[out] = 1;
        for (size_t i = n; i-- > 0;) {
            if (!alive[i]) continue;
            const FusedOp& op = ops[i];
            if (op.kind == FusedOp::Load) continue;
            alive[op.a] = 1;
            alive[op.b] = 1;
            if (op.kind == FusedOp::Min3 || op.kind == FusedOp::Max3 || op.kind == FusedOp::Med3) alive[op.c] = 1;
        }
    };
    mark_alive();
    // Pass 2: Associative min(min(x,y), z) -> min3(x,y,z) and max(max(x,y), z) -> max3(x,y,z)
    // whenever every live consumer of the child Min2/Max2 is a same-kind Min2/Max2.
    std::vector<uint8_t> foldable(n, 1);
    for (uint16_t out : program.outputs) foldable[out] = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!alive[i]) continue;
        const FusedOp& op = ops[i];
        if (op.kind == FusedOp::Load) continue;
        if (op.kind == FusedOp::Min2) {
            if (ops[op.a].kind != FusedOp::Min2) foldable[op.a] = 0;
            if (ops[op.b].kind != FusedOp::Min2) foldable[op.b] = 0;
        } else if (op.kind == FusedOp::Max2) {
            if (ops[op.a].kind != FusedOp::Max2) foldable[op.a] = 0;
            if (ops[op.b].kind != FusedOp::Max2) foldable[op.b] = 0;
        } else {
            foldable[op.a] = 0;
            foldable[op.b] = 0;
            if (op.kind == FusedOp::Min3 || op.kind == FusedOp::Max3 || op.kind == FusedOp::Med3) foldable[op.c] = 0;
        }
    }
    for (size_t i = 0; i < n; ++i) {
        if (!alive[i]) continue;
        FusedOp& op = ops[i];
        if (op.kind == FusedOp::Max2) {
            if (ops[op.a].kind == FusedOp::Max2 && foldable[op.a]) {
                op = {FusedOp::Max3, ops[op.a].a, ops[op.a].b, op.b};
            } else if (ops[op.b].kind == FusedOp::Max2 && foldable[op.b]) {
                op = {FusedOp::Max3, ops[op.b].a, ops[op.b].b, op.a};
            }
        } else if (op.kind == FusedOp::Min2) {
            if (ops[op.a].kind == FusedOp::Min2 && foldable[op.a]) {
                op = {FusedOp::Min3, ops[op.a].a, ops[op.a].b, op.b};
            } else if (ops[op.b].kind == FusedOp::Min2 && foldable[op.b]) {
                op = {FusedOp::Min3, ops[op.b].a, ops[op.b].b, op.a};
            }
        }
    }
    mark_alive();
    return ops;
}

std::vector<FusedOp> plain_steps(const Program& program, std::vector<uint8_t>& alive) {
    const size_t n = program.steps.size();
    std::vector<FusedOp> ops(n);
    for (size_t i = 0; i < n; ++i) {
        const Step& s = program.steps[i];
        if (s.kind == Step::Load) ops[i] = {FusedOp::Load, s.a, 0, 0};
        else if (s.kind == Step::Min) ops[i] = {FusedOp::Min2, s.a, s.b, 0};
        else ops[i] = {FusedOp::Max2, s.a, s.b, 0};
    }
    alive.assign(n, 0);
    for (uint16_t out : program.outputs) alive[out] = 1;
    for (size_t i = n; i-- > 0;) {
        if (!alive[i] || ops[i].kind == FusedOp::Load) continue;
        alive[ops[i].a] = 1;
        alive[ops[i].b] = 1;
    }
    return ops;
}

void write_steps(Text& text, const Program& program, const std::vector<FusedOp>& ops,
                 const std::vector<uint8_t>& alive, const char* reg_type, const char* key_fn, bool key64_high = false) {
    const uint32_t row = program.box[2], plane = program.box[1] * row;
    for (uint32_t i = 0; i < ops.size(); ++i) {
        if (!alive[i]) continue;
        const FusedOp& op = ops[i];
        text << "    const " << reg_type << " v" << i << " = ";
        if (op.kind == FusedOp::Load) {
            const uint32_t z = op.a / plane, y = op.a % plane / row, x = op.a % row;
            if (key64_high) text << "key64_hi(uint(q[";
            else if (key_fn) text << key_fn << "(q[";
            else text << "q[";
            if (z) text << z << " * p.plane + ";
            if (y) text << y << " * p.row + ";
            text << x << (key64_high ? "] >> 32));\n" : key_fn ? "]);\n" : "];\n");
        } else if (op.kind == FusedOp::Min2) {
            text << "min(v" << op.a << ", v" << op.b << ");\n";
        } else if (op.kind == FusedOp::Max2) {
            text << "max(v" << op.a << ", v" << op.b << ");\n";
        } else if (op.kind == FusedOp::Min3) {
            text << "min3(v" << op.a << ", v" << op.b << ", v" << op.c << ");\n";
        } else if (op.kind == FusedOp::Max3) {
            text << "max3(v" << op.a << ", v" << op.b << ", v" << op.c << ");\n";
        } else {
            text << "median3(v" << op.a << ", v" << op.b << ", v" << op.c << ");\n";
        }
    }
}

// `count` outputs side by side, from step list `values`, stored at o + x.
void write_store(Text& text, const std::string& values, uint32_t count, uint32_t x, Value value, Store store, bool native_float) {
    const std::string suffix = count == 1 ? "" : std::to_string(count);
    const std::string packed = count == 1 ? "device " : "device packed_";
    if (value != Value::Float32) {
        const std::string type = source_type(value) + suffix;
        text << "        *(" << packed << type << "*)(o + " << x << ") = " << type << "(" << values << ");\n";
        return;
    }
    if (native_float) {
        text << "        const float" << suffix << " f" << x << " = float" << suffix << "(" << values << ");\n";
        const std::string raw = "as_type<uint" + suffix + ">(f" + std::to_string(x) + ")";
        if (store == Store::Float64) {
            for (uint32_t i = 0; i < count; i += 2) {
                const char* part = count == 4 ? (i ? ".zw" : ".xy") : "";
                if (count == 1) text << "        *(device packed_uint2*)(o + " << x << ") = widen2(uint2(" << raw << ")).xy;\n";
                else text << "        *(device packed_uint4*)(o + " << x + i << ") = widen2(" << raw << part << ");\n";
            }
        } else {
            const std::string type = (store == Store::Int32 ? "int" : "uint") + suffix;
            text << "        *(" << packed << type << "*)(o + " << x << ") = ";
            if (store == Store::Float32) text << raw << ";\n";
            else text << type << "(f" << x << ");\n";
        }
        return;
    }
    text << "        const int" << suffix << " k" << x << " = int" << suffix << "(" << values << ");\n";
    const std::string raw = "bits" + suffix + "(k" + std::to_string(x) + ")";
    if (store == Store::Float64) {
        for (uint32_t i = 0; i < count; i += 2) {
            const char* part = count == 4 ? (i ? ".zw" : ".xy") : "";
            if (count == 1) text << "        *(device packed_uint2*)(o + " << x << ") = widen2(uint2(" << raw << ")).xy;\n";
            else text << "        *(device packed_uint4*)(o + " << x + i << ") = widen2(" << raw << part << ");\n";
        }
    } else {
        const std::string type = (store == Store::Int32 ? "int" : "uint") + suffix;
        text << "        *(" << packed << type << "*)(o + " << x << ") = ";
        if (store == Store::Float32) text << raw << ";\n";
        else text << type << "(as_type<float" << suffix << ">(" << raw << "));\n";
    }
    if (count == 1) text << "        zero |= as_type<uint>(k" << x << ") + 1u < 2u;\n";
    else text << "        zero |= any(as_type<uint" << suffix << ">(k" << x << ") + 1u < 2u);\n";
}

void write_kernel_f64_twophase(Text& text, const Program& program, const std::vector<FusedOp>& ops,
                               const std::vector<uint8_t>& alive, const Window& window) {
    const auto& tile = program.tile;
    const auto& ext = window.extent;
    const bool full_box = window.taps.size() == static_cast<size_t>(ext[0]) * ext[1] * ext[2];

    // Kernel 1 (`filter`): pure 32-bit uint selection network on precomputed src_hi (identical speed to f32!).
    text << "kernel void filter(constant Params& p [[buffer(0)]], device const uint* src_hi [[buffer(1)]],\n"
         << "                   device uint* hi_dst [[buffer(2)]], device atomic_uint* mixed [[buffer(3)]],\n"
         << "                   uint3 g [[thread_position_in_grid]]) {\n"
         << "    (void)mixed;\n"
         << "    if (g.x >= p.tiles[2] || g.y >= p.tiles[1] || g.z >= p.tiles[0]) return;\n";
    const char* names[3] = {"z", "y", "x"};
    for (uint32_t d = 0; d < 3; ++d)
        text << "    const int " << names[d] << " = min(p.first[" << d << "] + int(g." << names[d] << ") * " << tile[d]
             << ", p.last[" << d << "]);\n";
    text << "    const int W = int(p.dims[2]), S = W * int(p.dims[1]);\n"
         << "    device const uint* q = src_hi + p.base + z * p.plane + y * p.row + x;\n"
         << "    device uint* out = hi_dst + z * S + y * W + x;\n";
    write_steps(text, program, ops, alive, "uint", nullptr, /*key64_high=*/false);
    uint32_t output = 0;
    for (uint32_t oz = 0; oz < tile[0]; ++oz)
        for (uint32_t oy = 0; oy < tile[1]; ++oy) {
            text << "    {\n        device uint* o = out + " << oz << " * S + " << oy << " * W;\n";
            for (uint32_t ox = 0; ox < tile[2];) {
                const uint32_t left = tile[2] - ox, count = left >= 4 ? 4 : left >= 2 ? 2 : 1;
                const std::string suffix = count == 1 ? "" : std::to_string(count);
                const std::string packed = count == 1 ? "device uint" : "device packed_uint" + suffix;
                text << "        *(" << packed << "*)(o + " << ox << ") = uint" << suffix << "(";
                for (uint32_t i = 0; i < count; ++i)
                    text << (i ? ", v" : "v") << program.outputs[output++];
                text << ");\n";
                ox += count;
            }
            text << "    }\n";
        }
    text << "}\n";

    // Kernel 2 (`recover`): TG-cached precomputed src_hi + 32-bit src_lo lookup (128 MiB SoA total, 1 u32 load/pixel!).
    const bool use_tg_2d = ext[0] == 1 && ext[1] <= 9 && ext[2] <= 9;
    const bool use_tg_3d = !use_tg_2d && ext[0] <= 5 && ext[1] <= 5 && ext[2] <= 5;
    if (!full_box) {
        text << "constant short3 f64_taps[" << static_cast<uint32_t>(window.taps.size()) << "] = {";
        for (size_t i = 0; i < window.taps.size(); ++i)
            text << (i ? "," : "") << "short3(" << window.taps[i][0] << "," << window.taps[i][1] << "," << window.taps[i][2] << ")";
        text << "};\n";
    }
    if (use_tg_2d || use_tg_3d) {
        const uint32_t tx = use_tg_2d ? 32u : 8u;
        const uint32_t ty = 8u;
        const uint32_t tz = use_tg_2d ? 1u : 4u;
        const uint32_t tg_w = tx + ext[2] - 1u;
        const uint32_t tg_h = ty + ext[1] - 1u;
        const uint32_t tg_d = tz + ext[0] - 1u;
        const uint32_t tg_plane = tg_h * tg_w;
        const uint32_t tg_total = tg_d * tg_plane;
        const uint32_t tg_threads = tx * ty * tz;
        text << "kernel void recover(constant Params& p [[buffer(0)]], device const uint* src_lo [[buffer(1)]],\n"
             << "                    device const uint* src_hi [[buffer(2)]], device const uint* hi_src [[buffer(3)]],\n"
             << "                    device ulong* dst [[buffer(4)]], device atomic_uint* mixed [[buffer(5)]],\n"
             << "                    uint3 group [[threadgroup_position_in_grid]], uint3 lid [[thread_position_in_threadgroup]],\n"
             << "                    uint tid [[thread_index_in_threadgroup]]) {\n"
             << "    threadgroup uint tgh[" << tg_total << "];\n"
             << "    const int ez = min(p.first[0] + int(p.tiles[0]) * " << tile[0] << ", p.last[0] + " << tile[0] << ");\n"
             << "    const int ey = min(p.first[1] + int(p.tiles[1]) * " << tile[1] << ", p.last[1] + " << tile[1] << ");\n"
             << "    const int ex = min(p.first[2] + int(p.tiles[2]) * " << tile[2] << ", p.last[2] + " << tile[2] << ");\n"
             << "    const int gz0 = p.first[0] + int(group.z) * " << tz << ";\n"
             << "    const int gy0 = p.first[1] + int(group.y) * " << ty << ";\n"
             << "    const int gx0 = p.first[2] + int(group.x) * " << tx << ";\n"
             << "    const int lim_z = ez + " << (ext[0] - 1u) << ", lim_y = ey + " << (ext[1] - 1u)
             << ", lim_x = ex + " << (ext[2] - 1u) << ";\n"
             << "    for (uint idx = tid; idx < " << tg_total << "u; idx += " << tg_threads << "u) {\n"
             << "        const int lz = int(idx / " << tg_plane << "u);\n"
             << "        const uint rem = idx % " << tg_plane << "u;\n"
             << "        const int ly = int(rem / " << tg_w << "u), lx = int(rem % " << tg_w << "u);\n"
             << "        const int sz = gz0 + lz, sy = gy0 + ly, sx = gx0 + lx;\n"
             << "        uint hv = 0u;\n"
             << "        if (sz < lim_z && sy < lim_y && sx < lim_x)\n"
             << "            hv = src_hi[p.base + sz * p.plane + sy * p.row + sx];\n"
             << "        tgh[idx] = hv;\n"
             << "    }\n"
             << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
             << "    const int z = gz0 + int(lid.z), y = gy0 + int(lid.y), x = gx0 + int(lid.x);\n"
             << "    if (z >= ez || y >= ey || x >= ex) return;\n"
             << "    const int W = int(p.dims[2]), S = W * int(p.dims[1]);\n"
             << "    const int oidx = z * S + y * W + x;\n"
             << "    const uint h_star = hi_src[oidx];\n"
             << "    const uint tbase = lid.z * " << tg_plane << "u + lid.y * " << tg_w << "u + lid.x;\n"
             << "    uint hit_cnt = 0u, hit_idx = 0u;\n";
        if (full_box) {
            text << "    uint k_i = 0u;\n"
                 << "    for (uint bz = 0u; bz < " << ext[0] << "u; ++bz)\n"
                 << "        for (uint by = 0u; by < " << ext[1] << "u; ++by)\n"
                 << "            for (uint bx = 0u; bx < " << ext[2] << "u; ++bx, ++k_i) {\n"
                 << "                const bool eq = tgh[tbase + bz * " << tg_plane << "u + by * " << tg_w << "u + bx] == h_star;\n"
                 << "                hit_cnt += uint(eq);\n"
                 << "                hit_idx = select(hit_idx, k_i, eq);\n"
                 << "            }\n";
        } else {
            text << "    for (uint t = 0u; t < " << static_cast<uint32_t>(window.taps.size()) << "u; ++t) {\n"
                 << "        const short3 c = f64_taps[t];\n"
                 << "        const bool eq = tgh[tbase + uint(c.x) * " << tg_plane << "u + uint(c.y) * " << tg_w
                 << "u + uint(c.z)] == h_star;\n"
                 << "        hit_cnt += uint(eq);\n"
                 << "        hit_idx = select(hit_idx, t, eq);\n"
                 << "    }\n";
        }
        text << "    device const uint* qlo = src_lo + p.base + z * p.plane + y * p.row + x;\n"
             << "    uint lo;\n"
             << "    if (hit_cnt == 1u) {\n";
        if (full_box) {
            const uint32_t ep = ext[1] * ext[2];
            text << "        const int hbz = int(hit_idx / " << ep << "u);\n"
                 << "        const uint hrem = hit_idx % " << ep << "u;\n"
                 << "        const int hby = int(hrem / " << ext[2] << "u), hbx = int(hrem % " << ext[2] << "u);\n"
                 << "        lo = qlo[hbz * p.plane + hby * p.row + hbx];\n";
        } else {
            text << "        const short3 hc = f64_taps[hit_idx];\n"
                 << "        lo = qlo[int(hc.x) * p.plane + int(hc.y) * p.row + int(hc.z)];\n";
        }
        text << "    } else {\n"
             << "        lo = 0u; uint iv = 0u;\n";
        if (full_box) {
            text << "        for (uint bz = 0u; bz < " << ext[0] << "u; ++bz)\n"
                 << "            for (uint by = 0u; by < " << ext[1] << "u; ++by)\n"
                 << "                for (uint bx = 0u; bx < " << ext[2] << "u; ++bx) {\n"
                 << "                    if (tgh[tbase + bz * " << tg_plane << "u + by * " << tg_w << "u + bx] == h_star) {\n"
                 << "                        const uint l = qlo[int(bz) * p.plane + int(by) * p.row + int(bx)];\n"
                 << "                        lo |= l; iv |= ~l;\n"
                 << "                    }\n"
                 << "                }\n";
        } else {
            text << "        for (uint t = 0u; t < " << static_cast<uint32_t>(window.taps.size()) << "u; ++t) {\n"
                 << "            const short3 c = f64_taps[t];\n"
                 << "            if (tgh[tbase + uint(c.x) * " << tg_plane << "u + uint(c.y) * " << tg_w
                 << "u + uint(c.z)] == h_star) {\n"
                 << "                const uint l = qlo[int(c.x) * p.plane + int(c.y) * p.row + int(c.z)];\n"
                 << "                lo |= l; iv |= ~l;\n"
                 << "            }\n"
                 << "        }\n";
        }
        text << "        if (lo != ~iv) {\n"
             << "            const uint slot = atomic_fetch_add_explicit(mixed, 1u, memory_order_relaxed);\n"
             << "            if (slot < 4096u) {\n"
             << "                device uint* rec = (device uint*)mixed + 1u + slot * 3u;\n"
             << "                rec[0] = uint(z); rec[1] = uint(y); rec[2] = uint(x);\n"
             << "            }\n"
             << "        }\n"
             << "    }\n"
             << "    const uint hi = bits64_hi(h_star);\n"
             << "    dst[oidx] = ulong(lo) | (ulong(hi) << 32);\n"
             << "    if (p.negative_zero != 0u && ((hi & 0x7FFFFFFFu) | lo) == 0u) {\n"
             << "        bool negative = false;\n";
        if (full_box) {
            text << "        for (uint bz = 0u; bz < " << ext[0] << "u; ++bz)\n"
                 << "            for (uint by = 0u; by < " << ext[1] << "u; ++by)\n"
                 << "                for (uint bx = 0u; bx < " << ext[2] << "u; ++bx)\n"
                 << "                    negative |= (tgh[tbase + bz * " << tg_plane << "u + by * " << tg_w
                 << "u + bx] == 0x7FFFFFFFu) && (qlo[int(bz) * p.plane + int(by) * p.row + int(bx)] == 0u);\n";
        } else {
            text << "        for (uint t = 0u; t < " << static_cast<uint32_t>(window.taps.size()) << "u; ++t) {\n"
                 << "            const short3 c = f64_taps[t];\n"
                 << "            negative |= (tgh[tbase + uint(c.x) * " << tg_plane << "u + uint(c.y) * " << tg_w
                 << "u + uint(c.z)] == 0x7FFFFFFFu) && (qlo[int(c.x) * p.plane + int(c.y) * p.row + int(c.z)] == 0u);\n"
                 << "        }\n";
        }
        text << "        if (negative) atomic_fetch_or_explicit(mixed, 0x80000000u, memory_order_relaxed);\n"
             << "    }\n}\n";
        return;
    }
    text << "kernel void recover(constant Params& p [[buffer(0)]], device const uint* src_lo [[buffer(1)]],\n"
         << "                    device const uint* src_hi [[buffer(2)]], device const uint* hi_src [[buffer(3)]],\n"
         << "                    device ulong* dst [[buffer(4)]], device atomic_uint* mixed [[buffer(5)]],\n"
         << "                    uint3 g [[thread_position_in_grid]]) {\n"
         << "    const int z = p.first[0] + int(g.z), y = p.first[1] + int(g.y), x = p.first[2] + int(g.x);\n"
         << "    const int ez = min(p.first[0] + int(p.tiles[0]) * " << tile[0] << ", p.last[0] + " << tile[0] << ");\n"
         << "    const int ey = min(p.first[1] + int(p.tiles[1]) * " << tile[1] << ", p.last[1] + " << tile[1] << ");\n"
         << "    const int ex = min(p.first[2] + int(p.tiles[2]) * " << tile[2] << ", p.last[2] + " << tile[2] << ");\n"
         << "    if (z >= ez || y >= ey || x >= ex) return;\n"
         << "    const int W = int(p.dims[2]), S = W * int(p.dims[1]);\n"
         << "    const int oidx = z * S + y * W + x;\n"
         << "    const uint h_star = hi_src[oidx];\n"
         << "    device const uint* qlo = src_lo + p.base + z * p.plane + y * p.row + x;\n"
         << "    device const uint* qh = src_hi + p.base + z * p.plane + y * p.row + x;\n"
         << "    uint lo = 0u, iv = 0u;\n";
    if (full_box) {
        text << "    for (int bz = 0; bz < " << ext[0] << "; ++bz)\n"
             << "        for (int by = 0; by < " << ext[1] << "; ++by)\n"
             << "            for (int bx = 0; bx < " << ext[2] << "; ++bx) {\n"
             << "                const int off = bz * p.plane + by * p.row + bx;\n"
             << "                if (qh[off] == h_star) {\n"
             << "                    const uint l = qlo[off];\n"
             << "                    lo |= l; iv |= ~l;\n"
             << "                }\n"
             << "            }\n";
    } else {
        text << "    for (uint t = 0u; t < " << static_cast<uint32_t>(window.taps.size()) << "u; ++t) {\n"
             << "        const short3 c = f64_taps[t];\n"
             << "        const int off = int(c.x) * p.plane + int(c.y) * p.row + int(c.z);\n"
             << "        if (qh[off] == h_star) {\n"
             << "            const uint l = qlo[off];\n"
             << "            lo |= l; iv |= ~l;\n"
             << "        }\n"
             << "    }\n";
    }
    text << "    const uint hi = bits64_hi(h_star);\n"
         << "    dst[oidx] = ulong(lo) | (ulong(hi) << 32);\n"
         << "    if (lo != ~iv) {\n"
         << "        const uint slot = atomic_fetch_add_explicit(mixed, 1u, memory_order_relaxed);\n"
         << "        if (slot < 4096u) {\n"
         << "            device uint* rec = (device uint*)mixed + 1u + slot * 3u;\n"
         << "            rec[0] = uint(z); rec[1] = uint(y); rec[2] = uint(x);\n"
         << "        }\n"
         << "    }\n"
         << "    if (p.negative_zero != 0u && ((hi & 0x7FFFFFFFu) | lo) == 0u) {\n"
         << "        bool negative = false;\n";
    if (full_box) {
        text << "        for (int bz = 0; bz < " << ext[0] << "; ++bz)\n"
             << "            for (int by = 0; by < " << ext[1] << "; ++by)\n"
             << "                for (int bx = 0; bx < " << ext[2]
             << "; ++bx) { const int off = bz * p.plane + by * p.row + bx; negative |= (qh[off] == 0x7FFFFFFFu) && (qlo[off] == 0u); }\n";
    } else {
        text << "        for (uint t = 0u; t < " << static_cast<uint32_t>(window.taps.size()) << "u; ++t) {\n"
             << "            const short3 c = f64_taps[t];\n"
             << "            const int off = int(c.x) * p.plane + int(c.y) * p.row + int(c.z);\n"
             << "            negative |= (qh[off] == 0x7FFFFFFFu) && (qlo[off] == 0u);\n"
             << "        }\n";
    }
    text << "        if (negative) atomic_fetch_or_explicit(mixed, 0x80000000u, memory_order_relaxed);\n"
         << "    }\n}\n";
}

void write_kernel(Text& text, const Program& program, const std::vector<FusedOp>& ops,
                  const std::vector<uint8_t>& alive, Value value, Store store, bool native_float) {
    const auto& tile = program.tile;
    const char* src_t = native_float ? "float" : "Source";
    const char* reg_t = native_float ? "float" : register_type(value);
    text << "kernel void filter(constant Params& p [[buffer(0)]], device const " << src_t << "* src [[buffer(1)]],\n"
         << "                   device Target* dst [[buffer(2)]], device atomic_uint* mixed [[buffer(3)]],\n"
         << "                   uint3 g [[thread_position_in_grid]]) {\n"
         << "    if (g.x >= p.tiles[2] || g.y >= p.tiles[1] || g.z >= p.tiles[0]) return;\n";
    const char* names[3] = {"z", "y", "x"};
    for (uint32_t d = 0; d < 3; ++d)
        text << "    const int " << names[d] << " = min(p.first[" << d << "] + int(g." << names[d] << ") * " << tile[d]
             << ", p.last[" << d << "]);\n";
    text << "    const int W = int(p.dims[2]), S = W * int(p.dims[1]);\n"
         << "    device const " << src_t << "* q = src + p.base + z * p.plane + y * p.row + x;\n"
         << "    device Target* out = dst + z * S + y * W + x;\n";
    const char* key_fn = value == Value::Float64 ? "key64" : (value == Value::Float32 && !native_float ? "key" : nullptr);
    write_steps(text, program, ops, alive, reg_t, key_fn);
    if (key_fn) text << "    bool zero = false;\n";
    uint32_t output = 0;
    for (uint32_t z = 0; z < tile[0]; ++z)
        for (uint32_t y = 0; y < tile[1]; ++y) {
            text << "    {\n        device Target* o = out + " << z << " * S + " << y << " * W;\n";
            if (value == Value::Float64) {
                for (uint32_t x = 0; x < tile[2]; ++x) {
                    const uint16_t step = program.outputs[output++];
                    text << "        o[" << x << "] = bits64(v" << step << ");\n"
                         << "        zero |= (v" << step << " - 0x7FFFFFFFFFFFFFFFul) < 2ul;\n";
                }
            } else {
                for (uint32_t x = 0; x < tile[2];) {
                    const uint32_t left = tile[2] - x, count = left >= 4 ? 4 : left >= 2 ? 2 : 1;
                    std::string values;
                    for (uint32_t i = 0; i < count; ++i)
                        values += (i ? ", v" : "v") + std::to_string(program.outputs[output++]);
                    write_store(text, values, count, x, value, store, native_float);
                    x += count;
                }
            }
            text << "    }\n";
        }
    if (key_fn) {
        const char* neg0_lit = value == Value::Float64 ? "0x8000000000000000ul" : "int(0x80000000u)";
        text << "    if (zero && p.negative_zero != 0u) {\n        bool negative = false;\n        for (int i = 0; i < " << program.box[0]
             << "; ++i)\n            for (int j = 0; j < " << program.box[1] << "; ++j)\n                for (int k = 0; k < "
             << program.box[2] << "; ++k) negative |= q[i * p.plane + j * p.row + k] == " << neg0_lit << ";\n"
             << "        if (negative) atomic_store_explicit(mixed, 1u, memory_order_relaxed);\n    }\n";
    }
    text << "}\n";
}

} // namespace

std::string kernel_source(const Program& program, Value value, Store store, bool native_float,
                          const Window* window, uint32_t rank) {
    (void)rank;
    const uint32_t tile_count = program.tile[0] * program.tile[1] * program.tile[2];
    const bool twophase_f64 =
        value == Value::Float64 && window != nullptr && window->taps.size() > 9u && tile_count <= 8u;
    std::vector<uint8_t> alive;
    const std::vector<FusedOp> ops =
        (value == Value::Float64 && !twophase_f64) ? plain_steps(program, alive) : fuse_steps(program, alive);
    const bool use_float = native_float && value == Value::Float32;
    Text text;
    text << prelude << "typedef " << source_type(value) << " Source;\ntypedef "
         << (value != Value::Float32 ? source_type(value) : store == Store::Float64 ? "ulong" : "uint") << " Target;\n";
    if (twophase_f64) write_kernel_f64_twophase(text, program, ops, alive, *window);
    else write_kernel(text, program, ops, alive, value, store, use_float);
    return std::move(text.out);
}

} // namespace sm::detail::ndimage::tiles
