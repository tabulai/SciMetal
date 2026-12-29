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

void write_steps(Text& text, const Program& program, const std::vector<FusedOp>& ops,
                 const std::vector<uint8_t>& alive, const char* reg_type, bool use_key) {
    const uint32_t row = program.box[2], plane = program.box[1] * row;
    for (uint32_t i = 0; i < ops.size(); ++i) {
        if (!alive[i]) continue;
        const FusedOp& op = ops[i];
        text << "    const " << reg_type << " v" << i << " = ";
        if (op.kind == FusedOp::Load) {
            const uint32_t z = op.a / plane, y = op.a % plane / row, x = op.a % row;
            text << (use_key ? "key(q[" : "q[");
            if (z) text << z << " * p.plane + ";
            if (y) text << y << " * p.row + ";
            text << x << (use_key ? "]);\n" : "];\n");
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
    write_steps(text, program, ops, alive, reg_t, value == Value::Float32 && !native_float);
    if (value == Value::Float32 && !native_float) text << "    bool zero = false;\n";
    uint32_t output = 0;
    for (uint32_t z = 0; z < tile[0]; ++z)
        for (uint32_t y = 0; y < tile[1]; ++y) {
            text << "    {\n        device Target* o = out + " << z << " * S + " << y << " * W;\n";
            for (uint32_t x = 0; x < tile[2];) {
                const uint32_t left = tile[2] - x, count = left >= 4 ? 4 : left >= 2 ? 2 : 1;
                std::string values;
                for (uint32_t i = 0; i < count; ++i)
                    values += (i ? ", v" : "v") + std::to_string(program.outputs[output++]);
                write_store(text, values, count, x, value, store, native_float);
                x += count;
            }
            text << "    }\n";
        }
    if (value == Value::Float32 && !native_float)
        text << "    if (zero && p.negative_zero != 0u) {\n        bool negative = false;\n        for (int i = 0; i < " << program.box[0]
             << "; ++i)\n            for (int j = 0; j < " << program.box[1] << "; ++j)\n                for (int k = 0; k < "
             << program.box[2] << "; ++k) negative |= q[i * p.plane + j * p.row + k] == int(0x80000000u);\n"
             << "        if (negative) atomic_store_explicit(mixed, 1u, memory_order_relaxed);\n    }\n";
    text << "}\n";
}

} // namespace

std::string kernel_source(const Program& program, Value value, Store store, bool native_float) {
    std::vector<uint8_t> alive;
    const std::vector<FusedOp> ops = fuse_steps(program, alive);
    const bool use_float = native_float && value == Value::Float32;
    Text text;
    text << prelude << "typedef " << source_type(value) << " Source;\ntypedef "
         << (value != Value::Float32 ? source_type(value) : store == Store::Float64 ? "ulong" : "uint") << " Target;\n";
    write_kernel(text, program, ops, alive, value, store, use_float);
    return std::move(text.out);
}

} // namespace sm::detail::ndimage::tiles
