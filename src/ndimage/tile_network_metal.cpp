// Writes the Metal kernel of a selection network: see tile_network_metal.hpp.
#include "tile_network_metal.hpp"

#include <utility>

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

void write_steps(Text& text, const Program& program, Value value) {
    const uint32_t row = program.box[2], plane = program.box[1] * row;
    for (uint32_t i = 0; i < program.steps.size(); ++i) {
        const Step& step = program.steps[i];
        text << "    const " << register_type(value) << " v" << i << " = ";
        if (step.kind != Step::Load) {
            text << (step.kind == Step::Min ? "min(v" : "max(v") << step.a << ", v" << step.b << ");\n";
            continue;
        }
        const uint32_t z = step.a / plane, y = step.a % plane / row, x = step.a % row;
        text << (value == Value::Float32 ? "key(q[" : "q[");
        if (z) text << z << " * p.plane + ";
        if (y) text << y << " * p.row + ";
        text << x << (value == Value::Float32 ? "]);\n" : "];\n");
    }
}

// `count` outputs side by side, from step list `values`, stored at o + x.
void write_store(Text& text, const std::string& values, uint32_t count, uint32_t x, Value value, Store store) {
    const std::string suffix = count == 1 ? "" : std::to_string(count);
    const std::string packed = count == 1 ? "device " : "device packed_";
    if (value != Value::Float32) {
        const std::string type = source_type(value) + suffix;
        text << "        *(" << packed << type << "*)(o + " << x << ") = " << type << "(" << values << ");\n";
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

} // namespace

std::string kernel_source(const Program& program, Value value, Store store) {
    const auto& tile = program.tile;
    Text text;
    text << prelude << "typedef " << source_type(value) << " Source;\ntypedef "
         << (value != Value::Float32 ? source_type(value) : store == Store::Float64 ? "ulong" : "uint") << " Target;\n"
         << "kernel void filter(constant Params& p [[buffer(0)]], device const Source* src [[buffer(1)]],\n"
         << "                   device Target* dst [[buffer(2)]], device atomic_uint* mixed [[buffer(3)]],\n"
         << "                   uint3 g [[thread_position_in_grid]]) {\n"
         << "    if (g.x >= p.tiles[2] || g.y >= p.tiles[1] || g.z >= p.tiles[0]) return;\n";
    const char* names[3] = {"z", "y", "x"};
    for (uint32_t d = 0; d < 3; ++d)
        text << "    const int " << names[d] << " = min(p.first[" << d << "] + int(g." << names[d] << ") * " << tile[d]
             << ", p.last[" << d << "]);\n";
    text << "    const int W = int(p.dims[2]), S = W * int(p.dims[1]);\n"
         << "    device const Source* q = src + p.base + z * p.plane + y * p.row + x;\n"
         << "    device Target* out = dst + z * S + y * W + x;\n";
    write_steps(text, program, value);
    if (value == Value::Float32) text << "    bool zero = false;\n";
    uint32_t output = 0;
    for (uint32_t z = 0; z < tile[0]; ++z)
        for (uint32_t y = 0; y < tile[1]; ++y) {
            text << "    {\n        device Target* o = out + " << z << " * S + " << y << " * W;\n";
            for (uint32_t x = 0; x < tile[2];) {
                const uint32_t left = tile[2] - x, count = left >= 4 ? 4 : left >= 2 ? 2 : 1;
                std::string values;
                for (uint32_t i = 0; i < count; ++i)
                    values += (i ? ", v" : "v") + std::to_string(program.outputs[output++]);
                write_store(text, values, count, x, value, store);
                x += count;
            }
            text << "    }\n";
        }
    // Of zeros with different signs the general kernels return whichever their
    // order of comparisons leaves: report a tile where that can matter.
    if (value == Value::Float32)
        text << "    if (zero && p.negative_zero != 0u) {\n        bool negative = false;\n        for (int i = 0; i < " << program.box[0]
             << "; ++i)\n            for (int j = 0; j < " << program.box[1] << "; ++j)\n                for (int k = 0; k < "
             << program.box[2] << "; ++k) negative |= q[i * p.plane + j * p.row + k] == int(0x80000000u);\n"
             << "        if (negative) atomic_store_explicit(mixed, 1u, memory_order_relaxed);\n    }\n";
    text << "}\n";
    return std::move(text.out);
}

} // namespace sm::detail::ndimage::tiles
