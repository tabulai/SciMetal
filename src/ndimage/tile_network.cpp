// Construction of selection networks: see tile_network.hpp.
#include "tile_network.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace sm::detail::ndimage::tiles {
namespace {

constexpr int max_steps = 6000;

// A set of input points.
struct Points {
    static constexpr int words = max_points / 64;
    std::array<uint64_t, words> bits{};
    void add(int i) { bits[i >> 6] |= uint64_t{1} << (i & 63); }
    bool has(int i) const { return bits[i >> 6] >> (i & 63) & 1; }
    int count() const {
        int n = 0;
        for (uint64_t word : bits) n += std::popcount(word);
        return n;
    }
    Points operator&(const Points& other) const {
        Points out;
        for (int i = 0; i < words; ++i) out.bits[i] = bits[i] & other.bits[i];
        return out;
    }
    Points minus(const Points& other) const {
        Points out;
        for (int i = 0; i < words; ++i) out.bits[i] = bits[i] & ~other.bits[i];
        return out;
    }
    uint64_t hash(uint64_t seed) const {
        for (uint64_t word : bits) {
            seed = (seed ^ word) * 0x9E3779B97F4A7C15ull;
            seed ^= seed >> 29;
        }
        return seed;
    }
};

// Every distinct load, min and max once.
struct Node {
    Step::Kind kind;
    int32_t a, b;
};
class Graph {
public:
    std::vector<Node> nodes;

    void clear() {
        nodes.clear();
        if (++now_ == 0) { // stamps of an earlier round could look current
            std::fill(stamps_.begin(), stamps_.end(), 0u);
            now_ = 1;
        }
    }
    int32_t load(int point) { return node(Step::Load, point, 0); }
    int32_t min(int32_t a, int32_t b) { return a == b ? a : node(Step::Min, std::min(a, b), std::max(a, b)); }
    int32_t max(int32_t a, int32_t b) { return a == b ? a : node(Step::Max, std::min(a, b), std::max(a, b)); }

private:
    std::vector<int32_t> slots_ = std::vector<int32_t>(size_t{1} << 14);
    std::vector<uint32_t> stamps_ = std::vector<uint32_t>(size_t{1} << 14, 0u);
    uint32_t now_ = 1;

    static uint64_t hash(const Node& n) {
        return ((uint64_t{n.kind} << 60) ^ (uint64_t(uint32_t(n.a)) << 30) ^ uint32_t(n.b)) * 0x9E3779B97F4A7C15ull;
    }
    int32_t node(Step::Kind kind, int32_t a, int32_t b) {
        const Node wanted{kind, a, b};
        const size_t mask = slots_.size() - 1;
        for (size_t i = (hash(wanted) >> 40) & mask;; i = (i + 1) & mask) {
            if (stamps_[i] != now_) {
                stamps_[i] = now_;
                slots_[i] = static_cast<int32_t>(nodes.size());
                nodes.push_back(wanted);
                if (nodes.size() * 2 > slots_.size()) grow();
                return static_cast<int32_t>(nodes.size()) - 1;
            }
            const Node& found = nodes[slots_[i]];
            if (found.kind == kind && found.a == a && found.b == b) return slots_[i];
        }
    }
    void grow() {
        const size_t size = slots_.size() * 2, mask = size - 1;
        slots_.assign(size, 0);
        stamps_.assign(size, 0u);
        now_ = 1;
        for (size_t n = 0; n < nodes.size(); ++n) {
            size_t i = (hash(nodes[n]) >> 40) & mask;
            while (stamps_[i] == now_) i = (i + 1) & mask;
            stamps_[i] = now_;
            slots_[i] = static_cast<int32_t>(n);
        }
    }
};

// The fewest known comparators for up to nine values.
constexpr int largest_sorter = 9;
const std::vector<std::pair<int, int>>& sorter(int n) {
    static const std::vector<std::pair<int, int>> nets[largest_sorter + 1] = {
        {},
        {},
        {{0, 1}},
        {{0, 2}, {0, 1}, {1, 2}},
        {{0, 2}, {1, 3}, {0, 1}, {2, 3}, {1, 2}},
        {{0, 3}, {1, 4}, {0, 2}, {1, 3}, {0, 1}, {2, 4}, {1, 2}, {3, 4}, {2, 3}},
        {{0, 5}, {1, 3}, {2, 4}, {1, 2}, {3, 4}, {0, 3}, {2, 5}, {0, 1}, {2, 3}, {4, 5}, {1, 2}, {3, 4}},
        {{0, 6}, {2, 3}, {4, 5}, {0, 2}, {1, 4}, {3, 6}, {0, 1}, {2, 5}, {3, 4}, {1, 2}, {4, 6}, {2, 3}, {4, 5},
         {1, 2}, {3, 4}, {5, 6}},
        {{0, 2}, {1, 3}, {4, 6}, {5, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7}, {0, 1}, {2, 3}, {4, 5}, {6, 7}, {2, 4},
         {3, 5}, {1, 4}, {3, 6}, {1, 2}, {3, 4}, {5, 6}},
        {{0, 3}, {1, 7}, {2, 5}, {4, 8}, {0, 7}, {2, 4}, {3, 8}, {5, 6}, {0, 2}, {1, 3}, {4, 5}, {7, 8}, {1, 4},
         {3, 6}, {5, 7}, {0, 1}, {2, 4}, {3, 5}, {6, 8}, {2, 3}, {4, 5}, {6, 7}, {1, 2}, {3, 4}, {5, 6}}};
    return nets[n];
}

struct Random {
    uint64_t state;
    explicit Random(uint64_t seed) : state(seed * 0x9E3779B97F4A7C15ull | 1) {}
    uint32_t below(uint32_t n) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return static_cast<uint32_t>((state >> 20) % n);
    }
};

using Coord = std::array<int, 3>;

// The points and output windows of one tile.
struct Problem {
    int rank, size; // the wanted rank among `size` window points
    Coord tile, box;
    std::vector<Coord> points, outputs;
    std::vector<Points> windows;

    Problem(const Window& window, uint32_t wanted, std::array<uint32_t, 3> shape)
        : rank(static_cast<int>(wanted)), size(static_cast<int>(window.taps.size())) {
        for (int d = 0; d < 3; ++d) {
            tile[d] = static_cast<int>(shape[d]);
            box[d] = static_cast<int>(window.extent[d]) + tile[d] - 1;
        }
        for (int z = 0; z < box[0]; ++z)
            for (int y = 0; y < box[1]; ++y)
                for (int x = 0; x < box[2]; ++x) points.push_back({z, y, x});
        for (int z = 0; z < tile[0]; ++z)
            for (int y = 0; y < tile[1]; ++y)
                for (int x = 0; x < tile[2]; ++x) {
                    outputs.push_back({z, y, x});
                    Points covered;
                    for (const auto& tap : window.taps)
                        covered.add(((z + tap[0]) * box[1] + y + tap[1]) * box[2] + x + tap[2]);
                    windows.push_back(covered);
                }
    }
};

// One choice per open decision, keyed by the point set it is about.
using Choices = std::unordered_map<uint64_t, uint8_t>;

// The same choices as text, one character from '0' on for each decision in the
// order they come up: how a finished search is stored.
using Plan = std::string;

class Builder {
public:
    explicit Builder(const Problem& problem)
        : problem_(problem), extreme_(problem.rank == 0 || problem.rank + 1 == problem.size) {}

    struct Decision {
        uint64_t key;
        uint8_t options, choice;
    };
    std::vector<Decision> decisions; // of the last run, in the order they came up
    uint64_t work = 0;               // nodes built so far, over all runs

    // Builds the network for `choices`; decisions they leave open are drawn at random and added.
    void run(Choices& choices, uint64_t seed) {
        choices_ = &choices;
        random_ = Random(seed);
        run();
    }
    void run(std::string_view plan) {
        choices_ = nullptr;
        plan_ = plan;
        run();
    }
    Plan plan() const {
        Plan out;
        for (const Decision& decision : decisions) out += static_cast<char>('0' + decision.choice);
        return out;
    }

    size_t steps() const { return order_.size(); }
    double cost(const Search& search) const {
        double operations = 0;
        for (int32_t node : order_) operations += graph_.nodes[node].kind != Step::Load;
        return operations + search.live_weight * std::max(0.0, live() - search.registers);
    }
    int live() const {
        std::vector<int> last(graph_.nodes.size(), -1);
        const int end = static_cast<int>(order_.size());
        for (int i = 0; i < end; ++i) {
            const Node& node = graph_.nodes[order_[i]];
            if (node.kind != Step::Load) last[node.a] = last[node.b] = i;
        }
        for (int32_t node : results_) last[node] = end;
        std::vector<int> ending(static_cast<size_t>(end) + 1, 0);
        int now = 0, most = 0;
        for (int i = 0; i < end; ++i) {
            most = std::max(most, ++now);
            ++ending[last[order_[i]]];
            now -= ending[i];
        }
        return most;
    }

    std::unique_ptr<Program> program(bool mirrored) const {
        if (order_.size() > static_cast<size_t>(max_steps)) return nullptr;
        auto out = std::make_unique<Program>();
        for (int d = 0; d < 3; ++d) {
            out->tile[d] = static_cast<uint32_t>(problem_.tile[d]);
            out->box[d] = static_cast<uint32_t>(problem_.box[d]);
        }
        std::vector<uint16_t> position(graph_.nodes.size(), 0);
        for (int32_t index : order_) {
            const Node& node = graph_.nodes[index];
            position[index] = static_cast<uint16_t>(out->steps.size());
            if (node.kind == Step::Load) {
                out->steps.push_back({Step::Load, static_cast<uint16_t>(node.a), 0});
                ++out->loads;
            } else {
                const bool is_min = (node.kind == Step::Min) != mirrored;
                out->steps.push_back({is_min ? Step::Min : Step::Max, position[node.a], position[node.b]});
                ++out->operations;
            }
        }
        for (int32_t node : results_) out->outputs.push_back(position[node]);
        out->live = static_cast<uint32_t>(live());
        return out;
    }

private:
    using List = std::vector<int32_t>; // ascending values
    struct Cut {
        int axis, at;
    };

    const Problem& problem_;
    const bool extreme_; // of a minimum or maximum only the last value of a set matters
    Graph graph_;
    Random random_{1};
    Choices* choices_ = nullptr; // without them `plan_` decides
    std::string_view plan_;
    std::unordered_map<uint64_t, List> sorted_;
    std::vector<int32_t> results_;
    std::vector<int> finished_; // outputs in the order they were completed
    std::vector<int32_t> order_, depth_, stack_;
    std::vector<uint8_t> state_;
    std::vector<uint32_t> marks_;
    uint32_t mark_ = 0;

    void run() {
        graph_.clear();
        sorted_.clear();
        decisions.clear();
        finished_.clear();
        results_.assign(problem_.outputs.size(), -1);
        std::vector<int> all(problem_.outputs.size());
        for (size_t i = 0; i < all.size(); ++i) all[i] = static_cast<int>(i);
        solve(all, {}, 0, 0, Points{});
        schedule();
        work += graph_.nodes.size();
    }

    int decide(uint64_t key, int options) {
        if (options == 1) return 0;
        int choice = 0;
        if (!choices_) {
            const size_t next = decisions.size();
            if (next < plan_.size()) choice = std::clamp(plan_[next] - '0', 0, options - 1);
        } else if (const auto found = choices_->find(key); found != choices_->end() && found->second < options) {
            choice = found->second;
        } else {
            choice = static_cast<int>(random_.below(static_cast<uint32_t>(options)));
            (*choices_)[key] = static_cast<uint8_t>(choice);
        }
        decisions.push_back({key, static_cast<uint8_t>(options), static_cast<uint8_t>(choice)});
        return choice;
    }

    // Batcher's odd-even merge of A[0], A[step_a], ... and B[0], B[step_b], ...
    void odd_even_merge(const int32_t* A, int m, int step_a, const int32_t* B, int n, int step_b, int32_t* out) {
        if (m == 0 || n == 0) {
            for (int i = 0; i < m; ++i) out[i] = A[i * step_a];
            for (int i = 0; i < n; ++i) out[i] = B[i * step_b];
            return;
        }
        if (m == 1 && n == 1) {
            out[0] = graph_.min(A[0], B[0]);
            out[1] = graph_.max(A[0], B[0]);
            return;
        }
        const int evens = (m + 1) / 2 + (n + 1) / 2, odds = m / 2 + n / 2;
        std::vector<int32_t> even(static_cast<size_t>(evens)), odd(static_cast<size_t>(odds) + 1);
        odd_even_merge(A, (m + 1) / 2, 2 * step_a, B, (n + 1) / 2, 2 * step_b, even.data());
        odd_even_merge(A + step_a, m / 2, 2 * step_a, B + step_b, n / 2, 2 * step_b, odd.data());
        *out++ = even[0];
        for (int i = 0; i < std::max(odds, evens - 1); ++i) {
            if (i < odds && i + 1 < evens) {
                *out++ = graph_.min(odd[i], even[i + 1]);
                *out++ = graph_.max(odd[i], even[i + 1]);
            } else {
                *out++ = i < odds ? odd[i] : even[i + 1];
            }
        }
    }
    // Value k of the merged lists on its own, in the two dual forms.
    int32_t least_of_greater(const List& A, const List& B, int k) {
        const int m = static_cast<int>(A.size()), n = static_cast<int>(B.size());
        int32_t out = -1;
        for (int i = std::max(0, k + 1 - n); i <= std::min(m, k + 1); ++i) {
            const int j = k + 1 - i;
            const int32_t value = j == 0 ? A[i - 1] : i == 0 ? B[j - 1] : graph_.max(A[i - 1], B[j - 1]);
            out = out < 0 ? value : graph_.min(out, value);
        }
        return out;
    }
    int32_t greatest_of_lesser(const List& A, const List& B, int k) {
        const int m = static_cast<int>(A.size()), n = static_cast<int>(B.size());
        int32_t out = -1;
        for (int i = std::max(0, k - n); i <= std::min(m, k); ++i) {
            const int j = k - i;
            if (i == m && j == n) continue;
            const int32_t value = j >= n ? A[i] : i >= m ? B[j] : graph_.min(A[i], B[j]);
            out = out < 0 ? value : graph_.max(out, value);
        }
        return out;
    }
    // How many nodes made since `before` the values depend on.
    int added(const List& values, size_t before) {
        if (marks_.size() < graph_.nodes.size()) marks_.resize(graph_.nodes.size() * 2, 0u);
        ++mark_;
        int count = 0;
        stack_.assign(values.begin(), values.end());
        while (!stack_.empty()) {
            const int32_t node = stack_.back();
            stack_.pop_back();
            if (static_cast<size_t>(node) < before || marks_[node] == mark_) continue;
            marks_[node] = mark_;
            ++count;
            stack_.push_back(graph_.nodes[node].a);
            stack_.push_back(graph_.nodes[node].b);
        }
        return count;
    }
    // Values [lo, hi) of the merged lists, by whichever form adds the fewest nodes.
    List merge(List A, List B, int lo, int hi) {
        if (hi <= lo) return {};
        for (bool trimmed = true; trimmed;) { // entries that cannot land in [lo, hi)
            trimmed = false;
            for (List* list : {&A, &B})
                if (static_cast<int>(list->size()) > hi) {
                    list->resize(static_cast<size_t>(hi));
                    trimmed = true;
                }
            List* const lists[2] = {&A, &B};
            for (int side = 0; side < 2 && !trimmed; ++side) {
                const int mine = static_cast<int>(lists[side]->size()), other = static_cast<int>(lists[1 - side]->size());
                const int drop = std::clamp(lo - other, 0, mine);
                if (!drop) continue;
                lists[side]->erase(lists[side]->begin(), lists[side]->begin() + drop);
                lo -= drop;
                hi -= drop;
                trimmed = true;
            }
        }
        if (A.empty()) return List(B.begin() + lo, B.begin() + hi);
        if (B.empty()) return List(A.begin() + lo, A.begin() + hi);
        List best(A.size() + B.size());
        size_t before = graph_.nodes.size();
        odd_even_merge(A.data(), static_cast<int>(A.size()), 1, B.data(), static_cast<int>(B.size()), 1, best.data());
        best = List(best.begin() + lo, best.begin() + hi);
        int fewest = added(best, before);
        if (static_cast<size_t>(hi - lo) * std::min(A.size(), B.size()) <= 64) {
            for (const bool greater : {false, true}) {
                before = graph_.nodes.size();
                List values;
                for (int k = lo; k < hi; ++k)
                    values.push_back(greater ? greatest_of_lesser(A, B, k) : least_of_greater(A, B, k));
                const int count = added(values, before);
                if (count < fewest) {
                    fewest = count;
                    best = std::move(values);
                }
            }
        }
        return best;
    }

    // The planes between two occupied coordinates of a set.
    std::vector<Cut> cuts(const Points& set) const {
        std::vector<Cut> out;
        for (int axis = 0; axis < 3; ++axis) {
            if (problem_.box[axis] == 1) continue;
            std::vector<uint8_t> seen(static_cast<size_t>(problem_.box[axis]), 0);
            for (size_t i = 0; i < problem_.points.size(); ++i)
                if (set.has(static_cast<int>(i))) seen[problem_.points[i][axis]] = 1;
            bool first = true;
            for (int at = 0; at < problem_.box[axis]; ++at) {
                if (!seen[at]) continue;
                if (!first) out.push_back({axis, at});
                first = false;
            }
        }
        return out;
    }
    std::pair<Points, Points> split(const Points& set, Cut cut) const {
        std::pair<Points, Points> out;
        for (size_t i = 0; i < problem_.points.size(); ++i)
            if (set.has(static_cast<int>(i)))
                (problem_.points[i][cut.axis] < cut.at ? out.first : out.second).add(static_cast<int>(i));
        return out;
    }

    // The whole set in ascending order; every set is sorted at most once.
    List sorted(const Points& set) {
        const uint64_t key = set.hash(1);
        const auto found = sorted_.find(key);
        if (found != sorted_.end()) return found->second;
        const int count = set.count();
        List values;
        if (count > 1) {
            const std::vector<Cut> planes = cuts(set);
            const int direct = !extreme_ && count <= largest_sorter;
            const int choice = decide(key, static_cast<int>(planes.size()) + direct);
            if (direct && choice == 0) {
                for (size_t i = 0; i < problem_.points.size(); ++i)
                    if (set.has(static_cast<int>(i))) values.push_back(graph_.load(static_cast<int>(i)));
                for (const auto& [i, j] : sorter(count)) {
                    const int32_t low = graph_.min(values[i], values[j]);
                    values[j] = graph_.max(values[i], values[j]);
                    values[i] = low;
                }
            } else {
                const auto [low, high] = split(set, planes[choice - direct]);
                const List a = sorted(low), b = sorted(high);
                if (extreme_) values = {last(a[0], b[0])};
                else values = merge(a, b, 0, count);
            }
        } else {
            for (size_t i = 0; i < problem_.points.size(); ++i)
                if (set.has(static_cast<int>(i))) values = {graph_.load(static_cast<int>(i))};
        }
        sorted_[key] = values;
        return values;
    }
    int32_t last(int32_t a, int32_t b) { return problem_.rank == 0 ? graph_.min(a, b) : graph_.max(a, b); }

    // Adds a set to the kept values: ranks [first, first + list size) of `count` points.
    void add(List& kept, int& first, int& count, const Points& set, uint64_t tag) {
        const int more = set.count();
        const std::vector<Cut> planes = more > 1 ? cuts(set) : std::vector<Cut>{};
        const uint64_t key = set.hash(tag ^ 0xABCDEFull);
        const int choice = decide(key, 1 + static_cast<int>(planes.size()));
        if (choice > 0) {
            auto [low, high] = split(set, planes[choice - 1]);
            if (decide(key + 1, 2)) std::swap(low, high);
            add(kept, first, count, low, tag);
            add(kept, first, count, high, tag);
            return;
        }
        const List values = sorted(set);
        if (extreme_) {
            kept = {kept.empty() ? values[0] : last(kept[0], values[0])};
        } else {
            const int total = count + more;
            const int lo = std::max(0, total - problem_.size + problem_.rank), hi = std::min(total, problem_.rank + 1);
            kept = merge(std::move(kept), values, lo - first, hi - first);
            first = lo;
        }
        count += more;
    }

    // The outputs of a (part of a) tile, given the kept values of the points `before`.
    void solve(const std::vector<int>& outputs, List kept, int first, int count, const Points& before) {
        Points core = problem_.windows[outputs[0]];
        uint64_t tag = 77;
        for (int output : outputs) {
            core = core & problem_.windows[output];
            tag = (tag ^ static_cast<uint64_t>(output + 1)) * 0x9E3779B97F4A7C15ull;
        }
        const Points fresh = core.minus(before);
        if (fresh.count()) add(kept, first, count, fresh, tag);
        if (outputs.size() == 1) {
            results_[outputs[0]] = kept[0];
            finished_.push_back(outputs[0]);
            return;
        }
        int axes[3], open = 0;
        for (int axis = 0; axis < 3; ++axis) {
            const auto differs = [&](int output) {
                return problem_.outputs[output][axis] != problem_.outputs[outputs[0]][axis];
            };
            if (std::any_of(outputs.begin(), outputs.end(), differs)) axes[open++] = axis;
        }
        const int axis = axes[decide(tag, open)];
        const auto along = [&](int a, int b) { return problem_.outputs[a][axis] < problem_.outputs[b][axis]; };
        const auto [low, high] = std::minmax_element(outputs.begin(), outputs.end(), along);
        const int from = problem_.outputs[*low][axis], to = problem_.outputs[*high][axis];
        const int middle = from + (to - from + 1) / 2;
        std::vector<int> halves[2];
        for (int output : outputs) halves[problem_.outputs[output][axis] >= middle].push_back(output);
        solve(halves[0], kept, first, count, core);
        solve(halves[1], std::move(kept), first, count, core);
    }

    // Emission order: depth first from the outputs, the deeper operand first.
    void schedule() {
        const std::vector<Node>& nodes = graph_.nodes;
        depth_.assign(nodes.size(), 0);
        for (size_t i = 0; i < nodes.size(); ++i)
            if (nodes[i].kind != Step::Load) depth_[i] = 1 + std::max(depth_[nodes[i].a], depth_[nodes[i].b]);
        state_.assign(nodes.size(), 0);
        order_.clear();
        stack_.clear();
        for (int output : finished_) {
            stack_.push_back(results_[output]);
            while (!stack_.empty()) {
                const int32_t index = stack_.back();
                const Node& node = nodes[index];
                if (state_[index] == 2 || state_[index] == 1 || node.kind == Step::Load) {
                    if (state_[index] != 2) order_.push_back(index);
                    state_[index] = 2;
                    stack_.pop_back();
                    continue;
                }
                state_[index] = 1;
                const bool a_first = depth_[node.a] >= depth_[node.b];
                const int32_t early = a_first ? node.a : node.b, late = a_first ? node.b : node.a;
                if (state_[late] != 2) stack_.push_back(late);
                if (state_[early] != 2) stack_.push_back(early);
            }
        }
    }
};

// Local search over the choices from a few random starts.
Choices find_choices(Builder& builder, const Search& search) {
    constexpr int starts = 3, first_tries = 6;
    Random random(1);
    Choices best;
    double best_cost = 1e300;
    uint64_t seed = 1;
    const uint64_t begin = builder.work;
    for (int start = 1; start <= starts; ++start) {
        Choices current;
        double current_cost = 1e300;
        for (int i = 0; i < first_tries; ++i) {
            Choices choices;
            builder.run(choices, ++seed);
            const double cost = builder.cost(search);
            if (cost < current_cost) {
                current_cost = cost;
                current = std::move(choices);
            }
        }
        builder.run(current, ++seed);
        std::vector<Builder::Decision> open = builder.decisions;
        while (!open.empty() && builder.work - begin < search.effort * static_cast<uint64_t>(start) / starts) {
            Choices choices;
            for (const auto& decision : open) choices[decision.key] = current[decision.key];
            const uint32_t changes = random.below(5) < 3 ? 1 : 2 + random.below(3);
            for (uint32_t i = 0; i < changes; ++i) {
                const auto& decision = open[random.below(static_cast<uint32_t>(open.size()))];
                choices[decision.key] = static_cast<uint8_t>(random.below(decision.options));
            }
            builder.run(choices, ++seed);
            const double cost = builder.cost(search);
            if (cost > current_cost) continue;
            current_cost = cost;
            current = std::move(choices);
            open = builder.decisions;
        }
        if (current_cost < best_cost) {
            best_cost = current_cost;
            best = std::move(current);
        }
    }
    return best;
}

// Finished searches for common windows: full boxes, and discs (balls) of odd
// diameter. Each took a minute of annealing on eight cores, a search during a
// call less than 0.1 s; the programs run up to 1.8 times faster. The plans
// replay the decisions of Builder and are void when those change: `operations`
// is what each must come to.
struct StoredPlan {
    std::array<uint32_t, 3> extent;
    bool disc;
    uint32_t rank;
    std::array<uint32_t, 3> tile;
    uint32_t operations;
    const char* plan;
};
constexpr StoredPlan stored_plans[] = {
    {{1, 3, 3}, false, 1, {1, 2, 4}, 88,
     "03101010010110103011001100103020110221002302002000200"},
    {{1, 3, 3}, false, 2, {1, 2, 4}, 110,
     "00100110011010100110111002110020020021000200200"},
    {{1, 3, 3}, false, 3, {1, 2, 4}, 148,
     "0031110100101003110010300202210023121000210"},
    {{1, 3, 3}, false, 4, {1, 2, 4}, 148,
     "031011010110001103100100103220202032002"},
    {{1, 4, 4}, false, 7, {1, 2, 4}, 296,
     "001030000111102011011010300300300001011011110000300300"},
    {{1, 5, 5}, false, 2, {1, 2, 4}, 229,
     "00100020000011001100200100400400040021010110211110020001400400"},
    {{1, 5, 5}, false, 6, {1, 2, 4}, 433,
     "00104001001100110000400400040101100110000400400"},
    {{1, 5, 5}, false, 12, {1, 2, 4}, 502,
     "00104000001100110000400400040000110110000400400"},
    {{1, 6, 6}, false, 17, {1, 2, 4}, 750,
     "100215100001040401001102010300111001005002100004000311101104004500500"},
    {{1, 7, 7}, false, 12, {1, 2, 4}, 983,
     "0101001600002001011021010111131011011032111210411210131105320101060110210411031105001111500"},
    {{1, 7, 7}, false, 24, {1, 2, 4}, 1084,
     "3140312110000001300010500103002101011210100100101104210401053110101150011050050011600"},
    {{1, 8, 8}, false, 31, {1, 2, 2}, 1025,
     "<100110240040003021003210111103102111000070110700"},
    {{1, 9, 9}, false, 20, {1, 2, 2}, 1262,
     "40:1006051000004002051000000040005100040117000701100000070001806000"},
    {{1, 9, 9}, false, 40, {1, 2, 2}, 1380,
     "910:4103201110303200304000320000001100110000800800"},
    {{3, 3, 3}, false, 6, {2, 1, 4}, 606,
     "10300101102131030010003103101010000300400010400010032101031030031030003014001000400021"},
    {{3, 3, 3}, false, 13, {2, 1, 4}, 804,
     "10300003200110002111030102003202020011012000114100000310110011012021210103020002002100"},
    {{1, 3, 3}, true, 2, {1, 2, 4}, 68,
     "000110011021011011102012000200012002000"},
    {{1, 5, 5}, true, 6, {1, 2, 4}, 316,
     "10000010410123004200002101000210400100000300110210500110021012024030040"},
    {{1, 7, 7}, true, 14, {1, 2, 4}, 802,
     "001040010330050021311001110000061050032200214102002040106131510310303120050003151010033120050"},
    {{1, 9, 9}, true, 24, {1, 2, 2}, 790,
     "02400400100411101020610220100200;020010030510703002"},
    {{3, 3, 3}, true, 3, {2, 1, 4}, 164,
     "000004131110000311002241201100100004000312120000"},
};

bool covers(const StoredPlan& stored, uint32_t z, uint32_t y, uint32_t x) {
    const uint32_t at[3] = {z, y, x};
    uint32_t distance = 0; // from the centre, in half samples, squared
    for (int d = 0; d < 3; ++d) {
        const uint32_t twice = 2 * at[d], last = stored.extent[d] - 1;
        distance += twice > last ? (twice - last) * (twice - last) : (last - twice) * (last - twice);
    }
    const uint32_t diameter = stored.extent[2] - 1;
    return !stored.disc || distance <= diameter * diameter;
}

bool matches(const StoredPlan& stored, const Window& window) {
    if (stored.extent != window.extent) return false;
    size_t size = 0;
    for (uint32_t z = 0; z < stored.extent[0]; ++z)
        for (uint32_t y = 0; y < stored.extent[1]; ++y)
            for (uint32_t x = 0; x < stored.extent[2]; ++x) size += covers(stored, z, y, x);
    return size == window.taps.size() &&
           std::all_of(window.taps.begin(), window.taps.end(), [&](const auto& t) { return covers(stored, t[0], t[1], t[2]); });
}

uint32_t box_of(const Window& window, std::array<uint32_t, 3> tile) {
    uint64_t points = 1;
    for (int d = 0; d < 3; ++d) points *= window.extent[d] + tile[d] - 1;
    return static_cast<uint32_t>(std::min<uint64_t>(points, UINT32_MAX));
}

} // namespace

// The network of rank K - 1 - r is that of rank r with min and max exchanged:
// only the lower half is ever searched.
std::unique_ptr<Program> build(const Window& window, uint32_t rank, std::array<uint32_t, 3> tile, const Search& search) {
    const uint32_t size = static_cast<uint32_t>(window.taps.size());
    if (!size || rank >= size || box_of(window, tile) > max_points) return nullptr;
    const bool mirrored = rank > size - 1 - rank;
    const Problem problem(window, mirrored ? size - 1 - rank : rank, tile);
    Builder builder(problem);
    for (const StoredPlan& stored : stored_plans)
        if (stored.rank == static_cast<uint32_t>(problem.rank) && stored.tile == tile && matches(stored, window)) {
            builder.run(stored.plan);
            return builder.program(mirrored);
        }
    Choices choices = find_choices(builder, search);
    builder.run(choices, 1);
    return builder.program(mirrored);
}

std::unique_ptr<Program> build_for_gpu(const Window& window, uint32_t rank, bool wide, std::array<uint32_t, 3> room,
                                       bool wide64) {
    const uint32_t size = static_cast<uint32_t>(window.taps.size());
    const bool extreme = rank == 0 || rank + 1 == size;
    // Eight outputs per thread, spread over the axes along which windows
    // overlap (contiguous stores on the last one if possible); four when the
    // points of eight would not fit the registers. An axis with fewer than four
    // outputs, such as the colours of an image, is left to the others if it can be.
    const auto overlap = [&](int axis) { return window.extent[axis] > 1 && room[axis] >= 4; };
    const bool deep = overlap(0), tall = overlap(1), long_ = overlap(2);
    std::array<uint32_t, 3> large, small;
    if (deep && long_) {
        large = {2, 1, 4};
        small = tall ? std::array<uint32_t, 3>{1, 2, 2} : std::array<uint32_t, 3>{2, 1, 2};
    } else if (deep) {
        large = tall ? std::array<uint32_t, 3>{2, 4, 1} : std::array<uint32_t, 3>{8, 1, 1};
        small = tall ? std::array<uint32_t, 3>{2, 2, 1} : std::array<uint32_t, 3>{4, 1, 1};
    } else if (tall) {
        large = long_ ? std::array<uint32_t, 3>{1, 2, 4} : std::array<uint32_t, 3>{1, 8, 1};
        small = long_ ? std::array<uint32_t, 3>{1, 2, 2} : std::array<uint32_t, 3>{1, 4, 1};
    } else {
        large = {1, 1, 8};
        small = {1, 1, 4};
    }
    for (int d = 0; d < 3; ++d) {
        while (large[d] > std::max(room[d], 1u)) large[d] /= 2;
        while (small[d] > std::max(room[d], 1u)) small[d] /= 2;
    }
    const auto loads = [&](std::array<uint32_t, 3> tile) {
        if (box_of(window, tile) > max_points) return UINT32_MAX;
        Points all;
        for (const Points& points : Problem(window, rank, tile).windows)
            for (int i = 0; i < Points::words; ++i) all.bits[i] |= points.bits[i];
        return static_cast<uint32_t>(all.count());
    };
    const uint32_t max_large_loads = wide64 ? 72u : wide ? 84u : 200u;
    const std::array<uint32_t, 3> tile = extreme || loads(large) <= max_large_loads ? large : small;
    if (!extreme && loads(tile) > 256) return nullptr;
    Search search;
    search.effort = extreme ? 50'000 : size <= 9 ? 300'000 : 1'500'000;
    search.registers = wide64 ? 36 : wide ? 60 : 120;
    return build(window, rank, tile, search);
}

std::vector<StoredCheck> check_stored_plans() {
    std::vector<StoredCheck> out;
    for (const StoredPlan& stored : stored_plans) {
        StoredCheck check;
        check.rank = stored.rank;
        check.tile = stored.tile;
        check.operations = stored.operations;
        check.window.extent = stored.extent;
        for (uint32_t z = 0; z < stored.extent[0]; ++z)
            for (uint32_t y = 0; y < stored.extent[1]; ++y)
                for (uint32_t x = 0; x < stored.extent[2]; ++x)
                    if (covers(stored, z, y, x))
                        check.window.taps.push_back({static_cast<uint16_t>(z), static_cast<uint16_t>(y), static_cast<uint16_t>(x)});
        out.push_back(std::move(check));
    }
    return out;
}

} // namespace sm::detail::ndimage::tiles
