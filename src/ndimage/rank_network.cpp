// Planner of the selection networks: see rank_network.hpp.
#include "rank_network.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <unordered_map>

namespace sm::detail::ndimage::network {
namespace {

using Rows = std::vector<int>;      // sorted source rows of one sample column
using List = std::vector<Operand>;  // ascending values

// Cycles per vector on a performance core: four SIMD operations, three loads,
// two stores and four memory accesses per cycle, plus a share of the call.
double cost_of(int operations, int loads, int stores) {
    return std::max({operations / 4.0, loads / 3.0, stores / 2.0, (loads + stores) / 4.0}) + 0.3;
}

constexpr int sort_comparators[max_sort + 1] = {0, 0, 1, 3, 5, 9, 12, 16, 19, 25};

// Min and max operations of the odd-even merge when only ranks first .. last are wanted.
int merge_operations(int a, int b, int first, int last) {
    if (a == 0 || b == 0 || first > last) return 0;
    if (a == 1 && b == 1) return last - first + 1;
    const int evens = (a + 1) / 2 + (b + 1) / 2, odds = a / 2 + b / 2;
    int even_first = evens, even_last = -1, odd_first = odds, odd_last = -1, operations = 0;
    for (int t = first; t <= last; ++t) {
        const int even = (t + 1) / 2, odd = t == 0 ? odds : (t - 1) / 2;
        if (even < evens) even_first = std::min(even_first, even), even_last = std::max(even_last, even);
        if (odd < odds) odd_first = std::min(odd_first, odd), odd_last = std::max(odd_last, odd);
        if (even < evens && odd < odds) ++operations;
    }
    return operations + merge_operations((a + 1) / 2, (b + 1) / 2, even_first, even_last) +
           merge_operations(a / 2, b / 2, odd_first, odd_last);
}

// Rank t of two merged lists is the minimum over i + j = t + 1 of max(A[i - 1], B[j - 1]).
struct Diagonal {
    int pairs = 0, singles = 0;
};
Diagonal diagonal(int a, int b, int t) {
    Diagonal d;
    for (int i = std::max(0, t + 1 - b); i <= std::min(a, t + 1); ++i) {
        if (i > 0 && i < t + 1) ++d.pairs;
        else ++d.singles;
    }
    return d;
}
double select_cost(Diagonal d) {
    double cost = 0;
    while (d.pairs > max_select) {
        cost += cost_of(2 * max_select, 2 * max_select + 1, 1);
        d.pairs -= max_select;
        d.singles = 1;
    }
    return cost + cost_of(2 * d.pairs + d.singles - 1, 2 * d.pairs + d.singles, 1);
}

class Planner {
public:
    Planner(const std::vector<std::vector<Tap>>& taps, int sources, int rank, int phases, int lead)
        : sources_(sources), rank_(rank), count_(static_cast<int>(taps[0].size())), phases_(phases), lead_(lead),
          rows_(static_cast<int>(taps.size())), next_value_(sources * phases) {
        int width = 0;
        for (const Tap& tap : taps[0]) width = std::max(width, tap.column + 1);
        columns_ = lead + phases - 1 + width;
        footprint_.assign(static_cast<size_t>(rows_), std::vector<Rows>(static_cast<size_t>(width)));
        for (int k = 0; k < rows_; ++k) {
            for (const Tap& tap : taps[static_cast<size_t>(k)])
                footprint_[static_cast<size_t>(k)][static_cast<size_t>(tap.column)].push_back(tap.row);
            for (Rows& rows : footprint_[static_cast<size_t>(k)]) std::sort(rows.begin(), rows.end());
        }
        results_.resize(static_cast<size_t>(rows_ * phases_));
        std::vector<State> states(static_cast<size_t>(rows_));
        for (State& state : states) {
            state.covered.assign(static_cast<size_t>(columns_), {});
            state.remaining = count_;
            state.rank = rank_;
        }
        solve(0, phases_, std::move(states));
    }
    double cycles() const { return cycles_; }
    Program finish() const;

private:
    struct State {
        std::vector<Rows> covered;  // samples already in `list` or dropped, by column
        List list;                  // sorted candidates common to all pixels of the tile
        int remaining = 0;          // samples of one window that have not been dropped
        int rank = 0;               // the wanted rank among them
    };
    struct Group {
        int first = 0, columns = 0;  // span of sample columns
        List list;
        int total = 0;               // samples before pruning
        int dropped_low = 0;
    };
    struct Node {
        Kind kind;
        int a, b, first_output, outputs;
        std::vector<Operand> inputs;
    };
    enum class How : uint8_t { select, full, partial, split };
    struct Choice {
        double cost = 0;
        How how = How::select;
        int index = 0;
    };

    // Appends an instruction, or finds the equal one that was added before,
    // possibly for another tile (all shifts moved by the same distance).
    List emit(Kind kind, int a, int b, List inputs, int outputs, double cost) {
        int base = inputs[0].shift;
        for (const Operand& x : inputs) base = std::min(base, x.shift);
        std::vector<int32_t> key{static_cast<int32_t>(kind), a, b};
        for (Operand& x : inputs) {
            x.shift -= base;
            key.push_back(x.value);
            key.push_back(x.shift);
        }
        const auto [entry, added] = known_.try_emplace(std::move(key), next_value_);
        if (added) {
            nodes_.push_back({kind, a, b, next_value_, outputs, std::move(inputs)});
            block_.resize(static_cast<size_t>(next_value_));
            for (int i = 0; i < outputs; ++i)
                block_.push_back(kind == Kind::pair ? next_value_ + i : next_value_);
            next_value_ += outputs;
            cycles_ += cost;
        }
        List out(static_cast<size_t>(outputs));
        for (int i = 0; i < outputs; ++i) out[static_cast<size_t>(i)] = {entry->second + i, base};
        return out;
    }

    // `lists`: the operands are known to be in consecutive registers.
    Choice choose(int a, int b, int first, int last, bool lists = false) {
        if (a < b) std::swap(a, b);
        if (b == 0) return {};
        const uint64_t key = uint64_t(a) << 48 | uint64_t(b) << 32 | uint64_t(first) << 16 | uint64_t(last) << 1 | uint64_t(lists);
        if (const auto found = choices_.find(key); found != choices_.end()) return found->second;
        Choice best{0, How::select, 0};
        for (int t = first; t <= last; ++t) best.cost += select_cost(diagonal(a, b, t));
        const auto consider = [&best](Choice c) { if (c.cost < best.cost) best = c; };
        if (a <= max_merge) consider({cost_of(merge_operations(a, b, 0, a + b - 1), a + b, a + b), How::full, 0});
        for (size_t i = 0; i < std::size(partial_merges); ++i) {
            const PartialMerge& p = partial_merges[i];
            if (p.a == a && p.b == b && p.first <= first && p.first + p.count > last && (lists || !p.lists))
                consider({cost_of(merge_operations(a, b, p.first, p.first + p.count - 1), a + b, p.count), How::partial,
                          static_cast<int>(i)});
        }
        if (a > 1) {
            Split s = split(a, b, first, last);
            consider({s.cost + (s.even_first <= s.even_last ? choose((a + 1) / 2, (b + 1) / 2, s.even_first, s.even_last).cost : 0) +
                          (s.odd_first <= s.odd_last ? choose(a / 2, b / 2, s.odd_first, s.odd_last).cost : 0),
                      How::split, 0});
        }
        return choices_[key] = best;
    }
    struct Split {
        int even_first, even_last, odd_first, odd_last;
        double cost;
    };
    static Split split(int a, int b, int first, int last) {
        const int evens = (a + 1) / 2 + (b + 1) / 2, odds = a / 2 + b / 2;
        Split s{evens, -1, odds, -1, 0};
        for (int t = first; t <= last; ++t) {
            const int even = (t + 1) / 2, odd = t == 0 ? odds : (t - 1) / 2;
            if (even < evens) s.even_first = std::min(s.even_first, even), s.even_last = std::max(s.even_last, even);
            if (odd < odds) s.odd_first = std::min(s.odd_first, odd), s.odd_last = std::max(s.odd_last, odd);
            if (even >= evens || odd >= odds) continue;
            if (t % 2 == 1 && t < last) s.cost += cost_of(2, 2, 2), ++t;  // both results of one comparator
            else s.cost += cost_of(1, 2, 1);
            if (t % 2 == 0) {
                const int even2 = t / 2;
                if (even2 < evens) s.even_last = std::max(s.even_last, even2);
            }
        }
        return s;
    }

    bool consecutive(const List& list) const {
        for (size_t i = 0; i < list.size(); ++i)
            if (list[i].value < sources_ * phases_ || list[i].shift != list[0].shift ||
                list[i].value != list[0].value + static_cast<int>(i) || !same_block(list[0].value, list[i].value))
                return false;
        return true;
    }
    // Results of one instruction other than a pair.
    bool same_block(int x, int y) const { return block_[static_cast<size_t>(x)] == block_[static_cast<size_t>(y)]; }

    // Ranks first .. last of the union of two sorted lists.
    List merge(const List& x, const List& y, int first, int last) {
        const List &a = x.size() >= y.size() ? x : y, &b = x.size() >= y.size() ? y : x;
        const int m = static_cast<int>(a.size()), n = static_cast<int>(b.size());
        if (n == 0) return List(a.begin() + first, a.begin() + last + 1);
        List out;
        const Choice choice = choose(m, n, first, last, consecutive(a) && consecutive(b));
        const auto joined = [&] {
            List all = a;
            all.insert(all.end(), b.begin(), b.end());
            return all;
        };
        switch (choice.how) {
        case How::select:
            for (int t = first; t <= last; ++t) out.push_back(select(a, b, t));
            return out;
        case How::full: {
            const List all = m == 1 ? emit(Kind::pair, 0, 0, joined(), 2, cost_of(2, 2, 2))
                                    : emit(Kind::merge, m, n, joined(), m + n,
                                           cost_of(merge_operations(m, n, 0, m + n - 1), m + n, m + n));
            return List(all.begin() + first, all.begin() + last + 1);
        }
        case How::partial: {
            const PartialMerge& p = partial_merges[choice.index];
            const List some = emit(Kind::partial, choice.index, 0, joined(), p.count,
                                   cost_of(merge_operations(m, n, p.first, p.first + p.count - 1), m + n, p.count));
            return List(some.begin() + (first - p.first), some.begin() + (last - p.first + 1));
        }
        case How::split: break;
        }
        const auto half = [](const List& v, size_t begin) {
            List part;
            for (size_t i = begin; i < v.size(); i += 2) part.push_back(v[i]);
            return part;
        };
        const Split s = split(m, n, first, last);
        List even, odd;
        if (s.even_first <= s.even_last) even = merge(half(a, 0), half(b, 0), s.even_first, s.even_last);
        if (s.odd_first <= s.odd_last) odd = merge(half(a, 1), half(b, 1), s.odd_first, s.odd_last);
        const int evens = (m + 1) / 2 + (n + 1) / 2, odds = m / 2 + n / 2;
        for (int t = first; t <= last; ++t) {
            const int e = (t + 1) / 2, o = t == 0 ? odds : (t - 1) / 2;
            if (o >= odds) {
                out.push_back(even[static_cast<size_t>(e - s.even_first)]);
            } else if (e >= evens) {
                out.push_back(odd[static_cast<size_t>(o - s.odd_first)]);
            } else {
                const List two{even[static_cast<size_t>(e - s.even_first)], odd[static_cast<size_t>(o - s.odd_first)]};
                if (t % 2 == 1 && t < last) {
                    for (const Operand& v : emit(Kind::pair, 0, 0, two, 2, cost_of(2, 2, 2))) out.push_back(v);
                    ++t;
                } else {
                    out.push_back(emit(t % 2 ? Kind::low : Kind::high, 0, 0, two, 1, cost_of(1, 2, 1))[0]);
                }
            }
        }
        return out;
    }

    Operand select(const List& a, const List& b, int t) {
        List pairs, singles;
        for (int i = std::max(0, t + 1 - static_cast<int>(b.size())); i <= std::min(static_cast<int>(a.size()), t + 1); ++i) {
            const int j = t + 1 - i;
            if (i > 0 && j > 0) {
                pairs.push_back(a[static_cast<size_t>(i - 1)]);
                pairs.push_back(b[static_cast<size_t>(j - 1)]);
            } else {
                singles.push_back(i > 0 ? a[static_cast<size_t>(i - 1)] : b[static_cast<size_t>(j - 1)]);
            }
        }
        const auto step = [&](size_t n) {
            List in(pairs.end() - static_cast<ptrdiff_t>(2 * n), pairs.end());
            pairs.resize(pairs.size() - 2 * n);
            in.insert(in.end(), singles.begin(), singles.end());
            const int s = static_cast<int>(singles.size()), p = static_cast<int>(n);
            singles = emit(Kind::select, p, s, std::move(in), 1, cost_of(2 * p + s - 1, 2 * p + s, 1));
        };
        while (pairs.size() > 2 * max_select) step(max_select);
        if (pairs.empty() && singles.size() == 1) return singles[0];
        step(pairs.size() / 2);
        return singles[0];
    }

    double sort_cost(int n) {
        if (n <= 1) return 0;
        if (n <= max_sort) return cost_of(2 * sort_comparators[n], n, n);
        const int half = (n + 1) / 2;
        return sort_cost(half) + sort_cost(n - half) + choose(half, n - half, 0, n - 1).cost;
    }
    List sort(int column, const Rows& rows) {
        const int n = static_cast<int>(rows.size());
        if (n <= max_sort) {
            List in;
            for (int row : rows) in.push_back({row * phases_ + column % phases_, column / phases_});
            return n <= 1 ? in : emit(Kind::sort, n, 0, std::move(in), n, cost_of(2 * sort_comparators[n], n, n));
        }
        const ptrdiff_t half = (n + 1) / 2;
        return merge(sort(column, Rows(rows.begin(), rows.begin() + half)), sort(column, Rows(rows.begin() + half, rows.end())),
                     0, n - 1);
    }
    // One sample column for both output rows. Their windows overlap in all but a
    // few rows: sort the common part once if that is cheaper than two full sorts.
    std::vector<List> sort_column(int column, const std::vector<Rows>& rows) {
        std::vector<List> lists(rows.size());
        if (rows.size() == 2) {
            Rows common, rest[2];
            std::set_intersection(rows[0].begin(), rows[0].end(), rows[1].begin(), rows[1].end(), std::back_inserter(common));
            double direct = 0, shared = sort_cost(static_cast<int>(common.size()));
            for (size_t k = 0; k < 2; ++k) {
                std::set_difference(rows[k].begin(), rows[k].end(), common.begin(), common.end(), std::back_inserter(rest[k]));
                const int n = static_cast<int>(rows[k].size()), extra = static_cast<int>(rest[k].size());
                direct += sort_cost(n);
                shared += sort_cost(extra) + (common.empty() || !extra ? 0 : choose(n - extra, extra, 0, n - 1).cost);
            }
            if (shared < direct) {
                const List base = sort(column, common);
                for (size_t k = 0; k < 2; ++k)
                    lists[k] = merge(base, sort(column, rest[k]), 0, static_cast<int>(rows[k].size()) - 1);
                return lists;
            }
        }
        for (size_t k = 0; k < rows.size(); ++k) lists[k] = sort(column, rows[k]);
        return lists;
    }

    // Samples of `column` in the windows of all pixels first .. last - 1 of the tile.
    Rows common_samples(int k, int column, int first, int last) const {
        Rows common;
        for (int pixel = first; pixel < last; ++pixel) {
            const int c = column - lead_ - pixel;
            const auto& footprint = footprint_[static_cast<size_t>(k)];
            if (c < 0 || c >= static_cast<int>(footprint.size())) return {};
            const Rows& rows = footprint[static_cast<size_t>(c)];
            if (pixel == first) {
                common = rows;
            } else {
                Rows both;
                std::set_intersection(common.begin(), common.end(), rows.begin(), rows.end(), std::back_inserter(both));
                common = std::move(both);
            }
        }
        return common;
    }

    // Of a sorted group holding `total` samples, only ranks that leave room for
    // the wanted one among all count_ samples stay.
    Group combine(const Group& x, const Group& y) {
        Group g{x.first, x.columns + y.columns, {}, x.total + y.total, x.dropped_low + y.dropped_low};
        const int kept = static_cast<int>(x.list.size() + y.list.size());
        const int first = std::max(0, g.total - count_ + rank_ - g.dropped_low);
        const int last = std::min(kept - 1, rank_ - g.dropped_low);
        g.list = merge(x.list, y.list, first, last);
        g.dropped_low += first;
        return g;
    }

    void solve(int first, int last, std::vector<State> states) {
        std::vector<std::vector<Group>> groups(static_cast<size_t>(rows_));
        for (int column = 0; column < columns_; ++column) {
            std::vector<Rows> fresh(static_cast<size_t>(rows_));
            bool any = false;
            for (int k = 0; k < rows_; ++k) {
                State& state = states[static_cast<size_t>(k)];
                Rows& covered = state.covered[static_cast<size_t>(column)];
                Rows common = common_samples(k, column, first, last);
                std::set_difference(common.begin(), common.end(), covered.begin(), covered.end(),
                                    std::back_inserter(fresh[static_cast<size_t>(k)]));
                any |= !fresh[static_cast<size_t>(k)].empty();
                covered = std::move(common);
            }
            if (!any) continue;
            std::vector<List> lists = sort_column(column, fresh);
            for (int k = 0; k < rows_; ++k) {
                List& list = lists[static_cast<size_t>(k)];
                if (list.empty()) continue;
                Group g{column, 1, {}, static_cast<int>(list.size()), 0};
                const int low = std::max(0, g.total - count_ + rank_), high = std::min(g.total - 1, rank_);
                g.list.assign(list.begin() + low, list.begin() + high + 1);
                g.dropped_low = low;
                groups[static_cast<size_t>(k)].push_back(std::move(g));
            }
        }
        for (int k = 0; k < rows_; ++k) {
            State& state = states[static_cast<size_t>(k)];
            std::vector<Group>& g = groups[static_cast<size_t>(k)];
            // Neighbouring groups of equal width merge first: tiles further along
            // the row reuse the result. Pairs start at even columns so that they
            // lie within one tile.
            for (int width = 1; width <= columns_; width *= 2) {
                std::vector<Group> merged;
                for (size_t i = 0; i < g.size(); ++i) {
                    if (i + 1 < g.size() && g[i].columns == width && g[i + 1].columns == width &&
                        g[i].first + width == g[i + 1].first && (width > 1 || phases_ == 1 || g[i].first % 2 == 0)) {
                        merged.push_back(combine(g[i], g[i + 1]));
                        ++i;
                    } else {
                        merged.push_back(std::move(g[i]));
                    }
                }
                g = std::move(merged);
            }
            std::vector<List> lists;
            if (!state.list.empty()) lists.push_back(std::move(state.list));
            for (Group& group : g) {
                const int kept = static_cast<int>(group.list.size());
                state.remaining -= group.total - kept;
                state.rank -= group.dropped_low;
                if (kept) lists.push_back(std::move(group.list));
            }
            const auto shorter = [](const List& x, const List& y) { return x.size() < y.size(); };
            while (lists.size() > 1) {
                std::stable_sort(lists.begin(), lists.end(), shorter);
                const int kept = static_cast<int>(lists[0].size() + lists[1].size());
                const int low = std::max(0, kept - state.remaining + state.rank), high = std::min(kept - 1, state.rank);
                lists[1] = merge(lists[0], lists[1], low, high);
                lists.erase(lists.begin());
                state.remaining -= low + kept - 1 - high;
                state.rank -= low;
            }
            if (!lists.empty()) state.list = std::move(lists[0]);
            if (last - first == 1)
                results_[static_cast<size_t>(k * phases_ + first)] = state.list[static_cast<size_t>(state.rank)];
        }
        if (last - first == 1) return;
        const int middle = (first + last) / 2;
        solve(first, middle, states);
        solve(middle, last, std::move(states));
    }

    int sources_, rank_, count_, phases_, lead_, rows_, columns_ = 0;
    int32_t next_value_;
    std::vector<std::vector<Rows>> footprint_;  // [output row][column]
    std::vector<Node> nodes_;
    std::vector<int32_t> block_;  // by value: the first value of the consecutive results it belongs to
    std::map<std::vector<int32_t>, int32_t> known_;
    std::unordered_map<uint64_t, Choice> choices_;
    std::vector<Operand> results_;
    double cycles_ = 0;
};

Program Planner::finish() const {
    Program program;
    program.phases = phases_;
    program.rows = rows_;
    program.sources = sources_;
    program.lead = lead_;
    // How far past the requested tiles each value is read; -1 if never.
    std::vector<int> reach(static_cast<size_t>(next_value_), -1);
    const auto use = [&reach](const Operand& x, int extra) {
        int& r = reach[static_cast<size_t>(x.value)];
        r = std::max(r, x.shift + extra);
    };
    for (const Operand& x : results_) use(x, 0);
    std::vector<int> node_reach(nodes_.size(), -1);
    for (size_t i = nodes_.size(); i-- > 0;) {
        const Node& node = nodes_[i];
        for (int o = 0; o < node.outputs; ++o)
            node_reach[i] = std::max(node_reach[i], reach[static_cast<size_t>(node.first_output + o)]);
        if (node_reach[i] < 0) continue;
        for (const Operand& x : node.inputs) use(x, node_reach[i]);
    }
    const int inputs = sources_ * phases_;
    for (int v = 0; v < inputs; ++v) program.reach = std::max(program.reach, reach[static_cast<size_t>(v)]);

    std::vector<size_t> last_use(static_cast<size_t>(next_value_), 0);
    for (size_t i = 0; i < nodes_.size(); ++i) {
        if (node_reach[i] < 0) continue;
        for (const Operand& x : nodes_[i].inputs) last_use[static_cast<size_t>(x.value)] = i;
    }
    for (const Operand& x : results_) last_use[static_cast<size_t>(x.value)] = nodes_.size();
    // The results of an instruction take consecutive registers, even those nobody
    // reads. They may replace its inputs unless a list kernel or a sort has them
    // at other places: entry t is only written after everything up to t is read.
    std::vector<int32_t> place(static_cast<size_t>(next_value_), 0);
    std::vector<uint8_t> busy;
    const auto locate = [&](const Operand& x) {
        return Operand{x.value < inputs ? ~x.value : place[static_cast<size_t>(x.value)], x.shift};
    };
    const auto reserve = [&busy](int count) {
        int run = 0;
        for (size_t r = 0; r < busy.size(); ++r) {
            run = busy[r] ? 0 : run + 1;
            if (run == count) {
                std::fill_n(busy.begin() + static_cast<ptrdiff_t>(r) + 1 - count, count, uint8_t{1});
                return static_cast<int32_t>(r) + 1 - count;
            }
        }
        const int32_t first = static_cast<int32_t>(busy.size()) - run;
        std::fill(busy.end() - run, busy.end(), uint8_t{1});
        busy.resize(busy.size() + static_cast<size_t>(count - run), 1);
        return first;
    };
    for (size_t i = 0; i < nodes_.size(); ++i) {
        const Node& node = nodes_[i];
        if (node_reach[i] < 0) continue;
        Instruction step;
        step.kind = node.kind;
        step.a = static_cast<uint8_t>(node.a);
        step.b = static_cast<uint8_t>(node.b);
        step.inputs = static_cast<uint8_t>(node.inputs.size());
        step.outputs = static_cast<uint8_t>(node.outputs);
        step.first = static_cast<uint32_t>(program.operands.size());
        step.reach = node_reach[i];
        for (const Operand& x : node.inputs) program.operands.push_back(locate(x));
        for (const Operand& x : node.inputs)
            if (x.value >= inputs && last_use[static_cast<size_t>(x.value)] == i)
                busy[static_cast<size_t>(place[static_cast<size_t>(x.value)])] = 0;
        const int block = node.kind == Kind::pair ? 1 : node.outputs;
        for (int o = 0; o < node.outputs; o += block) {
            const int32_t first = reserve(block);
            for (int k = 0; k < block; ++k) {
                place[static_cast<size_t>(node.first_output + o + k)] = first + k;
                program.operands.push_back({first + k, 0});
            }
        }
        for (int o = 0; o < node.outputs; ++o) {
            const size_t value = static_cast<size_t>(node.first_output + o);
            if (reach[value] < 0) busy[static_cast<size_t>(place[value])] = 0;
        }
        program.code.push_back(step);
    }
    const int registers = static_cast<int>(busy.size());
    program.registers = registers;
    for (const Operand& x : results_) program.results.push_back(locate(x));
    program.cycles = cycles_;
    return program;
}

} // namespace

Program plan(const std::vector<std::vector<Tap>>& taps, int sources, int rank) {
    int width = 0;
    for (const Tap& tap : taps[0]) width = std::max(width, tap.column + 1);
    // Splitting a row into its phases and joining them again costs SIMD
    // operations too: one per source and output vector for each halving.
    const auto shuffle = [&](int phases) { return phases == 1 ? 0.0 : 0.5 * phases * (phases == 2 ? 1 : 2) * static_cast<double>(taps.size()); };
    // Which tiles are best is a question of the window's width. A lead of one
    // column suits odd widths: the pairs of columns then lie inside all windows of a tile.
    const bool small = taps[0].size() <= 49 && width <= 64;
    std::vector<Planner> candidates;
    size_t best = 0;
    double least = 0;
    for (int phases : {1, 2, 4}) {
        if (phases > 1 && phases >= width) continue;
        if (width > 2 && phases == 1) continue;
        if (!small && width > 10 && phases != 4) continue;
        for (int lead = 0; lead < std::min(phases, 2); ++lead) {
            if (!small && phases > 1 && lead != width % 2) continue;
            candidates.emplace_back(taps, sources, rank, phases, lead);
            const double cost = (candidates.back().cycles() + shuffle(phases)) / phases;
            if (candidates.size() == 1 || cost < least) {
                least = cost;
                best = candidates.size() - 1;
            }
        }
    }
    return candidates[best].finish();
}

} // namespace sm::detail::ndimage::network
