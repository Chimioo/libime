// SPDX-License-Identifier: LGPL-2.1-or-later
#pragma once

#include "pinyinhabits.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <istream>
#include <memory>
#include <ostream>
#include <span>
#include <string_view>

namespace libime::detail {

// Local next-word reranker. A key contains exact UTF-8 tokens including
// boundaries, app and role. Hashes only locate a small set of candidate rows.
class AdaptiveOrder {
    using Context = PinyinHabitMemory::Context;
    using Suggestion = PinyinHabitMemory::Suggestion;
    static constexpr size_t orders = 6;
    static constexpr size_t bucketCount = 2048;
    static constexpr size_t ways = 9; // Leave room for metadata in a 2 KiB slot.
    static constexpr size_t maxCandidates = 48;
    static constexpr uint64_t day = 86400;

    struct Key {
        std::array<char, 96> app{}, text{};
        std::array<uint8_t, orders> end{};
        uint8_t appLen = 0, role = 0, order = 0;

        std::string_view owner() const { return {app.data(), appLen}; }
        size_t length() const { return order ? end[order - 1] : 0; }
        std::string_view content() const { return {text.data(), length()}; }
        std::string_view token(size_t i) const {
            size_t start = i ? end[i - 1] : 0;
            return {text.data() + start, end[i] - start};
        }
        void setOwner(std::string_view name, int field) {
            const size_t n = std::min(name.size(), app.size());
            appLen = static_cast<uint8_t>(n);
            role = static_cast<uint8_t>(field);
            std::copy_n(name.begin(), n, app.begin());
        }
        bool append(std::string_view word) {
            const size_t pos = length();
            if (word.empty() || order >= orders || word.size() > text.size() - pos)
                return false;
            std::copy(word.begin(), word.end(), text.begin() + pos);
            end[order++] = static_cast<uint8_t>(pos + word.size());
            return true;
        }
        bool operator==(const Key &other) const {
            return role == other.role && order == other.order &&
                   std::equal(end.begin(), end.begin() + order, other.end.begin()) &&
                   owner() == other.owner() && content() == other.content();
        }
        size_t index() const {
            const std::hash<std::string_view> hash;
            size_t h = hash(content()) ^ (hash(owner()) + 31 * role);
            for (size_t i = 0; i < order; ++i) h = h * 16777619u ^ end[i];
            return h % bucketCount;
        }
    };
    struct Row {
        Key key;
        uint64_t updated = 0;
        float mass = 0;
        uint16_t hits = 0;

        float weight(uint64_t now) const {
            if (!hits) return 0;
            const auto elapsed = now > updated ? now - updated : 0;
            if (hits == 1 && elapsed > 36 * 3600) return 0;
            return mass * std::exp2(-float(elapsed) / (day * 21.f));
        }
    };
    using Bucket = std::array<Row, ways>;
    struct Table {
        std::array<std::unique_ptr<Bucket>, bucketCount> buckets{};
        size_t allocated = 0;
    };
    struct Window {
        Key words;
        uint64_t now = 0;
    };
    struct Change {
        Row *slot = nullptr;
        Row old;
    };
    struct StepUndo {
        Window previous;
        std::array<Change, orders> changes{};
        size_t changed = 0;
    };
    static constexpr size_t kMaxUndoDepth = 4;
    std::unique_ptr<Table> table;
    Window recent, previous;
    std::array<Change, orders> changes{};
    size_t changed = 0;
    std::deque<StepUndo> undoLog;

    // Validate continuity against the actual engine history. Never extend
    // the window from pasted editor text or across apps, roles or boundaries.
    bool continuous(const Context &ctx, std::string_view before) const {
        const auto &w = recent.words;
        if (!w.order || ctx.now < recent.now || ctx.now - recent.now > 45 ||
            ctx.role != w.role || ctx.app != w.owner()) return false;
        const auto last = w.token(w.order - 1);
        if (!before.ends_with(last)) return false;
        if (w.order == 1) return true;
        return last == ctx.previous && w.token(w.order - 2) == ctx.penultimate &&
               before.substr(0, before.size() - last.size()).ends_with(ctx.penultimate);
    }

    const Row *find(const Key &key) const {
        if (!table) return nullptr;
        auto &bucket = table->buckets[key.index()];
        if (bucket) {
            for (auto &r : *bucket)
                if (r.hits && r.key == key) return &r;
        }
        return nullptr;
    }

    Row &slot(const Key &key, uint64_t now) {
        if (!table) table = std::make_unique<Table>();
        auto &ptr = table->buckets[key.index()];
        if (!ptr) {
            ptr = std::make_unique<Bucket>();
            ++table->allocated;
        }
        Row *free = nullptr;
        for (auto &r : *ptr) {
            if (r.hits && r.key == key) return r;
            if (!r.hits) free = &r;
        }
        if (free) return *free;
        return *std::ranges::min_element(*ptr, {}, [now](const Row &r) {
            return r.weight(now);
        });
    }

    template<class Keep>
    void prune(Keep keep) {
        if (!table) return;
        for (auto &bucket : table->buckets) {
            if (!bucket) continue;
            bool any = false;
            for (auto &r : *bucket) {
                if (r.hits && !keep(r)) r = {};
                any |= r.hits != 0;
            }
            if (!any) {
                bucket.reset();
                --table->allocated;
            }
        }
        if (!table->allocated) table.reset();
    }

public:
    static constexpr size_t capacityBytes() {
        return sizeof(AdaptiveOrder) + sizeof(Table) + bucketCount * sizeof(Bucket);
    }
    size_t bytes() const {
        return sizeof(*this) + (table ? sizeof(Table) + table->allocated * sizeof(Bucket) : 0);
    }

    void reset() {
        recent = previous = {};
        changed = 0;
        changes = {};
        undoLog.clear();
    }
    void startCommit() {
        previous = recent;
        recent = {};
        changed = 0;
        undoLog.push_back(StepUndo{previous, {}, 0});
        while (undoLog.size() > kMaxUndoDepth) {
            undoLog.pop_front();
        }
    }
    void advanceContext(const Context &ctx, std::string_view before,
                        std::string_view word) {
        const bool linked = continuous(ctx, before);
        startCommit();
        const auto &history = previous.words;
        Key next;
        next.setOwner(ctx.app, ctx.role);
        for (int n = 0; n <= (linked ? history.order : 0); ++n) {
            Key key;
            key.setOwner(ctx.app, ctx.role);
            bool prefixOk = true;
            for (int i = history.order - n; i < history.order; ++i) {
                if (!key.append(history.token(i))) {
                    prefixOk = false;
                    break;
                }
            }
            if (!prefixOk || !key.append(word)) break;
            if (key.order < orders) next = key;
        }
        recent = {next, ctx.now};
    }

    void observe(const Context &ctx, std::string_view before,
                 std::string_view word, bool picked) {
        // Never self-reinforce zero-input prediction picks into variable-order
        // transition mass; only slide the transient context window.
        if (picked) {
            advanceContext(ctx, before, word);
            return;
        }
        const bool linked = continuous(ctx, before);
        startCommit();
        auto &curStep = undoLog.back();
        const auto &history = previous.words;
        Key next;
        next.setOwner(ctx.app, ctx.role);
        for (int n = 0; n <= (linked ? history.order : 0); ++n) {
            Key key;
            key.setOwner(ctx.app, ctx.role);
            bool prefixOk = true;
            for (int i = history.order - n; i < history.order; ++i) {
                if (!key.append(history.token(i))) {
                    prefixOk = false;
                    break;
                }
            }
            if (!prefixOk || !key.append(word)) break;
            Row &r = slot(key, ctx.now);
            curStep.changes[curStep.changed++] = {&r, r};
            changes[changed++] = {&r, r};
            const float prior = r.hits && r.key == key ? r.weight(ctx.now) : 0;
            if (prior < .05f) r = Row{key};
            r.mass = std::min(64.f, prior + 1.f);
            r.hits = std::min<int>(65535, r.hits + 1);
            r.updated = ctx.now;
            if (key.order < orders) next = key;
        }
        recent = {next, ctx.now};
    }

    void undo(bool rejected) {
        if (undoLog.empty()) {
            return;
        }
        auto step = std::move(undoLog.back());
        undoLog.pop_back();
        while (step.changed) {
            auto &c = step.changes[--step.changed];
            if (rejected && c.old.hits && c.old.key == c.slot->key)
                c.old.mass *= .5f;
            *c.slot = c.old;
        }
        recent = step.previous;
        previous = undoLog.empty() ? Window{} : undoLog.back().previous;
        changed = 0;
    }

    void rerank(const Context &ctx, std::string_view before, float trust,
                std::vector<Suggestion> &out) const {
        if (out.empty() || !table || !continuous(ctx, before)) return;
        const Key &history = recent.words;
        if (!history.order) return;
        const size_t size = std::min(out.size(), maxCandidates);
        std::array<float, maxCandidates> prob{}, counts{};
        std::array<uint8_t, maxCandidates> matched{};
        constexpr float kBasePrior = 1.f / 32.f;
        prob.fill(kBasePrior);
        // Interpolate each supported suffix using true prefix row weight when
        // available so scores are invariant to shortlist size. Never act on a singleton.
        for (int depth = 0; depth <= history.order; ++depth) {
            Key key;
            key.setOwner(ctx.app, ctx.role);
            bool keyOk = true;
            for (int i = history.order - depth; i < history.order; ++i) {
                if (!key.append(history.token(i))) {
                    keyOk = false;
                    break;
                }
            }
            if (!keyOk) continue;
            const Row *ctxRow = (depth > 0) ? find(key) : nullptr;
            const float ctxWeight =
                (ctxRow && ctxRow->hits >= 2) ? ctxRow->weight(ctx.now) : 0.f;
            float total = 0;
            for (size_t i = 0; i < size; ++i) {
                counts[i] = 0;
                auto candidate = key;
                if (!candidate.append(out[i].word)) continue;
                const Row *r = find(candidate);
                if (!r || r->hits < 2) continue;
                const float weight = r->weight(ctx.now);
                if (weight < 1.f) continue;
                counts[i] = weight;
                total += weight;
                if (depth) matched[i] = depth + 1;
            }
            if (!total) continue;
            for (size_t i = 0; i < size; ++i) {
                const float denom =
                    (depth == 0)
                        ? std::max(counts[i], 12.f)
                        : (ctxWeight > 0.f ? std::max(ctxWeight, counts[i])
                                           : std::max(total, counts[i]));
                prob[i] = (counts[i] + 2.f * prob[i]) / (denom + 2.f);
            }
        }
        for (size_t i = 0; i < size; ++i) {
            if (!matched[i]) continue;
            // Use a bounded adjustment, without adding a new candidate or
            // changing its observed confirmation count.
            out[i].score += trust * prob[i] * (.35f + .17f * (matched[i] - 2));
            out[i].reasons |= PinyinHabitMemory::VariableOrder;
            out[i].order = matched[i];
        }
    }

    // Batch-score competing composing or prediction candidates against the
    // 2..6-gram sequence history with zero heap allocations.
    // Uses true stored prefix row weights so scores are strictly invariant to
    // batch size (size=1, size=2, or size=48 produce identical probabilities).
    void scoreBatch(const Context &ctx, std::string_view before, float trust,
                    std::span<const std::string_view> words,
                    std::span<float> outBonuses,
                    std::span<uint8_t> outOrders = {}) const {
        const size_t size =
            std::min({words.size(), outBonuses.size(), maxCandidates});
        if (!size || !table || !continuous(ctx, before)) return;
        const Key &history = recent.words;
        if (!history.order) return;
        std::array<float, maxCandidates> prob{}, uniProb{}, counts{};
        std::array<uint8_t, maxCandidates> matched{};
        constexpr float kBasePrior = 1.f / 32.f;
        prob.fill(kBasePrior);
        uniProb.fill(kBasePrior);
        for (int depth = 0; depth <= history.order; ++depth) {
            Key key;
            key.setOwner(ctx.app, ctx.role);
            for (int i = history.order - depth; i < history.order; ++i) {
                if (!key.append(history.token(i))) break;
            }
            if (key.order != depth) continue;
            const Row *ctxRow = (depth > 0) ? find(key) : nullptr;
            const float ctxWeight =
                (ctxRow && ctxRow->hits >= 2) ? ctxRow->weight(ctx.now) : 0.f;
            float total = 0.f;
            for (size_t i = 0; i < size; ++i) {
                counts[i] = 0.f;
                if (words[i].empty()) continue;
                auto candidate = key;
                if (!candidate.append(words[i])) continue;
                const Row *r = find(candidate);
                if (!r || r->hits < 2) continue;
                const float weight = r->weight(ctx.now);
                if (weight < 1.f) continue;
                counts[i] = weight;
                total += weight;
                if (depth) matched[i] = static_cast<uint8_t>(depth + 1);
            }
            if (total <= 0.f) continue;
            const float alpha = depth == 0 ? 1.5f : 1.0f;
            for (size_t i = 0; i < size; ++i) {
                const float denom =
                    (depth == 0)
                        ? std::max(counts[i], 12.f)
                        : (ctxWeight > 0.f ? std::max(ctxWeight, counts[i])
                                           : std::max(total, counts[i]));
                prob[i] = (counts[i] + alpha * prob[i]) / (denom + alpha);
            }
            if (depth == 0) {
                uniProb = prob;
            }
        }
        for (size_t i = 0; i < size; ++i) {
            if (matched[i] < 2) continue;
            const float logRatio = std::max(
                0.f, std::log10((prob[i] + 1e-4f) / (uniProb[i] + 1e-4f)));
            const float orderScale =
                0.45f + 0.34f * static_cast<float>(matched[i] - 2);
            const float lift = std::min(
                2.25f, trust * (prob[i] * orderScale + 0.75f * logRatio));
            if (lift > outBonuses[i]) {
                outBonuses[i] = lift;
            }
            if (i < outOrders.size() && matched[i] > outOrders[i]) {
                outOrders[i] = matched[i];
            }
        }
    }

    uint64_t latestCommitSec() const { return recent.now; }

    void clear() { reset(); table.reset(); }
    void clearSession() {
        reset();
        prune([](const Row &r) { return r.hits >= 2; });
    }
    void forget(std::string_view word) {
        reset();
        prune([&](const Row &r) {
            for (size_t i = 0; i < r.key.order; ++i) {
                if (r.key.token(i) == word) return false;
            }
            return true;
        });
    }
    void clearApp(std::string_view app) {
        reset();
        prune([&](const Row &r) { return r.key.owner() != app; });
    }
    void merge(std::string_view from, std::string_view to) {
        reset();
        if (!table || from == to) return;
        std::vector<Row> moved;
        for (auto &bucket : table->buckets) {
            if (!bucket) continue;
            bool any = false;
            for (auto &r : *bucket) {
                if (r.hits && r.key.owner() == from) {
                    moved.push_back(r);
                    r = {};
                } else if (r.hits) {
                    any = true;
                }
            }
            if (!any) {
                bucket.reset();
                --table->allocated;
            }
        }
        for (auto &copy : moved) {
            copy.key.setOwner(to, copy.key.role);
            auto &dst = slot(copy.key, copy.updated);
            if (!dst.hits) {
                dst = copy;
            } else if (dst.key == copy.key) {
                const uint64_t refNow = std::max(dst.updated, copy.updated);
                dst.mass = std::min(
                    64.f, dst.weight(refNow) + copy.weight(refNow));
                dst.hits = static_cast<uint16_t>(
                    std::min<int>(65535, int(dst.hits) + int(copy.hits)));
                dst.updated = refNow;
            } else {
                const uint64_t refNow = std::max(dst.updated, copy.updated);
                if (copy.weight(refNow) > dst.weight(refNow)) {
                    dst = copy;
                }
            }
        }
        if (table && !table->allocated) table.reset();
    }

    void save(std::ostream &out) const {
        if (!table) return;
        for (auto &bucket : table->buckets) {
            if (!bucket) continue;
            for (const auto &r : *bucket) {
                if (r.hits < 2) continue;
                const auto &k = r.key;
                out << "H4\tng " << k.owner() << ' ' << int(k.role)
                    << ' ' << r.updated << ' ' << r.hits << ' ' << r.mass
                    << ' ' << int(k.order);
                for (size_t i = 0; i < k.order; ++i) out << ' ' << k.token(i);
                out << '\n';
            }
        }
    }

    template<class Check>
    void load(std::istream &in, std::string_view owner, int role, Check valid) {
        Row r;
        int n = 0;
        if (role == 1 || !(in >> r.updated >> r.hits >> r.mass >> n) ||
            !r.updated || r.hits < 2 || !(r.mass > 0 && r.mass <= 64) ||
            n < 1 || n > int(orders)) return;
        r.key.setOwner(owner, role);
        for (int i = 0; i < n; ++i) {
            std::string word;
            if (!(in >> word) || !valid(word) || !r.key.append(word)) return;
        }
        slot(r.key, r.updated) = r;
    }
};

// Leave space inside the decimal 5 MB budget for allocator overhead,
// bounded lookup scratch space and streaming profile I/O.
static_assert(AdaptiveOrder::capacityBytes() <= 4250000);

} // namespace libime::detail
