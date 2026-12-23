// SPDX-License-Identifier: LGPL-2.1-or-later
#include "pinyinhabits.h"

#include "pinyinadaptiveorder_p.h"
#include "libime/core/predictionfilter_p.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <iomanip>
#include <map>
#include <sstream>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <fcitx-utils/utf8.h>

namespace libime {
namespace {
using Memory = PinyinHabitMemory;
using Context = Memory::Context;
using Suggestion = Memory::Suggestion;
using Exposure = Memory::Exposure;
using Scope = std::pair<std::string, int>;
using Key = std::pair<Scope, std::string>;

constexpr size_t maxChars = 10;
constexpr size_t capacity = 4096;
constexpr uint64_t day = 86400;
constexpr uint64_t session = 600;
constexpr uint64_t chainWindow = 45;
constexpr uint64_t feedbackWindow = 30;

uint64_t age(uint64_t now, uint64_t then) {
    return now >= then ? now - then : 0ULL;
}

bool letters(std::string_view s) {
    return !s.empty() &&
           std::ranges::all_of(s, [](char c) { return c >= 'a' && c <= 'z'; });
}

bool validApp(std::string_view app) {
    return !app.empty() && app.size() <= 96 &&
           std::ranges::all_of(app, [](unsigned char c) {
               return c > 32 && c < 127 && c != '"' && c != '\\';
           });
}

bool valid(const Context &ctx) {
    return validApp(ctx.app) && ctx.role >= 0 && ctx.role < 4 && ctx.now != 0;
}

size_t count(std::string_view s) {
    return s.empty() ? 0 : fcitx::utf8::lengthValidated(s);
}

bool han(uint32_t c) {
    return (c >= 0x3400 && c <= 0x9fff) || (c >= 0xf900 && c <= 0xfaff) ||
           (c >= 0x20000 && c <= 0x323af);
}

bool safeWord(std::string_view s, bool allowMixed = false) {
    if (s.empty() || s.size() > maxChars * 4 || count(s) > maxChars)
        return false;
    bool hasHanOrLetter = false;
    for (auto c : fcitx::utf8::MakeUTF8CharRange(s)) {
        if (han(c)) {
            hasHanOrLetter = true;
            continue;
        }
        if (allowMixed) {
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) {
                hasHanOrLetter = true;
                continue;
            }
            if ((c >= '0' && c <= '9') || c == '+' || c == '#' || c == '_' ||
                c == '-') {
                continue;
            }
        }
        return false;
    }
    return hasHanOrLetter;
}

std::string escapeHabitJson(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(static_cast<char>(c));
        } else if (c >= 0x20) {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

// Suffixes are measured in Unicode code points. Never split an extension-B
// character. Callers pass validated UTF-8.
std::string_view tail(std::string_view text, size_t n) {
    size_t i = text.size();
    while (i && n) {
        if ((static_cast<unsigned char>(text[--i]) & 0xc0) != 0x80)
            --n;
    }
    return text.substr(i);
}

std::string anchor(std::string_view s) {
    if (s.empty() || s.size() > 256 || !fcitx::utf8::validate(s))
        return {};
    s = tail(s, 6);
    size_t n = 0;
    for (auto c : fcitx::utf8::MakeUTF8CharRange(s))
        n = han(c) ? n + 1 : 0;
    return std::string(tail(s, n));
}

std::string initials(std::string_view py) {
    std::string result;
    while (!py.empty()) {
        auto pos = py.find('\'');
        auto part = py.substr(0, pos);
        if (part.empty() || part.size() > 6 || !letters(part) ||
            result.size() == maxChars)
            return {};
        result += part.front();
        if (pos == py.npos)
            break;
        py.remove_prefix(pos + 1);
        if (py.empty())
            return {};
    }
    return result;
}

// Full, initial and mixed spelling. A bit at i means i input letters were
// consumed by exactly the syllables visited so far (xmu, xiangm, xm).
bool spells(std::string_view raw, std::string_view py) {
    if (raw.empty() || raw.size() > 60)
        return false;
    uint64_t states = 1;
    while (!py.empty() && states) {
        auto pos = py.find('\'');
        const auto syllable = py.substr(0, pos);
        if (syllable.empty())
            return false;
        uint64_t next = 0;
        for (size_t i = 0; i < raw.size(); ++i) {
            if (!(states & (1ULL << i)) || raw[i] != syllable.front())
                continue;
            next |= 1ULL << (i + 1);
            if (syllable.size() >= 2 &&
                (syllable[0] == 'z' || syllable[0] == 'c' ||
                 syllable[0] == 's') &&
                syllable[1] == 'h' && i + 2 <= raw.size() &&
                raw[i + 1] == 'h') {
                next |= 1ULL << (i + 2);
            }
            if (raw.substr(i).starts_with(syllable)) {
                next |= 1ULL << (i + syllable.size());
            }
        }
        states = next;
        if (pos == py.npos)
            break;
        py.remove_prefix(pos + 1);
    }
    return (states & (1ULL << raw.size())) != 0;
}

// Scene cues come only from confirmed words. A learned cue may guide
// ranking, but only explicit cues can label other words for training.
enum class Scene : uint8_t { None, Work, Tech, Daily, Travel, Study };
Scene cue(std::string_view word) {
    static constexpr std::string_view seeds[][6] = {
        {"会议", "合同", "需求", "审批", "报销", "同事"},
        {"编译", "部署", "代码", "回滚", "调试", "接口"},
        {"晚饭", "奶茶", "买菜", "外卖", "午饭", "火锅"},
        {"高铁", "机票", "酒店", "登机", "航班", "车站"},
        {"考试", "课程", "作业", "复习", "论文", "教材"},
    };
    Scene result = Scene::None;
    for (size_t i = 0; i < std::size(seeds); ++i) {
        for (auto seed : seeds[i]) {
            if (word.find(seed) == std::string_view::npos) continue;
            if (result != Scene::None) return Scene::None;
            result = static_cast<Scene>(i + 1);
            break;
        }
    }
    return result;
}

struct SceneState {
    Scope scope;
    uint64_t start = 0;
    Scene topic = Scene::None;
    int remaining = 0;
    bool direct = false;
    Scene active(const Scope &target, uint64_t now) const {
        return remaining && now >= start && now - start <= 120 && scope == target
                   ? topic : Scene::None;
    }
};

// Five saturating 3-bit counts fit in Entry's alignment padding.
constexpr uint16_t halveVotes(uint16_t votes) {
    return (votes >> 1) & 0x36db;
}

struct Entry {
    std::string word, pinyin, code, before;
    // A non-empty previous token marks a separate trigram row. before stores
    // the penultimate token in that row. Other rows keep the legacy format.
    std::string previous;
    uint64_t updated = 0;
    int hits = 0;
    int distinctDays = 0;
    int lastDay = 0;
    float recent = 0, stable = 0, rejection = 0;
    bool composite = false;
    bool wordBoundary = false;
    bool openerDismissed = false;
    uint16_t votes = 0;
    Scene preference(uint64_t now) const {
        if (!votes || rejection > 0 || age(now, updated) > 30 * day)
            return Scene::None;
        int best = 0, total = 0, winner = 0;
        for (int i = 0; i < 5; ++i) {
            const int n = (votes >> (i * 3)) & 7;
            total += n;
            if (n > best) {
                best = n;
                winner = i + 1;
            }
        }
        return best >= 2 && best * 2 > total ? static_cast<Scene>(winner)
                                             : Scene::None;
    }
    void vote(Scene topic) {
        const unsigned shift = (static_cast<unsigned>(topic) - 1) * 3;
        if (((votes >> shift) & 7) == 7) votes = halveVotes(votes);
        votes += 1u << shift;
    }
    bool durable() const { return hits >= 2; }
    bool longTerm() const {
        return durable() && (distinctDays >= 2 || hits >= 6);
    }
    float stableDecayDays() const {
        return distinctDays >= 3 ? 90.f : (distinctDays == 2 ? 60.f : 14.f);
    }
    float strength(uint64_t now) const {
        const float days = static_cast<float>(age(now, updated)) / day;
        return recent * std::exp(-days / 2.0f) * 0.35f +
               std::log1p(stable * std::exp(-days / stableDecayDays())) -
               rejection * std::exp(-days / 3.f);
    }
    void add(const Context &ctx, bool explicitChoice, Scene topic = Scene::None) {
        if (age(ctx.now, updated) > 30 * day) votes = 0;
        if (topic != Scene::None && !explicitChoice && !composite &&
            previous.empty() && (!before.empty() || !code.empty()))
            vote(topic);
        const float days = static_cast<float>(age(ctx.now, updated)) / day;
        const float gain = explicitChoice ? 0.65f : 1.f;
        recent = std::min(4.f, recent * std::exp(-days / 2.f) + gain);
        stable = std::min(
            24.f, stable * std::exp(-days / stableDecayDays()) + gain);
        rejection = std::max(0.f, rejection * std::exp(-days / 3.f) - 0.65f);
        if (lastDay != ctx.day || !hits) {
            distinctDays = std::min(255, distinctDays + 1);
            lastDay = ctx.day;
        }
        updated = ctx.now;
        hits = std::min(255, hits + 1);
    }
};

struct Counters {
    uint64_t trials = 0, hits = 0, baselineHits = 0, picked = 0, manual = 0;
    uint64_t improved = 0, worsened = 0;
    uint64_t undos = 0, saved = 0, shortcuts = 0, predictedChars = 0;
    float trust = 1.f;
};

struct Chain {
    Scope scope;
    std::string text, pinyin;
    std::vector<size_t> wordBreaks; // codepoint counts at committed word seams
    uint64_t updated = 0;
};

bool matches(const Scope &scope, const Exposure &e, const Context &ctx,
             uint64_t generation) {
    return e.generation == generation && e.context.app == scope.first &&
           e.context.role == scope.second &&
           age(ctx.now, e.context.now) <= feedbackWindow;
}

bool top3(const std::vector<std::string> &list, std::string_view word) {
    return std::find(list.begin(),
                     list.begin() + std::min<size_t>(3, list.size()),
                     word) != list.begin() + std::min<size_t>(3, list.size());
}

std::string nextBucketKey(std::string_view prefix) {
    const auto last1 = tail(prefix, 1);
    if (count(prefix) >= 2 &&
        prediction_filter::isHighEntropyFunctionWord(last1)) {
        return "N" + std::string(tail(prefix, 2));
    }
    return "N" + std::string(last1);
}

std::string stem(const Entry &e) {
    if (!e.previous.empty()) return "T" + e.previous;
    if (!e.before.empty())
        return nextBucketKey(e.before);
    return e.code.empty() ? std::string("O") : "A" + e.code.substr(0, 1);
}

bool usablePair(const Context &ctx, std::string_view before) {
    return ctx.role != 1 && safeWord(ctx.previous) &&
           safeWord(ctx.penultimate) &&
           before.ends_with(ctx.penultimate + ctx.previous);
}

using Table = std::map<Key, std::vector<Entry>>;
// Ephemeral, bounded summaries. Hashes only select possible peers. Actual
// candidate support still requires exact plaintext word, spelling and prefix.
struct Signature {
    std::array<size_t, 32> words{};
    size_t size = 0;
    bool dirty = true;
    void rebuild(const Table &table, const std::string &app, uint64_t now) {
        static constexpr std::string_view common[] = {
            "你好", "知道", "好的", "收到", "谢谢", "可以", "我们", "他们",
            "这个", "那个", "什么", "没有", "哈哈", "就是", "然后", "确认"};
        const Scope scope{app, 2};
        size = 0;
        dirty = false;
        std::array<int, 32> weights{};
        int minWeight = 0;
        for (auto it = table.lower_bound({scope, "A"});
             it != table.end() && it->first.first == scope &&
             it->first.second.starts_with('A'); ++it) {
            for (const auto &e : it->second) {
                if (!e.durable() || e.composite || e.rejection > 0 ||
                    age(now, e.updated) > 30 * day) continue;
                const auto weight = std::min(8, e.hits) +
                                    std::min(4, e.distinctDays) * 2;
                if (weight <= minWeight ||
                    std::ranges::find(common, e.word) != std::end(common))
                    continue;
                const auto hash = std::hash<std::string>{}(e.word);
                if (std::find(words.begin(), words.begin() + size, hash) !=
                    words.begin() + size) continue;
                const size_t slot = size < words.size() ? size++ :
                    std::min_element(weights.begin(), weights.end()) - weights.begin();
                words[slot] = hash;
                weights[slot] = weight;
                if (size == words.size())
                    minWeight = *std::min_element(weights.begin(), weights.end());
            }
        }
        std::sort(words.begin(), words.begin() + size);
    }

    float similarity(const Signature &other) const {
        size_t i = 0, j = 0, shared = 0;
        while (i < size && j < other.size) {
            if (words[i] < other.words[j]) ++i;
            else if (words[i] > other.words[j]) ++j;
            else { ++i; ++j; ++shared; }
        }
        if (shared < 2) return 0;
        // Smoothed Dice overlap discounts tiny samples.
        return 2.f * shared / (size + other.size + 4);
    }
};

struct Link {
    std::string app;
    float similarity = 0;
};

struct Undo {
    uint64_t id = 0, now = 0;
    Scope scope;
    Chain chain;
    SceneState scene;
    Counters counters;
    Table buckets;
    std::string chosen;
    std::string prefix, penultimate, previous;
    bool accepted = false;
};
} // namespace

struct PinyinHabitMemory::Impl {
    Options options;
    mutable std::map<std::string, Signature, std::less<>> peers;
    mutable std::array<Link, 3> links{};
    mutable std::string linkOwner;
    mutable uint64_t linkDay = 0;

    void resetLinks() {
        linkOwner.clear();
        links = {};
        for (auto &[_, sig] : peers) sig = {};
    }
    void markChanged(const Scope &scope) {
        if (scope.second != 2 || peers.empty()) return;
        if (auto it = peers.find(scope.first); it != peers.end()) {
            it->second.dirty = true;
            linkOwner.clear();
        }
    }
    const std::array<Link, 3> &related(const std::string &app, uint64_t now) const {
        if (linkDay != now / day) {
            linkDay = now / day;
            for (auto &[_, sig] : peers) sig.dirty = true;
        } else if (linkOwner == app) {
            return links;
        }
        linkOwner = app;
        links = {};
        auto &local = peers.at(app);
        if (local.dirty) local.rebuild(table, app, now);
        if (local.size < 2) return links;
        for (auto &[other, sig] : peers) {
            if (app == other) continue;
            if (sig.dirty) sig.rebuild(table, other, now);
            float score = local.similarity(sig);
            if (score < .12f || score <= links.back().similarity) continue;
            Link candidate{other, score};
            for (auto &link : links)
                if (candidate.similarity > link.similarity)
                    std::swap(link, candidate);
        }
        return links;
    }
    uint64_t generation = 1, nextId = 0;
    static constexpr size_t kMaxUndoDepth = 4;
    static constexpr uint64_t kUndoTtlSec = 15;
    Table table;
    size_t total = 0;
    Chain chain;
    std::deque<Undo> undoStack;
    std::map<Scope, Counters> metrics;
    std::vector<Suggestion> lastReasons;

    Undo &pushUndo() {
        undoStack.emplace_back();
        while (undoStack.size() > kMaxUndoDepth) {
            undoStack.pop_front();
        }
        return undoStack.back();
    }

    Undo &curUndo() {
        if (undoStack.empty()) {
            undoStack.emplace_back();
        }
        return undoStack.back();
    }

    uint64_t lastUndoNow() const {
        return undoStack.empty() ? 0ULL : undoStack.back().now;
    }

    detail::AdaptiveOrder adaptive;
    SceneState scene;
    void advanceScene(const Scope &scope, const Context &ctx,
                      std::string_view word, std::string_view code,
                      bool turnStart, bool predicted) {
        if (!options.scenes || ctx.role == 1) {
            scene = {};
            return;
        }
        if (turnStart || scene.active(scope, ctx.now) == Scene::None)
            scene = {};
        const auto label = cue(word);
        if (label != Scene::None) {
            scene = {scope, ctx.now, label, 4, !predicted};
            return;
        }
        if (scene.remaining > 0) {
            --scene.remaining;
            if (scene.direct || scene.remaining) return;
        }
        if (!options.shortcuts || code.size() < 2 || predicted) return;
        auto it = table.find({scope, "A" + std::string(code.substr(0, 1))});
        if (it == table.end()) return;
        for (const auto &e : it->second) {
            if (!e.composite && e.word == word && e.code == code) {
                auto learned = e.preference(ctx.now);
                if (learned != Scene::None)
                    scene = {scope, ctx.now, learned, 2, false};
                return;
            }
        }
    }

    void invalidate() {
        adaptive.reset();
        scene = {};
        resetLinks();
        ++generation;
        undoStack.clear();
        chain = {};
        lastReasons.clear();
    }
    void compact() {
        if (total + 16 > capacity) {
            // Prune weakest individual entries across all buckets rather than
            // wiping entire buckets (so 1 strong entry cannot shield 95 dead
            // ones and moderate buckets are never destroyed whole).
            struct Victim {
                int tier; // 0 = transient composite, 1 = transient non-composite, 2 = durable
                float score;
                Key key;
                size_t index;
            };
            std::vector<Victim> victims;
            victims.reserve(total);
            const auto now = lastUndoNow();
            for (const auto &[key, list] : table) {
                for (size_t i = 0; i < list.size(); ++i) {
                    const auto &e = list[i];
                    const int tier = e.longTerm()
                                         ? 3
                                         : (e.durable() ? 2
                                                        : (e.composite ? 0 : 1));
                    victims.push_back({tier, e.strength(now), key, i});
                }
            }
            const size_t target = capacity * 7 / 8;
            if (victims.size() <= target) {
                return;
            }
            resetLinks();
            const size_t dropCount = victims.size() - target;
            std::nth_element(victims.begin(), victims.begin() + dropCount,
                             victims.end(),
                             [](const Victim &a, const Victim &b) {
                                 if (a.tier != b.tier) return a.tier < b.tier;
                                 return a.score < b.score;
                             });
            std::map<Key, std::vector<size_t>> toErase;
            for (size_t i = 0; i < dropCount; ++i) {
                toErase[victims[i].key].push_back(victims[i].index);
            }
            for (auto &[key, indices] : toErase) {
                auto it = table.find(key);
                if (it == table.end()) continue;
                std::sort(indices.begin(), indices.end(), std::greater<size_t>());
                for (size_t idx : indices) {
                    if (idx < it->second.size()) {
                        it->second.erase(it->second.begin() + idx);
                        --total;
                    }
                }
                if (it->second.empty()) {
                    table.erase(it);
                }
            }
        }
    }

    void observe(const Scope &scope, Entry entry, const Context &ctx,
                 bool picked) {
        const Key key{scope, stem(entry)};
        const Scene training = scene.direct && scene.remaining
                                   ? scene.topic : Scene::None;
        auto &list = table[key];
        auto &u = curUndo();
        if (!u.buckets.contains(key))
            u.buckets.emplace(key, list);
        for (auto &e : list) {
            if (e.word == entry.word && e.before == entry.before &&
                e.code == entry.code &&
                (e.pinyin == entry.pinyin || e.pinyin.empty() ||
                 entry.pinyin.empty())) {
                // Singletons are visible for ten minutes. If the same process
                // survives overnight, allow a repeat on the next day.
                if (!e.durable() && age(ctx.now, e.updated) > day + day / 2) {
                    e = std::move(entry);
                    e.add(ctx, picked, training);
                    return;
                }
                // The signature uses capped frequency and day counts. Once
                // saturated, repeated commits need no re-selection of peers.
                if (key.second.front() == 'A' &&
                    (e.hits < 8 || e.lastDay != ctx.day || e.rejection > 0 ||
                     e.composite != entry.composite ||
                     age(ctx.now, e.updated) > 30 * day))
                    markChanged(scope);
                if (e.pinyin.empty())
                    e.pinyin = std::move(entry.pinyin);
                e.composite &= entry.composite;
                e.wordBoundary |= entry.wordBoundary;
                e.add(ctx, picked, training);
                return;
            }
        }
        const size_t cap = entry.before.empty() ? 96 : 24;
        if (list.size() >= cap) {
            auto weak = std::ranges::min_element(
                list, {}, [&](const Entry &e) {
                    const int tier =
                        e.longTerm() ? 2 : (e.durable() ? 1 : 0);
                    return std::pair<int, float>{tier, e.strength(ctx.now)};
                });
            if (key.second.front() == 'A') markChanged(scope);
            list.erase(weak);
            --total;
        }
        entry.add(ctx, picked, training);
        list.push_back(std::move(entry));
        ++total;
    }

    void evaluate(const Context &ctx, const Scope &scope, const Exposure &shown,
                  std::string_view word, std::string_view raw, bool picked) {
        auto &m = metrics[scope];
        if (!matches(scope, shown, ctx, generation) || shown.displayed.empty())
            return;
        if (shown.predict) {
            // A pass is neutral. Only score once the next commit is known.
            ++m.trials;
            const bool hit = top3(shown.displayed, word);
            const bool base = top3(shown.baseline, word);
            m.hits += hit;
            m.baselineHits += base;
            m.manual += hit && !picked;
            m.picked += picked;
            const int firstDelta = int(shown.displayed.front() == word) -
                int(!shown.baseline.empty() && shown.baseline.front() == word);
            m.improved += firstDelta > 0;
            m.worsened += firstDelta < 0;
            // A change inside the top three is invisible to the recall metric.
            m.trust = std::clamp(m.trust + (int(hit) - int(base)) * .06f +
                                     firstDelta * .025f, .5f, 1.25f);
        }
        for (const auto &s : shown.personal) {
            if (s.word != word || (!picked && !top3(shown.displayed, word)))
                continue;
            const size_t keys =
                s.pinyin.size() -
                std::count(s.pinyin.begin(), s.pinyin.end(), '\'');
            const bool shortened =
                !shown.predict && !raw.empty() && keys > raw.size() &&
                (shown.baseline.empty() || shown.baseline.front() != word);
            auto &u = curUndo();
            u.accepted = picked || shortened;
            if (shortened)
                ++m.shortcuts;
            if (picked)
                m.predictedChars += count(word);
            if (u.accepted && !s.pinyin.empty()) {
                // Full-spelling equivalent. Selection itself costs one tap.
                const size_t cost = raw.size() + 1;
                if (keys > cost)
                    m.saved += keys - cost;
            }
            break;
        }
    }

    void evictMetricIfFull(const Scope &incoming) {
        if (metrics.contains(incoming) || metrics.size() < 192)
            return;
        // Never evict the shared "*" scope! Evict the lowest-activity non-"*" scope.
        auto victim = metrics.end();
        uint64_t bestAct = UINT64_MAX;
        for (auto it = metrics.begin(); it != metrics.end(); ++it) {
            if (it->first.first == "*")
                continue;
            const uint64_t act = it->second.trials + it->second.picked +
                                 it->second.shortcuts + it->second.undos;
            if (act < bestAct) {
                bestAct = act;
                victim = it;
            }
        }
        if (victim != metrics.end()) {
            metrics.erase(victim);
        }
    }

    // A competing selection with the same spelling is much stronger evidence
    // than simply leaving an offered completion unused. Discount the skipped
    // top winner strongly and gently discount skipped rank 1..2 personal habits.
    void reconsider(const Scope &scope, const Exposure &shown,
                    std::string_view raw, std::string_view py) {
        auto &u = curUndo();
        if (shown.displayed.empty() || shown.personal.empty() ||
            shown.displayed.front() == u.chosen)
            return;
        const bool checkComposition = (raw.size() >= 2 && spells(raw, py));
        const size_t limit = std::min<size_t>(3, shown.displayed.size());
        for (size_t rankIdx = 0; rankIdx < limit; ++rankIdx) {
            const auto &dispWord = shown.displayed[rankIdx];
            if (dispWord == u.chosen)
                break;
            auto skipped = std::ranges::find(shown.personal, dispWord,
                                             &Suggestion::word);
            if (skipped == shown.personal.end())
                continue;
            const bool isPromotedTop = (rankIdx == 0 && skipped->promote);
            if (checkComposition && !skipped->pinyin.empty() &&
                !spells(raw, skipped->pinyin))
                continue;
            if (!isPromotedTop && !checkComposition && !shown.predict)
                continue;
            const bool contextual = skipped->reasons & ContextMatch;
            if (contextual && u.prefix.empty())
                continue;
            if (!contextual && raw.empty())
                continue;
            const Key key{scope, contextual
                                     ? nextBucketKey(u.prefix)
                                     : "A" + std::string(raw.substr(0, 1))};
            auto it = table.find(key);
            if (it == table.end())
                continue;
            const float rejDelta = isPromotedTop ? .85f : .30f;
            const float recScale = isPromotedTop ? .45f : .78f;
            if (!contextual) markChanged(scope);
            for (auto &e : it->second) {
                if (e.word != skipped->word)
                    continue;
                if (!skipped->pinyin.empty() && e.pinyin != skipped->pinyin)
                    continue;
                if (!contextual) {
                    if (!e.before.empty())
                        continue;
                } else {
                    const auto available =
                        std::min(count(u.prefix), count(e.before));
                    size_t matchLen = available;
                    while (matchLen &&
                           !u.prefix.ends_with(tail(e.before, matchLen)))
                        --matchLen;
                    if (matchLen == 0 ||
                        (matchLen < available && (matchLen < 2 || !e.durable())))
                        continue;
                }
                if (!u.buckets.contains(key))
                    u.buckets.emplace(key, it->second);
                e.recent *= recScale;
                e.rejection = std::min(6.f, e.rejection + rejDelta);
            }
        }
    }

    // Closed-loop negative feedback for zero-input prediction exposures:
    // when top-3 displayed personal predictions were ignored in favor of a
    // manually typed word outside top-3, gently dampen their recent strength
    // and increment rejection (recorded in undo.buckets for exact rollback).
    void penalizeIgnoredPrediction(const Scope &scope, const Exposure &shown,
                                   std::string_view actualWord) {
        if (!shown.predict || shown.displayed.empty() ||
            shown.personal.empty() || top3(shown.displayed, actualWord)) {
            return;
        }
        auto &u = curUndo();
        const size_t limit = std::min<size_t>(3, shown.displayed.size());
        auto applyInBucket = [&](const Key &key, std::string_view w,
                                 std::string_view py, float rejDelta,
                                 float recScale, auto &&matchEntry) {
            auto it = table.find(key);
            if (it == table.end()) {
                return;
            }
            for (auto &e : it->second) {
                if (e.word != w) {
                    continue;
                }
                if (!py.empty() && !e.pinyin.empty() && e.pinyin != py) {
                    continue;
                }
                if (!matchEntry(e)) {
                    continue;
                }
                if (!u.buckets.contains(key)) {
                    u.buckets.emplace(key, it->second);
                }
                e.recent *= recScale;
                e.rejection = std::min(6.f, e.rejection + rejDelta);
            }
        };
        for (size_t rankIdx = 0; rankIdx < limit; ++rankIdx) {
            const auto &dispWord = shown.displayed[rankIdx];
            if (dispWord.empty() || dispWord == actualWord) {
                continue;
            }
            auto skipped = std::ranges::find(shown.personal, dispWord,
                                             &Suggestion::word);
            if (skipped == shown.personal.end()) {
                continue;
            }
            const float rejDelta = (rankIdx == 0) ? .35f : .18f;
            const float recScale = (rankIdx == 0) ? .80f : .90f;
            if ((skipped->reasons & ContextMatch) && !u.prefix.empty()) {
                const auto matchBefore = [&](const Entry &e) {
                    if (e.before.empty() || !e.previous.empty()) {
                        return false;
                    }
                    const auto available =
                        std::min(count(u.prefix), count(e.before));
                    size_t matchLen = available;
                    while (matchLen &&
                           !u.prefix.ends_with(tail(e.before, matchLen))) {
                        --matchLen;
                    }
                    return matchLen > 0 &&
                           (matchLen == available ||
                            (matchLen >= 2 && e.durable()));
                };
                applyInBucket(
                    Key{scope, "N" + std::string(tail(u.prefix, 1))},
                    skipped->word, skipped->pinyin, rejDelta, recScale,
                    matchBefore);
                if (count(u.prefix) >= 2) {
                    applyInBucket(
                        Key{scope, "N" + std::string(tail(u.prefix, 2))},
                        skipped->word, skipped->pinyin, rejDelta, recScale,
                        matchBefore);
                }
            }
            if ((skipped->reasons & Trigram) &&
                !shown.context.previous.empty()) {
                applyInBucket(
                    Key{scope, "T" + shown.context.previous}, skipped->word,
                    skipped->pinyin, rejDelta, recScale, [&](const Entry &e) {
                        return e.previous == shown.context.previous &&
                               e.before == shown.context.penultimate;
                    });
            }
        }
    }

    // Exact two-word context and its one-word backoff share a bounded bucket.
    // Compute the conditional distribution before cutting to the top three.
    void predictTrigrams(const Context &ctx, float trust,
                         std::vector<Suggestion> &out) const {
        auto it = table.find({{ctx.app, ctx.role}, "T" + ctx.previous});
        if (it == table.end()) return;
        float biTotal = 0, triTotal = 0;
        auto weight = [&](const Entry &e) {
            return std::max(0.f, e.strength(ctx.now));
        };
        for (const auto &e : it->second) {
            if (!e.durable()) continue;
            const float w = weight(e);
            biTotal += w;
            if (e.before == ctx.penultimate) triTotal += w;
        }
        if (triTotal < 1.f || biTotal < 1.f) return;
        // One pseudo-observation from the lower order distribution.
        for (const auto &e : it->second) {
            if (e.before != ctx.penultimate || !e.durable()) continue;
            const float evidence = weight(e);
            if (evidence < 1.f) continue;
            float bi = 0;
            for (const auto &other : it->second)
                if (other.durable() && other.word == e.word) bi += weight(other);
            const float p = (evidence + bi / biTotal) / (triTotal + 1.f);
            const float score = trust * (1.45f + 3.25f * p);
            auto found = std::ranges::find(out, e.word, &Suggestion::word);
            // Do not add two bonuses for the same sequence of commits.
            if (found == out.end()) {
                out.push_back({e.word, e.pinyin, score, ContextMatch | Trigram,
                               e.hits, false, false});
            } else if (score > found->score) {
                found->score = score;
                found->reasons |= Trigram | ContextMatch;
                found->confirmations = e.hits;
            }
        }
    }

    // Read only exact context evidence from other opted-in applications.
    // Never import a word, opener, rank-zero promotion or foreign hit count.
    void breakTie(const Context &ctx, const std::string &prefix,
                  std::string_view raw, std::vector<Suggestion> &out) const {
        if (out.size() < 2 || ctx.role != 2 || peers.size() < 2 ||
            !peers.contains(ctx.app) || !ctx.backoffApp.empty() ||
            count(prefix) < 2 || out[0].score - out[1].score >= .12f)
            return;
        for (size_t i = 0; i < 2; ++i) {
            const auto &s = out[i];
            if (s.promote || s.partial || s.confirmations != 1 ||
                !(s.reasons & ContextMatch) || initials(s.pinyin) != raw)
                return;
        }
        const std::string key = nextBucketKey(prefix);
        float support[2]{};
        const Scene active = scene.active({ctx.app, ctx.role}, ctx.now);
        for (const auto &link : related(ctx.app, ctx.now)) {
            if (link.app.empty()) break;
            auto it = table.find({{link.app, ctx.role}, key});
            if (it == table.end()) continue;
            for (const auto &e : it->second) {
                if (e.composite || e.before != prefix || e.hits < 3 ||
                    e.rejection > 0) continue;
                const Scene preference = options.scenes && active != Scene::None
                                             ? e.preference(ctx.now) : Scene::None;
                if (preference != Scene::None && preference != active) continue;
                const float weight = .55f + .45f * link.similarity +
                                     (preference != Scene::None ? .15f : 0.f);
                for (size_t i = 0; i < 2; ++i)
                    if (e.word == out[i].word && e.pinyin == out[i].pinyin)
                        support[i] += weight * std::clamp(e.strength(ctx.now), 0.f, 3.f);
            }
        }
        if (support[1] - support[0] >= 1.f) {
            out[1].score += .12f;
            out[1].reasons |= Peer;
            std::swap(out[0], out[1]);
        }
    }
};

PinyinHabitMemory::PinyinHabitMemory() : d(std::make_unique<Impl>()) {}
PinyinHabitMemory::~PinyinHabitMemory() = default;
const PinyinHabitMemory::Options &PinyinHabitMemory::options() const {
    return d->options;
}
uint64_t PinyinHabitMemory::generation() const { return d->generation; }
size_t PinyinHabitMemory::size() const { return d->total; }

bool PinyinHabitMemory::isPeer(std::string_view app) const {
    return d->peers.contains(app);
}

std::string PinyinHabitMemory::closestPeer(const std::string &app,
                                            uint64_t now) const {
    if (!isPeer(app) || d->peers.size() < 2) return {};
    return d->related(app, now).front().app;
}

bool PinyinHabitMemory::setPeer(std::string_view app, bool enabled) {
    if (!validApp(app) || app == "*") return false;
    if (enabled) {
        if (d->peers.size() >= 32 && !isPeer(app)) return false;
        d->peers.try_emplace(std::string(app));
    } else {
        d->peers.erase(std::string(app));
    }
    d->invalidate();
    return true;
}

bool PinyinHabitMemory::setOption(std::string_view key, bool enabled) {
    if (key == "enabled")
        d->options.enabled = enabled;
    else if (key == "shortcuts")
        d->options.shortcuts = enabled;
    else if (key == "phrases")
        d->options.phrases = enabled;
    else if (key == "trigrams")
        d->options.trigrams = enabled;
    else if (key == "scenes")
        d->options.scenes = enabled;
    else if (key == "variableOrder")
        d->options.variableOrder = enabled;
    else if (key == "livingModel")
        d->options.livingModel = enabled;
    else
        return false;
    clearSession();
    return true;
}

uint64_t PinyinHabitMemory::commit(const Context &ctx, std::string_view before,
                                   std::string_view word,
                                   std::string_view pinyin,
                                   std::string_view raw, const Exposure &shown,
                                   bool prediction,
                                   const Exposure *composition,
                                   bool isTurnStart) {
    if (!d->options.enabled || !valid(ctx) || !safeWord(word, true)) {
        breakSequence();
        return 0;
    }
    const Scope scope{ctx.app, ctx.role};
    d->evictMetricIfFull(scope);
    auto &u = d->pushUndo();
    u.id = ++d->nextId;
    u.now = ctx.now;
    u.scope = scope;
    u.chain = d->chain;
    u.scene = d->scene;
    u.chosen = word;
    u.counters = d->metrics[scope];
    d->compact();
    d->evaluate(ctx, scope, shown, word, raw, prediction);
    if (composition && !composition->predict && !prediction) {
        d->evaluate(ctx, scope, *composition, word, raw, false);
    }
    std::string py(pinyin);
    if (prediction && matches(scope, shown, ctx, d->generation)) {
        for (const auto &s : shown.personal) {
            if (s.word == word)
                py = s.pinyin;
        }
    }
    auto code = initials(py);
    const size_t len = count(word);
    const bool aligned = code.size() == len && safeWord(word);
    if (!aligned) {
        py.clear();
        code.clear();
    }
    const auto prefix = anchor(before);
    u.prefix = prefix;
    u.penultimate = ctx.penultimate;
    u.previous = ctx.previous;
    if (aligned && !prediction && composition && !composition->predict &&
        matches(scope, *composition, ctx, d->generation)) {
        d->reconsider(scope, *composition, raw, py);
    }
    if (!prediction && shown.predict &&
        matches(scope, shown, ctx, d->generation)) {
        d->penalizeIgnoredPrediction(scope, shown, word);
    }
    // Some editors report a turn start while the engine still has a
    // confirmed prefix. Use the same boundary as openers. Message sends
    // and explicit resets already clear the transient scene separately.
    const bool opening = isTurnStart && prefix.empty();
    d->advanceScene(scope, ctx, word, code, opening, prediction);
    // Zero-input prediction picks must never self-reinforce shortcuts, openers,
    // trigrams, next-word habits, or synthetic phrase chains. Only telemetry,
    // transient scene, and the AdaptiveOrder context window advance.
    if (prediction) {
        if (ctx.role == 1 || !d->options.phrases) {
            d->adaptive.reset();
        } else if (d->options.trigrams && d->options.variableOrder &&
                   safeWord(word) && !ctx.previous.empty()) {
            d->adaptive.advanceContext(ctx, before, word);
        } else {
            d->adaptive.startCommit();
        }
        d->chain = {};
        return u.id;
    }
    const bool linked =
        d->options.phrases && ctx.role != 1 && !prefix.empty() &&
        !d->chain.text.empty() && d->chain.scope == scope &&
        age(ctx.now, d->chain.updated) <= chainWindow &&
        (prefix.ends_with(d->chain.text) || d->chain.text.ends_with(prefix));

    auto shortcut = [&](const std::string &text, const std::string &spelling,
                        bool composite) {
        if (!d->options.shortcuts)
            return;
        auto key = initials(spelling);
        if (key.size() < 2 || key.size() != count(text))
            return;
        Entry e;
        e.word = text;
        e.pinyin = spelling;
        e.code = key;
        e.composite = composite;
        d->observe(scope, e, ctx, prediction);
        // Only store nonstandard shortcuts actually selected more than once.
        // Never turn arbitrary ASCII, a typo in a long spelling, or a URL into
        // a shortcut.
        if (!composite && raw.size() >= 2 && raw.size() <= key.size() &&
            raw.front() == key.front() && letters(raw) &&
            !key.starts_with(raw) && !spells(raw, spelling)) {
            e.code = raw;
            e.composite = true;
            d->observe(scope, std::move(e), ctx, prediction);
        }
    };
    if (aligned)
        shortcut(std::string(word), py, false);
    // Record genuine start-of-turn commits into dedicated opener bucket 'O'
    // so openers() prioritizes real greeting/turn-start phrases over mid-turn words.
    if (opening && count(word) >= 2 && ctx.role != 1) {
        Entry oe;
        oe.word = std::string(word);
        d->observe(scope, std::move(oe), ctx, prediction);
    }
    if (ctx.role == 1 || !d->options.phrases) {
        d->adaptive.reset();
        d->chain = {};
        return u.id;
    }

    if (d->options.trigrams && d->options.variableOrder && safeWord(word) &&
        (!prediction || !ctx.previous.empty())) {
        d->adaptive.observe(ctx, before, word, prediction);
    } else {
        d->adaptive.startCommit();
    }
    if (d->options.trigrams && usablePair(ctx, before) &&
        safeWord(word) && word != ctx.previous) {
        Entry tri;
        tri.before = ctx.penultimate;
        tri.previous = ctx.previous;
        tri.word = word;
        tri.pinyin = py;
        d->observe(scope, std::move(tri), ctx, prediction);
    }
    auto recordNext = [&](std::string_view previous, std::string_view next,
                          std::string_view spelling, bool composite,
                          bool boundary = false) {
        if (previous.empty() || next.empty() || previous.ends_with(next))
            return;
        Entry e;
        e.before = tail(previous, 6);
        if (count(e.before) == 1 &&
            prediction_filter::isHighEntropyFunctionWord(e.before))
            return;
        e.word = next;
        e.pinyin = spelling;
        e.composite = composite;
        e.wordBoundary = boundary || count(e.before) == 1 ||
                         (!ctx.previous.empty() &&
                          ctx.previous == tail(e.before, 1));
        d->observe(scope, std::move(e), ctx, prediction);
    };
    if (!aligned) {
        if (!prefix.empty() && count(word) >= 2)
            recordNext(prefix, word, {}, false);
        d->chain = {};
        return u.id;
    }

    std::string text = linked ? d->chain.text : "";
    std::string spelling = linked ? d->chain.pinyin : "";
    std::vector<size_t> breaks = linked ? d->chain.wordBreaks : std::vector<size_t>{};
    // The editor may know preceding words outside our short chain. Preserve
    // them for disambiguation, but count the real seam only once.
    if (!prefix.empty())
        recordNext(prefix, word, py, false);
    const size_t prevChars = count(text);
    if (!spelling.empty())
        spelling += '\'';
    text.append(word);
    spelling += py;
    if (prevChars > 0) {
        breaks.push_back(prevChars);
    }
    const size_t total = count(text);
    if (total > maxChars) {
        const size_t trimmed = total - maxChars;
        text = tail(text, maxChars);
        for (size_t i = maxChars; i < total; ++i) {
            spelling.erase(0, spelling.find('\'') + 1);
        }
        std::vector<size_t> shifted;
        for (size_t b : breaks) {
            if (b > trimmed) shifted.push_back(b - trimmed);
        }
        breaks = std::move(shifted);
    }
    const size_t n = count(text);
    if (n > len)
        shortcut(text, spelling, true);
    // Split synthetic continuations ONLY at real committed word seams rather
    // than arbitrary mid-word character boundaries, preventing 1-hit fragments
    // from flooding the 4096 habit capacity.
    auto pyOffsetAtChar = [&](size_t charIdx) -> size_t {
        size_t off = 0;
        for (size_t c = 0; c < charIdx; ++c) {
            auto sep = spelling.find('\'', off);
            if (sep == std::string::npos) return std::string::npos;
            off = sep + 1;
        }
        return off;
    };
    for (size_t seam : breaks) {
        if (seam == 0 || seam >= n || n - seam == len)
            continue;
        const size_t pyOff = pyOffsetAtChar(seam);
        if (pyOff == std::string::npos)
            continue;
        const auto suffix = tail(text, n - seam);
        auto preceding =
            std::string_view(text).substr(0, text.size() - suffix.size());
        const bool seamIsOneCharWord =
            (seam == 1) ||
            (std::ranges::find(breaks, seam - 1) != breaks.end());
        recordNext(preceding, suffix,
                   std::string_view(spelling).substr(pyOff), true,
                   seamIsOneCharWord);
    }
    d->chain = {scope, std::move(text), std::move(spelling), std::move(breaks),
                ctx.now};
    return u.id;
}

bool PinyinHabitMemory::undo(uint64_t id, const Context &ctx) {
    if (!id || d->undoStack.empty())
        return false;
    const auto &top = d->undoStack.back();
    if (id != top.id || top.scope != Scope{ctx.app, ctx.role} ||
        age(ctx.now, top.now) > Impl::kUndoTtlSec)
        return false;
    auto u = std::move(d->undoStack.back());
    d->undoStack.pop_back();
    d->adaptive.undo(u.accepted);
    bool penalized = false;
    for (auto &[key, old] : u.buckets) {
        auto &bucket = d->table[key];
        d->total -= bucket.size();
        if (old.empty()) {
            d->table.erase(key);
            continue;
        }
        if (u.accepted) {
            for (auto &e : old) {
                if (e.word == u.chosen &&
                    (e.before.empty() || (!e.previous.empty()
                        ? e.previous == u.previous && e.before == u.penultimate
                        : u.prefix.ends_with(e.before)))) {
                    e.rejection = std::min(6.f, e.rejection + 1.8f);
                    penalized = true;
                }
            }
        }
        d->total += old.size();
        bucket = std::move(old);
    }
    // Zero-input prediction taps and opener taps do not write positive evidence
    // into d->table, so u.buckets may be empty; undoing an accepted prediction
    // must still apply rejection penalty to matching entries.
    if (u.accepted && !penalized && !u.chosen.empty()) {
        auto applyRejection = [&](const Key &key, auto &&pred) {
            if (auto it = d->table.find(key); it != d->table.end()) {
                for (auto &e : it->second) {
                    if (e.word == u.chosen && pred(e)) {
                        e.rejection = std::min(6.f, e.rejection + 1.8f);
                    }
                }
            }
        };
        if (!u.prefix.empty()) {
            applyRejection(
                Key{u.scope, nextBucketKey(u.prefix)},
                [&](const Entry &e) {
                    return !e.before.empty() && u.prefix.ends_with(e.before);
                });
        } else {
            applyRejection(
                Key{u.scope, "O"},
                [](const Entry &e) { return e.before.empty(); });
        }
        if (!u.previous.empty()) {
            applyRejection(
                Key{u.scope, "T" + u.previous},
                [&](const Entry &e) {
                    return e.previous == u.previous &&
                           e.before == u.penultimate;
                });
        }
    }
    d->chain = std::move(u.chain);
    d->scene = std::move(u.scene);
    d->markChanged(u.scope);
    auto &m = d->metrics[u.scope] = u.counters;
    if (u.accepted) {
        ++m.undos;
        m.trust = std::max(.5f, m.trust - .12f);
    }
    d->lastReasons.clear();
    return true;
}

void PinyinHabitMemory::rank(std::vector<Suggestion> &items) {
    std::sort(items.begin(), items.end(), [](const auto &a, const auto &b) {
        return a.score != b.score ? a.score > b.score : a.word < b.word;
    });
    // Repeated segments often unlock several lengths of one sentence.
    // Reserve only one slot for nested completions of the same prefix.
    size_t kept = 0;
    for (auto &candidate : items) {
        if (candidate.partial &&
            std::any_of(
                items.begin(), items.begin() + kept, [&](const Suggestion &s) {
                    return s.partial && (s.word.starts_with(candidate.word) ||
                                         candidate.word.starts_with(s.word));
                }))
            continue;
        if (&candidate != &items[kept])
            items[kept] = std::move(candidate);
        if (++kept == 3)
            break;
    }
    items.resize(kept);
    for (size_t i = 0; i < items.size(); ++i) {
        auto &s = items[i];
        const bool clear = items.size() < 2 || s.score - items[1].score >= .32f;
        s.promote = i == 0 && !s.partial && s.confirmations >= 2 && clear &&
                    s.score >= 2.15f &&
                    ((s.reasons & (ContextMatch | Topic)) ||
                     s.confirmations >= 4);
    }
}

std::vector<Suggestion>
PinyinHabitMemory::complete(const Context &ctx, std::string_view before,
                            std::string_view raw,
                            const TopicScore &topic) const {
    std::vector<Suggestion> out;
    if (!d->options.enabled || !valid(ctx) || raw.size() > 60 ||
        (!raw.empty() && !letters(raw)))
        return out;
    const Scope scope{ctx.app, ctx.role};
    const auto prefix = anchor(before);
    const std::string_view prevTok =
        !ctx.previous.empty() ? std::string_view(ctx.previous)
                              : std::string_view(prefix);
    const auto isPredictionEcho = [&](std::string_view w) -> bool {
        if (!raw.empty()) {
            return false;
        }
        if (prediction_filter::isInvalidPredictionTarget(w)) {
            return true;
        }
        if (prediction_filter::isImmediatePredictionEcho(
                prevTok, ctx.penultimate, w)) {
            return true;
        }
        return !prefix.empty() &&
               prediction_filter::isSuffixOverlapEcho(prefix, w);
    };
    const Scene active = d->scene.active(scope, ctx.now);
    float primaryTrust = 1.f;
    if (auto it = d->metrics.find(scope); it != d->metrics.end())
        primaryTrust = it->second.trust;
    auto visitScope = [&](const Scope &targetScope, float scopeWeight,
                          const std::string &key, bool next) {
        auto it = d->table.find({targetScope, key});
        if (it == d->table.end())
            return;
        float trust = scopeWeight;
        if (auto mit = d->metrics.find(targetScope); mit != d->metrics.end())
            trust *= mit->second.trust;
        for (const auto &e : it->second) {
            if (isPredictionEcho(e.word))
                continue;
            const auto elapsed = age(ctx.now, e.updated);
            // Require durability (hits >= 2) for next-word prediction (raw.empty())
            // or backoff scopes so a single incidental word pair never hijacks.
            if (!e.durable() && (raw.empty() || e.composite ||
                                 elapsed > session || scopeWeight < 0.99f))
                continue;
            if (!d->options.phrases && e.composite &&
                e.code == initials(e.pinyin))
                continue;
            const float evidence = e.strength(ctx.now);
            if (evidence < .12f)
                continue;
            uint32_t reason = elapsed < session ? Recent : Familiar;
            float score = std::min(2.8f, evidence) +
                          .12f * std::max(0.f, evidence - 2.8f);
            if (next) {
                const auto available = std::min(count(prefix), count(e.before));
                size_t matchLen = available;
                while (matchLen && !prefix.ends_with(tail(e.before, matchLen)))
                    --matchLen;
                // Back off from e.g. changing a subject to a shared two-Han
                // verb. One coincidental final character is too weak.
                if (matchLen < available) {
                    if (matchLen < 2 || !e.durable())
                        continue;
                    score -= .42f;
                }
                // For no-pinyin next-word prediction, a single-character match
                // must respect word boundaries on both current and stored sides:
                // "晚上->打游戏" must never trigger on "上", and "上->号" must
                // never trigger on "早上"/"车上", while "快 / 上 -> 号" and
                // standalone 1-char words backed by durable trigram/order state
                // (e.g. "... / 去 -> 开会") still match cleanly.
                if (raw.empty() && matchLen == 1) {
                    const auto lastChar = tail(prefix, 1);
                    if (prediction_filter::isHighEntropyFunctionWord(lastChar))
                        continue;
                    const bool currentBoundary =
                        count(prefix) == 1 || ctx.previous == lastChar;
                    const bool storedBoundary =
                        count(e.before) == 1 || e.wordBoundary;
                    if (!currentBoundary || !storedBoundary)
                        continue;
                }
                if (e.composite && count(e.word) > 4 && matchLen < 2 &&
                    e.hits < 3)
                    continue;
                score += .35f + .21f * std::min<size_t>(matchLen, 4);
                if (e.composite) {
                    score += .09f * std::min<size_t>(count(e.word), 5);
                    reason |= Phrase;
                }
                reason |= ContextMatch;
            } else {
                reason |= Shortcut;
            }
            bool partial = false;
            if (!raw.empty()) {
                const bool exact =
                    (!next && e.code == raw) || spells(raw, e.pinyin);
                if (!d->options.shortcuts && exact &&
                    raw.size() + count(e.word) - 1 != e.pinyin.size())
                    continue;
                partial = !exact && d->options.phrases && e.hits >= 3 &&
                          !e.pinyin.empty() && (next || raw.size() >= 2) &&
                          initials(e.pinyin).starts_with(raw);
                if ((!exact && !partial) || e.pinyin.empty())
                    continue;
                if (partial) {
                    score -= .75f - .045f * count(e.word);
                    reason |= Continuing | Phrase;
                }
                if (next)
                    reason |= Continuing;
            }
            if (active != Scene::None && scopeWeight == 1.f && !partial &&
                e.durable() && e.preference(ctx.now) == active) {
                score += .24f;
                reason |= SceneMatch;
            }
            score *= trust;
            auto existing = std::ranges::find(out, e.word, &Suggestion::word);
            Suggestion candidate{e.word, e.pinyin, score,  reason,
                                 e.hits, false,    partial};
            if (existing == out.end())
                out.push_back(std::move(candidate));
            else if (score > existing->score)
                *existing = std::move(candidate);
        }
    };
    const bool hasBackoff =
        !ctx.backoffApp.empty() && validApp(ctx.backoffApp) &&
        ctx.backoffApp != ctx.app;
    const Scope backoffScope{ctx.backoffApp, ctx.role};
    if (ctx.role != 1 && d->options.phrases && !prefix.empty()) {
        const std::string nk = nextBucketKey(prefix);
        visitScope(scope, 1.0f, nk, true);
        if (hasBackoff)
            visitScope(backoffScope, 0.78f, nk, true);
    }
    if (raw.size() >= 2 && d->options.shortcuts) {
        const std::string ak = "A" + std::string(raw.substr(0, 1));
        visitScope(scope, 1.0f, ak, false);
        if (hasBackoff)
            visitScope(backoffScope, 0.78f, ak, false);
    }
    if (raw.empty() && d->options.phrases && d->options.trigrams &&
        usablePair(ctx, before))
        d->predictTrigrams(ctx, primaryTrust, out);
    if (raw.empty()) {
        std::erase_if(out, [&](const Suggestion &s) {
            return isPredictionEcho(s.word);
        });
    }
    if (raw.empty() && ctx.role != 1 && d->options.phrases &&
        d->options.trigrams && d->options.variableOrder && !hasBackoff)
        d->adaptive.rerank(ctx, before, primaryTrust, out);
    if (topic && !out.empty()) {
        // Include close runners-up before cutting to the displayed top three.
        // Raise pre-topic truncation from 6 to 16 so 128d semantic/persona
        // signals can rescue lower-ranked habits in crowded buckets.
        if (out.size() > 16) {
            std::partial_sort(out.begin(), out.begin() + 16, out.end(),
                              [](const auto &a, const auto &b) {
                                  return a.score != b.score ? a.score > b.score
                                                            : a.word < b.word;
                              });
            out.resize(16);
        }
        for (auto &s : out) {
            const auto support = topic(s.word);
            if (support > .05f) {
                s.score += std::min(.6f, support) * primaryTrust;
                s.reasons |= Topic;
            }
        }
    }
    rank(out);
    if (!raw.empty() && d->options.phrases && d->options.shortcuts)
        d->breakTie(ctx, prefix, raw, out);
    if (!out.empty())
        d->lastReasons = out;
    return out;
}

uint64_t PinyinHabitMemory::latestEventSec() const {
    return std::max({d->chain.updated, d->scene.start,
                     d->adaptive.latestCommitSec()});
}

uint8_t PinyinHabitMemory::activeSceneId(const Context &ctx) const {
    if (!d->options.enabled || !d->options.scenes || !valid(ctx)) {
        return 0;
    }
    return static_cast<uint8_t>(d->scene.active({ctx.app, ctx.role}, ctx.now));
}

void PinyinHabitMemory::scoreCandidatesBatch(
    const Context &ctx, std::string_view before,
    std::span<const std::string_view> words,
    std::span<const std::string_view> pinyins,
    std::span<float> outBonuses,
    std::span<uint8_t> outOrders) const {
    const size_t n = std::min(words.size(), outBonuses.size());
    if (!n || !d->options.enabled || !valid(ctx) || ctx.role == 1) {
        return;
    }
    const Scope scope{ctx.app, ctx.role};
    float primaryTrust = 1.f;
    if (auto mit = d->metrics.find(scope); mit != d->metrics.end()) {
        primaryTrust = mit->second.trust;
    }

    // 1) Variable-order 2..6-gram sequence lift (AdaptiveOrder)
    if (d->options.phrases && d->options.trigrams && d->options.variableOrder) {
        d->adaptive.scoreBatch(ctx, before, primaryTrust, words, outBonuses,
                               outOrders);
    }

    // 2) Explicit T-trigram conditional lift (deduped via std::max with AdaptiveOrder)
    if (d->options.phrases && d->options.trigrams && usablePair(ctx, before)) {
        auto tit = d->table.find({scope, "T" + ctx.previous});
        if (tit != d->table.end()) {
            float biTotal = 0.f, triTotal = 0.f;
            auto weight = [&](const Entry &e) {
                return std::max(0.f, e.strength(ctx.now));
            };
            for (const auto &e : tit->second) {
                if (!e.durable()) continue;
                const float w = weight(e);
                biTotal += w;
                if (e.before == ctx.penultimate) triTotal += w;
            }
            if (triTotal >= 1.f && biTotal >= 1.f) {
                for (size_t i = 0; i < n; ++i) {
                    const auto w = words[i];
                    if (w.empty()) continue;
                    float triW = 0.f, biW = 0.f;
                    for (const auto &e : tit->second) {
                        if (!e.durable() || e.word != w) continue;
                        const float ew = weight(e);
                        biW += ew;
                        if (e.before == ctx.penultimate) triW += ew;
                    }
                    if (triW < 1.f) continue;
                    const float p = (triW + biW / biTotal) / (triTotal + 1.f);
                    const float lift =
                        std::min(1.85f, primaryTrust * (0.40f + 1.35f * p));
                    if (lift > outBonuses[i]) {
                        outBonuses[i] = lift;
                    }
                    if (i < outOrders.size() && outOrders[i] < 3) {
                        outOrders[i] = 3;
                    }
                }
            }
        }
    }

    // 3) Dynamic 5-scene classifier bonus (Work/Tech/Daily/Travel/Study)
    if (d->options.scenes) {
        const Scene active = d->scene.active(scope, ctx.now);
        if (active != Scene::None) {
            const auto prefix = anchor(before);
            const std::vector<Entry> *nBucket = nullptr;
            if (!prefix.empty()) {
                if (auto nit = d->table.find(
                        {scope, nextBucketKey(prefix)});
                    nit != d->table.end()) {
                    nBucket = &nit->second;
                }
            }
            // When pinyins is empty (next-word prediction mode), collect durable
            // scene-tagged words from this scope's 'A*' buckets once per batch
            // so dynamic 5-scene boosting also works in prediction mode!
            std::unordered_set<std::string_view> sceneShortcutWords;
            if (pinyins.empty()) {
                for (auto it = d->table.lower_bound({scope, "A"});
                     it != d->table.end() && it->first.first == scope &&
                     !it->first.second.empty() && it->first.second[0] == 'A';
                     ++it) {
                    for (const auto &e : it->second) {
                        if (e.durable() && e.preference(ctx.now) == active) {
                            sceneShortcutWords.insert(e.word);
                        }
                    }
                }
            }
            for (size_t i = 0; i < n; ++i) {
                const auto w = words[i];
                if (w.empty()) continue;
                bool matchedScene = (cue(w) == active) ||
                                    sceneShortcutWords.contains(w);
                if (!matchedScene && nBucket) {
                    for (const auto &e : *nBucket) {
                        if (e.word == w && e.durable() &&
                            e.preference(ctx.now) == active) {
                            matchedScene = true;
                            break;
                        }
                    }
                }
                if (!matchedScene && i < pinyins.size() &&
                    !pinyins[i].empty()) {
                    const auto init = initials(pinyins[i]);
                    if (!init.empty()) {
                        if (auto ait = d->table.find(
                                {scope, "A" + std::string(init.substr(0, 1))});
                            ait != d->table.end()) {
                            for (const auto &e : ait->second) {
                                if (e.word == w && e.durable() &&
                                    e.preference(ctx.now) == active) {
                                    matchedScene = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (matchedScene) {
                    outBonuses[i] =
                        std::min(2.35f, outBonuses[i] + 0.55f * primaryTrust);
                }
            }
        }
    }
}

std::vector<std::pair<std::string, float>>
PinyinHabitMemory::recallSequenceCandidates(const Context &ctx,
                                            std::string_view before,
                                            size_t maxResults) const {
    std::vector<std::pair<std::string, float>> out;
    if (!maxResults || !d->options.enabled || !d->options.phrases ||
        !valid(ctx) || ctx.role == 1) {
        return out;
    }
    const Scope scope{ctx.app, ctx.role};
    std::vector<std::string_view> candViews;
    candViews.reserve(32);
    const auto prefix = anchor(before);
    const std::string_view prevTok =
        !ctx.previous.empty() ? std::string_view(ctx.previous)
                              : std::string_view(prefix);
    auto addUnique = [&](std::string_view w) {
        if (w.empty() || prediction_filter::isInvalidPredictionTarget(w) ||
            prediction_filter::isImmediatePredictionEcho(prevTok,
                                                         ctx.penultimate, w) ||
            (!prefix.empty() &&
             prediction_filter::isSuffixOverlapEcho(prefix, w))) {
            return;
        }
        for (auto existing : candViews) {
            if (existing == w) return;
        }
        if (candViews.size() < 48) {
            candViews.push_back(w);
        }
    };
    if (d->options.trigrams && !ctx.previous.empty()) {
        if (auto tit = d->table.find({scope, "T" + ctx.previous});
            tit != d->table.end()) {
            for (const auto &e : tit->second) {
                if (e.durable() && e.strength(ctx.now) >= 0.5f) {
                    addUnique(e.word);
                }
            }
        }
    }
    if (!prefix.empty()) {
        if (auto nit =
                d->table.find({scope, nextBucketKey(prefix)});
            nit != d->table.end()) {
            for (const auto &e : nit->second) {
                if (e.durable() && e.strength(ctx.now) >= 0.5f) {
                    addUnique(e.word);
                }
            }
        }
    }
    if (candViews.empty()) {
        return out;
    }
    std::array<float, 48> bonuses{};
    std::array<uint8_t, 48> orders{};
    scoreCandidatesBatch(ctx, before, candViews, {},
                         std::span<float>(bonuses.data(), candViews.size()),
                         std::span<uint8_t>(orders.data(), candViews.size()));
    out.reserve(candViews.size());
    for (size_t i = 0; i < candViews.size(); ++i) {
        if (bonuses[i] >= 0.25f && orders[i] >= 2) {
            out.emplace_back(std::string(candViews[i]), bonuses[i]);
        }
    }
    std::sort(out.begin(), out.end(), [](const auto &a, const auto &b) {
        return a.second != b.second ? a.second > b.second : a.first < b.first;
    });
    if (out.size() > maxResults) {
        out.resize(maxResults);
    }
    return out;
}

std::vector<Suggestion>
PinyinHabitMemory::openers(const Context &ctx, size_t maxResults) const {
    std::vector<Suggestion> out;
    if (!d->options.enabled || !valid(ctx) || maxResults == 0)
        return out;
    auto scanScope = [&](const Scope &targetScope, float scopeWeight) {
        float trust = scopeWeight;
        if (auto it = d->metrics.find(targetScope); it != d->metrics.end())
            trust *= it->second.trust;
        // O(log N + K) range scan for this scope instead of O(N) full-table scan.
        for (auto it = d->table.lower_bound({targetScope, "A"});
             it != d->table.end() && it->first.first == targetScope; ++it) {
            const auto &stemStr = it->first.second;
            const bool isDedicatedOpener = (stemStr == "O");
            if (stemStr.empty() || (stemStr[0] != 'A' && !isDedicatedOpener))
                continue;
            for (const auto &e : it->second) {
                if (!e.durable() || !e.before.empty() || count(e.word) < 2 ||
                    e.openerDismissed)
                    continue;
                const float evidence = e.strength(ctx.now);
                if (evidence < 0.45f)
                    continue;
                uint32_t reason =
                    age(ctx.now, e.updated) < session ? Recent : Familiar;
                float score = std::min(2.8f, evidence) +
                              0.12f * std::max(0.f, evidence - 2.8f);
                if (isDedicatedOpener) {
                    // Strongly prefer true start-of-turn openers over incidental
                    // mid-sentence standalone words.
                    score += 0.40f;
                }
                if (e.composite) {
                    score += 0.14f * std::min<size_t>(count(e.word), 5);
                    reason |= Phrase;
                }
                score *= trust;
                auto existing =
                    std::ranges::find(out, e.word, &Suggestion::word);
                Suggestion cand{e.word, e.pinyin, score, reason, e.hits,
                                score >= 2.35f, false};
                if (existing == out.end())
                    out.push_back(std::move(cand));
                else if (score > existing->score)
                    *existing = std::move(cand);
            }
        }
    };
    scanScope({ctx.app, ctx.role}, 1.0f);
    if (!ctx.backoffApp.empty() && validApp(ctx.backoffApp) &&
        ctx.backoffApp != ctx.app) {
        scanScope({ctx.backoffApp, ctx.role}, 0.78f);
    }
    std::sort(out.begin(), out.end(), [](const auto &a, const auto &b) {
        return a.score != b.score ? a.score > b.score : a.word < b.word;
    });
    if (out.size() > maxResults)
        out.resize(maxResults);
    return out;
}

uint64_t PinyinHabitMemory::acceptOpener(const Context &ctx,
                                         std::string_view word) {
    if (!d->options.enabled || !valid(ctx) || !safeWord(word, true) ||
        count(word) < 2)
        return 0;
    const Scope scope{ctx.app, ctx.role};
    d->evictMetricIfFull(scope);
    auto &u = d->pushUndo();
    u.id = ++d->nextId;
    u.now = ctx.now;
    u.scope = scope;
    u.chain = d->chain;
    d->chain = {};
    u.scene = d->scene;
    d->adaptive.startCommit();
    d->advanceScene(scope, ctx, word, {}, true, true);
    u.chosen = word;
    u.counters = d->metrics[scope];
    u.accepted = true;
    d->compact();

    // Tapping a zero-prefix opener chip is a prediction pick: do NOT reinforce
    // or synthesize positive evidence in bucket 'O' (prevents self-reinforcement
    // collapse). Undo still applies rejection penalty to matching 'O' entries
    // without touching 'A' shortcuts.
    auto &m = d->metrics[scope];
    ++m.picked;
    m.predictedChars += count(word);
    return u.id;
}

bool PinyinHabitMemory::forgetOpener(const Context &ctx,
                                     std::string_view word) {
    if (word.empty() || !valid(ctx))
        return false;
    const Scope scope{ctx.app, ctx.role};
    bool removed = false;
    auto eraseInScope = [&](const Scope &s) {
        for (auto it = d->table.lower_bound({s, "A"});
             it != d->table.end() && it->first.first == s;) {
            const auto &st = it->first.second;
            if (st == "O") {
                const size_t n = std::erase_if(
                    it->second,
                    [&](const Entry &e) {
                        return e.before.empty() && e.word == word;
                    });
                if (n > 0) {
                    d->total -= n;
                    removed = true;
                }
                if (it->second.empty()) {
                    it = d->table.erase(it);
                    continue;
                }
            } else if (!st.empty() && st[0] == 'A') {
                // Suppress from openers() WITHOUT deleting the user's pinyin
                // 'A*' shortcut entry!
                for (auto &e : it->second) {
                    if (e.before.empty() && e.word == word &&
                        !e.openerDismissed) {
                        e.openerDismissed = true;
                        removed = true;
                    }
                }
            }
            ++it;
        }
    };
    eraseInScope(scope);
    if (!ctx.backoffApp.empty() && validApp(ctx.backoffApp) &&
        ctx.backoffApp != ctx.app) {
        eraseInScope({ctx.backoffApp, ctx.role});
    }
    if (removed) {
        d->invalidate();
    }
    return removed;
}

void PinyinHabitMemory::breakSequence() {
    d->adaptive.reset();
    d->scene = {};
    d->chain = {};
    d->undoStack.clear();
}

void PinyinHabitMemory::clearSession() {
    d->invalidate();
    d->adaptive.clearSession();
    for (auto &[_, list] : d->table) {
        d->total -=
            std::erase_if(list, [](const Entry &e) { return !e.durable(); });
    }
    std::erase_if(d->table, [](const auto &row) { return row.second.empty(); });
}

void PinyinHabitMemory::clear() {
    d->invalidate();
    d->adaptive.clear();
    d->table.clear();
    d->peers.clear();
    d->metrics.clear();
    d->total = 0;
}

void PinyinHabitMemory::forget(std::string_view word) {
    if (word.empty())
        return;
    d->invalidate();
    d->adaptive.forget(word);
    for (auto &[_, list] : d->table) {
        d->total -= std::erase_if(list, [&](const Entry &e) {
            return e.word.find(word) != std::string::npos ||
                   e.before.find(word) != std::string::npos ||
                   (e.before + e.previous + e.word).find(word) != std::string::npos;
        });
    }
    std::erase_if(d->table, [](const auto &row) { return row.second.empty(); });
}

void PinyinHabitMemory::clearApp(std::string_view app) {
    d->invalidate();
    d->adaptive.clearApp(app);
    const std::string appStr(app);
    d->peers.erase(appStr);
    for (auto it = d->table.lower_bound({{appStr, 0}, ""});
         it != d->table.end() && it->first.first.first == appStr;) {
        d->total -= it->second.size();
        it = d->table.erase(it);
    }
    for (auto it = d->metrics.lower_bound({appStr, 0});
         it != d->metrics.end() && it->first.first == appStr;) {
        it = d->metrics.erase(it);
    }
}

void PinyinHabitMemory::mergeApp(std::string_view from, std::string_view to) {
    if (from == to || !validApp(to))
        return;
    const uint64_t savedNow = d->lastUndoNow();
    d->invalidate();
    d->adaptive.merge(from, to);
    const std::string fromStr(from);
    for (auto it = d->table.lower_bound({{fromStr, 0}, ""});
         it != d->table.end() && it->first.first.first == fromStr;) {
        auto key = it->first;
        key.first.first = to;
        auto &dest = d->table[key];
        uint64_t maxUpdated = savedNow;
        for (const auto &o : dest)
            maxUpdated = std::max(maxUpdated, o.updated);
        for (const auto &o : it->second)
            maxUpdated = std::max(maxUpdated, o.updated);
        for (auto &e : it->second) {
            auto duplicate = std::ranges::find_if(dest, [&](const Entry &o) {
                return o.word == e.word && o.before == e.before &&
                       o.code == e.code &&
                       (o.pinyin == e.pinyin || o.pinyin.empty() ||
                        e.pinyin.empty());
            });
            if (duplicate != dest.end()) {
                const uint64_t refNow =
                    std::max({duplicate->updated, e.updated, maxUpdated});
                auto decayPair = [&](const Entry &en, float &rOut, float &sOut) {
                    const float days =
                        static_cast<float>(age(refNow, en.updated)) / day;
                    rOut = en.recent * std::exp(-days / 2.f);
                    sOut = en.stable *
                           std::exp(-days / (en.distinctDays >= 3 ? 90.f : 14.f));
                };
                float rA = 0.f, sA = 0.f, rB = 0.f, sB = 0.f;
                decayPair(*duplicate, rA, sA);
                decayPair(e, rB, sB);
                duplicate->recent = std::min(4.f, rA + rB);
                duplicate->stable = std::min(24.f, sA + sB);
                duplicate->hits = std::min(255, duplicate->hits + e.hits);
                duplicate->distinctDays =
                    std::min(255, std::max(duplicate->distinctDays,
                                           e.distinctDays));
                duplicate->lastDay = std::max(duplicate->lastDay, e.lastDay);
                duplicate->updated = std::max(duplicate->updated, e.updated);
                duplicate->wordBoundary |= e.wordBoundary;
                duplicate->openerDismissed &= e.openerDismissed;
                if (duplicate->pinyin.empty() && !e.pinyin.empty())
                    duplicate->pinyin = e.pinyin;
                if (!duplicate->votes && e.votes)
                    duplicate->votes = e.votes;
                --d->total;
            } else {
                const size_t cap = e.before.empty() ? 96u : 24u;
                if (dest.size() < cap) {
                    dest.push_back(std::move(e));
                } else {
                    const uint64_t refNow = std::max(e.updated, maxUpdated);
                    auto weak = std::ranges::min_element(
                        dest, {},
                        [&](const Entry &o) { return o.strength(refNow); });
                    if (weak != dest.end() &&
                        e.strength(refNow) > weak->strength(refNow)) {
                        *weak = std::move(e);
                    }
                    --d->total;
                }
            }
        }
        it = d->table.erase(it);
    }
    for (auto it = d->metrics.lower_bound({fromStr, 0});
         it != d->metrics.end() && it->first.first == fromStr; ++it) {
        const auto &scope = it->first;
        const auto &m = it->second;
        auto &dest = d->metrics[{std::string(to), scope.second}];
        if (m.trials) {
            const double total = double(dest.trials) + double(m.trials);
            dest.trust += (m.trust - dest.trust) * (double(m.trials) / total);
        }
        dest.trials += m.trials;
        dest.hits += m.hits;
        dest.improved += m.improved;
        dest.worsened += m.worsened;
        dest.baselineHits += m.baselineHits;
        dest.picked += m.picked;
        dest.manual += m.manual;
        dest.undos += m.undos;
        dest.saved += m.saved;
        dest.shortcuts += m.shortcuts;
        dest.predictedChars += m.predictedChars;
    }
    clearApp(from);
}

// Tagged extensions of the existing profile. Older readers ignore unknown
// records. No active chain, exposures, original keystrokes or undo log on disk.
void PinyinHabitMemory::save(std::ostream &out) const {
    const auto &o = d->options;
    out << "H4\toptions " << o.enabled << ' ' << o.shortcuts << ' ' << o.phrases
        << ' ' << o.trigrams << ' ' << o.scenes << ' ' << o.variableOrder
        << ' ' << o.livingModel << '\n';
    d->adaptive.save(out);
    for (const auto &[peer, _] : d->peers) out << "H4\tpeer " << peer << '\n';
    for (const auto &[key, bucket] : d->table) {
        for (const auto &e : bucket) {
            if (!e.durable())
                continue;
            out << (e.previous.empty() ? "H4\tentry " : "H4\ttri ")
                << key.first.first << ' ' << key.first.second
                << ' ' << std::quoted(e.word) << ' ' << std::quoted(e.pinyin)
                << ' ' << std::quoted(e.code) << ' ' << std::quoted(e.before)
                << ' ' << e.updated << ' ' << e.hits << ' ' << e.distinctDays
                << ' ' << e.lastDay << ' ' << e.recent << ' ' << e.stable << ' '
                << e.rejection << ' ' << e.composite;
            if (!e.previous.empty()) out << ' ' << std::quoted(e.previous);
            const unsigned flags =
                (e.wordBoundary ? 1u : 0u) | (e.openerDismissed ? 2u : 0u);
            if (e.votes || flags) {
                out << ' ' << e.votes;
                if (flags) out << ' ' << flags;
            }
            out << '\n';
        }
    }
    for (const auto &[scope, m] : d->metrics) {
        if (!m.trials && !m.shortcuts && !m.undos && !m.picked)
            continue;
        out << "H4\tstats " << scope.first << ' ' << scope.second << ' '
            << m.trials << ' ' << m.hits << ' ' << m.baselineHits << ' '
            << m.picked << ' ' << m.manual << ' ' << m.undos << ' ' << m.saved
            << ' ' << m.shortcuts << ' ' << m.predictedChars << ' ' << m.trust
            << ' ' << m.improved << ' ' << m.worsened << '\n';
    }
}

void PinyinHabitMemory::loadRecord(std::istream &in) {
    std::string kind;
    if (!(in >> kind))
        return;
    if (kind == "options") {
        Options o;
        if (in >> o.enabled >> o.shortcuts >> o.phrases) {
            if (!(in >> o.trigrams)) o.trigrams = true;
            if (!(in >> o.scenes)) o.scenes = true;
            if (!(in >> o.variableOrder)) o.variableOrder = false;
            if (!(in >> o.livingModel)) o.livingModel = true;
            d->options = o;
        }
        return;
    }
    if (kind == "peer") {
        std::string app;
        if (in >> app) setPeer(app, true);
        return;
    }
    Scope scope;
    if (!(in >> scope.first >> scope.second) || !validApp(scope.first) ||
        scope.second < 0 || scope.second > 3)
        return;
    if (kind == "ng") {
        d->adaptive.load(in, scope.first, scope.second,
                         [](std::string_view token) { return safeWord(token); });
        return;
    }
    if (kind == "stats" && d->metrics.size() < 192) {
        Counters m;
        if (in >> m.trials >> m.hits >> m.baselineHits >> m.picked >>
                m.manual >> m.undos >> m.saved >> m.shortcuts >>
                m.predictedChars >> m.trust &&
            m.hits <= m.trials && m.baselineHits <= m.trials &&
            m.trust >= .5f && m.trust <= 1.25f) {
            if (!(in >> m.improved >> m.worsened) || m.improved > m.trials ||
                m.worsened > m.trials - m.improved)
                m.improved = m.worsened = 0;
            d->metrics[scope] = m;
        }
        return;
    }
    if ((kind != "entry" && kind != "tri") || d->total >= capacity)
        return;
    Entry e;
    if (!(in >> std::quoted(e.word) >> std::quoted(e.pinyin) >>
          std::quoted(e.code) >> std::quoted(e.before) >> e.updated >> e.hits >>
          e.distinctDays >> e.lastDay >> e.recent >> e.stable >> e.rejection >>
          e.composite))
        return;
    if (!safeWord(e.word, true) || !e.updated || e.hits < 2 || e.hits > 255 ||
        e.distinctDays < 1 || e.distinctDays > e.hits || e.pinyin.size() > 70 ||
        !(e.recent >= 0 && e.recent <= 4 && e.stable >= 0 && e.stable <= 24 &&
          e.rejection >= 0 && e.rejection <= 6))
        return;
    if (!e.pinyin.empty() &&
        (!safeWord(e.word) || initials(e.pinyin).size() != count(e.word)))
        return;
    if (kind == "tri") {
        if (scope.second == 1 || !(in >> std::quoted(e.previous)) ||
            !safeWord(e.previous) || !safeWord(e.before) || !safeWord(e.word) ||
            !e.code.empty() || e.composite) return;
    } else if (e.before.empty()) {
        const bool isStandaloneOpener =
            e.pinyin.empty() && e.code.empty() && count(e.word) >= 2;
        const bool isValidShortcut =
            !e.pinyin.empty() && letters(e.code) && e.code.size() >= 2 &&
            e.code.size() <= maxChars && e.code.front() == e.pinyin.front();
        if (!isStandaloneOpener && !isValidShortcut)
            return;
    } else if (!e.code.empty() || !safeWord(e.before) || count(e.before) > 6)
        return;
    unsigned votes = 0;
    if (scope.second != 1 && e.previous.empty() && (in >> votes) &&
        votes <= 0x7fff) {
        if (!e.composite) e.votes = uint16_t(votes);
        unsigned flags = 0;
        if (in >> flags) {
            e.wordBoundary = (flags & 1u) != 0;
            e.openerDismissed = (flags & 2u) != 0;
        }
    }
    if (!e.code.empty()) d->markChanged(scope);
    auto &list = d->table[{scope, stem(e)}];
    auto dup = std::ranges::find_if(list, [&](const Entry &o) {
        return o.word == e.word && o.before == e.before && o.code == e.code &&
               (o.pinyin == e.pinyin || o.pinyin.empty() || e.pinyin.empty());
    });
    if (dup != list.end()) {
        if (e.hits >= dup->hits)
            *dup = std::move(e);
        ++d->generation;
        return;
    }
    if (list.size() >= (e.before.empty() ? 96u : 24u))
        return;
    list.push_back(std::move(e));
    ++d->total;
    ++d->generation;
}

void PinyinHabitMemory::writeDashboard(std::ostream &out,
                                       const Context &) const {
    Counters sum;
    for (const auto &[_, m] : d->metrics) {
        sum.trials += m.trials;
        sum.hits += m.hits;
        sum.baselineHits += m.baselineHits;
        sum.picked += m.picked;
        sum.improved += m.improved;
        sum.worsened += m.worsened;
        sum.manual += m.manual;
        sum.undos += m.undos;
        sum.saved += m.saved;
        sum.shortcuts += m.shortcuts;
        sum.predictedChars += m.predictedChars;
    }
    size_t durable = 0;
    for (const auto &[_, list] : d->table) {
        for (const auto &e : list) {
            durable += e.durable();
        }
    }
    const auto &o = d->options;
    const auto b = [](bool v) { return v ? "true" : "false"; };
    out << "{\"enabled\":" << b(o.enabled)
        << ",\"shortcuts\":" << b(o.shortcuts)
        << ",\"phrases\":" << b(o.phrases)
        << ",\"trigrams\":" << b(o.trigrams)
        << ",\"scenes\":" << b(o.scenes)
        << ",\"variableOrder\":" << b(o.variableOrder)
        << ",\"livingModel\":" << b(o.livingModel)
        << ",\"orderBytes\":" << d->adaptive.bytes()
        << ",\"improved\":" << sum.improved << ",\"worsened\":" << sum.worsened
        << ",\"entries\":" << d->total << ",\"durable\":" << durable
        << ",\"trials\":" << sum.trials
        << ",\"hits\":" << sum.hits << ",\"baselineHits\":" << sum.baselineHits
        << ",\"picked\":" << sum.picked << ",\"manual\":" << sum.manual
        << ",\"undos\":" << sum.undos << ",\"saved\":" << sum.saved
        << ",\"shortcutHits\":" << sum.shortcuts
        << ",\"predictedChars\":" << sum.predictedChars << ",\"reasons\":[";
    bool first = true;
    for (const auto &r : d->lastReasons) {
        if (!first)
            out << ',';
        first = false;
        out << "{\"word\":\"" << escapeHabitJson(r.word)
            << "\",\"flags\":" << r.reasons
            << ",\"order\":" << r.order
            << ",\"confirmations\":" << r.confirmations << "}";
    }
    out << "],\"byApp\":[";
    first = true;
    for (const auto &[s, m] : d->metrics) {
        if (!m.trials && !m.shortcuts && !m.undos && !m.picked)
            continue;
        if (!first)
            out << ',';
        first = false;
        out << "{\"appId\":\"" << escapeHabitJson(s.first)
            << "\",\"role\":" << s.second
            << ",\"trials\":" << m.trials << ",\"hits\":" << m.hits
            << ",\"baselineHits\":" << m.baselineHits
            << ",\"improved\":" << m.improved << ",\"worsened\":" << m.worsened
            << ",\"trust\":" << m.trust << "}";
    }
    out << "]}";
}

} // namespace libime
