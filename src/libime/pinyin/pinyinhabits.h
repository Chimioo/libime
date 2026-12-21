// SPDX-License-Identifier: LGPL-2.1-or-later
#pragma once

#include <cstdint>
#include <functional>
#include <iosfwd>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <libime/pinyin/libimepinyin_export.h>

namespace libime {

// All calls run on the input engine thread. No timers, I/O or inference on
// the key path.
class LIBIMEPINYIN_EXPORT PinyinHabitMemory {
public:
    struct Context {
        std::string app;
        int role = 0;
        uint64_t now = 0;
        int day = 0;
        /// Optional secondary scope for hierarchical backoff (e.g. persona
        /// scope or "*" when the active app is non-isolated). Empty disables
        /// cross-scope fallback (strict isolation).
        std::string backoffApp;
        // Exact token boundaries from the engine, never guessed from editor text.
        std::string penultimate{}, previous{};
    };
    enum Reason : uint32_t {
        Recent = 1,
        ContextMatch = 2,
        Phrase = 8,
        Shortcut = 16,
        Topic = 32,
        Continuing = 64,
        Familiar = 128,
        Trigram = 256,
        Peer = 512,
        SceneMatch = 1024,
        VariableOrder = 2048
    };
    struct Suggestion {
        std::string word;
        std::string pinyin;
        float score = 0;
        uint32_t reasons = 0;
        int confirmations = 0;
        bool promote = false;
        bool partial = false;
        int order = 0;
    };
    // Attached to an input context, consumed once by the *next* real commit.
    // Actual ranks are sampled after any Android rerank.
    struct Exposure {
        std::vector<std::string> baseline;
        std::vector<std::string> displayed;
        std::vector<Suggestion> personal;
        Context context;
        bool predict = true;
        uint64_t generation = 0;
    };
    struct Options {
        bool enabled = true;
        bool shortcuts = true;
        bool phrases = true;
        bool trigrams = true;
        bool scenes = true;
        bool variableOrder = false;
        bool livingModel = true;
    };

    PinyinHabitMemory();
    ~PinyinHabitMemory();
    const Options &options() const;
    bool setOption(std::string_view key, bool enabled);
    bool setPeer(std::string_view app, bool enabled);
    bool isPeer(std::string_view app) const;
    std::string closestPeer(const std::string &app, uint64_t now) const;
    uint64_t generation() const;

    // before contains committed words preceding this selection, never preedit.
    uint64_t commit(const Context &ctx, std::string_view before,
                    std::string_view word, std::string_view pinyin,
                    std::string_view raw, const Exposure &exposure,
                    bool prediction = false,
                    const Exposure *composition = nullptr,
                    bool isTurnStart = false);
    bool undo(uint64_t id, const Context &ctx);
    using TopicScore = std::function<float(std::string_view)>;
    std::vector<Suggestion> complete(const Context &ctx,
                                     std::string_view before,
                                     std::string_view raw = {},
                                     const TopicScore &topic = {}) const;

    /// Zero-allocation batch contextual sequence & dynamic scene scorer for
    /// composing and prediction candidate pools (AdaptiveOrder 2..6-gram +
    /// T-trigram backoff + 5-scene classifier).
    void scoreCandidatesBatch(
        const Context &ctx, std::string_view before,
        std::span<const std::string_view> words,
        std::span<const std::string_view> pinyins,
        std::span<float> outBonuses,
        std::span<uint8_t> outOrders = {}) const;

    /// Recall durable sequence continuations (from T-trigram & N-suffix buckets,
    /// scored by AdaptiveOrder 2..6-gram + Scene) to augment next-word prediction
    /// beyond zh_CN.lm.predict's static 2-gram top-15.
    std::vector<std::pair<std::string, float>>
    recallSequenceCandidates(const Context &ctx, std::string_view before,
                             size_t maxResults = 8) const;

    /// Latest commit timestamp observed by habit/sequence/scene state.
    uint64_t latestEventSec() const;
    /// Active dynamic scene id (0=None, 1=Work, 2=Tech, 3=Daily, 4=Travel, 5=Study).
    uint8_t activeSceneId(const Context &ctx) const;
    /// Zero-prefix start-of-turn openers weighted by (app, role) and durable
    /// recency.
    std::vector<Suggestion> openers(const Context &ctx,
                                    size_t maxResults = 5) const;
    /// Reinforce an opener chip accepted directly by the user.
    /// Returns an undo handle that can be passed to undo().
    uint64_t acceptOpener(const Context &ctx, std::string_view word);
    /// Forget an opener (or standalone habit) in the active scope (e.g. from
    /// inline long-press dismiss on the Smart Openers bar).
    bool forgetOpener(const Context &ctx, std::string_view word);
    void breakSequence();
    void clearSession();
    void clear();
    void forget(std::string_view word);
    void clearApp(std::string_view app);
    void mergeApp(std::string_view from, std::string_view to);
    void save(std::ostream &out) const;
    void loadRecord(std::istream &in);
    void writeDashboard(std::ostream &out, const Context &ctx) const;
    size_t size() const;

private:
    static void rank(std::vector<Suggestion> &items);
    struct Impl;
    std::unique_ptr<Impl> d;
};

} // namespace libime
