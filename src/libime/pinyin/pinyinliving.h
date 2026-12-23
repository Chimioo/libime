// SPDX-License-Identifier: LGPL-2.1-or-later
#pragma once

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <libime/pinyin/libimepinyin_export.h>

namespace libime {

/**
 * \brief On-device Living Neural Next-Word & 1-3 Key Prefix Engine (Living v2).
 *
 * Architecture:
 *   - L0: Frozen 5.79 MiB INT8 4-layer Compositional Causal Nano-Transformer
 *         with KV-Cache (loaded asynchronously on a background thread).
 *   - L1: Scoped exact personal continuations (1..3-gram + OOV phrases).
 *   - L2: Surprise-gated INT8 episodic vector cache (supports OOV phrases).
 *   - L3a: Cold-start warmup-gated low-rank semantic residual adapter
 *          (closed-form online update, zero backbone backpropagation).
 *
 * Thread safety: Model loading happens asynchronously on a worker thread.
 * All prediction, learning, undo, forget, and persistence calls run on the
 * input engine thread.
 */
class LIBIMEPINYIN_EXPORT PinyinLivingModel {
public:
    struct Context {
        std::string app;
        int role = 0; // 1 = SearchQuery (excluded)
        uint64_t now = 0;
        int peer = 0; // 0 = default, 1..6 = user-selected app-local slots
    };

    struct Prediction {
        std::string word;
        std::string pinyin;
        float prob = 0.0F;
        bool isPersonal = false;
        bool isOov = false;
    };

    struct Stats {
        bool ready = false;
        bool loading = false;
        size_t scopes = 0;
        size_t episodes = 0;
        size_t updates = 0;
        size_t bytes = 0;
    };

    PinyinLivingModel();
    ~PinyinLivingModel();
    PinyinLivingModel(const PinyinLivingModel &) = delete;
    PinyinLivingModel &operator=(const PinyinLivingModel &) = delete;

    /// Start loading MIO2 INT8 model asynchronously. Safe to call once at startup.
    void loadModelAsync(const std::string &path);
    /// Synchronous load (for unit tests and native tools).
    bool loadModelSync(const std::string &path);
    bool isReady() const;

    /// Observe a committed word/sentence on the engine thread.
    /// `isPredictionPick == true` advances context and light L1 counts without
    /// reinforcing L3a neural weights (prevents echo-chamber self-feeding).
    /// Returns a monotonic commit ID (0 if skipped) usable with `undoCommit`.
    uint64_t observeCommit(const Context &ctx,
                           std::span<const std::string> priorWords,
                           std::string_view committedText,
                           std::string_view targetPinyin,
                           bool isPredictionPick = false);

    /// Observe pre-segmented lattice words with their decoded full pinyin
    /// directly (avoids greedy re-segmentation mismatches on multi-word commits).
    uint64_t observeCommitSegments(
        const Context &ctx, std::span<const std::string> priorWords,
        std::span<const std::pair<std::string, std::string>>
            committedWordsWithPinyin,
        bool isPredictionPick = false);

    /// Apply gentle negative feedback when top-ranked zero-input predictions
    /// were displayed to the user and ignored in favor of a manually typed
    /// commit outside the displayed top-3.
    void observePredictionIgnored(
        const Context &ctx, std::span<const std::string> priorWords,
        std::span<const std::string> displayedTop,
        std::string_view actualCommitted);

    /// Zero-key next-word prediction fusing L0 INT8 + L1 + L2 + L3a with strict
    /// anti-echo gating. `nativeCandidates` are always scored alongside the
    /// Top-4096 shortlist and personal pools.
    std::vector<Prediction>
    predictNext(const Context &ctx,
                std::span<const std::string> sentenceWords,
                std::span<const std::string_view> nativeCandidates,
                size_t maxResults = 8,
                bool *outEndLikely = nullptr) const;

    /// 1-3 key lowercase pinyin prefix & Jianpin completion reusing the cached
    /// context query vector (zero extra Transformer runs when context matches).
    std::vector<Prediction>
    completePrefix(const Context &ctx,
                   std::span<const std::string> sentenceWords,
                   std::string_view rawPinyin,
                   size_t maxResults = 3) const;

    /// One locally repeated multi-word tail for a verified manual prefix.
    std::string predictContinuation(const Context &ctx,
                                    std::span<const std::string> prior) const;
    /// Mark an explicit send or punctuation boundary, then break the sequence.
    void finishClause(const Context &ctx);

    /// Whole-word hypotheses for the decoder, with exact syllable initials.
    std::vector<Prediction> recallInitials(const Context &ctx,
                                           std::span<const std::string> prior,
                                           std::string_view raw) const;

    std::vector<Prediction> recallSpelling(const Context &ctx, std::string_view raw) const;
    void clearPeer(std::string_view app, int peer);

    /// Score homophones with L0/L3a and L1. committedCount excludes any
    /// partially selected words, allowing verified reuse of the longer clause.
    void scoreCandidatesBatch(const Context &ctx,
                              std::span<const std::string> sentenceWords,
                              std::span<const std::string_view> candidates,
                              std::span<float> outLogLifts,
                              size_t committedCount = 0) const;

    /// Return bounded recency evidence only for exact word/pronunciation pairs.
    /// This volatile session is separate from the persisted app profile.
    void scoreTopicsBatch(const Context &ctx,
                          std::span<const std::string_view> candidates,
                          std::span<const std::string_view> pinyins,
                          std::span<float> out) const;
    /// Discard volatile context on focus, privacy, app or role boundaries.
    void endSession();

    /// Accept one verified editor replacement for the most recent manual commit.
    bool observeRewrite(const Context &ctx, uint64_t commitId,
                        std::string_view before, std::string_view after);
    void scoreStyleBatch(const Context &ctx, bool opener,
                         std::span<const std::string_view> words,
                         std::span<float> lifts) const;
    /// Roll back the latest commit, including style and rewrite votes.
    bool undoLastCommit(const Context &ctx);
    /// Roll back only if the most recent commit matches `expectedCommitId`
    /// (or any latest commit if `expectedCommitId == 0`).
    bool undoCommit(const Context &ctx, uint64_t expectedCommitId);
    /// End the clause (send or punctuation), retaining session topic mentions.
    void breakSequence();
    /// Forget a phrase across all layers, including rewrites (all scopes).
    void forgetWord(std::string_view word);
    /// Clear user state for a single app scope.
    void clearApp(std::string_view app);
    /// Merge user state from one app scope into another.
    void mergeApp(std::string_view fromApp, std::string_view toApp);
    /// Clear all learned user state (keeps loaded L0 backbone intact).
    void clearUserState();

    /// Compact binary persistence for per-user L1/L2/L3a state (separate from
    /// static MIO2 model weights).
    bool saveUserState(std::ostream &out) const;
    bool loadUserState(std::istream &in);

    Stats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> d_;
};

} // namespace libime
