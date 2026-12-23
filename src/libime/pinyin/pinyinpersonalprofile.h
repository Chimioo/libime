/*
 * SPDX-FileCopyrightText: 2026 Chimioo
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#ifndef _FCITX_LIBIME_PINYIN_PINYINPERSONALPROFILE_H_
#define _FCITX_LIBIME_PINYIN_PINYINPERSONALPROFILE_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <istream>
#include <memory>
#include <optional>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>
#include <libime/pinyin/libimepinyin_export.h>
#include <libime/pinyin/pinyinhabits.h>
#include <libime/pinyin/pinyinliving.h>
#include <libime/pinyin/pinyintap.h>
#include <libime/pinyin/pinyinusertwin.h>

namespace libime {

class ShuangpinProfile;

enum class PinyinCorrectionOpType : uint8_t {
    Sub = 1,
    Double = 2,
    Swap = 3,
    Insert = 4,
    Omit = 5,
};

enum class InputRole : uint8_t {
    General = 0,
    SearchQuery = 1,
    ShortMessage = 2,
    LongText = 3,
    Count = 4,
};

enum class TouchPosture : uint8_t {
    Portrait = 0,
    Landscape = 1,
    Count = 2,
};

struct LIBIMEPINYIN_EXPORT PinyinCorrectionOp {
    PinyinCorrectionOpType type;
    char typed = '\0';
    char intended = '\0';

    uint32_t packedKey() const {
        return (static_cast<uint32_t>(type) << 16) |
               (static_cast<uint32_t>(static_cast<unsigned char>(typed)) << 8) |
               static_cast<uint32_t>(static_cast<unsigned char>(intended));
    }

    static std::optional<PinyinCorrectionOp> fromPackedKey(uint32_t key);
};

enum class PinyinCorrectionFeedback : uint8_t {
    None,
    Accepted,
    Selected,
    Rejected,
    Undone,
};

/// Classify a single-error relationship between raw typed syllable and target syllable.
LIBIMEPINYIN_EXPORT std::optional<PinyinCorrectionOp>
extractCorrectionOp(std::string_view rawSyl, std::string_view targetSyl);

class HistoryBigram;
class PinyinPersonalProfilePrivate;

/**
 * \brief Lean, single-authority per-user learning store for:
 *  1) Adaptive 2D per-key touch Gaussians & physical graze calibration
 *  2) Key-op correction bias, candidate frecency ('P'/'R'), backtrack learning
 *  3) Scoped PinyinHabitMemory (phrases, shortcuts, next-word, openers)
 *  4) L0 ephemeral entities, L3 staging phrase buffer, mixed-case memory
 */
class LIBIMEPINYIN_EXPORT PinyinPersonalProfile {
public:
    PinyinPersonalProfile();
    ~PinyinPersonalProfile();
    PinyinPersonalProfile(const PinyinPersonalProfile &) = delete;
    PinyinPersonalProfile &operator=(const PinyinPersonalProfile &) = delete;

    /// Scoped read-only scoring batch cache that hoists clock_gettime() and
    /// optionally binds the leading previous word for contextual Viterbi scoring.
    class LIBIMEPINYIN_EXPORT ScoringBatchGuard {
    public:
        explicit ScoringBatchGuard(const PinyinPersonalProfile &profile,
                                   std::string_view leadingPrevWord = {},
                                   bool suppressPersonal = false);
        ~ScoringBatchGuard();
        ScoringBatchGuard(const ScoringBatchGuard &) = delete;
        ScoringBatchGuard &operator=(const ScoringBatchGuard &) = delete;
        ScoringBatchGuard(ScoringBatchGuard &&other) noexcept;
        ScoringBatchGuard &operator=(ScoringBatchGuard &&) = delete;

    private:
        const PinyinPersonalProfile *profile_ = nullptr;
        std::string_view savedPrevWord_;
        bool savedSuppressPersonal_ = false;
    };

    ScoringBatchGuard
    beginScoringBatch(std::string_view leadingPrevWord = {},
                      bool suppressPersonal = false) const;
    std::string_view batchLeadingPrevWord() const;
    bool batchPersonalSuppressed() const;

    void beginCommitTick();

    // --- Correction Key-Op & Exact Margin Adaptation ---
    void recordCorrection(std::span<const PinyinCorrectionOp> confirmedOps,
                          std::span<const PinyinCorrectionOp> rejectedOps,
                          PinyinCorrectionFeedback feedback =
                              PinyinCorrectionFeedback::None,
                          float confirmationWeight = 1.0F);
    float corrToleranceBias() const;
    float scoreCorrectionOp(const PinyinCorrectionOp &op) const;

    // --- Candidate Frecency ('P' / 'R' / 'X' contextual) & Pairwise Feedback ---
    void recordCandidateSelection(std::string_view rawInput,
                                  std::string_view targetPinyin,
                                  std::string_view chosenWord,
                                  std::string_view skippedTopWord,
                                  std::string_view skippedTopPinyin,
                                  bool wasCorrection,
                                  bool skippedTopWasCorrection = false,
                                  std::string_view prevWord = {});
    /// Record an intra-sentence contextual homophone preference
    /// `(prevWord, targetPinyin) -> chosenWord` (optionally penalizing
    /// `skippedWord`) without polluting global unigram preferences.
    void recordContextualCandidatePair(std::string_view prevWord,
                                       std::string_view targetPinyin,
                                       std::string_view chosenWord,
                                       std::string_view skippedWord = {});
    void recordSkippedCandidates(
        std::string_view rawInput,
        std::span<const std::pair<std::string, std::string>> skippedPinyinWords,
        std::string_view prevWord = {});

    /// Zero-allocation hot-path lookup using encoded binary pinyin bytes.
    float scoreNodePinyinPrefEncoded(std::string_view encodedPinyin,
                                     std::string_view word) const;
    /// Zero-allocation contextual transition lookup `(prevWord, encodedPinyin) -> word`.
    float scoreNodeContextualEncoded(std::string_view prevWord,
                                     std::string_view encodedPinyin,
                                     std::string_view word) const;
    bool hasEncodedContextualPrefs() const;
    /// Contextual homophone disambiguation boost `(prevWord, targetPinyin) -> word`.
    float scoreContextualCandidate(std::string_view prevWord,
                                   std::string_view targetPinyin,
                                   std::string_view word) const;
    /// Lattice-level word boost combining encoded-pinyin preference, word-level
    /// Mio-HBT UserTwin (Persona + 24-dim Topic + HPYP), and L0 ephemeral entity
    /// rescue so multi-node sentences rescue homophones inside the lattice.
    float scoreNodeLatticeBoost(std::string_view encodedPinyin,
                                std::string_view word) const;
    float scoreCandidate(std::string_view rawInput,
                         std::string_view targetPinyin, std::string_view word,
                         bool includeRawPref = true,
                         bool includePinyinPref = true) const;
    float rawPreferenceHits(std::string_view rawInput,
                            std::string_view word) const;
    float pinyinPreferenceHits(std::string_view targetPinyin,
                               std::string_view word) const;

    // --- Backtrack Typo Learning ---
    bool recordBacktrackCorrection(std::string_view failedRaw,
                                   std::string_view finalRaw,
                                   std::string_view targetPinyin,
                                   std::string_view chosenWord,
                                   bool learnKeyOps);
    float scoreBacktrackMatch(std::string_view rawInput,
                              std::string_view targetPinyin,
                              std::string_view word) const;
    float backtrackMatchStrength(std::string_view rawInput,
                                 std::string_view word) const;

    struct BacktrackInjection {
        std::string word;
        std::string targetPinyin;
        float score = 0.0F;
    };
    std::vector<BacktrackInjection>
    backtrackMatchesForRaw(std::string_view rawInput,
                           size_t maxResults = 2) const;

    struct BacktrackSubstringRewrite {
        std::string rewrittenRaw;
        std::string word;
        std::string targetPinyin;
        float score = 0.0F;
    };
    /// Sub-word backtrack rewrite (prefix/middle/suffix) when a learned >=4-char
    /// typo occurs inside a longer pinyin input (e.g. "womne" inside "womnequ").
    std::vector<BacktrackSubstringRewrite>
    backtrackSubstringRewrites(std::string_view rawInput,
                               size_t maxResults = 2) const;

    /// Apply a verified homophone in-editor replacement (`before -> after`)
    /// directly into C++ 'P' (and contextual 'X' when prevWord is available)
    /// candidate preferences. Requires explicit `pinyin`.
    void recordEditorReplacement(std::string_view before,
                                 std::string_view after,
                                 std::string_view pinyin,
                                 std::string_view prevWord = {});

    // --- Unified Personal Score Fusion ---
    struct UnifiedPersonalScore {
        float total = 0.0F;
        float postLatticeDelta = 0.0F;
    };
    UnifiedPersonalScore scoreUnifiedCandidate(
        std::string_view rawInput, std::string_view targetPinyin,
        std::string_view word, bool useCandLearn, bool useBacktrackLearn,
        float alreadyAppliedLatticeBoost = 0.0F,
        bool isSingleNode = true,
        float contextualScore = 0.0F,
        float alreadyAppliedCtxY = 0.0F,
        float nodeTwinResidual = 0.0F,
        size_t nodeCount = 1) const;

    // --- Closed-Loop 2D Per-Key Touch Spatial Model ---
    bool recordTouchCommit(std::string_view rawInput,
                           std::string_view targetPinyin,
                           std::span<const PinyinTapHint> tapHints,
                           bool isShuangpin = false,
                           bool wasCorrection = false,
                           bool skipTwinMotor = false,
                           const ShuangpinProfile *spProfile = nullptr);
    float calibratedGrazeScore(const PinyinTapHint &hint,
                               char primaryCh) const;
    /// Single-pass O(26) personalized Mahalanobis delta-costs for nearby keys.
    /// Keys outside the local window keep their prior delta passed in by caller.
    bool personalizedSpatialDeltas(const PinyinTapHint &hint,
                                   std::array<float, 26> &outDeltas,
                                   char prevCh = '\0') const;
    std::optional<float> personalizedSpatialDelta(const PinyinTapHint &hint,
                                                  char targetCh) const;
    uint8_t personalizedTopKeys(
        const PinyinTapHint &hint,
        std::array<PinyinTapCandidate, PinyinTapHint::MaxCandidates> &out) const;
    bool hasLearnedSpatialModel() const;
    std::pair<float, float> keyGaussianMean(char c) const;
    std::tuple<float, float, float> keyGaussianCov(char c) const;
    void setTouchPosture(TouchPosture posture);
    TouchPosture touchPosture() const;
    void resetSpatialModel();

    // --- Scoped Habit Memory (Phrases, Shortcuts, Next-Word, Openers) ---
    PinyinHabitMemory &habits();
    const PinyinHabitMemory &habits() const;
    PinyinHabitMemory::Context habitContext() const;
    bool isolateTransitions() const;

    // --- Mio-HBT Hierarchical Bayesian User Twin ---
    PinyinUserTwin &userTwin();
    const PinyinUserTwin &userTwin() const;
    PinyinUserTwin::Context twinContext() const;

    // --- Living v2 On-Device Neural Predictor (L0 INT8 + L1/L2/L3a) ---
    PinyinLivingModel &living();
    const PinyinLivingModel &living() const;
    PinyinLivingModel::Context livingContext() const;

    // --- Mixed-Script / English Case-Preference Memory ---
    void observeMixedWord(std::string_view word);
    std::string preferredMixedCase(std::string_view lowerAscii) const;

    // --- L0 Zero-Shot Ephemeral Entity Priming (in-memory only) ---
    void primeEphemeralEntity(std::string_view word, float boost = 1.45F,
                              uint64_t ttlSec = 240);
    void primeEphemeralEntityWithPinyin(std::string_view word,
                                        std::string_view pinyin,
                                        float boost = 1.45F,
                                        uint64_t ttlSec = 240);
    struct EphemeralMatch {
        std::string word;
        std::string pinyin;
        float boost = 0.0F;
    };
    std::vector<EphemeralMatch>
    matchEphemeralEntities(std::string_view strippedInput,
                           size_t maxResults = 4) const;
    bool isEphemeralEntity(std::string_view word) const;
    float scoreEphemeralEntity(std::string_view word) const;
    void clearEphemeralEntities();
    size_t ephemeralEntityCount() const;
    bool isKnownPersonalWord(std::string_view word) const;

    // --- Lightweight Per-App Scoping & Input Role Metadata ---
    void setActiveApp(std::string_view appId);
    std::string activeApp() const;
    std::string resolvedActiveApp() const;
    bool isActiveAppIsolated() const;
    void setActiveInputRole(InputRole role);
    void setLivingPeer(int peer);
    InputRole activeInputRole() const;
    void setCandidateLearningEnabled(bool enabled);
    bool candidateLearningEnabled() const;
    InputRole inferredAppInputRole(std::string_view appId,
                                   InputRole reportedRole) const;
    void recordCommitStats(std::string_view appId, std::string_view word,
                           int displayedRank);
    void setAppIsolated(std::string_view appId, bool isolated);
    bool setPredictionIsolated(std::string_view appId, bool isolated);
    bool setAppPeer(std::string_view appId, bool enabled);
    bool mergeAppProfile(std::string_view sourceAppId,
                         std::string_view targetAppId);
    bool clearAppProfile(std::string_view appId);

    // --- L3 Staging Phrase Buffer (observe -> 2x confirm -> promote) ---
    bool observeCompositePhrase(std::string_view targetPinyin,
                                std::string_view word);
    bool hasStagingPhrase(std::string_view targetPinyin,
                          std::string_view word) const;
    void rejectStagingPhrase(std::string_view targetPinyin,
                             std::string_view word);
    bool removeStagingPhrase(std::string_view targetPinyin,
                             std::string_view word);
    bool promoteStagingPhrase(std::string_view targetPinyin,
                              std::string_view word);
    std::optional<std::pair<std::string, std::string>>
    stagingPhraseForInput(std::string_view strippedPinyin) const;
    size_t stagingPhraseCount() const;

    // --- Forget / Undo / Persistence / Dashboard ---
    void forgetWord(std::string_view word);
    bool forgetContextualPref(std::string_view prevWord,
                              std::string_view pinyin, std::string_view word);
    /// Roll back candidate/backtrack preferences for one segment of a
    /// multi-partial commit without double-counting commit-level undo metrics
    /// or invoking UserTwin sentence-level undo.
    void unlearnPartialCandidate(std::string_view rawInput,
                                 std::string_view targetPinyin,
                                 std::string_view committedWord,
                                 std::string_view prevWord = {});
    void unlearnCommit(std::string_view rawInput, std::string_view targetPinyin,
                       std::string_view committedWord, bool wasCorrection,
                       std::span<const PinyinCorrectionOp> correctionOps,
                       bool wasTop1 = false,
                       std::string_view failedBacktrackRaw = {},
                       std::string_view prevWord = {});
    /// Record local Stage-Loss Attribution counters (graph / trie / lattice /
    /// rerank / undo) for offline/dashboard telemetry.
    enum class LossStage : uint8_t {
        Graph = 0,
        Trie = 1,
        Lattice = 2,
        Rerank = 3,
        Undo = 4,
    };
    void recordStageLoss(LossStage stage);
    void clear();

    std::string exportDashboardJson() const;

    void load(std::istream &in);
    void save(std::ostream &out) const;

    size_t opCount() const;
    size_t candidatePrefCount() const;
    size_t contextualPrefCount() const;
    size_t backtrackCount() const;
    size_t learnedSpatialKeyCount() const;
    uint64_t scoringRevision() const;

private:
    friend class PinyinIME;
    void bindHistory(HistoryBigram &history);
    std::unique_ptr<PinyinPersonalProfilePrivate> d_ptr;
};

} // namespace libime

#endif // _FCITX_LIBIME_PINYIN_PINYINPERSONALPROFILE_H_
