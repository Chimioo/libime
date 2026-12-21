/*
 * SPDX-FileCopyrightText: 2026 Fcitx5 for Android Contributors
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#ifndef _FCITX_LIBIME_PINYIN_PINYINUSERTWIN_H_
#define _FCITX_LIBIME_PINYIN_PINYINUSERTWIN_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>
#include <libime/pinyin/libimepinyin_export.h>
#include <libime/pinyin/pinyinencoder.h>
#include <libime/pinyin/pinyintap.h>

namespace libime {

/// Implicit physical grip states inferred online from touch kinematics.
enum class MotorGrip : uint8_t {
    TwoThumb = 0,
    RightOneHand = 1,
    LeftOneHand = 2,
    Landscape = 3,
    Count = 4,
};

/**
 * \brief Mio-HBT (Hierarchical Bayesian User Twin)
 *
 * Single-authority, zero-LLM, sub-50us on-device personalized learning engine:
 *  1) Sticky Cross-App Latent Persona Filter (belief b_t(z) + BMA scoring)
 *  2) Hierarchical Pitman-Yor (HPYP) Memory + int8 Private Semantic Field
 *     (Online Signed-SPMI micro-embeddings + 1-hop direct SPMI graph)
 *  3) Hierarchical Kalman Session Drift + 4-Grip Auto-Inference +
 *     Co-Articulation Undershoot + EM-Attributed Asymmetric Soft Phonology
 *  4) Cognitive Micro-Signals (Hesitation Latency, Prosodic Pause Rhythm,
 *     Typed-Slot Pattern Mining, Circadian 8-band Time Priors)
 *  5) Counterfactual Safety-Locked Meta-Controller (per-channel trust gates &
 *     persona-adaptive exact protection)
 *
 * All hot-path queries run on the input engine thread with zero I/O and bounded
 * memory (~250-350 KB total). Sensitive/password fields must be bypassed by
 * callers before calling observe/pulse methods.
 */
class LIBIMEPINYIN_EXPORT PinyinUserTwin {
public:
    static constexpr size_t kMaxPersonas = 8;
    static size_t embeddingDimension();
    static constexpr size_t kTimeBandCount = 8;

    enum class RerankMode : uint8_t {
        Compose = 0,
        Predict = 1,
        Count = 2,
    };

    enum class RerankChannel : uint8_t {
        Persona = 0,
        TopicGraph = 1,
        TopicEmbed = 2,
        Hpyp = 3,
        Circadian = 4,
        Pref = 5,
        Sequence = 6,
        Ephemeral = 7,
        Count = 8,
    };

    struct Context {
        std::string app;
        int role = 0;
        uint64_t now = 0;
        int day = 0;
        uint8_t timeBand = 0; // 0..7: (weekend ? 4 : 0) + quarterOfDay
        bool isolated = false;
    };

    struct CommitObservation {
        Context ctx;
        std::string_view beforeText;
        std::string_view word;
        std::string_view targetPinyin;
        std::string_view rawInput;
        std::string_view skippedTopWord;
        std::span<const PinyinTapHint> tapHints;
        int displayedRank = 0;
        bool wasCorrection = false;
        bool isPrediction = false;
        bool isShuangpin = false;
        bool isLandscape = false;
        float chooseLatencyMs = 0.0F;
        float avgKeyDtMs = 0.0F;
        float selfInfo = 0.0F; // <= 0 falls back to built-in salience filter
        std::string_view runnerUpWord;
        std::span<const std::string_view> segmentWords;
        // Optional pre-commit external channel features for unified online
        // pairwise rerank weight learning (all default to 0.0F).
        float chosenPrefScore = 0.0F;
        float competitorPrefScore = 0.0F;
        float chosenSeqScore = 0.0F;
        float competitorSeqScore = 0.0F;
        float chosenEphScore = 0.0F;
        float competitorEphScore = 0.0F;
    };

    struct SoftPhonologyArc {
        PinyinInitial initial = PinyinInitial::Invalid;
        PinyinFinal final_ = PinyinFinal::Invalid;
        float log10Cost = -1.5F;
        uint16_t ruleId = 0;
    };

    struct SlotSuggestion {
        std::string word;
        std::string pinyin;
        std::string pattern;
        float score = 0.0F;
        int hits = 0;
    };

    struct PhraseProposal {
        std::string text;
        std::string pinyin;
        int hits = 0;
        int distinctDays = 0;
        uint8_t timeBandMask = 0;
    };

    struct JianpinSuggestion {
        std::string word;
        std::string pinyin;
        float score = 0.0F;
        int hits = 0;
        int distinctDays = 0;
    };

    struct ChannelBreakdown {
        float persona = 0.0F;
        float topic = 0.0F;
        float topicGraph = 0.0F;
        float topicEmbed = 0.0F;
        float hpyp = 0.0F;
        float circadian = 0.0F;
        float total = 0.0F;
    };

    struct AlignedTap {
        char trueKey = '\0';
        char prevKey = '\0';
        PinyinTapHint hint;
        bool isSwap = false;
    };

    struct MotorKeySnapshot {
        float meanDx = 0.0F;
        float meanDy = 0.0F;
        float varX = 0.1764F;
        float varY = 0.2304F;
        float covXY = 0.0F;
        float samples = 0.0F;
    };

    PinyinUserTwin();
    ~PinyinUserTwin();
    PinyinUserTwin(const PinyinUserTwin &) = delete;
    PinyinUserTwin &operator=(const PinyinUserTwin &) = delete;

    /// Compute 8-bit circadian band (0..7) from Unix epoch seconds (local time).
    static uint8_t computeTimeBand(uint64_t epochSec);

    // --- Switches & Governance ---
    void setEnabled(bool enabled);
    bool enabled() const;
    bool setChannelEnabled(std::string_view channel, bool enabled);
    bool channelEnabled(std::string_view channel) const;

    // --- Online Context & Observation (Fast Path) ---
    /// Update active app isolation scope for scope-aware Twin scoring.
    void setActiveScope(std::string_view app, bool isolated);
    /// Drop transient topic evidence immediately when the input role changes.
    void resetTopicContext();

    /// Advance sticky persona belief & refresh active semantic field from
    /// editor text / recent conversation turns (non-sensitive only).
    void onContextPulse(
        const Context &ctx, std::string_view contextText,
        bool isMessageBoundary = false,
        std::span<const std::string_view> preSegmentedWords = {});

    /// Record a real committed word/phrase across all 5 Mio-HBT sub-engines.
    void observeCommit(const CommitObservation &obs);

    /// Reinforce a Typed-Slot completion accepted via prediction or habit recall
    /// (also updates session context and credits channel 4 trust).
    void reinforceSlotSelection(const Context &ctx, std::string_view beforeText,
                                std::string_view word,
                                std::string_view pinyin = {},
                                bool isExplicitSelection = true);

    /// Direct touch-only update (for callers invoking recordTouchCommit
    /// independently of full commit observations).
    void observeTouchOnly(std::string_view rawInput,
                          std::string_view targetPinyin,
                          std::span<const PinyinTapHint> tapHints,
                          bool isLandscape, uint64_t now = 0);

    /// Unified motor touch update accepting pre-aligned taps (covers full
    /// pinyin, adjacent swaps, jianpin, shuangpin, and 1-char insert/omit).
    void observeAlignedTaps(std::span<const AlignedTap> taps, bool isLandscape,
                            uint64_t now = 0, bool recordUndoSnap = false,
                            bool evalCounterfactual = false);

    /// Reset transient Kalman session drift without altering learned Gaussians
    /// (e.g. when toggling or repositioning a floating keyboard).
    void resetSessionDrift();

    /// Observe a backtracked phonology typo (`failedRaw` -> `targetPinyin`)
    /// so backtracked accent habits (e.g. zidao -> zhidao) train soft phonology.
    void observeBacktrackPhonology(std::string_view failedRaw,
                                   std::string_view targetPinyin,
                                   std::string_view word, int day = 0);

    /// Notify posture switch (Portrait <-> Landscape) to reset transient Kalman
    /// session drift cleanly across orientations.
    void notifyPostureChanged(bool isLandscape);

    /// Roll back the most recent commit across belief, Kalman drift, grip,
    /// HPYP, personas, and apply counterfactual regret penalty to channels
    /// that boosted the undone word.
    bool observeUndo(std::string_view undoneWord, bool wasCorrection);

    /// Observe deferred in-editor micro-edits (e.g. deleting trailing '。',
    /// homophone replacement, mixed-case/spacing fix) to refine active persona
    /// stylistic signature.
    void observeEditorEdit(std::string_view before, std::string_view after);

    /// Slow-path background consolidation (called on keyboard hide / save):
    /// updates micro-embeddings, merges duplicate personas, compacts
    /// tables, and refreshes common-phrase proposals.
    void consolidateIdle();

    // --- Real-Time Scoring Queries (Const, Zero I/O, < 50us) ---
    /// Score a word's alignment with the active semantic field + 1-hop
    /// SPMI co-occurrence graph. Directly backs PinyinHabitMemory::TopicScore.
    float scoreTopicWord(std::string_view word) const;

    /// Score a word under Bayesian Model Averaging over active latent personas.
    float scorePersonaWord(std::string_view word) const;

    /// Score a word's HPYP burstiness & durable-table prior.
    float scoreHpypPrior(std::string_view word, uint64_t cachedNow = 0) const;

    /// Unified counterfactual-gated log10 residual for candidate ranking.
    ChannelBreakdown scoreCandidateTwin(std::string_view word,
                                        uint64_t cachedNow = 0,
                                        bool isPredict = false) const;

    /// Ultra-fast lattice-node Twin residual lookup (cached active persona/topic
    /// + HPYP, zero wall-clock syscalls when cachedNow > 0).
    float scoreCandidateTwinFast(std::string_view word,
                                 uint64_t cachedNow = 0,
                                 bool isPredict = false) const;

    /// Bounded online pairwise rerank channel weight for Compose or Predict.
    float rerankWeight(RerankMode mode, RerankChannel ch) const;
    std::array<float, static_cast<size_t>(RerankChannel::Count)>
    rerankWeights(RerankMode mode) const;

    /// Zero-shot 128-dim semantic scene generalization against the active
    /// dynamic scene prototype (sceneId 1..5: Work, Tech, Daily, Travel, Study).
    float scoreSceneSemantic(uint8_t activeSceneId, std::string_view word,
                             bool isPredict = false) const;

    /// Fast O(1) membership check in the active scope's HPYP or semantic vocabulary
    /// (used to keep personal phrases intact when segmenting surrounding context).
    bool hasKnownWordInActiveScope(std::string_view word) const;

    /// Pure int8 SIMD semantic recall of top-K active-scope personal words
    /// aligned with the current multi-scale session context (for prediction recall).
    std::vector<std::pair<std::string, float>>
    recallSemanticCandidates(std::string_view excludeWord,
                             size_t maxResults = 6) const;

    /// Circadian time-band affinity bonus [0, 0.85] for zero-prefix openers.
    float scoreOpenerTimeBand(std::string_view word, uint8_t timeBand) const;

    /// Circadian time-band affinity bonus [0, 0.22] for composing & prediction
    /// homophone disambiguation when a durable word is time-specific.
    float scoreCircadianAffinity(std::string_view word,
                                 uint8_t timeBand = 255) const;

    /// BMA-weighted mixed-script rate [0, 1] of active mature personas, or < 0
    /// if no mature persona exists yet (used to modulate SpellCandidate margin).
    float activePersonaMixedRate() const;

    /// Persona-adaptive exact-protection margin delta in [-0.25, +0.35].
    float exactProtectMarginDelta() const;

    /// Directional soft phonology transitions (Empirical Bayes + opportunities)
    /// validated against PinyinEncoder::isValidInitialFinal.
    std::vector<SoftPhonologyArc>
    softPhonologyTransitions(PinyinInitial typedInit,
                             PinyinFinal typedFinal) const;

    /// Gentle prosodic boundary bonus [0, 0.16] when inter-key pause dtMs
    /// significantly exceeds the user's learned intra-syllable cadence.
    float prosodicBoundaryBonus(float dtMs) const;

    /// Hierarchical 4-Grip + Kalman Session Drift + Co-Articulation spatial
    /// Mahalanobis delta-costs for nearby keys.
    bool personalizedSpatialDeltas(const PinyinTapHint &hint, char prevCh,
                                   bool isLandscape,
                                   std::array<float, 26> &outDeltas) const;
    std::optional<float> personalizedSpatialDelta(const PinyinTapHint &hint,
                                                  char targetCh,
                                                  bool isLandscape,
                                                  char prevCh = '\0') const;
    uint8_t personalizedTopKeys(
        const PinyinTapHint &hint, bool isLandscape,
        std::array<PinyinTapCandidate, PinyinTapHint::MaxCandidates> &out,
        char prevCh = '\0') const;
    bool hasLearnedMotorModel(bool isLandscape) const;
    size_t learnedMotorKeyCount(bool isLandscape) const;
    std::pair<float, float> motorKeyGaussianMean(char c, bool isLandscape) const;
    std::tuple<float, float, float> motorKeyGaussianCov(char c,
                                                        bool isLandscape) const;
    MotorKeySnapshot motorKeySnapshot(char c, bool isLandscape) const;

    /// Typed-slot continuation recall (supports <NUM>, <ENG>, <TIME> wildcards
    /// across non-Han boundaries where PinyinHabitMemory truncates).
    std::vector<SlotSuggestion>
    matchSlotTemplates(std::string_view beforeText,
                       std::string_view rawInput = {},
                       size_t maxResults = 3) const;

    /// Recurring multi-day phrases suggested for promotion to Common Phrases.
    std::vector<PhraseProposal> phraseProposals(size_t maxResults = 6) const;
    void dismissPhraseProposal(std::string_view text);

    /// Proactive zero-shot Jianpin recall: matches 2..5 char initials against
    /// durable full-pinyin HPYP phrases (count >= 3 or distinctDays >= 2),
    /// strictly enforcing active app ScopeTag isolation.
    std::vector<JianpinSuggestion>
    proactiveJianpinMatches(std::string_view rawInput,
                            size_t maxResults = 3) const;

    /// Durable circadian & persona-aligned opener phrases for zero-prefix
    /// SmartOpeners fallback when explicit habit openers are sparse.
    std::vector<std::string>
    durableOpenerCandidates(uint8_t timeBand, size_t maxResults = 4) const;
    /// Suppress a phrase from appearing in durableOpenerCandidates without
    /// erasing its lexical/pinyin memory.
    bool dismissOpener(std::string_view word);

    // --- Introspection & State Accessors ---
    int activePersonaId() const;
    float activePersonaBelief() const;
    size_t personaCount() const;
    size_t semanticVocabSize() const;
    size_t activePhonologyRuleCount() const;
    size_t slotTemplateCount() const;
    MotorGrip inferredGrip() const;
    float gripConfidence() const;
    std::pair<float, float> sessionDrift() const;
    std::pair<float, float> coarticulationCoeff() const;
    float channelTrust(std::string_view channel) const;
    uint64_t revision() const;
    /// Structural revision that only advances when motor/phonology/switches
    /// change (prevents lexical commits from wiping matchState_ LRU).
    uint64_t motorRevision() const;

    // --- Surgical Unlearning, Cleanup & Persistence ---
    void forgetWord(std::string_view word);
    bool forgetPersona(int personaId);
    bool renamePersona(int personaId, std::string_view label);
    bool pinPersona(int personaId, bool pinned);
    bool forgetPhonologyRule(uint16_t ruleId);
    bool unblockPhonologyRule(uint16_t ruleId);
    void resetMotorTwin();
    void clearApp(std::string_view app);
    void mergeApp(std::string_view from, std::string_view to,
                  bool targetIsolated = false);
    void clear();

    void save(std::ostream &out) const;
    void loadRecord(std::istream &in);
    void writeDashboard(std::ostream &out, const Context &ctx) const;

private:
    struct Impl;
    std::unique_ptr<Impl> d;
};

} // namespace libime

#endif // _FCITX_LIBIME_PINYIN_PINYINUSERTWIN_H_
