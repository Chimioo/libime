/*
 * SPDX-FileCopyrightText: 2026 Fcitx5 for Android Contributors
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#ifndef _FCITX_LIBIME_PINYIN_PINYINSYLLABLEFST_H_
#define _FCITX_LIBIME_PINYIN_PINYINSYLLABLEFST_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <libime/core/segmentgraph.h>
#include <libime/pinyin/libimepinyin_export.h>
#include <libime/pinyin/pinyincorrectionprofile.h>
#include <libime/pinyin/pinyinencoder.h>
#include <libime/pinyin/pinyinpersonalprofile.h>
#include <libime/pinyin/pinyintap.h>

namespace libime {

/// Compact static prefix trie over all ~410 standard exact Pinyin syllables.
/// Fits in L1 cache (~30 KB) and replaces pre-expanded flat typo hash tables.
class LIBIMEPINYIN_EXPORT PinyinSyllableTrie {
public:
    struct Node {
        std::array<int16_t, 26> next{};
        uint32_t childMask = 0;
        uint8_t depth = 0;
        PinyinInitial initial = PinyinInitial::Invalid;
        PinyinFinal final_ = PinyinFinal::Invalid;
        bool isTerminal = false;
        bool isVeUe = false;
    };

    static const PinyinSyllableTrie &instance();

    const std::vector<Node> &nodes() const { return nodes_; }
    const Node &node(int16_t id) const { return nodes_[static_cast<size_t>(id)]; }

    /// Walk exact lowercase ASCII string in O(len). Returns -1 if not a prefix.
    int16_t findNode(std::string_view s) const;

    /// True if `s` is a complete standard syllable (excluding bare m/n/r).
    bool isCompleteSyllable(std::string_view s, bool allowVeUe = true) const;

private:
    PinyinSyllableTrie();
    std::vector<Node> nodes_;
};

/// A single weighted phonetic transition along a SegmentGraph edge `[from, to)`.
/// Supports both 1-syllable arcs (exact, fuzzy, sub, intra-swap, bounce, insert,
/// omit) and 2-syllable arcs (cross-boundary transposition such as nhiao -> ni'hao).
struct LIBIMEPINYIN_EXPORT ScoredPhoneticArc {
    PinyinInitial initial1 = PinyinInitial::Invalid;
    PinyinFinal final1 = PinyinFinal::Invalid;
    PinyinInitial initial2 = PinyinInitial::Invalid;
    PinyinFinal final2 = PinyinFinal::Invalid;
    float extraCost = 0.0F;
    float corrCost = 0.0F;
    uint8_t editCount = 0;
    bool isCorrection = false;
    bool isSoftPhonology = false;
    bool requiresMultiSyllable = false;
    bool hasOp = false;
    PinyinCorrectionOp op{PinyinCorrectionOpType::Sub, '\0', '\0'};

    bool isTwoSyllable() const {
        return initial2 != PinyinInitial::Invalid &&
               final2 != PinyinFinal::Invalid;
    }
};

/// Key packing `(fromIdx, toIdx)` for O(1) edge arc lookup during dictionary match.
inline uint64_t packSegmentEdgeKey(size_t fromIdx, size_t toIdx) {
    return (static_cast<uint64_t>(fromIdx) << 32) |
           static_cast<uint64_t>(toIdx & 0xFFFFFFFFULL);
}

using PhoneticEdgeArcMap =
    std::unordered_map<uint64_t, std::vector<ScoredPhoneticArc>>;

/// Per-tap precomputed symmetric spatial & timing acoustic table.
struct LIBIMEPINYIN_EXPORT TapAcousticFrame {
    char rawCh = '\0';
    bool hasCoords = false;
    bool hasLearnedModel = false;
    float dtMs = 200.0F;
    bool overlapWithPrev = false;
    float physicalGraze = 0.0F;
    // Symmetric log10 spatial penalty for every letter 'a'..'z' (<= 0.0).
    // For the most spatially probable key, spatialLog10[k] == 0.0.
    std::array<float, 26> spatialLog10{};
    // Relative NLL in nats from minNll (for uncertainty & pruning).
    std::array<float, 26> deltaNats{};
    // Top spatially probable letters (sorted ascending by NLL).
    std::array<char, 8> topKeys{};
    uint8_t topKeyCount = 0;
    float rawDeltaNats = 0.0F; // nll(rawCh) - minNll

    /// Symmetric log10 substitution score for emitting `targetCh` on this tap.
    /// Returns a value <= 0.0 for BOTH exact (`targetCh == rawCh`) and
    /// substituted (`targetCh != rawCh`) letters.
    float subLog10(char targetCh, const PinyinCorrectionProfile *corrProfile,
                   const PinyinPersonalProfile *personal,
                   bool adaptiveCorrLearn) const;
};

/// Build per-tap acoustic frames for `rawInput` + aligned `tapHints`.
LIBIMEPINYIN_EXPORT std::vector<TapAcousticFrame> buildTapAcousticFrames(
    std::string_view rawInput, std::span<const PinyinTapHint> tapHints,
    const PinyinCorrectionProfile *corrProfile,
    const PinyinPersonalProfile *personal);

/// Score a single Shuangpin key substitution symmetrically using the unified
/// acoustic channel (for Step 4/5 Shuangpin compatibility).
LIBIMEPINYIN_EXPORT float scoreShuangpinKeySub(
    char origCh, char targetCh, char prevCh, const PinyinTapHint *hint,
    const PinyinCorrectionProfile *corrProfile,
    const PinyinPersonalProfile *personal, bool adaptiveCorrLearn);

/// Build a unified SegmentGraph + pre-scored PhoneticEdgeArcMap directly from
/// the tap stream via the PinyinSyllableTrie FST.
///
/// Exact paths are ALWAYS preserved intact; typo arcs (Close/Far/Wildcard Sub,
/// Intra-Syllable & Cross-Boundary Swap, Bounce, 1/2-key Graze Insert, and
/// Controlled Omission) are generated uniformly and composably over the same DAG.
LIBIMEPINYIN_EXPORT SegmentGraph buildSmartPhoneticGraph(
    std::string userPinyin, const PinyinCorrectionProfile *profile,
    PinyinFuzzyFlags flags, std::span<const PinyinTapHint> tapHints,
    const PinyinPersonalProfile *personal, bool adaptiveCorrLearn,
    PhoneticEdgeArcMap *arcsOut);

} // namespace libime

#endif // _FCITX_LIBIME_PINYIN_PINYINSYLLABLEFST_H_
