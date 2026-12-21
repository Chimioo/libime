/*
 * SPDX-FileCopyrightText: 2026 Fcitx5 for Android Contributors
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#include "pinyinsyllablefst.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <queue>
#include <ranges>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>
#include <fcitx-utils/charutils.h>
#include "constants.h"
#include "pinyindata.h"

namespace libime {

namespace {

constexpr float kLnToLog10 = 0.43429448F;
constexpr float kPriorSigmaX = 0.42F;
constexpr float kPriorSigmaY = 0.48F;
constexpr float kSpatialLog10Scale = 2.35F;
constexpr float kVisualMismatchPriorMax = 0.25F;
constexpr float kFuzzyLog10Cost = -0.301029995F; // log10(0.5)

inline float logSumExp10(float a, float b) {
    const float m = std::max(a, b);
    const float d = std::min(a, b) - m;
    if (d < -8.0F) {
        return m;
    }
    return m + std::log10(1.0F + std::pow(10.0F, d));
}

inline float physicalGrazeKeepPenalty(float physicalGraze) {
    return (physicalGraze >= 0.55F) ? (-0.50F * (physicalGraze - 0.45F)) : 0.0F;
}

constexpr PinyinFuzzyFlags kAllSmartCorrMask{
    PinyinFuzzyFlag::Correction,
    PinyinFuzzyFlag::SmartCorrection,
    PinyinFuzzyFlag::SmartCorrectionFar,
    PinyinFuzzyFlag::SmartCorrectionAmbiguous,
    PinyinFuzzyFlag::SmartCorrectionSwap,
    PinyinFuzzyFlag::SmartCorrectionInsert,
    PinyinFuzzyFlag::SmartCorrectionOmit,
    PinyinFuzzyFlag::SmartCorrectionOmitInitialAmbiguous,
};

inline bool isLowerAscii(char c) { return c >= 'a' && c <= 'z'; }

inline char toLowerAscii(char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

inline bool isBareInitialStr(std::string_view s) {
    if (s.size() == 1) {
        const char c = s[0];
        return isLowerAscii(c) && c != 'a' && c != 'e' && c != 'o' &&
               c != 'i' && c != 'u' && c != 'v';
    }
    return s == "zh" || s == "ch" || s == "sh";
}

inline bool isEdgeKey(char c) {
    return c == 'q' || c == 'a' || c == 'z' || c == 'p' || c == 'l' || c == 'm';
}

inline bool isBoundaryBounceChar(char c) {
    return c == 'a' || c == 'e' || c == 'o' || c == 'n' || c == 'g' || c == 'r';
}

float priorKeyNll(char c, float nx, float ny) {
    auto p = canonicalQwertyPos(c);
    if (!p) {
        return 40.0F;
    }
    const float ux = (nx - p->x) / kPriorSigmaX;
    const float uy = (ny - p->y) / kPriorSigmaY;
    return 0.5F * (ux * ux + uy * uy);
}

float canonicalKeyDist(char a, char b) {
    auto p1 = canonicalQwertyPos(a);
    auto p2 = canonicalQwertyPos(b);
    if (!p1 || !p2) {
        return 5.0F;
    }
    const float dx = p1->x - p2->x;
    const float dy = p1->y - p2->y;
    return std::sqrt(dx * dx + dy * dy);
}

/// Compute pure physical graze score (brief dwell, large contact area, drag,
/// edge key). Intentionally avoids firing solely on rapid two-thumb rollover
/// with normal dwell/area, which is a transposition signal rather than graze.
float computePhysicalGrazeScore(const PinyinTapHint &h, char rawCh,
                                const PinyinPersonalProfile *personal) {
    if (!h.hasPhysical) {
        // Without physical telemetry, only treat extreme edge overlap as mild graze.
        if (isEdgeKey(rawCh) && h.overlapWithPrev && h.dtMs < 65.0F) {
            return 0.35F;
        }
        return 0.0F;
    }
    float phys = 0.0F;
    if (h.dwellMs > 0.0F && h.dwellMs < 28.0F) {
        phys += 0.48F;
    } else if (h.dwellMs > 0.0F && h.dwellMs < 40.0F) {
        phys += 0.24F;
    }
    if (h.touchSize > 0.16F) {
        phys += 0.26F;
    }
    if (h.moveDist > 0.45F) {
        phys += 0.22F;
    }
    if (phys > 0.05F) {
        if (h.overlapWithPrev && h.dtMs < 85.0F) {
            phys += 0.18F;
        }
        if (isEdgeKey(rawCh) && (phys > 0.15F || std::abs(h.relDx) > 0.32F)) {
            phys += 0.18F;
        }
        phys = std::clamp(phys, 0.0F, 1.0F);
    }
    if (personal) {
        // Always consult per-device calibrated graze baseline even when raw
        // static heuristics are below threshold (e.g. devices with larger
        // touchSize baselines or quicker natural dwell).
        const float cal = personal->calibratedGrazeScore(h, rawCh);
        return std::clamp(std::max(phys, cal * 0.85F), 0.0F, 1.0F);
    }
    return phys;
}

float swapLog10Cost(const TapAcousticFrame *secondFrame, bool isUiIuSwap,
                    const PinyinPersonalProfile *personal,
                    bool adaptiveCorrLearn, char intendedA, char intendedB) {
    float cost = -1.80F;
    if (secondFrame) {
        if (secondFrame->overlapWithPrev || secondFrame->dtMs < 95.0F) {
            cost = -0.82F;
        } else if (secondFrame->dtMs < 135.0F) {
            cost = -1.25F;
        } else if (secondFrame->dtMs > 300.0F) {
            cost = -2.35F;
        }
    }
    if (isUiIuSwap) {
        cost += 0.22F;
    }
    if (personal && adaptiveCorrLearn) {
        const float opBias = std::clamp(
            personal->scoreCorrectionOp(
                PinyinCorrectionOp{PinyinCorrectionOpType::Swap, intendedA,
                                   intendedB}),
            -0.35F, 0.35F);
        cost += opBias;
    }
    return std::min(-0.20F, cost);
}

float bounceLog10Cost(char ch, const TapAcousticFrame *secondFrame,
                      const PinyinPersonalProfile *personal,
                      bool adaptiveCorrLearn) {
    const bool boundaryCh = isBoundaryBounceChar(ch);
    float cost = boundaryCh ? -2.15F : -1.60F;
    if (secondFrame &&
        (secondFrame->overlapWithPrev || secondFrame->dtMs < 115.0F)) {
        cost = boundaryCh ? -1.20F : -0.92F;
    }
    if (personal && adaptiveCorrLearn) {
        const float opBias = std::clamp(
            personal->scoreCorrectionOp(
                PinyinCorrectionOp{PinyinCorrectionOpType::Double, ch, ch}),
            -0.35F, 0.35F);
        cost += opBias;
    }
    return std::min(-0.20F, cost);
}

float insertLog10Cost(char extraCh, char anchorCh,
                      const TapAcousticFrame *frame,
                      const PinyinPersonalProfile *personal,
                      bool adaptiveCorrLearn) {
    const bool isImpossibleV = (extraCh == 'v');
    const bool isStandardVowel =
        (extraCh == 'a' || extraCh == 'e' || extraCh == 'i' || extraCh == 'o' ||
         extraCh == 'u');
    // Standard vowels ('i','u','a','e','o') are rarely un-grazed stray inserts
    // (e.g. "shiu" is an iu/ui swap for "shui", not "shi" + extra 'u').
    // Stray broken consonants (e.g. "niqhao", "woxmen", "zhoqngguo") are
    // gated by `nearBroken || strongGraze` and scored cleanly against bare
    // consonant abbreviation fallback (e.g. "你恰好").
    float cost = isImpossibleV ? -2.45F : (isStandardVowel ? -3.15F : -1.75F);
    if (frame && frame->physicalGraze > 0.05F) {
        cost *= (1.0F - 0.45F * frame->physicalGraze);
    }
    if (personal && adaptiveCorrLearn && isLowerAscii(anchorCh)) {
        const float opBias = std::clamp(
            personal->scoreCorrectionOp(
                PinyinCorrectionOp{PinyinCorrectionOpType::Insert, extraCh,
                                   anchorCh}),
            -0.35F, 0.35F);
        cost += opBias;
    }
    return std::min(-0.35F, cost);
}

float omitLog10Cost(char omittedCh, bool omittedInitial,
                    const TapAcousticFrame *nearFrame,
                    const PinyinPersonalProfile *personal,
                    bool adaptiveCorrLearn) {
    float cost = omittedInitial ? -3.15F : -2.45F;
    if (nearFrame &&
        (nearFrame->overlapWithPrev || nearFrame->dtMs < 110.0F)) {
        cost *= 0.90F;
    }
    if (personal && adaptiveCorrLearn && isLowerAscii(omittedCh)) {
        const float opBias = std::clamp(
            personal->scoreCorrectionOp(
                PinyinCorrectionOp{PinyinCorrectionOpType::Omit, omittedCh,
                                   omittedCh}),
            -0.35F, 0.35F);
        cost += opBias;
    }
    return std::min(-0.40F, cost);
}

void upsertArc(std::vector<ScoredPhoneticArc> &bucket,
               const ScoredPhoneticArc &cand) {
    for (auto &ex : bucket) {
        if (ex.initial1 == cand.initial1 && ex.final1 == cand.final1 &&
            ex.initial2 == cand.initial2 && ex.final2 == cand.final2) {
            if (cand.extraCost > ex.extraCost + 1e-4F ||
                (std::abs(cand.extraCost - ex.extraCost) <= 1e-4F &&
                 !cand.isCorrection && ex.isCorrection)) {
                ex = cand;
            } else if (!cand.requiresMultiSyllable && ex.requiresMultiSyllable &&
                       cand.extraCost >= ex.extraCost - 0.15F) {
                ex.requiresMultiSyllable = false;
            }
            return;
        }
    }
    bucket.push_back(cand);
}

bool hasExactFuzzyMatch(const PinyinMap &map, std::string_view range,
                        PinyinFuzzyFlags flags) {
    auto [begin, end] = map.equal_range(range);
    for (const auto &item : std::ranges::subrange(begin, end)) {
        if (flags.test(item.flags())) {
            return true;
        }
    }
    return false;
}

size_t fuzzyStepCount(PinyinFuzzyFlags f) {
    size_t steps = 0;
    if (f.test(PinyinFuzzyFlag::AdvancedTypo)) {
        f = f.unset(PinyinFuzzyFlag::AdvancedTypo);
        steps += PINYIN_ADVACNED_TYPO_FUZZY_FACTOR;
    }
    if (f != 0) {
        steps += 1;
    }
    return steps;
}

} // namespace

// =============================================================================
// PinyinSyllableTrie
// =============================================================================

PinyinSyllableTrie::PinyinSyllableTrie() {
    nodes_.reserve(900);
    Node root;
    root.next.fill(-1);
    nodes_.push_back(root);

    const auto &base = getPinyinMapV2();
    for (const auto &item : base) {
        const auto fl = item.flags();
        if (fl != PinyinFuzzyFlag::None && fl != PinyinFuzzyFlag::VE_UE) {
            continue;
        }
        const auto sv = item.pinyinView();
        if (sv.empty() || sv == "m" || sv == "n" || sv == "r") {
            continue;
        }
        bool allLower = true;
        for (char c : sv) {
            if (!isLowerAscii(c)) {
                allLower = false;
                break;
            }
        }
        if (!allLower) {
            continue;
        }
        int16_t cur = 0;
        for (size_t i = 0; i < sv.size(); ++i) {
            const size_t ci = static_cast<size_t>(sv[i] - 'a');
            int16_t nxt = nodes_[static_cast<size_t>(cur)].next[ci];
            if (nxt < 0) {
                nxt = static_cast<int16_t>(nodes_.size());
                Node nn;
                nn.next.fill(-1);
                nn.depth = static_cast<uint8_t>(i + 1);
                nodes_.push_back(nn);
                nodes_[static_cast<size_t>(cur)].next[ci] = nxt;
                nodes_[static_cast<size_t>(cur)].childMask |=
                    (1U << static_cast<uint32_t>(ci));
            }
            cur = nxt;
        }
        auto &term = nodes_[static_cast<size_t>(cur)];
        if (!term.isTerminal || fl == PinyinFuzzyFlag::None) {
            term.isTerminal = true;
            term.initial = item.initial();
            term.final_ = item.final();
            term.isVeUe = (fl == PinyinFuzzyFlag::VE_UE);
        }
    }
    nodes_.shrink_to_fit();
}

const PinyinSyllableTrie &PinyinSyllableTrie::instance() {
    static const PinyinSyllableTrie inst;
    return inst;
}

int16_t PinyinSyllableTrie::findNode(std::string_view s) const {
    int16_t cur = 0;
    for (char c : s) {
        if (!isLowerAscii(c)) {
            return -1;
        }
        cur = nodes_[static_cast<size_t>(cur)]
                  .next[static_cast<size_t>(c - 'a')];
        if (cur < 0) {
            return -1;
        }
    }
    return cur;
}

bool PinyinSyllableTrie::isCompleteSyllable(std::string_view s,
                                            bool allowVeUe) const {
    const int16_t id = findNode(s);
    if (id < 0) {
        return false;
    }
    const auto &nd = nodes_[static_cast<size_t>(id)];
    return nd.isTerminal && (allowVeUe || !nd.isVeUe);
}

// =============================================================================
// TapAcousticFrame & Symmetric Spatial Channel
// =============================================================================

float TapAcousticFrame::subLog10(char targetCh,
                                 const PinyinCorrectionProfile *corrProfile,
                                 const PinyinPersonalProfile *personal,
                                 bool adaptiveCorrLearn) const {
    const char lc = toLowerAscii(targetCh);
    if (!isLowerAscii(lc)) {
        return -6.0F;
    }
    const size_t idx = static_cast<size_t>(lc - 'a');
    if (lc == rawCh) {
        // Exact visual keycap match: symmetric spatial cost is 0.0 when rawCh
        // is the spatial argmin, and smoothly negative only when a learned
        // user Gaussian shifted the touch closer to another key.
        return hasCoords ? spatialLog10[idx] : 0.0F;
    }

    float cost = 0.0F;
    const bool close =
        corrProfile && corrProfile->isCloseNeighbor(rawCh, lc);
    const bool neighbor = corrProfile && corrProfile->isNeighbor(rawCh, lc);
    const float dist = canonicalKeyDist(rawCh, lc);
    if (hasCoords) {
        // Bayesian Gaussian + Cognitive-Slip Mixture:
        //   P(x | k) = (1 - eps) * N(x; mu_k, Sigma_k) + eps * U_slip(k)
        // Gives sharp border discrimination near key edges while smoothly
        // bounding centered / far-key cognitive slips (e.g. wosini, womvn,
        // shpnme, jinvian) instead of exploding to -7.5 log10.
        const float sp = spatialLog10[idx];
        float slipFloor = -2.85F - 0.12F * std::min(std::max(0.0F, dist - 1.55F), 4.0F);
        if (close || dist <= 1.25F) {
            slipFloor = -1.76F;
        } else if (neighbor || dist <= 1.55F) {
            slipFloor = -2.25F;
        } else if (rawCh == 'v') {
            // 'v' is an invalid Pinyin letter everywhere except after l/n.
            slipFloor = -2.42F;
        }
        const float mixSp = std::min(0.0F, logSumExp10(sp, slipFloor));
        const float relAboveRaw = std::max(0.0F, deltaNats[idx] - rawDeltaNats);
        // Smooth C0 mismatch prior: 0.0 when target is spatially at least as
        // likely as the visual keycap, ramping gently across the border region.
        const float mismatchPrior =
            -kVisualMismatchPriorMax *
            std::clamp(relAboveRaw / 0.75F, 0.0F, 1.0F);
        cost = mixSp + mismatchPrior;
        if (overlapWithPrev || dtMs < 100.0F) {
            cost *= 0.90F;
        }
        cost = std::max(cost, -4.5F);
    } else {
        if (close) {
            cost = -1.82F;
        } else if (neighbor) {
            cost = -2.45F;
        } else if (rawCh == 'v') {
            cost = -2.65F;
        } else {
            cost = -3.15F - 0.12F * std::min(std::max(0.0F, dist - 1.55F), 4.0F);
        }
        if (overlapWithPrev || dtMs < 100.0F) {
            cost *= 0.88F;
        }
    }

    if (personal && adaptiveCorrLearn) {
        const float opBias = std::clamp(
            personal->scoreCorrectionOp(
                PinyinCorrectionOp{PinyinCorrectionOpType::Sub, rawCh, lc}),
            -0.35F, 0.35F);
        cost += opBias;
        return std::min(opBias > 0.0F ? 0.15F : 0.0F, cost);
    }
    return std::min(0.0F, cost);
}

std::vector<TapAcousticFrame> buildTapAcousticFrames(
    std::string_view rawInput, std::span<const PinyinTapHint> tapHints,
    const PinyinCorrectionProfile * /*corrProfile*/,
    const PinyinPersonalProfile *personal) {
    const size_t n = rawInput.size();
    const bool hintsAligned = (tapHints.size() == n);
    std::vector<TapAcousticFrame> frames(n);

    for (size_t i = 0; i < n; ++i) {
        auto &f = frames[i];
        f.rawCh = toLowerAscii(rawInput[i]);
        f.spatialLog10.fill(-6.5F);
        f.deltaNats.fill(15.0F);

        if (!isLowerAscii(f.rawCh)) {
            continue;
        }
        const size_t rawIdx = static_cast<size_t>(f.rawCh - 'a');
        f.spatialLog10[rawIdx] = 0.0F;
        f.deltaNats[rawIdx] = 0.0F;
        f.topKeys[0] = f.rawCh;
        f.topKeyCount = 1;

        if (!hintsAligned) {
            continue;
        }
        const auto &h = tapHints[i];
        f.dtMs = h.dtMs;
        f.overlapWithPrev = h.overlapWithPrev;
        f.physicalGraze = computePhysicalGrazeScore(h, f.rawCh, personal);

        if (!h.hasNormPos && !h.hasSpatial) {
            continue;
        }

        f.hasCoords = true;
        const bool useLearned =
            h.hasNormPos && personal && personal->hasLearnedSpatialModel();
        f.hasLearnedModel = useLearned;

        std::array<float, 26> nlls{};
        float minNll = std::numeric_limits<float>::max();

        if (h.hasNormPos) {
            if (useLearned) {
                // Single-pass O(26) personalized Mahalanobis deltas for nearby
                // keys, with smooth prior Mahalanobis fallback for far keys.
                float priorMin = std::numeric_limits<float>::max();
                std::array<float, 26> priorNlls{};
                for (size_t ci = 0; ci < 26; ++ci) {
                    const char c = static_cast<char>('a' + ci);
                    priorNlls[ci] = priorKeyNll(c, h.normX, h.normY);
                    if (priorNlls[ci] < priorMin) {
                        priorMin = priorNlls[ci];
                    }
                }
                for (size_t ci = 0; ci < 26; ++ci) {
                    nlls[ci] = priorNlls[ci] - priorMin;
                }
                const char prevCh = (i > 0) ? frames[i - 1].rawCh : '\0';
                personal->personalizedSpatialDeltas(h, nlls, prevCh);
                for (size_t ci = 0; ci < 26; ++ci) {
                    if (nlls[ci] < minNll) {
                        minNll = nlls[ci];
                    }
                }
            } else {
                for (size_t ci = 0; ci < 26; ++ci) {
                    const char c = static_cast<char>('a' + ci);
                    nlls[ci] = priorKeyNll(c, h.normX, h.normY);
                    if (nlls[ci] < minNll) {
                        minNll = nlls[ci];
                    }
                }
            }
        } else {
            // Legacy spatial candidates only (no normX/normY).
            auto rawPos = canonicalQwertyPos(f.rawCh);
            const float refX = rawPos ? rawPos->x : 4.5F;
            const float refY = rawPos ? rawPos->y : 1.0F;
            for (size_t ci = 0; ci < 26; ++ci) {
                const char c = static_cast<char>('a' + ci);
                nlls[ci] = priorKeyNll(c, refX, refY) + 0.25F;
            }
            nlls[rawIdx] = 0.0F;
            for (uint8_t k = 0;
                 k < h.candidateCount && k < PinyinTapHint::MaxCandidates;
                 ++k) {
                const char ch = toLowerAscii(h.candidates[k].ch);
                if (isLowerAscii(ch)) {
                    nlls[static_cast<size_t>(ch - 'a')] =
                        std::max(0.0F, h.candidates[k].deltaCost);
                }
            }
            for (size_t ci = 0; ci < 26; ++ci) {
                if (nlls[ci] < minNll) {
                    minNll = nlls[ci];
                }
            }
        }

        std::array<std::pair<char, float>, 26> order{};
        for (size_t ci = 0; ci < 26; ++ci) {
            const float dn = std::max(0.0F, nlls[ci] - minNll);
            f.deltaNats[ci] = dn;
            f.spatialLog10[ci] =
                std::max(-7.5F, -kSpatialLog10Scale * (dn * kLnToLog10));
            order[ci] = {static_cast<char>('a' + ci), dn};
        }
        f.rawDeltaNats = f.deltaNats[rawIdx];

        constexpr size_t kTopK = 8;
        std::partial_sort(
            order.begin(), order.begin() + kTopK, order.end(),
            [](const auto &a, const auto &b) { return a.second < b.second; });
        f.topKeyCount = static_cast<uint8_t>(kTopK);
        for (size_t k = 0; k < kTopK; ++k) {
            f.topKeys[k] = order[k].first;
        }
    }

    return frames;
}

float scoreShuangpinKeySub(char origCh, char targetCh, char prevCh,
                           const PinyinTapHint *hint,
                           const PinyinCorrectionProfile *corrProfile,
                           const PinyinPersonalProfile *personal,
                           bool adaptiveCorrLearn) {
    char buf[2] = {prevCh ? prevCh : 'a', origCh};
    std::string_view sv(prevCh ? buf : (buf + 1), prevCh ? 2 : 1);
    std::array<PinyinTapHint, 2> hints{};
    std::span<const PinyinTapHint> hintSpan;
    if (hint) {
        if (prevCh) {
            hints[1] = *hint;
            hintSpan = std::span<const PinyinTapHint>(hints.data(), 2);
        } else {
            hints[0] = *hint;
            hintSpan = std::span<const PinyinTapHint>(hints.data(), 1);
        }
    }
    auto frames = buildTapAcousticFrames(
        sv, hintSpan, corrProfile, adaptiveCorrLearn ? personal : nullptr);
    return frames.back().subLog10(targetCh, corrProfile, personal,
                                  adaptiveCorrLearn);
}

// =============================================================================
// Unified Tap-Stream FST Phonetic Graph Builder
// =============================================================================

SegmentGraph buildSmartPhoneticGraph(
    std::string userPinyin, const PinyinCorrectionProfile *profile,
    PinyinFuzzyFlags flags, std::span<const PinyinTapHint> tapHints,
    const PinyinPersonalProfile *personal, bool adaptiveCorrLearn,
    PhoneticEdgeArcMap *arcsOut) {
    if (arcsOut) {
        arcsOut->clear();
    }
    const PinyinFuzzyFlags exactFlags = flags.unset(kAllSmartCorrMask);

    // 1) Exact-Track Segmentation: 100% preserved, never evicted by typos.
    SegmentGraph result =
        PinyinEncoder::parseUserPinyin(std::move(userPinyin), nullptr, exactFlags);

    const std::string_view raw = result.data();
    const size_t n = raw.size();
    if (n == 0) {
        return result;
    }

    const bool isSmart =
        profile && profile->isSmart() && flags.testAny(kAllSmartCorrMask);
    if (!isSmart) {
        return result;
    }

    PinyinFuzzyFlags effFlags = flags;
    if (effFlags.test(PinyinFuzzyFlag::Correction)) {
        effFlags |= kAllSmartCorrMask;
    }

    const PinyinPersonalProfile *effPersonal =
        adaptiveCorrLearn ? personal : nullptr;
    const auto &trie = PinyinSyllableTrie::instance();
    const auto &basePinyinMap = getPinyinMapV2();
    const auto frames =
        buildTapAcousticFrames(raw, tapHints, profile, effPersonal);

    // Emit exact/standard-fuzzy arcs on all exact edges first.
    auto emitExactEdgeArcs = [&](size_t from, size_t to) {
        if (!arcsOut || to <= from || to > n) {
            return;
        }
        const auto seg = raw.substr(from, to - from);
        if (seg[0] == '\'') {
            return;
        }
        float exactSpatial = 0.0F;
        for (size_t k = from; k < to; ++k) {
            if (isLowerAscii(raw[k])) {
                if (frames[k].hasCoords) {
                    exactSpatial += frames[k].spatialLog10[static_cast<size_t>(
                        raw[k] - 'a')];
                }
                exactSpatial +=
                    physicalGrazeKeepPenalty(frames[k].physicalGraze);
            }
        }
        // Prosodic boundary prior: reward starting a syllable after a clear
        // inter-key pause, and gently penalize merging across an internal pause
        // (e.g. xi[pause]an -> 西安 vs xian -> 先, fang[pause]an -> 方案 vs fan'gan).
        float prosodyBonus =
            (from > 0 && effPersonal && frames[from].dtMs >= 165.0F)
                ? effPersonal->userTwin().prosodicBoundaryBonus(
                      frames[from].dtMs)
                : 0.0F;
        if (effPersonal && to > from + 1) {
            float maxInternalPause = 0.0F;
            for (size_t k = from + 1; k < to; ++k) {
                if (frames[k].dtMs >= 180.0F) {
                    maxInternalPause = std::max(
                        maxInternalPause,
                        effPersonal->userTwin().prosodicBoundaryBonus(
                            frames[k].dtMs));
                }
            }
            if (maxInternalPause > 0.0F) {
                prosodyBonus -= 0.55F * maxInternalPause;
            }
        }
        auto &bucket = (*arcsOut)[packSegmentEdgeKey(from, to)];
        auto exactSyls = PinyinEncoder::stringToSyllablesWithFuzzyFlags(
            seg, nullptr, exactFlags);
        for (const auto &[init, finals] : exactSyls) {
            if (init == PinyinInitial::Invalid) {
                continue;
            }
            for (const auto &[fn, fnFlags] : finals) {
                const float fCost =
                    static_cast<float>(fuzzyStepCount(fnFlags)) *
                    kFuzzyLog10Cost;
                upsertArc(bucket, ScoredPhoneticArc{
                                      .initial1 = init,
                                      .final1 = fn,
                                      .extraCost =
                                          fCost + exactSpatial + prosodyBonus,
                                      .corrCost = 0.0F,
                                      .editCount = 0,
                                      .isCorrection = false,
                                      .requiresMultiSyllable = false,
                                  });
                // Emit directional EM-attributed personal soft phonology arcs
                // (e.g. asymmetric in->ing or zh->z) when strongly learned,
                // skipping pairs already covered by static fuzzy flags.
                if (fnFlags == PinyinFuzzyFlag::None && personal &&
                    adaptiveCorrLearn) {
                    const auto softArcs =
                        personal->userTwin().softPhonologyTransitions(init, fn);
                    for (const auto &sa : softArcs) {
                        bool coveredByStaticFuzzy = false;
                        for (const auto &[eInit, eFinals] : exactSyls) {
                            if (eInit != sa.initial) {
                                continue;
                            }
                            for (const auto &[eFn, _] : eFinals) {
                                if (eFn == sa.final_) {
                                    coveredByStaticFuzzy = true;
                                    break;
                                }
                            }
                            if (coveredByStaticFuzzy) {
                                break;
                            }
                        }
                        if (coveredByStaticFuzzy) {
                            continue;
                        }
                        upsertArc(
                            bucket,
                            ScoredPhoneticArc{
                                .initial1 = sa.initial,
                                .final1 = sa.final_,
                                .extraCost =
                                    sa.log10Cost + exactSpatial + prosodyBonus,
                                .corrCost = sa.log10Cost,
                                .editCount = 1,
                                .isCorrection = true,
                                .isSoftPhonology = true,
                                .requiresMultiSyllable =
                                    (to - from < 3 && n > (to - from)),
                            });
                    }
                }
            }
        }
    };

    // Helper: ensure any newly created graph node `pos < n` connects cleanly
    // to `n` via exact edges (so SegmentGraph never has dangling dead-ends).
    // Try a bounded local suffix window first to merge back into existing
    // graph nodes in O(1), only falling back to full-suffix parsing when the
    // local window cannot reconnect to an existing node.
    auto ensureConnectedToEnd = [&](size_t startPos) {
        if (startPos >= n || !result.nodes(startPos).empty()) {
            return;
        }
        auto connectFromTail = [&](size_t windowLen, bool requireMerge) -> bool {
            const bool isFullTail = (startPos + windowLen >= n);
            SegmentGraph tailGraph = PinyinEncoder::parseUserPinyin(
                std::string(raw.substr(startPos, windowLen)), nullptr,
                exactFlags);
            if (requireMerge && !isFullTail) {
                // Verify all reachable frontiers merge into existing `result`
                // nodes strictly before the window boundary.
                std::vector<uint8_t> vis(windowLen + 1, 0);
                std::queue<size_t> checkQ;
                checkQ.push(0);
                vis[0] = 1;
                while (!checkQ.empty()) {
                    const size_t rel = checkQ.front();
                    checkQ.pop();
                    if (rel >= tailGraph.size()) {
                        return false;
                    }
                    bool hasNext = false;
                    for (const auto &node : tailGraph.nodes(rel)) {
                        for (const auto &nxt : node.nexts()) {
                            hasNext = true;
                            const size_t relTo = nxt.index();
                            const size_t absTo = startPos + relTo;
                            if (absTo < n && !result.nodes(absTo).empty()) {
                                continue;
                            }
                            if (relTo >= tailGraph.size()) {
                                return false;
                            }
                            if (!vis[relTo]) {
                                vis[relTo] = 1;
                                checkQ.push(relTo);
                            }
                        }
                    }
                    if (!hasNext) {
                        return false;
                    }
                }
            }
            std::vector<uint8_t> visited(windowLen + 1, 0);
            std::queue<size_t> q;
            q.push(0);
            visited[0] = 1;
            while (!q.empty()) {
                const size_t rel = q.front();
                q.pop();
                if (rel >= tailGraph.size()) {
                    continue;
                }
                for (const auto &node : tailGraph.nodes(rel)) {
                    for (const auto &nxt : node.nexts()) {
                        const size_t relTo = nxt.index();
                        const size_t absFrom = startPos + rel;
                        const size_t absTo = startPos + relTo;
                        const bool existed = !result.nodes(absTo).empty();
                        result.addNext(absFrom, absTo);
                        emitExactEdgeArcs(absFrom, absTo);
                        if (!existed && relTo < tailGraph.size() &&
                            !visited[relTo]) {
                            visited[relTo] = 1;
                            q.push(relTo);
                        }
                    }
                }
            }
            return true;
        };

        constexpr size_t kLocalReconnectWindow = 24;
        const size_t rem = n - startPos;
        if (rem > kLocalReconnectWindow &&
            connectFromTail(kLocalReconnectWindow, true)) {
            return;
        }
        connectFromTail(rem, false);
    };

    // Detect cleanly covered character positions on the exact graph.
    std::vector<uint8_t> coveredClean(n, 0);
    std::vector<uint8_t> hasCleanOut(n + 1, 0);
    hasCleanOut[n] = 1;

    auto isCleanExactSeg = [&](size_t from, size_t to) -> bool {
        if (to <= from || to > n) {
            return false;
        }
        const auto seg = raw.substr(from, to - from);
        if (seg[0] == '\'' || fcitx::charutils::isupper(seg[0])) {
            return true;
        }
        if (to == n && isBareInitialStr(seg)) {
            return true;
        }
        if (isBareInitialStr(seg)) {
            return false;
        }
        if (seg == "m" || seg == "n" || seg == "r") {
            return false;
        }
        const PinyinFuzzyFlags strictCleanFlags =
            exactFlags.unset(PinyinFuzzyFlag::AdvancedTypo)
                .unset(PinyinFuzzyFlag::CommonTypo);
        return hasExactFuzzyMatch(basePinyinMap, seg, strictCleanFlags);
    };

    for (size_t i = 0; i < n; ++i) {
        for (const auto &node : result.nodes(i)) {
            for (const auto &nxt : node.nexts()) {
                const size_t to = nxt.index();
                emitExactEdgeArcs(i, to);
                if (isCleanExactSeg(i, to)) {
                    hasCleanOut[i] = 1;
                    for (size_t k = i; k < to; ++k) {
                        coveredClean[k] = 1;
                    }
                }
            }
        }
    }

    // Prosodic Zero-Initial Split Injection: when the user pauses naturally
    // before a zero-initial vowel ('a'/'e'/'o') inside a merged syllable
    // (e.g. xi[pause]an -> 西安, qi[pause]e -> 企鹅, ti[pause]an -> 提案,
    // pi[pause]ao -> 皮袄), inject the exact 2-syllable split without needing
    // a manual apostrophe, with zero overhead or clutter during smooth typing.
    if (effPersonal && n >= 3) {
        struct ProsodicSplit {
            size_t from;
            size_t mid;
            size_t to;
        };
        std::vector<ProsodicSplit> splits;
        for (size_t mid = 1; mid < n; ++mid) {
            const char mc = raw[mid];
            if ((mc != 'a' && mc != 'e' && mc != 'o') ||
                frames[mid].dtMs < 180.0F ||
                effPersonal->userTwin().prosodicBoundaryBonus(frames[mid].dtMs) <
                    0.08F) {
                continue;
            }
            for (size_t s = (mid > 5 ? mid - 5 : 0); s < mid; ++s) {
                if (result.nodes(s).empty()) {
                    continue;
                }
                const int16_t lid = trie.findNode(raw.substr(s, mid - s));
                if (lid < 0 || !trie.node(lid).isTerminal) {
                    continue;
                }
                for (const auto &node : result.nodes(s)) {
                    for (const auto &nxt : node.nexts()) {
                        const size_t e = nxt.index();
                        if (e <= mid || e - mid > 3) {
                            continue;
                        }
                        const int16_t rid =
                            trie.findNode(raw.substr(mid, e - mid));
                        if (rid >= 0 && trie.node(rid).isTerminal &&
                            trie.node(rid).initial == PinyinInitial::Zero) {
                            splits.push_back({s, mid, e});
                        }
                    }
                }
            }
        }
        for (const auto &sp : splits) {
            result.addNext(sp.from, sp.mid);
            result.addNext(sp.mid, sp.to);
            emitExactEdgeArcs(sp.from, sp.mid);
            emitExactEdgeArcs(sp.mid, sp.to);
            if (arcsOut) {
                const float strength = std::clamp(
                    effPersonal->userTwin().prosodicBoundaryBonus(
                        frames[sp.mid].dtMs) /
                        0.34F,
                    0.0F, 1.0F);
                // When user pauses specifically before a zero-initial vowel
                // inside a merged syllable (e.g. xi[pause]an -> 西安), give a
                // decisive prosodic boundary boost to the split arc and a
                // symmetric penalty to the merged straddling edge.
                if (auto rit =
                        arcsOut->find(packSegmentEdgeKey(sp.mid, sp.to));
                    rit != arcsOut->end()) {
                    for (auto &a : rit->second) {
                        if (!a.isCorrection) {
                            a.extraCost += 1.15F * strength;
                        }
                    }
                }
                if (auto mit =
                        arcsOut->find(packSegmentEdgeKey(sp.from, sp.to));
                    mit != arcsOut->end()) {
                    for (auto &a : mit->second) {
                        if (!a.isCorrection) {
                            a.extraCost -= 0.55F * strength;
                        }
                    }
                }
            }
        }
    }

    // Also run backward reachability on clean exact edges so a prefix that only
    // leads to a broken tail (like "qia" in "qiamg" or "wo" in "womvn") marks
    // the broken suffix accurately without masking broken interiors.
    std::vector<uint8_t> cleanPathFrom(n + 1, 0);
    cleanPathFrom[n] = 1;
    for (size_t i = n; i-- > 0;) {
        for (const auto &node : result.nodes(i)) {
            for (const auto &nxt : node.nexts()) {
                const size_t to = nxt.index();
                if (cleanPathFrom[to] && isCleanExactSeg(i, to)) {
                    cleanPathFrom[i] = 1;
                    break;
                }
            }
        }
    }
    // Refine coveredClean: a char is only cleanly covered if it sits on a
    // clean exact edge whose endpoint can reach the end cleanly (or at least
    // isn't directly landing on an unparseable dead node).
    std::vector<uint8_t> brokenPos(n, 0);
    for (size_t i = 0; i < n; ++i) {
        if (!coveredClean[i]) {
            brokenPos[i] = 1;
        }
    }
    if (!cleanPathFrom[0]) {
        for (size_t i = 0; i < n; ++i) {
            for (const auto &node : result.nodes(i)) {
                for (const auto &nxt : node.nexts()) {
                    const size_t to = nxt.index();
                    if (to < n && !hasCleanOut[to]) {
                        for (size_t k = i; k < to; ++k) {
                            brokenPos[k] = 1;
                        }
                    }
                }
            }
        }
    }

    // Protect complete exact single syllables (e.g. "huang", "xian", "jin",
    // "fou") from being internally split into two pieces by typo edges.
    const bool allowVeUe = exactFlags.test(PinyinFuzzyFlag::VE_UE);
    const bool wholeIsExactSingleSyllable =
        n >= 2 && n <= 6 && trie.isCompleteSyllable(raw, allowVeUe);

    const bool allowSub = effFlags.testAny(
        PinyinFuzzyFlags{PinyinFuzzyFlag::SmartCorrection,
                         PinyinFuzzyFlag::SmartCorrectionFar});
    const bool allowFarSub = effFlags.test(PinyinFuzzyFlag::SmartCorrectionFar);
    const bool allowAmbig =
        effFlags.test(PinyinFuzzyFlag::SmartCorrectionAmbiguous);
    const bool allowIntraSwap = effFlags.testAny(PinyinFuzzyFlags{
        PinyinFuzzyFlag::SmartCorrection, PinyinFuzzyFlag::SmartCorrectionSwap});
    const bool allowCrossSwap =
        effFlags.test(PinyinFuzzyFlag::SmartCorrectionSwap);
    const bool allowBounce = effFlags.testAny(
        PinyinFuzzyFlags{PinyinFuzzyFlag::SmartCorrection,
                         PinyinFuzzyFlag::SmartCorrectionInsert});
    const bool allowArbitraryInsert =
        effFlags.test(PinyinFuzzyFlag::SmartCorrectionInsert);
    const bool allowOmit = effFlags.test(PinyinFuzzyFlag::SmartCorrectionOmit);
    const bool allowOmitInitAmbig =
        effFlags.test(PinyinFuzzyFlag::SmartCorrectionOmitInitialAmbiguous);

    // Budget on edits to reach a starting position in the DAG (enables smooth
    // multi-error composition across long sentences without state explosion).
    const uint8_t maxSentenceEdits =
        static_cast<uint8_t>(std::clamp<size_t>(n / 4 + 1, 2, 4));
    constexpr uint8_t kInfEdits = 99;
    std::vector<uint8_t> minEditsTo(n + 1, kInfEdits);
    minEditsTo[0] = 0;

    // Collect candidate typo arcs per edge before filtering/capping.
    PhoneticEdgeArcMap corrEdgeMap;

    auto recordCorrArc = [&](size_t from, size_t to,
                             ScoredPhoneticArc arc) {
        if (to <= from || to > n) {
            return;
        }
        if (wholeIsExactSingleSyllable && (from > 0 || to < n)) {
            return;
        }
        // Apply prosodic boundary rhythm symmetrically to correction arcs.
        if (from > 0 && effPersonal && frames[from].dtMs >= 165.0F) {
            arc.extraCost +=
                effPersonal->userTwin().prosodicBoundaryBonus(frames[from].dtMs);
        }
        auto &vec = corrEdgeMap[packSegmentEdgeKey(from, to)];
        upsertArc(vec, arc);
    };

    // Helper: expand user-enabled phonetic fuzzy flags (e.g., C_CH, AN_ANG)
    // lightly on top of a corrected syllable only when needed? Keep corrected
    // syllables exact-phonetic to avoid cascading fuzzy*typo noise!

    // Sweep topologically left-to-right across tap stream `0 .. n-1`.
    for (size_t start = 0; start < n; ++start) {
        // Propagate exact edges from `start`.
        if (minEditsTo[start] < kInfEdits) {
            for (const auto &node : result.nodes(start)) {
                for (const auto &nxt : node.nexts()) {
                    const size_t to = nxt.index();
                    if (minEditsTo[start] < minEditsTo[to]) {
                        minEditsTo[to] = minEditsTo[start];
                    }
                }
            }
        }

        if (minEditsTo[start] >= maxSentenceEdits) {
            continue;
        }
        if (result.nodes(start).empty() && minEditsTo[start] == kInfEdits) {
            continue;
        }
        if (!isLowerAscii(raw[start])) {
            continue;
        }

        // ---------------------------------------------------------------------
        // 1) Single-Key Substitution DFS on PinyinSyllableTrie
        // ---------------------------------------------------------------------
        if (allowSub) {
            auto dfsSub = [&](auto &&self, int16_t nodeId, size_t pos,
                              bool didSub, float accCost, float subOnlyCost,
                              char origCh, char repCh) -> void {
                if (pos >= n || (pos - start) >= 6 || !isLowerAscii(raw[pos])) {
                    return;
                }
                const auto &nd = trie.node(nodeId);
                const auto &fr = frames[pos];
                const char curCh = raw[pos];
                const size_t curCi = static_cast<size_t>(curCh - 'a');

                // Branch A: exact character match
                const int16_t exactNext = nd.next[curCi];
                if (exactNext >= 0) {
                    const float stepSpatial =
                        fr.hasCoords ? fr.spatialLog10[curCi] : 0.0F;
                    const float nextAcc = accCost + stepSpatial;
                    if (didSub) {
                        const auto &child = trie.node(exactNext);
                        const size_t endPos = pos + 1;
                        if (child.isTerminal && (!child.isVeUe || allowVeUe)) {
                            const auto rawSeg = raw.substr(start, endPos - start);
                            const bool rawValid =
                                trie.isCompleteSyllable(rawSeg, allowVeUe);
                            if (!rawValid || allowAmbig) {
                                recordCorrArc(
                                    start, endPos,
                                    ScoredPhoneticArc{
                                        .initial1 = child.initial,
                                        .final1 = child.final_,
                                        .extraCost = nextAcc,
                                        .corrCost = subOnlyCost,
                                        .editCount = 1,
                                        .isCorrection = true,
                                        .requiresMultiSyllable = false,
                                        .hasOp = true,
                                        .op = {PinyinCorrectionOpType::Sub,
                                               origCh, repCh},
                                    });
                            }
                        }
                    }
                    self(self, exactNext, pos + 1, didSub, nextAcc, subOnlyCost,
                         origCh, repCh);
                }

                // Branch B: substitute `curCh` -> valid syllable child `c`
                if (!didSub) {
                    const bool posBroken =
                        brokenPos[pos] != 0 || curCh == 'v' ||
                        (pos == start && (curCh == 'i' || curCh == 'u'));
                    uint32_t mask = nd.childMask;
                    while (mask != 0) {
                        const uint32_t bit = mask & (~mask + 1U);
                        const size_t ci =
                            static_cast<size_t>(__builtin_ctz(bit));
                        mask ^= bit;
                        if (ci == curCi) {
                            continue;
                        }
                        const char rep = static_cast<char>('a' + ci);
                        const bool closeNb = profile->isCloseNeighbor(curCh, rep);
                        const bool anyNb =
                            closeNb || profile->isNeighbor(curCh, rep);

                        bool eligible = false;
                        if (posBroken) {
                            // Broken / impossible slot: allow any valid
                            // phonetic continuation (replaces Tier C wildcard!).
                            eligible = true;
                        } else if (fr.hasCoords) {
                            eligible =
                                closeNb || (fr.deltaNats[ci] <= 3.6F) ||
                                (allowFarSub && anyNb &&
                                 fr.deltaNats[ci] <= 5.5F);
                        } else {
                            eligible = closeNb || (allowFarSub && anyNb);
                        }
                        if (!eligible) {
                            continue;
                        }

                        const float stepCost =
                            fr.subLog10(rep, profile, personal, adaptiveCorrLearn);
                        if (!posBroken && stepCost < -4.2F) {
                            continue;
                        }

                        const int16_t subNext = nd.next[ci];
                        const auto &child = trie.node(subNext);
                        const float nextAcc = accCost + stepCost;
                        const size_t endPos = pos + 1;
                        if (child.isTerminal && (!child.isVeUe || allowVeUe)) {
                            const auto rawSeg = raw.substr(start, endPos - start);
                            const bool rawValid =
                                trie.isCompleteSyllable(rawSeg, allowVeUe);
                            if (!rawValid || allowAmbig) {
                                recordCorrArc(
                                    start, endPos,
                                    ScoredPhoneticArc{
                                        .initial1 = child.initial,
                                        .final1 = child.final_,
                                        .extraCost = nextAcc,
                                        .corrCost = stepCost,
                                        .editCount = 1,
                                        .isCorrection = true,
                                        .requiresMultiSyllable = false,
                                        .hasOp = true,
                                        .op = {PinyinCorrectionOpType::Sub,
                                               curCh, rep},
                                    });
                            }
                        }
                        self(self, subNext, pos + 1, true, nextAcc, stepCost,
                             curCh, rep);
                    }
                }
            };
            dfsSub(dfsSub, 0, start, false, 0.0F, 0.0F, '\0', '\0');
        }

        // ---------------------------------------------------------------------
        // 2) Intra-Syllable Swap
        // ---------------------------------------------------------------------
        if (allowIntraSwap) {
            const size_t maxLen = std::min<size_t>(6, n - start);
            for (size_t len = 2; len <= maxLen; ++len) {
                const auto rawSeg = raw.substr(start, len);
                bool allLow = true;
                for (char c : rawSeg) {
                    if (!isLowerAscii(c)) {
                        allLow = false;
                        break;
                    }
                }
                if (!allLow) {
                    break;
                }
                const bool rawValid =
                    trie.isCompleteSyllable(rawSeg, allowVeUe);
                if (rawValid && !allowAmbig) {
                    continue;
                }
                std::array<char, 8> buf{};
                for (size_t i = 0; i < len; ++i) {
                    buf[i] = rawSeg[i];
                }
                for (size_t k = 0; k + 1 < len; ++k) {
                    if (buf[k] == buf[k + 1]) {
                        continue;
                    }
                    std::swap(buf[k], buf[k + 1]);
                    const int16_t nid =
                        trie.findNode(std::string_view(buf.data(), len));
                    if (nid >= 0) {
                        const auto &nd = trie.node(nid);
                        if (nd.isTerminal && (!nd.isVeUe || allowVeUe)) {
                            const bool isUiIu =
                                (buf[k] == 'u' && buf[k + 1] == 'i') ||
                                (buf[k] == 'i' && buf[k + 1] == 'u');
                            const float sc = swapLog10Cost(
                                &frames[start + k + 1], isUiIu, personal,
                                adaptiveCorrLearn, buf[k], buf[k + 1]);
                            recordCorrArc(
                                start, start + len,
                                ScoredPhoneticArc{
                                    .initial1 = nd.initial,
                                    .final1 = nd.final_,
                                    .extraCost = sc,
                                    .corrCost = sc,
                                    .editCount = 1,
                                    .isCorrection = true,
                                    .requiresMultiSyllable = false,
                                    .hasOp = true,
                                    .op = {PinyinCorrectionOpType::Swap,
                                           buf[k], buf[k + 1]},
                                });
                        }
                    }
                    std::swap(buf[k], buf[k + 1]);
                }
            }
        }

        // ---------------------------------------------------------------------
        // 3) Cross-Boundary Swap (2-syllable arc, replaces Tier A!)
        // ---------------------------------------------------------------------
        if (allowCrossSwap && !wholeIsExactSingleSyllable && start + 3 <= n) {
            const size_t maxFirstLen = std::min<size_t>(6, n - start - 1);
            for (size_t len1 = 2; len1 <= maxFirstLen; ++len1) {
                const size_t swapIdx = start + len1 - 1;
                if (swapIdx + 1 >= n || !isLowerAscii(raw[swapIdx]) ||
                    !isLowerAscii(raw[swapIdx + 1]) ||
                    raw[swapIdx] == raw[swapIdx + 1]) {
                    continue;
                }
                // Check timing or broken span gate to keep clean typing lean.
                const auto &f2 = frames[swapIdx + 1];
                const bool fastRoll = f2.overlapWithPrev || f2.dtMs < 115.0F;
                const bool nearBroken =
                    brokenPos[swapIdx] != 0 || brokenPos[swapIdx + 1] != 0 ||
                    (start < swapIdx && brokenPos[start] != 0);
                if (!fastRoll && !nearBroken) {
                    continue;
                }
                // Walk syl1 = raw[start .. swapIdx) + raw[swapIdx + 1]
                int16_t cur1 = 0;
                bool ok1 = true;
                for (size_t p = start; p < swapIdx; ++p) {
                    if (!isLowerAscii(raw[p])) {
                        ok1 = false;
                        break;
                    }
                    cur1 = trie.node(cur1).next[static_cast<size_t>(raw[p] - 'a')];
                    if (cur1 < 0) {
                        ok1 = false;
                        break;
                    }
                }
                if (!ok1) {
                    continue;
                }
                cur1 = trie.node(cur1)
                           .next[static_cast<size_t>(raw[swapIdx + 1] - 'a')];
                if (cur1 < 0) {
                    continue;
                }
                const auto &nd1 = trie.node(cur1);
                if (!nd1.isTerminal || (nd1.isVeUe && !allowVeUe)) {
                    continue;
                }

                // Now walk syl2 = raw[swapIdx] + raw[swapIdx + 2 .. end)
                int16_t cur2 =
                    trie.node(0).next[static_cast<size_t>(raw[swapIdx] - 'a')];
                if (cur2 < 0) {
                    continue;
                }
                const float sc = swapLog10Cost(&f2, false, personal,
                                               adaptiveCorrLearn,
                                               raw[swapIdx + 1], raw[swapIdx]);
                auto tryEmit2 = [&](int16_t nid2, size_t endPos) {
                    const auto &nd2 = trie.node(nid2);
                    if (!nd2.isTerminal || (nd2.isVeUe && !allowVeUe)) {
                        return;
                    }
                    // Never split a valid complete exact single syllable into 2
                    // syllables via swap (e.g., "xian" -> "xi'na").
                    const auto fullSeg = raw.substr(start, endPos - start);
                    if (fullSeg.size() <= 6 &&
                        trie.isCompleteSyllable(fullSeg, allowVeUe)) {
                        return;
                    }
                    recordCorrArc(
                        start, endPos,
                        ScoredPhoneticArc{
                            .initial1 = nd1.initial,
                            .final1 = nd1.final_,
                            .initial2 = nd2.initial,
                            .final2 = nd2.final_,
                            .extraCost = sc,
                            .corrCost = sc,
                            .editCount = 1,
                            .isCorrection = true,
                            .requiresMultiSyllable = false,
                            .hasOp = true,
                            .op = {PinyinCorrectionOpType::Swap,
                                   raw[swapIdx + 1], raw[swapIdx]},
                        });
                    // When the swapped midpoint `mid = swapIdx + 1` has NO
                    // clean exact continuation (e.g. "nh|iao" -> "ni" + "hao",
                    // "nq|iu" -> "ni" + "qu") and prefix is not a valid exact
                    // syllable, also emit leak-free 1+1 split arcs conserving
                    // exact total cost (0.5*sc + 0.5*sc == sc) so the LM can
                    // compose high-frequency 1+1 bigrams like "你"+"好".
                    const size_t mid = swapIdx + 1;
                    if (mid > start && mid < endPos && !hasCleanOut[mid] &&
                        !trie.isCompleteSyllable(
                            raw.substr(start, mid - start), allowVeUe)) {
                        const float halfSc = 0.5F * sc;
                        recordCorrArc(
                            start, mid,
                            ScoredPhoneticArc{
                                .initial1 = nd1.initial,
                                .final1 = nd1.final_,
                                .extraCost = halfSc,
                                .corrCost = halfSc,
                                .editCount = 1,
                                .isCorrection = true,
                                .requiresMultiSyllable = false,
                                .hasOp = true,
                                .op = {PinyinCorrectionOpType::Swap,
                                       raw[swapIdx + 1], raw[swapIdx]},
                            });
                        recordCorrArc(
                            mid, endPos,
                            ScoredPhoneticArc{
                                .initial1 = nd2.initial,
                                .final1 = nd2.final_,
                                .extraCost = halfSc,
                                .corrCost = halfSc,
                                .editCount = 0,
                                .isCorrection = true,
                                .requiresMultiSyllable = false,
                                .hasOp = false,
                            });
                    }
                };

                // 1-char syl2 (a/e/o)
                tryEmit2(cur2, swapIdx + 2);
                const size_t maxEnd2 = std::min<size_t>(n, swapIdx + 7);
                for (size_t p = swapIdx + 2; p < maxEnd2; ++p) {
                    if (!isLowerAscii(raw[p])) {
                        break;
                    }
                    cur2 = trie.node(cur2).next[static_cast<size_t>(raw[p] - 'a')];
                    if (cur2 < 0) {
                        break;
                    }
                    tryEmit2(cur2, p + 1);
                }
            }
        }

        // ---------------------------------------------------------------------
        // 4) Key Bounce & 1/2-Key Accidental Insertion (replaces Tier B!)
        // ---------------------------------------------------------------------
        if (allowBounce || allowArbitraryInsert) {
            auto dfsSkip = [&](auto &&self, int16_t nodeId, size_t pos,
                               uint8_t skipsUsed, bool prevWasSkip,
                               float accCost, char lastMatchedCh,
                               PinyinCorrectionOp firstOp,
                               bool hasFirstOp) -> void {
                const auto &nd = trie.node(nodeId);
                if (skipsUsed > 0 && nd.isTerminal &&
                    (!nd.isVeUe || allowVeUe)) {
                    float finalCost = accCost;
                    // Prevent deleting a letter from a 5+ char cross-boundary
                    // swap span (e.g. "nhiao" -> "niao" 鸟) from hijacking the
                    // true 2-syllable swap ("你好") via 1-char unigram bias.
                    if (pos - start >= 5) {
                        auto swIt =
                            corrEdgeMap.find(packSegmentEdgeKey(start, pos));
                        if (swIt != corrEdgeMap.end()) {
                            for (const auto &ex : swIt->second) {
                                if (ex.isTwoSyllable()) {
                                    finalCost -= 2.20F;
                                    break;
                                }
                            }
                        }
                    }
                    recordCorrArc(
                        start, pos,
                        ScoredPhoneticArc{
                            .initial1 = nd.initial,
                            .final1 = nd.final_,
                            .extraCost = finalCost,
                            .corrCost = finalCost,
                            .editCount = skipsUsed,
                            .isCorrection = true,
                            .requiresMultiSyllable = false,
                            .hasOp = hasFirstOp,
                            .op = firstOp,
                        });
                }
                if (pos >= n || (pos - start) >= 8 || !isLowerAscii(raw[pos])) {
                    return;
                }
                const char ch = raw[pos];
                const size_t ci = static_cast<size_t>(ch - 'a');

                // Branch A: consume `ch` into the syllable trie.
                const int16_t nxt = nd.next[ci];
                if (nxt >= 0) {
                    const float keepPen =
                        physicalGrazeKeepPenalty(frames[pos].physicalGraze);
                    self(self, nxt, pos + 1, skipsUsed, false,
                         accCost + keepPen, ch, firstOp, hasFirstOp);
                }

                // Branch B: skip `ch` (1 skip anywhere, or 2nd skip only if
                // contiguous palm brush / triple bounce).
                if (skipsUsed == 0 || (skipsUsed == 1 && prevWasSkip)) {
                    const auto &fr = frames[pos];
                    const bool isBounce =
                        (pos > start && ch == raw[pos - 1]) ||
                        (pos + 1 < n && ch == raw[pos + 1]);
                    const bool strongGraze = fr.physicalGraze >= 0.45F;
                    const bool isTrailing = (pos + 1 == n);
                    const bool isImpVowel =
                        (ch == 'v' || ch == 'i' || ch == 'u');

                    // Protect intentional trailing consonants (e.g. "nihaoq")
                    // unless bounce or strong physical edge graze!
                    if (isTrailing && !isImpVowel && !isBounce &&
                        !strongGraze) {
                        return;
                    }

                    const bool nearBroken =
                        brokenPos[pos] != 0 ||
                        (pos > 0 && brokenPos[pos - 1] != 0) ||
                        (pos + 1 < n && brokenPos[pos + 1] != 0);
                    const bool allowThisSkip =
                        (allowBounce && isBounce) ||
                        (allowArbitraryInsert &&
                         (strongGraze || nearBroken || ch == 'v' ||
                          (isTrailing && isImpVowel)));
                    if (!allowThisSkip) {
                        return;
                    }
                    // Avoid skipping leading chars when `start` is already
                    // cleanly handled by an earlier syllable's trailing skip
                    // UNLESS `start == 0` or `pos > start` or `skipsUsed == 1`.
                    // (Allowing leading skip at any reachable `start` cleanly
                    // handles "qnihao", "zhongqvguo", "nizxhao"!)

                    float stepCost = 0.0F;
                    PinyinCorrectionOp op{};
                    if (isBounce) {
                        const size_t pairEnd =
                            (pos > start && ch == raw[pos - 1]) ? pos
                                                                : (pos + 1);
                        const TapAcousticFrame *secondFr =
                            pairEnd < n ? &frames[pairEnd] : &fr;
                        stepCost = bounceLog10Cost(ch, secondFr, personal,
                                                   adaptiveCorrLearn);
                        op = {PinyinCorrectionOpType::Double, ch, ch};
                    } else {
                        const char anchor =
                            isLowerAscii(lastMatchedCh)
                                ? lastMatchedCh
                                : ((pos + 1 < n && isLowerAscii(raw[pos + 1]))
                                       ? raw[pos + 1]
                                       : ch);
                        stepCost = insertLog10Cost(ch, anchor, &fr, personal,
                                                   adaptiveCorrLearn);
                        op = {PinyinCorrectionOpType::Insert, ch, anchor};
                    }
                    // Attenuate 2nd contiguous skip slightly for genuine 2-key
                    // palm brush ("zhongqvguo", "nizxhao", "niiihao").
                    if (skipsUsed == 1) {
                        stepCost *= 0.50F;
                    }
                    const float nextCost = accCost + stepCost;
                    if (nextCost < -5.2F) {
                        return;
                    }
                    self(self, nodeId, pos + 1,
                         static_cast<uint8_t>(skipsUsed + 1), true, nextCost,
                         lastMatchedCh, hasFirstOp ? firstOp : op, true);
                }
            };
            dfsSkip(dfsSkip, 0, start, 0, false, 0.0F, '\0', {}, false);
        }

        // ---------------------------------------------------------------------
        // 5) Missing Key Omission (handles zhngguo, huanjin->环境/黄金, wome, jintia)
        // ---------------------------------------------------------------------
        // Note: allow omission even when `wholeIsExactSingleSyllable` so prefix
        // trie nodes (e.g. "huan" -> "huang") stay cached for incremental
        // extension into "huanjin" ("黄金"), while `requiresMultiSyllable`
        // ensures standalone "huan"/"jin" never emit single-char omissions.
        if (allowOmit) {
            auto dfsOmit = [&](auto &&self, int16_t nodeId, size_t pos,
                               bool didOmit, bool omittedInit, char omittedCh,
                               float accCost) -> void {
                const auto &nd = trie.node(nodeId);
                const size_t consumed = pos - start;
                if (didOmit && consumed >= 2 && nd.isTerminal &&
                    (!nd.isVeUe || allowVeUe)) {
                    const auto rawSeg = raw.substr(start, consumed);
                    const bool rawValid =
                        trie.isCompleteSyllable(rawSeg, allowVeUe);
                    if (!rawValid || allowAmbig) {
                        const bool reqMulti = omittedInit || rawValid;
                        recordCorrArc(
                            start, pos,
                            ScoredPhoneticArc{
                                .initial1 = nd.initial,
                                .final1 = nd.final_,
                                .extraCost = accCost,
                                .corrCost = accCost,
                                .editCount = 1,
                                .isCorrection = true,
                                .requiresMultiSyllable = reqMulti,
                                .hasOp = true,
                                .op = {PinyinCorrectionOpType::Omit,
                                       omittedCh, omittedCh},
                            });
                    }
                }
                if (nd.depth >= 6) {
                    return;
                }

                // Branch A: consume raw[pos]
                if (pos < n && isLowerAscii(raw[pos])) {
                    const int16_t nxt =
                        nd.next[static_cast<size_t>(raw[pos] - 'a')];
                    if (nxt >= 0) {
                        self(self, nxt, pos + 1, didOmit, omittedInit,
                             omittedCh, accCost);
                    }
                }

                // Branch B: omit one letter (advance in trie without consuming tap)
                if (!didOmit) {
                    const bool isInitSlot = (pos == start);
                    if (isInitSlot && !allowOmitInitAmbig &&
                        !brokenPos[start]) {
                        return;
                    }
                    const TapAcousticFrame *nearFr =
                        (pos < n) ? &frames[pos]
                                  : (pos > start ? &frames[pos - 1] : nullptr);
                    uint32_t mask = nd.childMask;
                    while (mask != 0) {
                        const uint32_t bit = mask & (~mask + 1U);
                        const size_t ci =
                            static_cast<size_t>(__builtin_ctz(bit));
                        mask ^= bit;
                        const char omCh = static_cast<char>('a' + ci);
                        // Avoid duplicate insertion at exact same letter as raw[pos]
                        if (pos < n && raw[pos] == omCh) {
                            continue;
                        }
                        const float oc = omitLog10Cost(omCh, isInitSlot, nearFr,
                                                       personal,
                                                       adaptiveCorrLearn);
                        self(self, nd.next[ci], pos, true, isInitSlot, omCh,
                             accCost + oc);
                    }
                }
            };
            dfsOmit(dfsOmit, 0, start, false, false, '\0', 0.0F);
        }

        // Propagate minEditsTo for newly discovered correction edges from `start`.
        const size_t maxSpan = std::min<size_t>(11, n - start);
        for (size_t span = 1; span <= maxSpan; ++span) {
            const size_t endPos = start + span;
            auto it = corrEdgeMap.find(packSegmentEdgeKey(start, endPos));
            if (it == corrEdgeMap.end() || it->second.empty()) {
                continue;
            }
            uint8_t minEdgeEdit = 2;
            for (const auto &arc : it->second) {
                minEdgeEdit = std::min(minEdgeEdit, arc.editCount);
            }
            const uint8_t nextEdits =
                static_cast<uint8_t>(minEditsTo[start] + minEdgeEdit);
            if (nextEdits < minEditsTo[endPos]) {
                minEditsTo[endPos] = nextEdits;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Commit filtered, bounded correction arcs into SegmentGraph & arcsOut.
    // -------------------------------------------------------------------------
    // Compute which nodes can reach `n` cleanly (or via valid correction edges)
    // so we don't pollute SegmentGraph with dead-end typo edges!
    std::vector<uint8_t> canReachEnd(n + 1, 0);
    canReachEnd[n] = 1;
    for (size_t pos = n; pos-- > 0;) {
        // Exact edges
        for (const auto &node : result.nodes(pos)) {
            for (const auto &nxt : node.nexts()) {
                if (canReachEnd[nxt.index()]) {
                    canReachEnd[pos] = 1;
                    break;
                }
            }
            if (canReachEnd[pos]) {
                break;
            }
        }
        if (canReachEnd[pos]) {
            continue;
        }
        // Correction edges
        const size_t maxSpan = std::min<size_t>(11, n - pos);
        for (size_t span = 1; span <= maxSpan; ++span) {
            const size_t endPos = pos + span;
            if (!canReachEnd[endPos]) {
                continue;
            }
            auto it = corrEdgeMap.find(packSegmentEdgeKey(pos, endPos));
            if (it != corrEdgeMap.end() && !it->second.empty()) {
                canReachEnd[pos] = 1;
                break;
            }
        }
    }

    // Snapshot which nodes exist in the exact graph so typo edges never
    // slice healthy syllables into garbage mid-syllable split nodes.
    std::vector<uint8_t> isExactNode(n + 1, 0);
    for (size_t i = 0; i <= n; ++i) {
        if (!result.nodes(i).empty()) {
            isExactNode[i] = 1;
        }
    }

    auto hasCleanTailAt = [&](size_t pos) -> bool {
        if (pos >= n) {
            return true;
        }
        if (hasCleanOut[pos]) {
            return true;
        }
        // Check if raw[pos..] starts with a valid complete exact syllable >= 2 chars.
        const size_t maxL = std::min<size_t>(6, n - pos);
        for (size_t l = maxL; l >= 2; --l) {
            if (trie.isCompleteSyllable(raw.substr(pos, l), allowVeUe)) {
                return true;
            }
        }
        return false;
    };

    // Merge correction edges in ascending `from` order.
    for (size_t from = 0; from < n; ++from) {
        if (minEditsTo[from] >= maxSentenceEdits) {
            continue;
        }
        const size_t maxSpan = std::min<size_t>(11, n - from);
        for (size_t span = 1; span <= maxSpan; ++span) {
            const size_t to = from + span;
            if (!canReachEnd[to]) {
                continue;
            }
            const uint64_t key = packSegmentEdgeKey(from, to);
            auto it = corrEdgeMap.find(key);
            if (it == corrEdgeMap.end() || it->second.empty()) {
                continue;
            }
            auto &corrVec = it->second;
            // Remove any correction arc that duplicates an exact arc on this edge.
            if (arcsOut) {
                if (auto exIt = arcsOut->find(key); exIt != arcsOut->end()) {
                    std::erase_if(corrVec, [&](const ScoredPhoneticArc &c) {
                        if (c.isTwoSyllable()) {
                            return false;
                        }
                        for (const auto &e : exIt->second) {
                            if (!e.isCorrection && !e.isTwoSyllable() &&
                                e.initial1 == c.initial1 &&
                                e.final1 == c.final1) {
                                return true;
                            }
                        }
                        return false;
                    });
                }
            }
            if (corrVec.empty()) {
                continue;
            }

            // Avoid creating brand-new mid-syllable split nodes inside healthy
            // exact syllables unless near a broken span OR backed by strong
            // spatial/timing evidence with a clean continuation.
            if (to < n && !isExactNode[to]) {
                float bestCost = -100.0F;
                for (const auto &c : corrVec) {
                    if (c.extraCost > bestCost) {
                        bestCost = c.extraCost;
                    }
                }
                const bool nearBroken = brokenPos[from] != 0 ||
                                        brokenPos[to - 1] != 0 ||
                                        brokenPos[to] != 0;
                const bool strongBoundaryEvidence =
                    (bestCost >= -1.15F) && hasCleanTailAt(to);
                if (!nearBroken && !strongBoundaryEvidence) {
                    continue;
                }
            }

            // Cap correction arcs per edge cleanly: tighter on healthy exact
            // edges to keep per-keystroke latency crisp, generous on broken spans.
            const bool edgeBroken =
                brokenPos[from] != 0 || brokenPos[to - 1] != 0 ||
                (to < n && !isExactNode[to]);
            const size_t maxCorrArcs =
                (n > 64) ? (edgeBroken ? 8 : 4) : (edgeBroken ? 14 : 8);
            if (!edgeBroken && corrVec.size() > 4) {
                std::erase_if(corrVec, [](const ScoredPhoneticArc &a) {
                    return a.extraCost < -3.20F;
                });
            }
            if (corrVec.empty()) {
                continue;
            }
            if (corrVec.size() > maxCorrArcs) {
                std::partial_sort(
                    corrVec.begin(), corrVec.begin() + maxCorrArcs,
                    corrVec.end(),
                    [](const ScoredPhoneticArc &a, const ScoredPhoneticArc &b) {
                        return a.extraCost > b.extraCost;
                    });
                corrVec.resize(maxCorrArcs);
            }

            // Ensure endpoints exist and stay connected to `n`.
            if (result.nodes(from).empty()) {
                continue;
            }
            if (to < n && result.nodes(to).empty()) {
                ensureConnectedToEnd(to);
            }
            result.addNext(from, to);
            if (arcsOut) {
                // If (from, to) was not present in the exact graph (e.g. "jinvian"
                // where greedy exact parsing chose "ji"+"nv" instead of "jin"+"v"),
                // ensure exact phonetic arcs on (from, to) are emitted too!
                if (!arcsOut->contains(key) &&
                    trie.isCompleteSyllable(raw.substr(from, to - from),
                                            allowVeUe)) {
                    emitExactEdgeArcs(from, to);
                }
                auto &dst = (*arcsOut)[key];
                for (const auto &arc : corrVec) {
                    upsertArc(dst, arc);
                }
            }
        }
    }

    return result;
}

} // namespace libime
