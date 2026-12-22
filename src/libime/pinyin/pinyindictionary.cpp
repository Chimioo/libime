/*
 * SPDX-FileCopyrightText: 2017-2017 CSSlayer <wengxt@gmail.com>
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include "pinyindictionary.h"
#include <algorithm>
#ifdef MIO_ENABLE_SMART_LEARNING
#include <array>
#endif
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <ios>
#include <istream>
#include <iterator>
#include <list>
#include <memory>
#include <optional>
#include <ostream>
#include <queue>
#ifdef MIO_ENABLE_SMART_LEARNING
#include <ranges>
#include <span>
#endif
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#ifdef MIO_ENABLE_SMART_LEARNING
#include <unordered_map>
#endif
#include <unordered_set>
#include <utility>
#include <vector>
#include <boost/container_hash/hash.hpp>
#include <fcitx-utils/macros.h>
#include <fcitx-utils/signals.h>
#include <fcitx-utils/stringutils.h>
#include "libime/core/datrie.h"
#include "libime/core/dictionary.h"
#include "libime/core/languagemodel.h"
#include "libime/core/lattice.h"
#include "libime/core/lrucache.h"
#include "libime/core/segmentgraph.h"
#include "libime/core/triedictionary.h"
#include "libime/core/utils.h"
#include "libime/core/utils_p.h"
#include "libime/core/zstdfilter.h"
#include "libime/pinyin/pinyinmatchstate.h"
#include "constants.h"
#ifdef MIO_ENABLE_SMART_LEARNING
#include "pinyincorrectionprofile.h"
#include "pinyindata.h"
#endif
#include "pinyindecoder_p.h"
#include "pinyinencoder.h"
#include "pinyinmatchstate_p.h"
#ifdef MIO_ENABLE_SMART_LEARNING
#include "pinyinpersonalprofile.h"
#include "pinyinsyllablefst.h"
#include "pinyintap.h"
#include "shuangpinprofile.h"
#endif

namespace libime {

namespace {
const float fuzzyCost = std::log10(0.5F);
const size_t minimumLongWordLength = 3;
const float invalidPinyinCost = -100.0F;
const char pinyinHanziSep = '!';
#ifdef MIO_ENABLE_SMART_LEARNING
constexpr size_t kMaxTrieCorrPositionsPerStep = 12;
constexpr uint8_t kMaxCorrStepsPerWord = 2;
#endif

constexpr uint32_t pinyinBinaryFormatMagic = 0x000fc613;
constexpr uint32_t pinyinBinaryFormatVersion = 0x2;

#ifdef MIO_ENABLE_SMART_LEARNING
constexpr PinyinFuzzyFlags kSmartCorrectionFlagsMask{
    PinyinFuzzyFlag::SmartCorrection,
    PinyinFuzzyFlag::SmartCorrectionFar,
    PinyinFuzzyFlag::SmartCorrectionAmbiguous,
    PinyinFuzzyFlag::SmartCorrectionSwap,
    PinyinFuzzyFlag::SmartCorrectionInsert,
    PinyinFuzzyFlag::SmartCorrectionOmit,
    PinyinFuzzyFlag::SmartCorrectionOmitInitialAmbiguous};
#else
struct PinyinSegmentGraphPathHasher {
    PinyinSegmentGraphPathHasher(const SegmentGraph &graph) : graph_(graph) {}
#endif

#ifdef MIO_ENABLE_SMART_LEARNING
struct PinyinSegmentGraphPathHasher {
    PinyinSegmentGraphPathHasher(
        const SegmentGraph &graph, std::span<const PinyinTapHint> tapHints = {},
        bool includeSpatialTags = false,
        const PhoneticEdgeArcMap *phoneticArcs = nullptr)
        : graph_(graph), tapHints_(tapHints),
          includeSpatialTags_(includeSpatialTags &&
                              tapHints.size() == graph.size()),
          phoneticArcs_(phoneticArcs && !phoneticArcs->empty() ? phoneticArcs
                                                               : nullptr) {}

    template <typename EmitFn>
    void forEachKeyByte(const SegmentGraphPath &path, EmitFn &&emit) const {
        if (path.size() <= 1) {
            return;
        }
#else
    // Generate a "|" separated raw pinyin string from given path, skip all
    // separator.
    std::string pathToPinyins(const SegmentGraphPath &path) const {
        std::string result;
        result.reserve(path.size() + path.back()->index() -
                       path.front()->index() + 1);
#endif
        const auto &data = graph_.data();
        auto iter = path.begin();
        while (iter + 1 < path.end()) {
            auto begin = (*iter)->index();
#ifdef MIO_ENABLE_SMART_LEARNING
            const auto end = (*std::next(iter))->index();
#else
            auto end = (*std::next(iter))->index();
#endif
            iter++;
            if (data[begin] == '\'') {
                continue;
            }
#ifdef MIO_ENABLE_SMART_LEARNING
            for (size_t idx = begin; idx < end; ++idx) {
                const char ch = data[idx];
                if (!emit(ch)) {
                    return;
                }
                if (includeSpatialTags_) {
                    const uint16_t tag = tapHints_[idx].spatialCacheTag(ch);
                    if (tag != 0) {
                        if (!emit('\x01') ||
                            !emit(static_cast<char>(tag & 0xFFU)) ||
                            !emit(static_cast<char>((tag >> 8) & 0xFFU))) {
                            return;
                        }
                    }
                }
            }
            if (phoneticArcs_) {
                auto it = phoneticArcs_->find(packSegmentEdgeKey(begin, end));
                if (it != phoneticArcs_->end() && !it->second.empty()) {
                    uint16_t sig = static_cast<uint16_t>(it->second.size());
                    for (const auto &a : it->second) {
                        sig = static_cast<uint16_t>(
                            sig * 131U ^
                            (static_cast<uint16_t>(a.initial1) << 1) ^
                            static_cast<uint16_t>(a.final1) ^
                            (static_cast<uint16_t>(a.initial2) << 3) ^
                            static_cast<uint16_t>(
                                std::lround(a.extraCost * 10.0F)));
                    }
                    if (!emit('\x02') ||
                        !emit(static_cast<char>(sig & 0xFFU)) ||
                        !emit(static_cast<char>((sig >> 8) & 0xFFU))) {
                        return;
                    }
                }
            }
            if (!emit('|')) {
                return;
#else
            while (begin < end) {
                result.push_back(data[begin]);
                begin++;
#endif
            }
#ifndef MIO_ENABLE_SMART_LEARNING
            result.push_back('|');
#endif
        }
#ifdef MIO_ENABLE_SMART_LEARNING
    }

    std::string pathToPinyins(const SegmentGraphPath &path) const {
        std::string result;
        result.reserve(path.size() +
                       (path.size() > 1
                            ? (path.back()->index() - path.front()->index()) * 2
                            : 0) +
                       1);
        forEachKeyByte(path, [&result](char c) {
            result.push_back(c);
            return true;
        });
#endif
        return result;
    }

#ifndef MIO_ENABLE_SMART_LEARNING
    // Generate hash for path but avoid allocate the string.
#endif
    size_t operator()(const SegmentGraphPath &path) const {
        if (path.size() <= 1) {
            return 0;
        }
        boost::hash<char> hasher;
#ifndef MIO_ENABLE_SMART_LEARNING

#endif
        size_t seed = 0;
#ifdef MIO_ENABLE_SMART_LEARNING
        forEachKeyByte(path, [&seed, &hasher](char c) {
            boost::hash_combine(seed, hasher(c));
            return true;
        });
#else
        const auto &data = graph_.data();
        auto iter = path.begin();
        while (iter + 1 < path.end()) {
            auto begin = (*iter)->index();
            auto end = (*std::next(iter))->index();
            iter++;
            if (data[begin] == '\'') {
                continue;
            }
            while (begin < end) {
                boost::hash_combine(seed, hasher(data[begin]));
                begin++;
            }
            boost::hash_combine(seed, hasher('|'));
        }
#endif
        return seed;
    }

#ifndef MIO_ENABLE_SMART_LEARNING
    // Check equality of pinyin string and the path. The string s should be
    // equal to pathToPinyins(path), but this function just try to avoid
    // allocate a string for comparison.
#endif
    bool operator()(const SegmentGraphPath &path, const std::string &s) const {
        if (path.size() <= 1) {
            return false;
        }
        auto is = s.begin();
#ifdef MIO_ENABLE_SMART_LEARNING
        bool ok = true;
        forEachKeyByte(path, [&is, &s, &ok](char c) {
            if (is == s.end() || *is != c) {
                ok = false;
#else
        const auto &data = graph_.data();
        auto iter = path.begin();
        while (iter + 1 < path.end() && is != s.end()) {
            auto begin = (*iter)->index();
            auto end = (*std::next(iter))->index();
            iter++;
            if (data[begin] == '\'') {
                continue;
            }
            while (begin < end && is != s.end()) {
                if (*is != data[begin]) {
                    return false;
                }
                is++;
                begin++;
            }
            if (begin != end) {
#endif
                return false;
            }
#ifdef MIO_ENABLE_SMART_LEARNING
            ++is;
            return true;
        });
        return ok && is == s.end();
#else

            if (is == s.end() || *is != '|') {
                return false;
            }
            is++;
        }
        return iter + 1 == path.end() && is == s.end();
#endif
    }

private:
    const SegmentGraph &graph_;
#ifdef MIO_ENABLE_SMART_LEARNING
    std::span<const PinyinTapHint> tapHints_;
    bool includeSpatialTags_ = false;
    const PhoneticEdgeArcMap *phoneticArcs_ = nullptr;
#endif
};

struct SegmentGraphNodeGreater {
    bool operator()(const SegmentGraphNode *lhs,
                    const SegmentGraphNode *rhs) const {
        return lhs->index() > rhs->index();
    }
};

#ifndef MIO_ENABLE_SMART_LEARNING
// Check if the prev not is a pinyin. Separator always contrains in its own
// segment.
#endif
const SegmentGraphNode *prevIsSeparator(const SegmentGraph &graph,
                                        const SegmentGraphNode &node) {
    if (node.prevSize() == 1) {
        const auto range = node.prevs();
        const auto &prev = range.front();
        auto pinyin = graph.segment(prev, node);
        if (pinyin.starts_with("\'")) {
            return &prev;
        }
    }
    return nullptr;
}

inline void searchOneStep(
    std::list<std::pair<const PinyinTrie *, PinyinTrie::position_type>> &nodes,
    char current) {
    std::list<std::pair<const PinyinTrie *, PinyinTrie::position_type>>
        extraNodes;
    auto iter = nodes.begin();
    while (iter != nodes.end()) {
        if (current != 0) {
            const auto resultRaw =
                iter->first->traverseRaw(&current, 1, iter->second);

            if (PinyinTrie::isNoPathRaw(resultRaw)) {
                nodes.erase(iter++);
            } else {
                iter++;
            }
        } else {
            bool changed = false;
            for (char test = PinyinEncoder::firstFinal;
                 test <= PinyinEncoder::lastFinal; test++) {
                decltype(extraNodes)::value_type p = *iter;
                const auto resultRaw = p.first->traverseRaw(&test, 1, p.second);
                if (!PinyinTrie::isNoPathRaw(resultRaw)) {
                    extraNodes.push_back(p);
                    changed = true;
                }
            }
            if (changed) {
                *iter = extraNodes.back();
                extraNodes.pop_back();
                iter++;
            } else {
                nodes.erase(iter++);
            }
        }
    }
    nodes.splice(nodes.end(), std::move(extraNodes));
}

#ifdef MIO_ENABLE_SMART_LEARNING
std::pair<size_t, size_t> fuzzyFactorSplit(PinyinFuzzyFlags flags) {
    size_t corrFactor = 0;
    size_t extraFactor = 0;
#else
size_t fuzzyFactor(PinyinFuzzyFlags flags) {
    size_t factor = 0;
#endif
    if (flags.test(PinyinFuzzyFlag::Correction)) {
        flags = flags.unset(PinyinFuzzyFlag::Correction);
#ifdef MIO_ENABLE_SMART_LEARNING
        corrFactor += PINYIN_CORRECTION_FUZZY_FACTOR;
    }
    if (flags.test(PinyinFuzzyFlag::SmartCorrection)) {
        flags = flags.unset(PinyinFuzzyFlag::SmartCorrection);
        corrFactor += PINYIN_SMART_CORRECTION_CLOSE_FACTOR;
    }
    if (flags.test(PinyinFuzzyFlag::SmartCorrectionFar)) {
        flags = flags.unset(PinyinFuzzyFlag::SmartCorrectionFar);
        corrFactor += PINYIN_SMART_CORRECTION_FAR_FACTOR;
    }
    const bool hasAmbig = flags.test(PinyinFuzzyFlag::SmartCorrectionAmbiguous);
    flags = flags.unset(PinyinFuzzyFlag::SmartCorrectionAmbiguous);
    if (flags.test(PinyinFuzzyFlag::SmartCorrectionSwap)) {
        flags = flags.unset(PinyinFuzzyFlag::SmartCorrectionSwap);
        corrFactor += hasAmbig ? 9 : PINYIN_SMART_CORRECTION_SWAP_FACTOR;
    } else if (flags.test(PinyinFuzzyFlag::SmartCorrectionOmit)) {
        flags = flags.unset(PinyinFuzzyFlag::SmartCorrectionOmit);
        corrFactor += hasAmbig ? 11 : PINYIN_SMART_CORRECTION_OMIT_FACTOR;
    } else if (hasAmbig) {
        corrFactor += PINYIN_SMART_CORRECTION_AMBIGUOUS_FACTOR;
    }
    if (flags.test(PinyinFuzzyFlag::SmartCorrectionInsert)) {
        flags = flags.unset(PinyinFuzzyFlag::SmartCorrectionInsert);
        corrFactor += PINYIN_SMART_CORRECTION_INSERT_FACTOR;
    }
    if (flags.test(PinyinFuzzyFlag::SmartCorrectionOmitInitialAmbiguous)) {
        flags = flags.unset(PinyinFuzzyFlag::SmartCorrectionOmitInitialAmbiguous);
        corrFactor += PINYIN_SMART_CORRECTION_OMIT_INITIAL_AMBIGUOUS_FACTOR;
#else
        factor += PINYIN_CORRECTION_FUZZY_FACTOR;
#endif
    }
    if (flags.test(PinyinFuzzyFlag::AdvancedTypo)) {
        flags = flags.unset(PinyinFuzzyFlag::AdvancedTypo);
#ifdef MIO_ENABLE_SMART_LEARNING
        extraFactor += PINYIN_ADVACNED_TYPO_FUZZY_FACTOR;
#else
        factor += PINYIN_ADVACNED_TYPO_FUZZY_FACTOR;
#endif
    }
    if (flags != 0) {
#ifdef MIO_ENABLE_SMART_LEARNING
        extraFactor += 1;
#else
        factor += 1;
#endif
    }
#ifdef MIO_ENABLE_SMART_LEARNING
    return {corrFactor + extraFactor, corrFactor};
}

bool isCorrectionFlags(PinyinFuzzyFlags flags) {
    return flags.testAny(kSmartCorrectionFlagsMask |
                         PinyinFuzzyFlag::Correction);
}

const PinyinTapHint *hintAt(std::span<const PinyinTapHint> hints, size_t idx) {
    return idx < hints.size() ? &hints[idx] : nullptr;
}

bool scoreShuangpinEdgeCorrection(
    std::string_view rawSyl, size_t rawStart, std::string_view fullRaw,
    PinyinInitial targetInitial, PinyinFinal targetFinal,
    const ShuangpinProfile *spProfile,
    const PinyinCorrectionProfile *corrProfile,
    const PinyinPersonalProfile *personal, bool adaptiveCorrLearn,
    std::span<const PinyinTapHint> hints, float &corrCostOut,
    PinyinCorrectionOp *opOut = nullptr) {
    if (!spProfile || rawSyl.size() != 2) {
        return false;
    }
    const auto &tbl = spProfile->table();
    auto matchesExactTarget = [&](std::string_view key, bool *exactValid) {
        if (exactValid) {
            *exactValid = false;
        }
        auto it = tbl.find(std::string(key));
        if (it == tbl.end()) {
            return false;
        }
        bool matched = false;
        for (const auto &[syl, flags] : it->second) {
            if (!isCorrectionFlags(flags)) {
                if (exactValid) {
                    *exactValid = true;
                }
                if (syl.initial() == targetInitial &&
                    syl.final() == targetFinal) {
                    matched = true;
                }
            }
        }
        return matched;
    };

    bool rawIsExact = false;
    if (matchesExactTarget(rawSyl, &rawIsExact)) {
        corrCostOut = 0.0F;
        return true;
    }

    if (rawSyl[0] != rawSyl[1]) {
        char swappedBuf[2] = {rawSyl[1], rawSyl[0]};
        if (matchesExactTarget(std::string_view(swappedBuf, 2), nullptr)) {
            const auto *h2 = hintAt(hints, rawStart + 1);
            float penalty = -1.65F;
            if (h2) {
                if (h2->overlapWithPrev || h2->dtMs < 95.0F) {
                    penalty = -0.82F;
                } else if (h2->dtMs < 135.0F) {
                    penalty = -1.25F;
                } else if (h2->dtMs > 300.0F) {
                    penalty = -2.35F;
                }
            }
            if (personal && adaptiveCorrLearn) {
                penalty += std::clamp(
                    personal->scoreCorrectionOp(PinyinCorrectionOp{
                        PinyinCorrectionOpType::Swap, rawSyl[1], rawSyl[0]}),
                    -0.35F, 0.35F);
            }
            corrCostOut = std::min(-0.15F, penalty);
            if (opOut) {
                *opOut = PinyinCorrectionOp{PinyinCorrectionOpType::Swap,
                                            rawSyl[1], rawSyl[0]};
            }
            return true;
        }
    }

    float bestPenalty = -100.0F;
    PinyinCorrectionOp bestOp{PinyinCorrectionOpType::Sub, '\0', '\0'};
    bool found = false;
    std::string candidate(rawSyl);
    for (size_t pos = 0; pos < 2; ++pos) {
        const char origCh = rawSyl[pos];
        const size_t absIdx = rawStart + pos;
        const auto *h = hintAt(hints, absIdx);
        const char prevCh = (absIdx > 0 && absIdx <= fullRaw.size())
                                ? fullRaw[absIdx - 1]
                                : '\0';
        uint32_t testedMask = 0;
        auto trySub = [&](char ch) {
            if (ch == origCh || ch < 'a' || ch > 'z') {
                return;
            }
            const uint32_t bit = 1U << static_cast<uint32_t>(ch - 'a');
            if ((testedMask & bit) != 0) {
                return;
            }
            testedMask |= bit;
            candidate[pos] = ch;
            if (matchesExactTarget(candidate, nullptr)) {
                const float pen = scoreShuangpinKeySub(
                    origCh, ch, prevCh, h, corrProfile, personal,
                    adaptiveCorrLearn);
                if (!found || pen > bestPenalty) {
                    bestPenalty = pen;
                    bestOp = PinyinCorrectionOp{PinyinCorrectionOpType::Sub,
                                                origCh, ch};
                    found = true;
                }
            }
        };

        if (corrProfile) {
            const auto &cmap = corrProfile->correctionMap();
            if (auto it = cmap.find(origCh); it != cmap.end()) {
                for (char nb : it->second) {
                    trySub(nb);
                }
            }
        }
        if (h) {
            std::array<PinyinTapCandidate, PinyinTapHint::MaxCandidates>
                topKeys{};
            uint8_t nKeys = 0;
            if (personal && h->hasNormPos) {
                nKeys = personal->personalizedTopKeys(*h, topKeys);
            } else {
                nKeys = std::min<uint8_t>(h->candidateCount,
                                          PinyinTapHint::MaxCandidates);
                for (uint8_t ci = 0; ci < nKeys; ++ci) {
                    topKeys[ci] = h->candidates[ci];
                }
            }
            for (uint8_t ci = 0; ci < nKeys; ++ci) {
                trySub(topKeys[ci].ch);
            }
        }
        candidate[pos] = origCh;
    }
    if (found) {
        corrCostOut = bestPenalty;
        if (opOut) {
            *opOut = bestOp;
        }
        return true;
    }
    return false;
#else
    return factor;
#endif
}

PinyinDictionary::TrieType loadTextImpl(std::istream &in) {
    PinyinDictionary::TrieType trie;

    size_t lineNo = 0;
    std::string lineBuf;
    while (!in.eof()) {
        if (!std::getline(in, lineBuf)) {
            break;
        }
        lineNo++;

        std::string_view line = lineBuf;
        std::vector<std::string> tokens;
        while (!line.empty()) {
            std::string token;
            auto consumed = fcitx::stringutils::consumeMaybeEscapedValue(
                line, FCITX_WHITESPACE, &token);
            if (!consumed.empty()) {
                tokens.push_back(std::string(token));
            }
        }
        if (tokens.size() == 3 || tokens.size() == 2) {
            const std::string &hanzi = tokens[0];
            std::string_view pinyin = tokens[1];

            try {
                float prob = 0.0F;
                if (tokens.size() == 3) {
                    prob = std::stof(tokens[2]);
                }
                auto result = PinyinEncoder::encodeFullPinyinWithFlags(
                    pinyin, PinyinFuzzyFlag::VE_UE);
                result.push_back(pinyinHanziSep);
                result.insert(result.end(), hanzi.begin(), hanzi.end());
                trie.set(result.data(), result.size(), prob);
            } catch (const std::invalid_argument &e) {
                LIBIME_ERROR()
                    << "Skipped line " << lineNo << ", exception: " << e.what();
            } catch (const std::out_of_range &e) {
                LIBIME_ERROR()
                    << "Skipped line " << lineNo << ", exception: " << e.what();
            }
        }
    }
    return trie;
}

PinyinDictionary::TrieType loadBinaryImpl(std::istream &in) {
    PinyinDictionary::TrieType trie;
    uint32_t magic = 0;
    uint32_t version = 0;
    throw_if_io_fail(unmarshall(in, magic));
    if (magic != pinyinBinaryFormatMagic) {
        throw std::invalid_argument("Invalid pinyin magic.");
    }
    throw_if_io_fail(unmarshall(in, version));
    switch (version) {
    case 0x1:
        trie.load(in);
        break;
    case pinyinBinaryFormatVersion:
        readZSTDCompressed(
            in, [&trie](std::istream &compressIn) { trie.load(compressIn); });
        break;
    default:
        throw std::invalid_argument("Invalid pinyin version.");
        break;
    }
    return trie;
}

} // namespace

class PinyinMatchContext {
public:
    explicit PinyinMatchContext(
        const SegmentGraph &graph, const GraphMatchCallback &callback,
        const std::unordered_set<const SegmentGraphNode *> &ignore,
        PinyinMatchState *matchState)
#ifdef MIO_ENABLE_SMART_LEARNING
        : graph_(graph),
          tapHints_(matchState->tapHints()),
          hasAnySpatialOrTiming_(
              std::ranges::any_of(tapHints_, [](const auto &h) {
                  return h.hasSpatial || h.hasNormPos || h.overlapWithPrev ||
                         h.dtMs < 130.0F;
              })),
          phoneticArcs_(matchState->phoneticArcs().empty()
                            ? nullptr
                            : &matchState->phoneticArcs()),
          hasher_(graph, tapHints_, hasAnySpatialOrTiming_, phoneticArcs_),
          callback_(callback), ignore_(ignore),
#else
        : graph_(graph), hasher_(graph), callback_(callback), ignore_(ignore),
#endif
          matchedPathsMap_(&matchState->d_func()->matchedPaths_),
          nodeCacheMap_(&matchState->d_func()->nodeCacheMap_),
          matchCacheMap_(&matchState->d_func()->matchCacheMap_),
          flags_(matchState->fuzzyFlags()),
          spProfile_(matchState->shuangpinProfile()),
          correctionProfile_(matchState->correctionProfile()),
#ifdef MIO_ENABLE_SMART_LEARNING
          personalProfile_(matchState->personalProfile()),
          adaptiveCorrectionLearning_(
              matchState->adaptiveCorrectionLearning()),
#endif
          partialLongWordLimit_(matchState->partialLongWordLimit()) {}

    explicit PinyinMatchContext(
        const SegmentGraph &graph, const GraphMatchCallback &callback,
        const std::unordered_set<const SegmentGraphNode *> &ignore,
        NodeToMatchedPinyinPathsMap &matchedPaths)
        : graph_(graph), hasher_(graph), callback_(callback), ignore_(ignore),
          matchedPathsMap_(&matchedPaths) {}

    PinyinMatchContext(const PinyinMatchContext &) = delete;

    const SegmentGraph &graph_;
#ifdef MIO_ENABLE_SMART_LEARNING
    std::span<const PinyinTapHint> tapHints_;
    bool hasAnySpatialOrTiming_ = false;
    const PhoneticEdgeArcMap *phoneticArcs_ = nullptr;
#endif
    PinyinSegmentGraphPathHasher hasher_;

    const GraphMatchCallback &callback_;
    const std::unordered_set<const SegmentGraphNode *> &ignore_;
    NodeToMatchedPinyinPathsMap *matchedPathsMap_;
    PinyinTrieNodeCache *nodeCacheMap_ = nullptr;
    PinyinMatchResultCache *matchCacheMap_ = nullptr;
    PinyinFuzzyFlags flags_{PinyinFuzzyFlag::None};
    std::shared_ptr<const ShuangpinProfile> spProfile_;
    std::shared_ptr<const PinyinCorrectionProfile> correctionProfile_;
#ifdef MIO_ENABLE_SMART_LEARNING
    const PinyinPersonalProfile *personalProfile_ = nullptr;
    bool adaptiveCorrectionLearning_ = false;
#endif
    size_t partialLongWordLimit_ = 0;
};

class PinyinDictionaryPrivate : fcitx::QPtrHolder<PinyinDictionary> {
public:
    PinyinDictionaryPrivate(PinyinDictionary *q)
        : fcitx::QPtrHolder<PinyinDictionary>(q) {}

    void addEmptyMatch(const PinyinMatchContext &context,
                       const SegmentGraphNode &currentNode,
                       MatchedPinyinPaths &currentMatches) const;

    void findMatchesBetween(const PinyinMatchContext &context,
                            const SegmentGraphNode &prevNode,
                            const SegmentGraphNode &currentNode,
                            MatchedPinyinPaths &currentMatches) const;

    bool matchWords(const PinyinMatchContext &context,
                    const MatchedPinyinPaths &newPaths) const;
    bool matchWordsForOnePath(const PinyinMatchContext &context,
                              const MatchedPinyinPath &path) const;

    void matchNode(const PinyinMatchContext &context,
                   const SegmentGraphNode &currentNode) const;

    fcitx::ScopedConnection conn_;
    std::vector<PinyinDictFlags> flags_;
};

void PinyinDictionaryPrivate::addEmptyMatch(
    const PinyinMatchContext &context, const SegmentGraphNode &currentNode,
    MatchedPinyinPaths &currentMatches) const {
    FCITX_Q();
    const SegmentGraph &graph = context.graph_;
#ifndef MIO_ENABLE_SMART_LEARNING
    // Create a new starting point for current node, and put it in matchResult.
#endif
    if (&currentNode != &graph.end() &&
        !graph.segment(currentNode.index(), currentNode.index() + 1)
             .starts_with("\'")) {
        SegmentGraphPath vec;
        if (const auto *prev = prevIsSeparator(graph, currentNode)) {
            vec.push_back(prev);
        }

        vec.push_back(&currentNode);
        for (size_t i = 0; i < q->dictSize(); i++) {
            if (flags_[i].test(PinyinDictFlag::FullMatch) &&
                &currentNode != &graph.start()) {
                continue;
            }
            if (flags_[i].test(PinyinDictFlag::Disabled)) {
                continue;
            }
            const auto &trie = *q->trie(i);
            currentMatches.emplace_back(&trie, 0, vec, flags_[i]);
#ifdef MIO_ENABLE_SMART_LEARNING
            currentMatches.back().triePositions().push_back(
                PinyinTriePosition{});
#else
            currentMatches.back().triePositions().emplace_back(0, 0);
#endif
        }
    }
}

#ifdef MIO_ENABLE_SMART_LEARNING
/// Fast dictionary lookahead bonus used ONLY to guide beam retention among
/// correction Trie positions (never added to extraCost_ / LM score).
float probeTrieWordPrior(const PinyinTrie *trie, uint64_t pos) {
    const char sep = pinyinHanziSep;
    uint64_t sepPos = pos;
    const auto sepRaw = trie->traverseRaw(&sep, 1, sepPos);
    if (PinyinTrie::isNoPathRaw(sepRaw)) {
        return -0.35F;
    }
    float bestVal = -6.0F;
    int seen = 0;
    trie->foreach(
        [&bestVal, &seen](PinyinTrie::value_type value, size_t, uint64_t) {
            if (value > bestVal) {
                bestVal = value;
            }
            return ++seen < 6;
        },
        sepPos);
    return std::clamp(bestVal * 0.25F, -1.50F, 0.50F) + 0.35F;
}

PinyinTriePositions traverseAlongPathOneStepByScoredArcs(
    const MatchedPinyinPath &path, std::span<const ScoredPhoneticArc> arcs,
    bool enableBeamPruning) {
#else
PinyinTriePositions traverseAlongPathOneStepBySyllables(
    const MatchedPinyinPath &path,
    const MatchedPinyinSyllablesWithFuzzyFlags &syls) {
#endif
    PinyinTriePositions positions;
#ifdef MIO_ENABLE_SMART_LEARNING
    positions.reserve(std::min<size_t>(
        64, path.triePositions().size() * std::max<size_t>(1, arcs.size())));

    auto upsertPos = [&positions](const PinyinTriePosition &cand) {
        for (auto &ex : positions) {
            if (ex.pos_ == cand.pos_ && ex.sylCount_ == cand.sylCount_) {
                const bool candBetter =
                    (cand.extraCost_ > ex.extraCost_ + 1e-4F) ||
                    (std::abs(cand.extraCost_ - ex.extraCost_) <= 1e-4F &&
                     !cand.isCorrection_ && ex.isCorrection_);
                if (candBetter) {
                    ex = cand;
                } else if (!cand.requiresMultiSyllable_ &&
                           ex.requiresMultiSyllable_ &&
                           cand.extraCost_ >= ex.extraCost_ - 0.15F) {
                    ex.requiresMultiSyllable_ = false;
                }
                return;
            }
        }
        positions.push_back(cand);
    };

#endif
    for (const auto &pr : path.triePositions()) {
#ifdef MIO_ENABLE_SMART_LEARNING
        for (const auto &arc : arcs) {
            if (arc.initial1 == PinyinInitial::Invalid) {
                continue;
            }
            const uint8_t stepEdits =
                arc.isCorrection ? std::max<uint8_t>(1, arc.editCount) : 0;
            if (enableBeamPruning && arc.isCorrection &&
                pr.corrSteps_ + stepEdits > kMaxCorrStepsPerWord) {
#else
        uint64_t _pos;
        size_t fuzzies;
        std::tie(_pos, fuzzies) = pr;
        for (const auto &syl : syls) {
            // make a copy
            auto pos = _pos;
            auto initial = static_cast<char>(syl.first);
            const auto resultRaw = path.trie()->traverseRaw(&initial, 1, pos);
            if (PinyinTrie::isNoPathRaw(resultRaw)) {
#endif
                continue;
            }
#ifndef MIO_ENABLE_SMART_LEARNING
            const auto &finals = syl.second;
#endif

#ifdef MIO_ENABLE_SMART_LEARNING
            auto pos = pr.pos_;
            const char init1 = static_cast<char>(arc.initial1);
            const auto init1Raw = path.trie()->traverseRaw(&init1, 1, pos);
            if (PinyinTrie::isNoPathRaw(init1Raw)) {
                continue;
            }
#else
            auto updateNext = [fuzzies, &path, &positions](PinyinFinal pyFinal,
                                                           size_t fuzzyFactor,
                                                           auto pos) {
                auto final = static_cast<char>(pyFinal);
                const auto resultRaw = path.trie()->traverseRaw(&final, 1, pos);
#endif

#ifdef MIO_ENABLE_SMART_LEARNING
            auto makeNext = [&](uint64_t nextTriePos, uint8_t addSyls,
                                float addExtra, float addCorr, bool isCorr,
                                bool reqMulti) {
                PinyinTriePosition np;
                np.pos_ = nextTriePos;
                np.extraCost_ = pr.extraCost_ + addExtra;
                np.corrCost_ = pr.corrCost_ + addCorr;
                np.sylCount_ = static_cast<uint8_t>(pr.sylCount_ + addSyls);
                np.corrSteps_ =
                    static_cast<uint8_t>(pr.corrSteps_ + (isCorr ? stepEdits : 0));
                np.isCorrection_ = pr.isCorrection_ || isCorr;
                np.isSoftPhonology_ =
                    pr.isSoftPhonology_ || arc.isSoftPhonology;
                np.requiresMultiSyllable_ =
                    pr.requiresMultiSyllable_ || reqMulti;
                np.ops_ = pr.ops_;
                np.opCount_ = pr.opCount_;
                if (arc.hasOp && np.opCount_ < np.ops_.size()) {
                    np.ops_[np.opCount_++] = arc.op;
#else
                if (!PinyinTrie::isNoPathRaw(resultRaw)) {
                    size_t newFuzzies = fuzzies + fuzzyFactor;
                    positions.emplace_back(pos, newFuzzies);
#endif
                }
#ifdef MIO_ENABLE_SMART_LEARNING
                upsertPos(np);
#endif
            };
#ifdef MIO_ENABLE_SMART_LEARNING

            if (arc.final1 != PinyinFinal::Invalid) {
                const char fin1 = static_cast<char>(arc.final1);
                const auto fin1Raw = path.trie()->traverseRaw(&fin1, 1, pos);
                if (PinyinTrie::isNoPathRaw(fin1Raw)) {
                    continue;
                }
                if (arc.isTwoSyllable()) {
                    const char syl2Bytes[2] = {static_cast<char>(arc.initial2),
                                               static_cast<char>(arc.final2)};
                    const auto syl2Raw =
                        path.trie()->traverseRaw(syl2Bytes, 2, pos);
                    if (PinyinTrie::isNoPathRaw(syl2Raw)) {
                        continue;
                    }
                    makeNext(pos, 2, arc.extraCost, arc.corrCost,
                             arc.isCorrection, arc.requiresMultiSyllable);
                } else {
                    makeNext(pos, 1, arc.extraCost, arc.corrCost,
                             arc.isCorrection, arc.requiresMultiSyllable);
#else
            if (finals.size() > 1 || finals[0].first != PinyinFinal::Invalid) {
                for (auto final : finals) {
                    updateNext(final.first, fuzzyFactor(final.second), pos);
#endif
                }
            } else if (!path.flags_.test(PinyinDictFlag::FullMatch)) {
                for (char test = PinyinEncoder::firstFinal;
                     test <= PinyinEncoder::lastFinal; test++) {
#ifdef MIO_ENABLE_SMART_LEARNING
                    auto finalChar =
                        static_cast<char>(static_cast<PinyinFinal>(test));
                    auto posCopy = pos;
                    const auto resultRaw =
                        path.trie()->traverseRaw(&finalChar, 1, posCopy);
                    if (!PinyinTrie::isNoPathRaw(resultRaw)) {
                        PinyinTriePosition nextPos;
                        nextPos.pos_ = posCopy;
                        nextPos.extraCost_ = pr.extraCost_ + fuzzyCost;
                        nextPos.corrCost_ = pr.corrCost_;
                        nextPos.sylCount_ =
                            static_cast<uint8_t>(pr.sylCount_ + 1);
                        nextPos.corrSteps_ = pr.corrSteps_;
                        nextPos.isCorrection_ = pr.isCorrection_;
                        nextPos.isSoftPhonology_ = pr.isSoftPhonology_;
                        nextPos.requiresMultiSyllable_ =
                            pr.requiresMultiSyllable_;
                        nextPos.ops_ = pr.ops_;
                        nextPos.opCount_ = pr.opCount_;
                        upsertPos(nextPos);
                    }
#else
                    updateNext(static_cast<PinyinFinal>(test), 1, pos);
#endif
                }
            }
        }
    }
#ifdef MIO_ENABLE_SMART_LEARNING

    constexpr size_t kMaxTrieExactPositionsPerStep = 64;
    if (positions.size() > kMaxTrieExactPositionsPerStep ||
        (enableBeamPruning && positions.size() > kMaxTrieCorrPositionsPerStep)) {
        // Dual-track Trie beam: cap exact/abbreviation positions only under
        // extreme long-abbreviation blowups (>64), and prune correction
        // positions using acoustic cost + dictionary lookahead prior.
        auto corrBegin = std::partition(
            positions.begin(), positions.end(),
            [](const PinyinTriePosition &p) { return !p.isCorrection_; });
        size_t exactCount =
            static_cast<size_t>(std::distance(positions.begin(), corrBegin));
        const size_t corrCount =
            static_cast<size_t>(std::distance(corrBegin, positions.end()));
        const bool pruneExact = exactCount > kMaxTrieExactPositionsPerStep;
        const bool pruneCorr =
            enableBeamPruning && corrCount > kMaxTrieCorrPositionsPerStep;
        if (pruneExact || pruneCorr) {
            const size_t baseOffset = exactCount;
            if (pruneExact) {
                std::partial_sort(
                    positions.begin(),
                    positions.begin() + kMaxTrieExactPositionsPerStep,
                    corrBegin,
                    [](const PinyinTriePosition &a,
                       const PinyinTriePosition &b) {
                        return a.extraCost_ > b.extraCost_;
                    });
                exactCount = kMaxTrieExactPositionsPerStep;
            }
            if (pruneCorr) {
                // Pre-filter to top 18 by acoustic extraCost_ before running
                // dict lookahead so long sentences skip wasted trie probes.
                constexpr size_t kProbePreCap = 18;
                size_t probeCount = corrCount;
                if (corrCount > kProbePreCap) {
                    std::partial_sort(
                        corrBegin, corrBegin + kProbePreCap, positions.end(),
                        [](const PinyinTriePosition &a,
                           const PinyinTriePosition &b) {
                            return a.extraCost_ > b.extraCost_;
                        });
                    probeCount = kProbePreCap;
                }
                std::vector<std::pair<float, size_t>> ranked;
                ranked.reserve(probeCount);
                for (size_t i = 0; i < probeCount; ++i) {
                    const auto &p = positions[baseOffset + i];
                    // Keep 1-edit hypotheses prioritized over 2-edit hypotheses
                    // so a broken-slot single repair (e.g. jinvian -> jin'tian)
                    // is never evicted by 2-edit combinations.
                    const float singleEditBonus =
                        (p.corrSteps_ <= 1) ? 0.80F : 0.0F;
                    const float prio = p.extraCost_ + singleEditBonus +
                                       probeTrieWordPrior(path.trie(), p.pos_);
                    ranked.emplace_back(prio, baseOffset + i);
                }
                std::partial_sort(
                    ranked.begin(),
                    ranked.begin() + kMaxTrieCorrPositionsPerStep, ranked.end(),
                    [](const auto &a, const auto &b) {
                        return a.first > b.first;
                    });
                PinyinTriePositions kept;
                kept.reserve(exactCount + kMaxTrieCorrPositionsPerStep);
                for (size_t i = 0; i < exactCount; ++i) {
                    kept.push_back(positions[i]);
                }
                for (size_t i = 0; i < kMaxTrieCorrPositionsPerStep; ++i) {
                    kept.push_back(positions[ranked[i].second]);
                }
                positions = std::move(kept);
            } else {
                PinyinTriePositions kept;
                kept.reserve(exactCount + corrCount);
                for (size_t i = 0; i < exactCount; ++i) {
                    kept.push_back(positions[i]);
                }
                for (size_t i = 0; i < corrCount; ++i) {
                    kept.push_back(positions[baseOffset + i]);
                }
                positions = std::move(kept);
            }
        }
    }

#endif
    return positions;
}

template <typename T>
void matchWordsOnTrie(const PinyinTrie *userDict, const MatchedPinyinPath &path,
                      bool matchLongWord, const T &callback) {
    for (const auto &pr : path.triePositions()) {
#ifdef MIO_ENABLE_SMART_LEARNING
        const size_t sylCount =
            pr.sylCount_ > 0 ? static_cast<size_t>(pr.sylCount_) : path.size();
        if (pr.requiresMultiSyllable_ && sylCount <= 1) {
            continue;
        }
        uint64_t pos = pr.pos_;
        const float extraCost = pr.extraCost_;
        const float corrCost = pr.corrCost_;
        const bool isCorrection = pr.isCorrection_;
        const bool isSoftPhonology = pr.isSoftPhonology_;
        const auto ops = pr.ops_;
        const uint8_t opCount = pr.opCount_;
        if (matchLongWord && !isCorrection) {
#else
        uint64_t pos;
        size_t fuzzies;
        std::tie(pos, fuzzies) = pr;
        const float extraCost = fuzzies * fuzzyCost;
        // This is an inaccuration estimation, since fuzzies may contain real
        // fuzzy pinyin. But since this value is 10, it is a good estimate.
        // After all 10 fuzzies in a word is kinda impossible.
        const bool isCorrection = fuzzies >= PINYIN_CORRECTION_FUZZY_FACTOR;
        if (matchLongWord) {
#endif
            path.trie()->foreach(
#ifdef MIO_ENABLE_SMART_LEARNING
                [userDict, &path, &callback, sylCount, extraCost, corrCost,
                 isCorrection, isSoftPhonology, ops,
                 opCount](PinyinTrie::value_type value, size_t len,
                          uint64_t pos) {
#else
                [userDict, &path, &callback, extraCost, isCorrection](
                    PinyinTrie::value_type value, size_t len, uint64_t pos) {
#endif
                    std::string s;
#ifdef MIO_ENABLE_SMART_LEARNING
                    s.reserve(len + (sylCount * 2));
                    path.trie()->suffix(s, len + (sylCount * 2), pos);
                    if (size_t separator = s.find(pinyinHanziSep, sylCount * 2);
#else
                    s.reserve(len + (path.size() * 2));
                    path.trie()->suffix(s, len + (path.size() * 2), pos);
                    if (size_t separator =
                            s.find(pinyinHanziSep, path.size() * 2);
#endif
                        separator != std::string::npos) {
                        std::string_view view(s);
                        auto encodedPinyin = view.substr(0, separator);
                        auto hanzi = view.substr(separator + 1);
                        const size_t lengthDiff =
#ifdef MIO_ENABLE_SMART_LEARNING
                            ((encodedPinyin.size() / 2) - sylCount);
#else
                            ((encodedPinyin.size() / 2) - path.size());
                        // Don't match long word for "custom".
#endif
                        if (path.trie() == userDict && value < 0 &&
                            lengthDiff > 0) {
                            return true;
                        }
                        float overLengthCost = fuzzyCost * lengthDiff;

                        callback(encodedPinyin, hanzi,
                                 value + extraCost + overLengthCost,
#ifdef MIO_ENABLE_SMART_LEARNING
                                 isCorrection, corrCost, ops, opCount,
                                 isSoftPhonology);
#else
                                 isCorrection);
#endif
                    }
                    return true;
                },
                pos);
        } else {
            const char sep = pinyinHanziSep;
            const auto resultRaw = path.trie()->traverseRaw(&sep, 1, pos);
            if (PinyinTrie::isNoPathRaw(resultRaw)) {
                continue;
            }

            path.trie()->foreach(
#ifdef MIO_ENABLE_SMART_LEARNING
                [&path, &callback, sylCount, extraCost, corrCost, isCorrection,
                 isSoftPhonology, ops, opCount](PinyinTrie::value_type value,
                                                size_t len, uint64_t pos) {
#else
                [&path, &callback, extraCost, isCorrection](
                    PinyinTrie::value_type value, size_t len, uint64_t pos) {
#endif
                    std::string s;
#ifdef MIO_ENABLE_SMART_LEARNING
                    s.reserve(len + (sylCount * 2) + 1);
                    path.trie()->suffix(s, len + (sylCount * 2) + 1, pos);
#else
                    s.reserve(len + (path.size() * 2) + 1);
                    path.trie()->suffix(s, len + (path.size() * 2) + 1, pos);
#endif
                    std::string_view view(s);
#ifdef MIO_ENABLE_SMART_LEARNING
                    auto encodedPinyin = view.substr(0, sylCount * 2);
                    auto hanzi = view.substr((sylCount * 2) + 1);
#else
                    auto encodedPinyin = view.substr(0, path.size() * 2);
                    auto hanzi = view.substr((path.size() * 2) + 1);
#endif
                    callback(encodedPinyin, hanzi, value + extraCost,
#ifdef MIO_ENABLE_SMART_LEARNING
                             isCorrection, corrCost, ops, opCount,
                             isSoftPhonology);
#else
                             isCorrection);
#endif
                    return true;
                },
                pos);
        }
    }
}

#ifdef MIO_ENABLE_SMART_LEARNING
const std::unordered_set<std::string_view> &exactRegularSyllableSet() {
    static const std::unordered_set<std::string_view> syls = []() {
        std::unordered_set<std::string_view> s;
        for (const auto &entry : getPinyinMapV2()) {
            if (entry.flags() != PinyinFuzzyFlag::None) {
                continue;
            }
            const auto sv = entry.pinyinView();
            if (sv.size() >= 2 &&
                sv.find_first_of("aeiouv") != std::string_view::npos) {
                s.insert(sv);
            }
        }
        return s;
    }();
    return syls;
}

// Compute a continuous log10 prior penalty for implicit inner-syllable splits
// (no explicit separator "'") where two consecutive segments form a regular
// valid single syllable that already exists as a direct edge in the graph:
//  - Splitting into prefix + bare consonant initial (e.g. "jin" -> "ji"+"n")
//    carries a stronger prior penalty than splitting into two full syllables
//    (e.g. "xian" -> "xi"+"an", "qie" -> "qi"+"e").
//  - Explicit separator paths ("xi'an", "qi'e"), vowelless abbreviations
//    ("ng" -> "n"+"g"), and multi-syllable words ("jinan" -> "ji"+"nan") incur
//    zero penalty.
float computeImplicitInnerSplitCost(const SegmentGraph &graph,
                                    const SegmentGraphPath &path) {
    if (path.size() < 2) {
        return 0.0F;
    }
    constexpr float kImplicitInnerSplitCost = -1.35F;
    constexpr float kImplicitBareInitialSplitCost = -1.95F;
    const auto &regularSyls = exactRegularSyllableSet();

    auto isMergedRegularDirect = [&](const SegmentGraphNode *pp,
                                     const SegmentGraphNode *prev,
                                     const SegmentGraphNode *target) -> bool {
        if (!pp || pp->index() >= prev->index() ||
            prev->index() >= target->index()) {
            return false;
        }
        if (graph.segment(*pp, *prev) == "'") {
            return false;
        }
        const auto merged = graph.segment(*pp, *target);
        if (merged.size() < 3 || merged.size() > 6 ||
            !regularSyls.contains(merged)) {
            return false;
        }
        for (const auto &nx : pp->nexts()) {
            if (&nx == target) {
                return true;
            }
        }
        return false;
    };

    float penalty = 0.0F;
    for (size_t j = 0; j + 1 < path.size(); ++j) {
        const auto *prev = path[j];
        const auto *target = path[j + 1];
        const auto seg = graph.segment(*prev, *target);
        if (seg.empty() || seg[0] == '\'') {
            continue;
        }
        const bool isBareInitial =
            seg.size() == 1 && seg[0] >= 'a' && seg[0] <= 'z' &&
            seg[0] != 'a' && seg[0] != 'e' && seg[0] != 'o';
        const bool startsWithVowel =
            seg[0] == 'a' || seg[0] == 'e' || seg[0] == 'o';
        if (!isBareInitial && !startsWithVowel) {
            continue;
        }
        bool isSplit = false;
        if (j > 0) {
            isSplit = isMergedRegularDirect(path[j - 1], prev, target);
        } else {
            for (const auto &pp : prev->prevs()) {
                if (isMergedRegularDirect(&pp, prev, target)) {
                    isSplit = true;
                    break;
                }
            }
        }
        if (isSplit) {
            penalty += isBareInitial ? kImplicitBareInitialSplitCost
                                     : kImplicitInnerSplitCost;
        }
    }
    return penalty;
}

#endif
bool PinyinDictionaryPrivate::matchWordsForOnePath(
    const PinyinMatchContext &context, const MatchedPinyinPath &path) const {
    FCITX_Q();
    bool matched = false;
    assert(path.path_.size() >= 2);
    const SegmentGraphNode &prevNode = *path.path_[path.path_.size() - 2];

    if (path.flags_.test(PinyinDictFlag::FullMatch) &&
        (path.path_.front() != &context.graph_.start() ||
         path.path_.back() != &context.graph_.end())) {
        return false;
    }

#ifndef MIO_ENABLE_SMART_LEARNING
    // minimumLongWordLength is to prevent algorithm runs too slow.
#endif
    const bool matchLongWordEnabled =
        context.partialLongWordLimit_ &&
        std::max(minimumLongWordLength, context.partialLongWordLimit_) + 1 <=
            path.path_.size() &&
        !path.flags_.test(PinyinDictFlag::FullMatch);

    const bool matchLongWord =
        (path.path_.back() == &context.graph_.end() && matchLongWordEnabled);

#ifdef MIO_ENABLE_SMART_LEARNING
    const float implicitSplitCost =
        context.spProfile_
            ? 0.0F
            : computeImplicitInnerSplitCost(context.graph_, path.path_);

    auto foundOneWord = [&path, &prevNode, &matched, &context, implicitSplitCost](
#else
    auto foundOneWord = [&path, &prevNode, &matched, &context](
#endif
                            std::string_view encodedPinyin, WordNode &word,
#ifdef MIO_ENABLE_SMART_LEARNING
                            float cost, bool isCorrection, float corrCost,
                            const std::array<PinyinCorrectionOp, 2> &ops,
                            uint8_t opCount, bool isSoftPhonology) {
        context.callback_(path.path_, word, cost + implicitSplitCost,
#else
                            float cost, bool isCorrection) {
        context.callback_(path.path_, word, cost,
#endif
                          std::make_unique<PinyinLatticeNodePrivate>(
#ifdef MIO_ENABLE_SMART_LEARNING
                              encodedPinyin, isCorrection,
                              context.spProfile_ != nullptr, corrCost, ops,
                              opCount, isSoftPhonology));
#else
                              encodedPinyin, isCorrection));
#endif
        if (path.size() == 1 &&
            path.path_[path.path_.size() - 2] == &prevNode) {
            matched = true;
        }
    };

    if (context.matchCacheMap_) {
#ifdef MIO_ENABLE_SMART_LEARNING
        auto &matchCache =
            context.matchCacheMap_->try_emplace(path.trie(), 1024)
                .first->second;
#else
        auto &matchCache = (*context.matchCacheMap_)[path.trie()];
#endif
        auto *result =
            matchCache.find(path.path_, context.hasher_, context.hasher_);
        if (!result) {
            result =
                matchCache.insert(context.hasher_.pathToPinyins(path.path_));
            result->clear();

            auto &items = *result;
            matchWordsOnTrie(
                q->trie(PinyinDictionary::UserDict), path, matchLongWordEnabled,
                [&items](std::string_view encodedPinyin, std::string_view hanzi,
#ifdef MIO_ENABLE_SMART_LEARNING
                         float cost, bool isCorrection, float corrCost,
                         const std::array<PinyinCorrectionOp, 2> &ops,
                         uint8_t opCount, bool isSoftPhonology) {
                    items.emplace_back(hanzi, cost, encodedPinyin, isCorrection,
                                       corrCost, ops, opCount, isSoftPhonology);
#else
                         float cost, bool isCorrection) {
                    items.emplace_back(hanzi, cost, encodedPinyin,
                                       isCorrection);
#endif
                });
        }
        for (auto &item : *result) {
#ifdef MIO_ENABLE_SMART_LEARNING
            if (!matchLongWord && !item.isCorrection_ &&
#else
            if (!matchLongWord &&
#endif
                item.encodedPinyin_.size() / 2 > path.size()) {
                continue;
            }
            foundOneWord(item.encodedPinyin_, item.word_, item.value_,
#ifdef MIO_ENABLE_SMART_LEARNING
                         item.isCorrection_, item.corrValue_, item.ops_,
                         item.opCount_, item.isSoftPhonology_);
#else
                         item.isCorrection_);
#endif
        }
    } else {
        matchWordsOnTrie(
            q->trie(PinyinDictionary::UserDict), path, matchLongWord,
            [&foundOneWord](std::string_view encodedPinyin,
                            std::string_view hanzi, float cost,
#ifdef MIO_ENABLE_SMART_LEARNING
                            bool isCorrection, float corrCost,
                            const std::array<PinyinCorrectionOp, 2> &ops,
                            uint8_t opCount, bool isSoftPhonology) {
#else
                            bool isCorrection) {
#endif
                WordNode word(hanzi, InvalidWordIndex);
#ifdef MIO_ENABLE_SMART_LEARNING
                foundOneWord(encodedPinyin, word, cost, isCorrection, corrCost,
                             ops, opCount, isSoftPhonology);
#else
                foundOneWord(encodedPinyin, word, cost, isCorrection);
#endif
            });
    }

    return matched;
}

bool PinyinDictionaryPrivate::matchWords(
    const PinyinMatchContext &context,
    const MatchedPinyinPaths &newPaths) const {
    bool matched = false;
    for (const auto &path : newPaths) {
        matched |= matchWordsForOnePath(context, path);
    }

    return matched;
}

#ifdef MIO_ENABLE_SMART_LEARNING
namespace {

std::vector<ScoredPhoneticArc>
buildScoredArcsForEdge(const PinyinMatchContext &context,
                       const SegmentGraphNode &prevNode,
                       const SegmentGraphNode &currentNode,
                       std::string_view pinyin) {
    // Fast O(1) lookup of FST-generated arcs for SmartQwerty full pinyin.
    if (!context.spProfile_ && context.phoneticArcs_) {
        auto it = context.phoneticArcs_->find(
            packSegmentEdgeKey(prevNode.index(), currentNode.index()));
        if (it != context.phoneticArcs_->end()) {
            return it->second;
        }
    }

    std::vector<ScoredPhoneticArc> scored;
    const bool isSmartSp =
        context.spProfile_ && context.correctionProfile_ &&
        context.correctionProfile_->isSmart() &&
        context.flags_.testAny(kSmartCorrectionFlagsMask |
                               PinyinFuzzyFlag::Correction);

    auto upsertScored = [&scored](const ScoredPhoneticArc &cand) {
        for (auto &ex : scored) {
            if (ex.initial1 == cand.initial1 && ex.final1 == cand.final1 &&
                !ex.isTwoSyllable()) {
                if (cand.extraCost > ex.extraCost + 1e-4F ||
                    (std::abs(cand.extraCost - ex.extraCost) <= 1e-4F &&
                     !cand.isCorrection && ex.isCorrection)) {
                    ex = cand;
                }
                return;
            }
        }
        scored.push_back(cand);
    };

    const bool hintsAligned = context.tapHints_.size() == context.graph_.size() &&
                              prevNode.index() < currentNode.index() &&
                              currentNode.index() <= context.tapHints_.size();
    const auto hintsSpan =
        hintsAligned ? context.tapHints_ : std::span<const PinyinTapHint>{};

    // Shuangpin (SmartQwerty or Legacy) OR Full Pinyin Legacy / No-Correction.
    auto syls = context.spProfile_
                    ? PinyinEncoder::shuangpinToSyllablesWithFuzzyFlags(
                          pinyin, *context.spProfile_, context.flags_)
                    : PinyinEncoder::stringToSyllablesWithFuzzyFlags(
                          pinyin, context.correctionProfile_.get(),
                          context.flags_);

    std::vector<ScoredPhoneticArc> spCorrCands;
    for (const auto &[init, finals] : syls) {
        if (init == PinyinInitial::Invalid) {
            continue;
        }
        for (const auto &[fn, fnFlags] : finals) {
            auto [stepTotal, stepCorr] = fuzzyFactorSplit(fnFlags);
            const bool isCorr = isCorrectionFlags(fnFlags);
            float eCost = static_cast<float>(stepTotal) * fuzzyCost;
            float cCost = static_cast<float>(stepCorr) * fuzzyCost;
            if (isSmartSp && isCorr && pinyin.size() == 2 &&
                fn != PinyinFinal::Invalid) {
                float continuousCost = 0.0F;
                PinyinCorrectionOp spOp{PinyinCorrectionOpType::Sub, '\0', '\0'};
                if (scoreShuangpinEdgeCorrection(
                        pinyin, prevNode.index(), context.graph_.data(), init,
                        fn, context.spProfile_.get(),
                        context.correctionProfile_.get(),
                        context.personalProfile_,
                        context.adaptiveCorrectionLearning_, hintsSpan,
                        continuousCost, &spOp)) {
                    eCost = (eCost - cCost) + continuousCost;
                    cCost = continuousCost;
                }
                spCorrCands.push_back(ScoredPhoneticArc{
                    .initial1 = init,
                    .final1 = fn,
                    .extraCost = eCost,
                    .corrCost = cCost,
                    .editCount = 1,
                    .isCorrection = true,
                    .requiresMultiSyllable = false,
                    .hasOp = (spOp.typed != '\0'),
                    .op = spOp,
                });
            } else {
                upsertScored(ScoredPhoneticArc{
                    .initial1 = init,
                    .final1 = fn,
                    .extraCost = eCost,
                    .corrCost = cCost,
                    .editCount = static_cast<uint8_t>(isCorr ? 1 : 0),
                    .isCorrection = isCorr,
                    .requiresMultiSyllable = fnFlags.test(
                        PinyinFuzzyFlag::SmartCorrectionOmitInitialAmbiguous),
                });
            }
        }
    }

    if (isSmartSp && !spCorrCands.empty()) {
        constexpr size_t kMaxSpCorrPerEdge = 8;
        if (spCorrCands.size() > kMaxSpCorrPerEdge) {
            std::partial_sort(
                spCorrCands.begin(), spCorrCands.begin() + kMaxSpCorrPerEdge,
                spCorrCands.end(),
                [](const ScoredPhoneticArc &a, const ScoredPhoneticArc &b) {
                    return a.extraCost > b.extraCost;
                });
            spCorrCands.resize(kMaxSpCorrPerEdge);
        }
        for (const auto &c : spCorrCands) {
            upsertScored(c);
        }
    }

    return scored;
}

} // namespace

#endif
void PinyinDictionaryPrivate::findMatchesBetween(
    const PinyinMatchContext &context, const SegmentGraphNode &prevNode,
    const SegmentGraphNode &currentNode,
    MatchedPinyinPaths &currentMatches) const {
    const SegmentGraph &graph = context.graph_;
    auto &matchedPathsMap = *context.matchedPathsMap_;
    auto pinyin = graph.segment(prevNode, currentNode);
#ifndef MIO_ENABLE_SMART_LEARNING
    // If predecessor is a separator, just copy every existing match result
    // over and don't traverse on the trie.
#endif
    if (pinyin.starts_with("\'")) {
        const auto &prevMatches = matchedPathsMap[&prevNode];
        for (const auto &match : prevMatches) {
#ifndef MIO_ENABLE_SMART_LEARNING
            // copy the path, and append current node.
#endif
            auto path = match.path_;
            path.push_back(&currentNode);
            currentMatches.emplace_back(match.result_, std::move(path),
                                        match.flags_);
        }
#ifndef MIO_ENABLE_SMART_LEARNING
        // If the last segment is separator, there
#endif
        if (&currentNode == &graph.end()) {
            WordNode word("", 0);
            context.callback_({&prevNode, &currentNode}, word, 0, nullptr);
        }
        return;
    }

#ifdef MIO_ENABLE_SMART_LEARNING
    const bool isSmart =
        context.correctionProfile_ && context.correctionProfile_->isSmart() &&
        context.flags_.testAny(kSmartCorrectionFlagsMask |
                               PinyinFuzzyFlag::Correction);

    std::optional<std::vector<ScoredPhoneticArc>> lazyScoredArcs;
    auto getScoredArcs = [&]() -> std::span<const ScoredPhoneticArc> {
        if (!lazyScoredArcs) {
            lazyScoredArcs = buildScoredArcsForEdge(context, prevNode,
                                                    currentNode, pinyin);
        }
        return *lazyScoredArcs;
    };

#else
    const auto syls =
        context.spProfile_
            ? PinyinEncoder::shuangpinToSyllablesWithFuzzyFlags(
                  pinyin, *context.spProfile_, context.flags_)
            : PinyinEncoder::stringToSyllablesWithFuzzyFlags(
                  pinyin, context.correctionProfile_.get(), context.flags_);
#endif
    const MatchedPinyinPaths &prevMatchedPaths = matchedPathsMap[&prevNode];
    MatchedPinyinPaths newPaths;
    for (const auto &path : prevMatchedPaths) {
#ifndef MIO_ENABLE_SMART_LEARNING
        // Make a copy of path so we can modify based on it.
#endif
        auto segmentPath = path.path_;
        segmentPath.push_back(&currentNode);

#ifndef MIO_ENABLE_SMART_LEARNING
        // A map from trie (dict) to a lru cache.
#endif
        if (context.nodeCacheMap_) {
#ifdef MIO_ENABLE_SMART_LEARNING
            auto &nodeCache =
                context.nodeCacheMap_->try_emplace(path.trie(), 1024)
                    .first->second;
#else
            auto &nodeCache = (*context.nodeCacheMap_)[path.trie()];
#endif
            auto *p =
                nodeCache.find(segmentPath, context.hasher_, context.hasher_);
            std::shared_ptr<MatchedPinyinTrieNodes> result;
            if (!p) {
                result = std::make_shared<MatchedPinyinTrieNodes>(
                    path.trie(), path.size() + 1);
                nodeCache.insert(context.hasher_.pathToPinyins(segmentPath),
                                 result);
                result->triePositions_ =
#ifdef MIO_ENABLE_SMART_LEARNING
                    traverseAlongPathOneStepByScoredArcs(
                        path, getScoredArcs(), isSmart);
#else
                    traverseAlongPathOneStepBySyllables(path, syls);
#endif
            } else {
                result = *p;
                assert(result->size_ == path.size() + 1);
            }

            if (!result->triePositions_.empty()) {
                newPaths.emplace_back(result, segmentPath, path.flags_);
            }
        } else {
#ifndef MIO_ENABLE_SMART_LEARNING
            // make an empty one
#endif
            newPaths.emplace_back(path.trie(), path.size() + 1, segmentPath,
                                  path.flags_);

            newPaths.back().result_->triePositions_ =
#ifdef MIO_ENABLE_SMART_LEARNING
                traverseAlongPathOneStepByScoredArcs(
                    path, getScoredArcs(), isSmart);
#else
                traverseAlongPathOneStepBySyllables(path, syls);
            // if there's nothing, pop it.
#endif
            if (newPaths.back().triePositions().empty()) {
                newPaths.pop_back();
            }
        }
    }

    if (!context.ignore_.contains(&currentNode)) {
#ifndef MIO_ENABLE_SMART_LEARNING
        // after we match current syllable, we first try to match word.
#endif
        if (!matchWords(context, newPaths)) {
#ifndef MIO_ENABLE_SMART_LEARNING
            // If we failed to match any length 1 word, add a new empty word
            // to make lattice connect together.
#endif
            SegmentGraphPath vec;
            vec.reserve(3);
            if (const auto *prevPrev =
                    prevIsSeparator(context.graph_, prevNode)) {
                vec.push_back(prevPrev);
            }
            vec.push_back(&prevNode);
            vec.push_back(&currentNode);
            WordNode word(pinyin, InvalidWordIndex);
            context.callback_(vec, word, invalidPinyinCost, nullptr);
        }
    }

    std::move(newPaths.begin(), newPaths.end(),
              std::back_inserter(currentMatches));
}

void PinyinDictionaryPrivate::matchNode(
    const PinyinMatchContext &context,
    const SegmentGraphNode &currentNode) const {
    auto &matchedPathsMap = *context.matchedPathsMap_;
#ifndef MIO_ENABLE_SMART_LEARNING
    // Check if the node has been searched already.
#endif
    if (matchedPathsMap.contains(&currentNode)) {
        return;
    }
    auto &currentMatches = matchedPathsMap[&currentNode];
#ifndef MIO_ENABLE_SMART_LEARNING
    // To create a new start.
#endif
    addEmptyMatch(context, currentNode, currentMatches);

#ifndef MIO_ENABLE_SMART_LEARNING
    // Iterate all predecessor and search from them.
#endif
    for (const auto &prevNode : currentNode.prevs()) {
        findMatchesBetween(context, prevNode, currentNode, currentMatches);
    }
}

void PinyinDictionary::matchPrefixImpl(
    const SegmentGraph &graph, const GraphMatchCallback &callback,
    const std::unordered_set<const SegmentGraphNode *> &ignore,
    void *helper) const {
    FCITX_D();

    NodeToMatchedPinyinPathsMap localMatchedPaths;
    PinyinMatchContext context =
        helper ? PinyinMatchContext{graph, callback, ignore,
                                    static_cast<PinyinMatchState *>(helper)}
               : PinyinMatchContext{graph, callback, ignore, localMatchedPaths};

#ifndef MIO_ENABLE_SMART_LEARNING
    // A queue to make sure that node with smaller index will be visted first
    // because we want to make sure every predecessor node are visited before
    // visit the current node.
#endif
    using SegmentGraphNodeQueue =
        std::priority_queue<const SegmentGraphNode *,
                            std::vector<const SegmentGraphNode *>,
                            SegmentGraphNodeGreater>;
    SegmentGraphNodeQueue q;
#ifdef MIO_ENABLE_SMART_LEARNING
    std::unordered_set<const SegmentGraphNode *> queued;
    queued.reserve(graph.size() * 2 + 4);
#endif

    const auto &start = graph.start();
#ifdef MIO_ENABLE_SMART_LEARNING
    queued.insert(&start);
#endif
    q.push(&start);

#ifndef MIO_ENABLE_SMART_LEARNING
    // The match is done with a bfs.
    // E.g
    // xian is
    // start - xi - an - end
    //       \           /
    //        -- xian ---
    // We start with start, then xi, then an and xian, then end.
#endif
    while (!q.empty()) {
        const auto *currentNode = q.top();
        q.pop();

#ifndef MIO_ENABLE_SMART_LEARNING
        // Push successors into the queue.
#endif
        for (const auto &node : currentNode->nexts()) {
#ifdef MIO_ENABLE_SMART_LEARNING
            if (queued.insert(&node).second) {
                q.push(&node);
            }
#else
            q.push(&node);
#endif
        }

        d->matchNode(context, *currentNode);
    }
}

void PinyinDictionary::matchWords(const char *data, size_t size,
                                  PinyinMatchCallback callback) const {
    if (!PinyinEncoder::isValidUserPinyin(data, size)) {
        return;
    }

    FCITX_D();
    std::list<std::pair<const PinyinTrie *, PinyinTrie::position_type>> nodes;
    for (size_t i = 0; i < dictSize(); i++) {
        if (d->flags_[i].test(PinyinDictFlag::Disabled)) {
            continue;
        }
        const auto &trie = *this->trie(i);
        nodes.emplace_back(&trie, 0);
    }
    for (size_t i = 0; i <= size && !nodes.empty(); i++) {
        char current;
        if (i < size) {
            current = data[i];
        } else {
            current = pinyinHanziSep;
        }
        searchOneStep(nodes, current);
    }

    for (auto &node : nodes) {
        node.first->foreach(
            [&node, &callback, size](PinyinTrie::value_type value, size_t len,
                                     uint64_t pos) {
                std::string s;
                node.first->suffix(s, len + size + 1, pos);

                auto view = std::string_view(s);
                return callback(view.substr(0, size), view.substr(size + 1),
                                value);
            },
            node.second);
    }
}

void PinyinDictionary::matchWordsPrefix(const char *data, size_t size,
                                        PinyinMatchCallback callback) const {
    if (!PinyinEncoder::isValidUserPinyin(data, size)) {
        return;
    }

    FCITX_D();
    std::list<std::pair<const PinyinTrie *, PinyinTrie::position_type>> nodes;
    for (size_t i = 0; i < dictSize(); i++) {
        if (d->flags_[i].test(PinyinDictFlag::Disabled)) {
            continue;
        }
        const auto &trie = *this->trie(i);
        nodes.emplace_back(&trie, 0);
    }
    for (size_t i = 0; i < size && !nodes.empty(); i++) {
        searchOneStep(nodes, data[i]);
    }

    for (auto &node : nodes) {
        node.first->foreach(
            [&node, &callback, size](PinyinTrie::value_type value, size_t len,
                                     uint64_t pos) {
                std::string s;
                node.first->suffix(s, len + size, pos);

                std::string_view view(s);
                if (auto sep = view.find(pinyinHanziSep, size);
                    sep != std::string::npos) {
                    return callback(view.substr(0, sep), view.substr(sep + 1),
                                    value);
                }
                return true;
            },
            node.second);
    }
}

PinyinDictionary::PinyinDictionary()
    : d_ptr(std::make_unique<PinyinDictionaryPrivate>(this)) {
    FCITX_D();
    d->conn_ = connect<TrieDictionary::dictSizeChanged>([this](size_t size) {
        FCITX_D();
        d->flags_.resize(size);
    });
    d->flags_.resize(dictSize());
}

PinyinDictionary::~PinyinDictionary() {}

void PinyinDictionary::load(size_t idx, const char *filename,
                            PinyinDictFormat format) {
    std::ifstream in(filename, std::ios::in | std::ios::binary);
    throw_if_io_fail(in);
    load(idx, in, format);
}

void PinyinDictionary::load(size_t idx, std::istream &in,
                            PinyinDictFormat format) {
    setTrie(idx, load(in, format));
}

PinyinDictionary::TrieType PinyinDictionary::load(std::istream &in,
                                                  PinyinDictFormat format) {
    switch (format) {
    case PinyinDictFormat::Text:
        return loadTextImpl(in);
    case PinyinDictFormat::Binary:
        return loadBinaryImpl(in);
    default:
        throw std::invalid_argument("invalid format type");
    }
}

void PinyinDictionary::loadText(size_t idx, std::istream &in) {
    *mutableTrie(idx) = loadTextImpl(in);
}

void PinyinDictionary::loadBinary(size_t idx, std::istream &in) {
    *mutableTrie(idx) = loadBinaryImpl(in);
}

void PinyinDictionary::save(size_t idx, const char *filename,
                            PinyinDictFormat format) {
    std::ofstream fout(filename, std::ios::out | std::ios::binary);
    throw_if_io_fail(fout);
    save(idx, fout, format);
}

void PinyinDictionary::save(size_t idx, std::ostream &out,
                            PinyinDictFormat format) {
    switch (format) {
    case PinyinDictFormat::Text:
        saveText(idx, out);
        break;
    case PinyinDictFormat::Binary: {
        throw_if_io_fail(marshall(out, pinyinBinaryFormatMagic));
        throw_if_io_fail(marshall(out, pinyinBinaryFormatVersion));

        writeZSTDCompressed(out, [this, idx](std::ostream &compressOut) {
            mutableTrie(idx)->save(compressOut);
        });
    } break;
    default:
        throw std::invalid_argument("invalid format type");
    }
}

void PinyinDictionary::saveText(size_t idx, std::ostream &out) {
    std::string buf;
    std::ios state(nullptr);
    state.copyfmt(out);
    const auto &trie = *this->trie(idx);
    trie.foreach([&trie, &buf, &out](float value, size_t _len,
                                     PinyinTrie::position_type pos) {
        trie.suffix(buf, _len, pos);
        auto sep = buf.find(pinyinHanziSep);
        if (sep == std::string::npos) {
            return true;
        }
        auto fullPinyin = PinyinEncoder::decodeFullPinyin(buf.data(), sep);
        std::string_view ref(buf);
        out << fcitx::stringutils::escapeForValue(ref.substr(sep + 1)) << " "
            << fullPinyin << " " << std::setprecision(16) << value << '\n';
        return true;
    });
    out.copyfmt(state);
}

void PinyinDictionary::addWord(size_t idx, std::string_view fullPinyin,
                               std::string_view hanzi, float cost) {
    auto result = PinyinEncoder::encodeFullPinyinWithFlags(
        fullPinyin, PinyinFuzzyFlag::VE_UE);
    result.push_back(pinyinHanziSep);
    result.insert(result.end(), hanzi.begin(), hanzi.end());
    TrieDictionary::addWord(idx, std::string_view(result.data(), result.size()),
                            cost);
}

std::optional<float>
PinyinDictionary::lookupWord(size_t idx, std::string_view fullPinyin,
                             std::string_view hanzi) const {
    auto result = PinyinEncoder::encodeFullPinyinWithFlags(
        fullPinyin, PinyinFuzzyFlag::VE_UE);
    result.push_back(pinyinHanziSep);
    result.insert(result.end(), hanzi.begin(), hanzi.end());
    auto value = trie(idx)->exactMatchSearchRaw(result.data(), result.size());
    if (PinyinTrie::isValidRaw(value)) {
        return value;
    }
    return std::nullopt;
}

bool PinyinDictionary::removeWord(size_t idx, std::string_view fullPinyin,
                                  std::string_view hanzi) {
    auto result = PinyinEncoder::encodeFullPinyinWithFlags(
        fullPinyin, PinyinFuzzyFlag::VE_UE);
    result.push_back(pinyinHanziSep);
    result.insert(result.end(), hanzi.begin(), hanzi.end());
    return TrieDictionary::removeWord(
        idx, std::string_view(result.data(), result.size()));
}

#ifdef MIO_ENABLE_SMART_LEARNING
size_t PinyinDictionary::removeWordByText(size_t idx, std::string_view hanzi) {
    if (idx >= dictSize() || hanzi.empty()) {
        return 0;
    }
    std::vector<std::string> keysToRemove;
    std::string buf;
    const auto &t = *this->trie(idx);
    t.foreach([&t, &buf, hanzi, &keysToRemove](float, size_t len,
                                               PinyinTrie::position_type pos) {
        t.suffix(buf, len, pos);
        const auto sep = buf.find(pinyinHanziSep);
        if (sep != std::string::npos &&
            std::string_view(buf).substr(sep + 1) == hanzi) {
            keysToRemove.push_back(buf);
        }
        return true;
    });
    size_t removed = 0;
    for (const auto &key : keysToRemove) {
        if (TrieDictionary::removeWord(idx, key)) {
            ++removed;
        }
    }
    return removed;
}

#endif
void PinyinDictionary::setFlags(size_t idx, PinyinDictFlags flags) {
    FCITX_D();
    if (idx >= dictSize()) {
        return;
    }
    d->flags_.resize(dictSize());
    d->flags_[idx] = flags;
}
} // namespace libime
