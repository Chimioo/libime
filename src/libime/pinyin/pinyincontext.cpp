/*
 * SPDX-FileCopyrightText: 2017-2017 CSSlayer <wengxt@gmail.com>
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#include "pinyincontext.h"
#include <algorithm>
#ifdef MIO_ENABLE_SMART_LEARNING
#include <array>
#endif
#include <cassert>
#include <cstddef>
#ifdef MIO_ENABLE_SMART_LEARNING
#include <cmath>
#include <deque>
#endif
#include <functional>
#include <iterator>
#include <limits>
#include <list>
#include <memory>
#ifdef MIO_ENABLE_SMART_LEARNING
#include <optional>
#include <ranges>
#endif
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <boost/container_hash/hash.hpp>
#include <fcitx-utils/charutils.h>
#include <fcitx-utils/inputbuffer.h>
#include <fcitx-utils/keysym.h>
#include <fcitx-utils/macros.h>
#include <fcitx-utils/signals.h>
#include <fcitx-utils/stringutils.h>
#include <fcitx-utils/utf8.h>
#include "libime/core/historybigram.h"
#include "libime/core/inputbuffer.h"
#include "libime/core/languagemodel.h"
#include "libime/core/lattice.h"
#include "libime/core/segmentgraph.h"
#include "libime/core/userlanguagemodel.h"
#include "libime/pinyin/constants.h"
#ifdef MIO_ENABLE_SMART_LEARNING
#include "pinyincorrectionprofile.h"
#endif
#include "pinyindecoder.h"
#include "pinyindecoder_p.h"
#include "pinyinencoder.h"
#include "pinyinime.h"
#include "pinyinmatchstate.h"
#ifdef MIO_ENABLE_SMART_LEARNING
#include "pinyinpersonalprofile.h"
#include "pinyinsyllablefst.h"
#endif

namespace libime {

#ifdef MIO_ENABLE_SMART_LEARNING
namespace {

std::vector<PinyinCorrectionOp>
extractSentenceOps(const SegmentGraph &segs, const SentenceResult &cand) {
    std::vector<PinyinCorrectionOp> ops;
    for (const auto *node : cand.sentence()) {
        const auto &pNode = node->as<PinyinLatticeNode>();
        if (!pNode.isCorrection() || pNode.isSoftPhonology()) {
            continue;
        }
        const auto recordedOps = pNode.correctionOps();
        if (!recordedOps.empty()) {
            ops.insert(ops.end(), recordedOps.begin(), recordedOps.end());
            continue;
        }
        const auto &path = node->path();
        const auto &encoded = pNode.encodedPinyin();
        std::vector<std::pair<size_t, size_t>> segsNoSep;
        if (path.size() >= 2) {
            segsNoSep.reserve(path.size() - 1);
            for (size_t k = 0; k + 1 < path.size(); k++) {
                const size_t s = path[k]->index();
                const size_t e = path[k + 1]->index();
                if (s > e || e > segs.size()) {
                    continue;
                }
                if (segs.segment(s, e) != "'") {
                    segsNoSep.emplace_back(s, e);
                }
            }
        }
        if (segsNoSep.empty() || segsNoSep.size() * 2 != encoded.size()) {
            continue;
        }
        for (size_t k = 0; k < segsNoSep.size(); k++) {
            auto rawSyl = segs.segment(segsNoSep[k].first, segsNoSep[k].second);
            auto targetSyl =
                PinyinEncoder::decodeFullPinyin(&encoded[k * 2], 2);
            if (auto op = extractCorrectionOp(rawSyl, targetSyl)) {
                ops.push_back(*op);
            }
        }
    }
    return ops;
}

float sentenceCorrCost(const SentenceResult &cand) {
    float total = 0.0F;
    for (const auto *node : cand.sentence()) {
        const auto &pNode = node->as<PinyinLatticeNode>();
        if (pNode.isCorrection()) {
            total += pNode.corrCost();
        }
    }
    return total;
}

bool arcListsEqual(const std::vector<ScoredPhoneticArc> &a,
                   const std::vector<ScoredPhoneticArc> &b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].initial1 != b[i].initial1 || a[i].final1 != b[i].final1 ||
            a[i].initial2 != b[i].initial2 || a[i].final2 != b[i].final2 ||
            a[i].isCorrection != b[i].isCorrection ||
            a[i].requiresMultiSyllable != b[i].requiresMultiSyllable ||
            std::abs(a[i].extraCost - b[i].extraCost) > 1e-4F ||
            std::abs(a[i].corrCost - b[i].corrCost) > 1e-4F) {
            return false;
        }
    }
    return true;
}

std::string_view candidateRawSegment(const SegmentGraph &segs,
                                     const SentenceResult &cand,
                                     size_t endOverride = 0) {
    if (cand.sentence().empty()) {
        return {};
    }
    const size_t startIdx = cand.sentence().front()->from()->index();
    const size_t endIdx =
        endOverride > 0 ? endOverride : cand.sentence().back()->to()->index();
    if (endIdx <= startIdx || endIdx > segs.size()) {
        return {};
    }
    return segs.segment(startIdx, endIdx);
}

bool isFullSpanSingleSyllableExact(const SegmentGraphNode * /*bos*/,
                                   size_t fullEnd,
                                   const SentenceResult &cand) {
    if (cand.sentence().size() != 1) {
        return false;
    }
    const auto *node = cand.sentence().front();
    if (node->from()->index() != 0 || node->to()->index() != fullEnd) {
        return false;
    }
    const auto &pNode = node->as<PinyinLatticeNode>();
    return !pNode.isCorrection() && pNode.encodedPinyin().size() == 2;
}

bool isFullSpan(const SegmentGraphNode * /*bos*/, size_t fullEnd,
                const SentenceResult &cand, size_t endOverride = 0) {
    if (cand.sentence().empty()) {
        return false;
    }
    const size_t endIdx =
        endOverride > 0 ? endOverride : cand.sentence().back()->to()->index();
    return cand.sentence().front()->from()->index() == 0 && endIdx == fullEnd;
}

} // namespace

#endif
namespace {
enum class LearnWordResult {
    Normal,  /// word is consisted all from regular word from dict.
    Custom,  /// word is consisted with custom word (e.g. symbol replacement).
    Ignored, /// not learned as word.
};

enum class SelectedPinyinType {
    Normal,
    Custom,
    Separator,
#ifdef MIO_ENABLE_SMART_LEARNING
    PersonalPhrase,
    ScopedRecall,
#endif
};

// Get encoded full pinyin.
std::string sentenceEncodedFullPinyin(const SentenceResult &candidate) {
    std::string pinyin;
    size_t length = 0;
    for (const auto &node : candidate.sentence()) {
        if (!node->as<PinyinLatticeNode>().encodedPinyin().empty()) {
            length += node->as<PinyinLatticeNode>().encodedPinyin().size();
        }
    }
    pinyin.reserve(length);
    for (const auto &node : candidate.sentence()) {
        if (!node->as<PinyinLatticeNode>().encodedPinyin().empty()) {
            pinyin += node->as<PinyinLatticeNode>().encodedPinyin();
        }
    }
    return pinyin;
}

size_t candidateSelectTo(const SentenceResult &candidate) {
    return candidate.sentence().empty()
               ? 0
               : candidate.sentence().back()->to()->index();
}

struct SelectedPinyin {
    SelectedPinyin(size_t s, PinyinWordNode word, SelectedPinyinType type)
        : offset_(s), word_(std::move(word)), type_(type) {}

    const std::string &encodedPinyin() const { return word_.encodedPinyin(); }

    size_t offset_;
    PinyinWordNode word_;
    SelectedPinyinType type_;
};

struct CandidateDedupByPinyin {
    std::string text_;
    std::string fullPinyin_;

    bool operator==(const CandidateDedupByPinyin &other) const {
        return text_ == other.text_ && fullPinyin_ == other.fullPinyin_;
    }
};

struct CandidateDedupByPinyinHash {
    size_t operator()(const CandidateDedupByPinyin &key) const {
        size_t seed = std::hash<std::string>()(key.text_);
        boost::hash_combine(seed, std::hash<std::string>()(key.fullPinyin_));
        return seed;
    }
};

CandidateDedupByPinyin candidateDedupByPinyin(const SentenceResult &candidate) {
    return {.text_ = candidate.toString(),
            .fullPinyin_ = sentenceEncodedFullPinyin(candidate)};
}

struct CandidateDedupBySelectRange {
    std::string text_;
#ifdef MIO_ENABLE_SMART_LEARNING
    size_t end_ = 0;
#else
    std::string end_;
#endif

    bool operator==(const CandidateDedupBySelectRange &other) const {
#ifdef MIO_ENABLE_SMART_LEARNING
        return end_ == other.end_ && text_ == other.text_;
#else
        return text_ == other.text_ && end_ == other.end_;
#endif
    }
};

struct CandidateDedupBySelectRangeHash {
    size_t operator()(const CandidateDedupBySelectRange &key) const {
        size_t seed = std::hash<std::string>()(key.text_);
#ifdef MIO_ENABLE_SMART_LEARNING
        boost::hash_combine(seed, key.end_);
#else
        boost::hash_combine(seed, std::hash<std::string>()(key.end_));
#endif
        return seed;
    }
};

CandidateDedupBySelectRange
#ifdef MIO_ENABLE_SMART_LEARNING
candidateDedupBySelectRange(const SentenceResult &candidate,
                            size_t endOverride = 0) {
#else
candidateDedupBySelectRange(const SentenceResult &candidate) {
#endif
    return {.text_ = candidate.toString(),
#ifdef MIO_ENABLE_SMART_LEARNING
            .end_ = endOverride > 0 ? endOverride : candidateSelectTo(candidate)};
#else
            .end_ = std::to_string(candidateSelectTo(candidate))};
#endif
}

bool hasCorrection(const SentenceResult &candidate) {
    return std::ranges::any_of(
        candidate.sentence(), [](const LatticeNode *node) {
            return node->as<PinyinLatticeNode>().isCorrection();
        });
}

} // namespace

class PinyinContextPrivate : public fcitx::QPtrHolder<PinyinContext> {
public:
    PinyinContextPrivate(PinyinContext *q, PinyinIME *ime)
        : QPtrHolder(q), ime_(ime), matchState_(q) {}

    std::vector<std::vector<SelectedPinyin>> selected_;

    bool sp_ = false;
#ifdef MIO_ENABLE_SMART_LEARNING
    bool sensitiveField_ = false;
#endif
    int maxSentenceLength_ = -1;
    PinyinIME *ime_;
    SegmentGraph segs_;
    Lattice lattice_;
    PinyinMatchState matchState_;
    std::vector<SentenceResult> candidates_;
#ifdef MIO_ENABLE_SMART_LEARNING
    std::vector<float> cachedCandidatePersonalScores_;
#endif
    std::unordered_set<std::string> candidatesSet_;
    mutable bool candidatesToCursorNeedUpdate_ = true;
    mutable std::vector<SentenceResult> candidatesToCursor_;
    mutable std::unordered_set<std::string> candidatesToCursorSet_;
    std::vector<fcitx::ScopedConnection> conn_;
    std::list<PinyinWordNode> contextWords_;

#ifdef MIO_ENABLE_SMART_LEARNING
    struct PendingPersonalObs {
        std::vector<PinyinCorrectionOp> confirmedOps;
        std::vector<PinyinCorrectionOp> rejectedOps;
        std::string rawInput;
        std::string targetPinyin;
        std::string chosenWord;
        std::string skippedTopWord;
        std::string skippedTopPinyin;
        std::string runnerUpWord;
        std::string prevWord;
        struct IntraNodeCtxPair {
            std::string prevWord;
            std::string targetPinyin;
            std::string chosenWord;
            std::string skippedWord;
        };
        std::vector<IntraNodeCtxPair> intraNodePairs;
        bool wasCorrection = false;
        bool skippedTopWasCorrection = false;
        PinyinCorrectionFeedback correctionFeedback =
            PinyinCorrectionFeedback::None;
        int displayedRank = 0;
        bool rerankPromotedTop = false;
        std::vector<std::pair<std::string, std::string>> skippedRunners;
    };
    std::vector<PendingPersonalObs> pendingObs_;
    PinyinContext::DisplayRerankSnapshot displaySnapshot_;
    std::string backtrackPeakRaw_;
    std::vector<std::string> backtrackPeakCandidates_;
    size_t backtrackStartOffset_ = 0;
    bool backtracking_ = false;
    std::vector<PinyinTapHint> tapHints_;
    std::optional<PinyinTapHint> queuedTapHint_;
    std::optional<std::span<const PinyinTapHint>> overrideTapHints_;
    uint64_t lastScoringRevision_ = 0;
    std::string lastLeadingPrevWord_;
    float effectiveExactProtectMargin_ = 1.45F;
    struct AuxSegmentGraph {
        SegmentGraph graph;
    };
    std::deque<AuxSegmentGraph> auxGraphs_;
    std::deque<Lattice> auxLattices_;
    std::vector<std::unique_ptr<PinyinLatticeNode>> livingNodes_;
    std::unordered_map<const LatticeNode *, PinyinCorrectionOp> auxCorrOps_;
    std::unordered_map<const LatticeNode *, size_t> auxFullSpanEnd_;
    std::unordered_set<const LatticeNode *> auxJianpinNodes_;
    PinyinContext::LastLearnRecord lastLearnRecord_;
    std::string pendingTwinBeforeText_;
    float pendingTwinChooseLatencyMs_ = 0.0F;
    float pendingTwinSelfInfo_ = 0.0F;

    std::string currentLeadingPrevWord() const {
        for (auto it = selected_.rbegin(); it != selected_.rend(); ++it) {
            for (auto itemIt = it->rbegin(); itemIt != it->rend(); ++itemIt) {
                if (itemIt->type_ != SelectedPinyinType::Separator &&
                    !itemIt->word_.word().empty()) {
                    return itemIt->word_.word();
                }
            }
        }
        if (!contextWords_.empty()) {
            return contextWords_.back().word();
        }
        return {};
    }

    size_t effectiveCandidateEnd(const SentenceResult &cand) const {
        if (cand.sentence().empty()) {
            return 0;
        }
        const auto *last = cand.sentence().back();
        if (auto it = auxFullSpanEnd_.find(last);
            it != auxFullSpanEnd_.end()) {
            return it->second;
        }
        return last->to()->index();
    }

    bool isAuxBacktrackCandidate(const SentenceResult &cand) const {
        if (cand.sentence().empty()) {
            return false;
        }
        const auto *last = cand.sentence().back();
        return auxFullSpanEnd_.contains(last) && !auxJianpinNodes_.contains(last);
    }

    bool isCandidateCorrection(const SentenceResult &cand) const {
        return hasCorrection(cand) || isAuxBacktrackCandidate(cand) ||
               std::ranges::any_of(cand.sentence(), [this](const LatticeNode *n) {
                   return auxCorrOps_.contains(n);
               });
    }

    std::span<const PinyinTapHint> activeTapHintsSub(size_t offset) const {
        if (offset >= tapHints_.size()) {
            return {};
        }
        return std::span<const PinyinTapHint>(tapHints_).subspan(offset);
    }

#endif
    size_t alignCursorToNextSegment() const {
        FCITX_Q();
        auto currentCursor = q->cursor();
        auto start = q->selectedLength();
        if (currentCursor < start) {
            return start;
        }
        while (segs_.nodes(currentCursor - start).empty() &&
               currentCursor < q->size()) {
            currentCursor += 1;
        }
        return currentCursor;
    }

    bool needCandidatesToCursor() const {
        FCITX_Q();
        if (q->cursor() == q->selectedLength()) {
            return false;
        }

        return alignCursorToNextSegment() != q->size();
    }

    void clearCandidates() {
        candidates_.clear();
#ifdef MIO_ENABLE_SMART_LEARNING
        cachedCandidatePersonalScores_.clear();
#endif
        candidatesToCursor_.clear();
        candidatesToCursorNeedUpdate_ = false;
        candidatesSet_.clear();
        candidatesToCursorSet_.clear();
#ifdef MIO_ENABLE_SMART_LEARNING
        livingNodes_.clear();
        auxLattices_.clear();
        auxGraphs_.clear();
        auxCorrOps_.clear();
        auxFullSpanEnd_.clear();
        auxJianpinNodes_.clear();
        displaySnapshot_ = {};
#endif
    }

    void updateCandidatesToCursor() const {
        FCITX_Q();
        if (!candidatesToCursorNeedUpdate_) {
            return;
        }
        candidatesToCursorNeedUpdate_ = false;
        candidatesToCursor_.clear();
        candidatesToCursorSet_.clear();

        std::unordered_map<CandidateDedupByPinyin, size_t,
                           CandidateDedupByPinyinHash>
            duplicateByPinyin;
        auto insertCandidate = [this,
                                &duplicateByPinyin](SentenceResult candidate) {
            auto byPinyin = candidateDedupByPinyin(candidate);
            auto byPinyinIter = duplicateByPinyin.find(byPinyin);
            if (byPinyinIter != duplicateByPinyin.end()) {
                auto &oldCandidate = candidatesToCursor_[byPinyinIter->second];
                if (std::make_tuple(candidateSelectTo(candidate),
                                    candidate.score()) >
                    std::make_tuple(candidateSelectTo(oldCandidate),
                                    oldCandidate.score())) {
                    oldCandidate = std::move(candidate);
                }
                return;
            }

            candidatesToCursor_.push_back(std::move(candidate));
            duplicateByPinyin.emplace(byPinyin, candidatesToCursor_.size() - 1);
            candidatesToCursorSet_.insert(std::move(byPinyin.text_));
        };

        auto start = q->selectedLength();
        auto currentCursor = alignCursorToNextSegment();
        // Poke best sentence from lattice, ignore nbest option for now.
        auto nodeRange = lattice_.nodes(&segs_.node(currentCursor - start));
        if (!nodeRange.empty()) {
            insertCandidate(nodeRange.front().toSentenceResult());
        }
        for (const auto &candidate : candidates_) {
            const auto &sentence = candidate.sentence();
#ifdef MIO_ENABLE_SMART_LEARNING
            if (sentence.empty()) {
                continue;
            }
            if (auxFullSpanEnd_.contains(sentence.back()) &&
                effectiveCandidateEnd(candidate) + start > currentCursor) {
                continue;
            }
#endif
            if (sentence.size() == 1) {
#ifdef MIO_ENABLE_SMART_LEARNING
                if (effectiveCandidateEnd(candidate) + start > currentCursor) {
#else
                if (candidateSelectTo(candidate) + start > currentCursor) {
#endif
                    continue;
                }
                insertCandidate(candidate);
            } else if (sentence.size() > 1) {
                auto newSentence = sentence;
                while (!newSentence.empty() &&
#ifdef MIO_ENABLE_SMART_LEARNING
                       newSentence.back()->to()->index() + start >
                           currentCursor) {
#else
                       candidateSelectTo(candidate) + start > currentCursor) {
#endif
                    newSentence.pop_back();
                }
                if (!newSentence.empty()) {
                    SentenceResult partial(newSentence,
                                           newSentence.back()->score());
                    insertCandidate(std::move(partial));
                }
            }
        }

        std::unordered_set<CandidateDedupBySelectRange,
                           CandidateDedupBySelectRangeHash>
            duplicateByRange;
        std::erase_if(
            candidatesToCursor_,
            [&duplicateByRange](const SentenceResult &candidate) {
                if (duplicateByRange
                        .insert(candidateDedupBySelectRange(candidate))
                        .second) {
                    return false;
                }
                return hasCorrection(candidate);
            });
    }

    template <typename FillSentence>
    void selectHelper(const FillSentence &fillSentence) {
        FCITX_Q();
        selected_.emplace_back();

        auto &selection = selected_.back();
        fillSentence(selection);
        // add some special code for handling separator at the end
        auto remain =
            std::string_view(q->userInput()).substr(q->selectedLength());
        if (!remain.empty()) {
            if (std::all_of(remain.begin(), remain.end(),
                            [](char c) { return c == '\''; })) {
                selection.emplace_back(q->size(), PinyinWordNode({}, 0),
                                       SelectedPinyinType::Separator);
            }
        }

#ifdef MIO_ENABLE_SMART_LEARNING
        if (!q->selected()) {
            // Reset incremental lattice & match paths so remaining syllables
            // always decode conditioned on the newly selected prefix state.
            lattice_.clear();
            matchState_.clearPaths();
            segs_ = SegmentGraph();
        }
#endif
        q->update();
    }

    void select(const SentenceResult &sentence) {
        FCITX_Q();
#ifdef MIO_ENABLE_SMART_LEARNING
        PendingPersonalObs obs;
        const bool collectCorr = ime_->adaptiveCorrectionLearning();
        const bool collectCand = ime_->adaptiveCandidateLearning();
        if ((collectCorr || collectCand) && !sentence.sentence().empty()) {
            obs.prevWord = currentLeadingPrevWord();
            obs.chosenWord = sentence.toString();
            const size_t effEnd = effectiveCandidateEnd(sentence);
            obs.rawInput =
                std::string(candidateRawSegment(segs_, sentence, effEnd));
            obs.targetPinyin = q->candidateFullPinyin(sentence);
            std::vector<PinyinCorrectionOp> auxOps;
            for (const auto *node : sentence.sentence()) {
                if (auto it = auxCorrOps_.find(node); it != auxCorrOps_.end()) {
                    auxOps.push_back(it->second);
                }
            }
            const bool isAuxBt = isAuxBacktrackCandidate(sentence);
            obs.wasCorrection = hasCorrection(sentence) || !auxOps.empty() || isAuxBt;
            if (collectCorr && !sp_ && obs.wasCorrection) {
                if (!isAuxBt) {
                    obs.confirmedOps = extractSentenceOps(segs_, sentence);
                } else if (obs.targetPinyin.find('\'') == std::string::npos) {
                    if (auto op = extractCorrectionOp(obs.rawInput, obs.targetPinyin)) {
                        obs.confirmedOps.push_back(*op);
                    }
                }
                obs.confirmedOps.insert(obs.confirmedOps.end(), auxOps.begin(),
                                        auxOps.end());
            }
            const size_t chosenSpan = effEnd;
            const auto &activeCands =
                needCandidatesToCursor() ? candidatesToCursor_ : candidates_;
            int chosenCandIdx = -1;
            for (size_t i = 0; i < activeCands.size(); ++i) {
                if (&activeCands[i] == &sentence) {
                    chosenCandIdx = static_cast<int>(i);
                    break;
                }
            }
            if (chosenCandIdx < 0) {
                for (size_t i = 0; i < activeCands.size(); ++i) {
                    if (effectiveCandidateEnd(activeCands[i]) == chosenSpan &&
                        activeCands[i].toString() == obs.chosenWord) {
                        chosenCandIdx = static_cast<int>(i);
                        break;
                    }
                }
            }

            auto isCandCorr = [this](const SentenceResult &cand) {
                return isCandidateCorrection(cand);
            };
            const SentenceResult *shownTop = nullptr;

            if (displaySnapshot_.valid &&
                !displaySnapshot_.displayToCandidateIdx.empty()) {
                obs.rerankPromotedTop = displaySnapshot_.rerankChangedTop;
                int displayedRank = -1;
                if (chosenCandIdx >= 0) {
                    for (size_t r = 0;
                         r < displaySnapshot_.displayToCandidateIdx.size();
                         ++r) {
                        if (displaySnapshot_.displayToCandidateIdx[r] ==
                            chosenCandIdx) {
                            displayedRank = static_cast<int>(r);
                            break;
                        }
                    }
                }
                if (displayedRank < 0) {
                    displayedRank = chosenCandIdx >= 0 ? chosenCandIdx : 0;
                }
                obs.displayedRank = displayedRank;

                const int topIdx = displaySnapshot_.displayedTopCandidateIdx;
                if (topIdx >= 0 &&
                    static_cast<size_t>(topIdx) < activeCands.size()) {
                    shownTop = &activeCands[topIdx];
                }
                const bool topMatchesChosen =
                    (displayedRank == 0) ||
                    (displaySnapshot_.displayedTopWord == obs.chosenWord);

                if (!topMatchesChosen) {
                    const bool topSameSpan =
                        shownTop != nullptr &&
                        effectiveCandidateEnd(*shownTop) == chosenSpan;
                    if (topSameSpan) {
                        obs.skippedTopWord = displaySnapshot_.displayedTopWord;
                        obs.skippedTopPinyin =
                            displaySnapshot_.displayedTopPinyin;
                        const auto &topCand = *shownTop;
                        if (obs.skippedTopWord.empty()) {
                            obs.skippedTopWord = topCand.toString();
                        }
                        if (obs.skippedTopPinyin.empty()) {
                            obs.skippedTopPinyin =
                                q->candidateFullPinyin(topCand);
                        }
                        obs.skippedTopWasCorrection = isCandCorr(topCand);
                    }
                    // Pairwise Top-K skipped runners (display ranks 1..min(rank-1, 3)).
                    const int maxRunner = std::min(displayedRank, 4);
                    for (int r = 1; r < maxRunner; ++r) {
                        if (static_cast<size_t>(r) >=
                            displaySnapshot_.displayToCandidateIdx.size()) {
                            break;
                        }
                        const int cIdx =
                            displaySnapshot_.displayToCandidateIdx[r];
                        if (cIdx >= 0 &&
                            static_cast<size_t>(cIdx) < activeCands.size()) {
                            const auto &rc = activeCands[cIdx];
                            if (effectiveCandidateEnd(rc) == chosenSpan) {
                                auto w = rc.toString();
                                if (w != obs.chosenWord) {
                                    if (obs.skippedTopWord.empty()) {
                                        obs.skippedTopWord = std::move(w);
                                        obs.skippedTopPinyin =
                                            q->candidateFullPinyin(rc);
                                        obs.skippedTopWasCorrection =
                                            isCandCorr(rc);
                                    } else {
                                        obs.skippedRunners.emplace_back(
                                            q->candidateFullPinyin(rc),
                                            std::move(w));
                                    }
                                }
                            }
                        }
                    }
                    // Picking the #1 partial-span candidate when display rank 0
                    // was a longer span is NOT a Lattice/Rerank stage loss!
                    if (!topSameSpan && obs.skippedTopWord.empty()) {
                        obs.displayedRank = 0;
                    }
                } else if (displayedRank == 0) {
                    // Record same-span display rank-1 runner-up so Mio-HBT can
                    // perform unbiased Top-1 counterfactual trust evaluation.
                    for (size_t r = 1;
                         r < displaySnapshot_.displayToCandidateIdx.size() &&
                         r <= 4;
                         ++r) {
                        const int cIdx =
                            displaySnapshot_.displayToCandidateIdx[r];
                        if (cIdx >= 0 &&
                            static_cast<size_t>(cIdx) < activeCands.size()) {
                            const auto &rc = activeCands[cIdx];
                            if (effectiveCandidateEnd(rc) == chosenSpan) {
                                auto w = rc.toString();
                                if (w != obs.chosenWord) {
                                    obs.runnerUpWord = std::move(w);
                                    break;
                                }
                            }
                        }
                    }
                }
            } else {
                if (!activeCands.empty()) {
                    shownTop = &activeCands.front();
                }
                int sameSpanRank = 0;
                bool foundChosen = false;
                for (const auto &topCand : activeCands) {
                    if (effectiveCandidateEnd(topCand) != chosenSpan) {
                        continue;
                    }
                    auto topWord = topCand.toString();
                    if (!foundChosen) {
                        if (topWord == obs.chosenWord) {
                            obs.displayedRank = sameSpanRank;
                            foundChosen = true;
                            if (sameSpanRank > 0) {
                                break;
                            }
                            continue;
                        }
                        if (sameSpanRank == 0) {
                            obs.skippedTopWord = std::move(topWord);
                            obs.skippedTopPinyin = q->candidateFullPinyin(topCand);
                            const bool topIsCorr = isCandCorr(topCand);
                            obs.skippedTopWasCorrection = topIsCorr;
                        } else if (obs.skippedRunners.size() < 3) {
                            obs.skippedRunners.emplace_back(
                                q->candidateFullPinyin(topCand),
                                std::move(topWord));
                        }
                        sameSpanRank++;
                    } else if (topWord != obs.chosenWord) {
                        // Record rank-1 runner-up on Rank-0 commits even when
                        // displaySnapshot_ is absent (offline / non-Android runs).
                        obs.runnerUpWord = std::move(topWord);
                        break;
                    }
                }
            }
            // Detect intra-sentence contextual homophone divergence against
            // shownTop (e.g. user picked "找+师姐" over "找+世界" on "zhaoshijie").
            if (collectCand && obs.displayedRank > 0 && shownTop &&
                sentence.sentence().size() >= 2 &&
                shownTop->sentence().size() == sentence.sentence().size()) {
                for (size_t k = 1; k < sentence.sentence().size(); ++k) {
                    const auto *prevCh = sentence.sentence()[k - 1];
                    const auto *prevTop = shownTop->sentence()[k - 1];
                    const auto *curCh = sentence.sentence()[k];
                    const auto *curTop = shownTop->sentence()[k];
                    if (prevCh->word() == prevTop->word() &&
                        !prevCh->word().empty() &&
                        curCh->word() != curTop->word() &&
                        !curCh->word().empty()) {
                        const auto &encCh =
                            curCh->as<PinyinLatticeNode>().encodedPinyin();
                        const auto &encTop =
                            curTop->as<PinyinLatticeNode>().encodedPinyin();
                        if (!encCh.empty() && encCh == encTop) {
                            obs.intraNodePairs.push_back(
                                PendingPersonalObs::IntraNodeCtxPair{
                                    prevCh->word(),
                                    PinyinEncoder::decodeFullPinyin(encCh),
                                    curCh->word(), curTop->word()});
                        }
                    }
                }
            }
            if (collectCorr && shownTop &&
                effectiveCandidateEnd(*shownTop) == chosenSpan) {
                auto isExact = [&](const SentenceResult &cand) {
                    if (effectiveCandidateEnd(cand) != chosenSpan ||
                        isCandCorr(cand) ||
                        std::ranges::any_of(cand.sentence(),
                                            [this](const auto *n) {
                                                return ime_->model()->isNodeUnknown(*n);
                                            })) {
                        return false;
                    }
                    const auto letters = std::views::filter(
                        [](char ch) { return ch != '\''; });
                    const auto target = q->candidateFullPinyin(cand);
                    return !target.empty() &&
                           std::ranges::equal(obs.rawInput | letters,
                                              target | letters);
                };
                const bool fullSelection =
                    q->selectedLength() == 0 && chosenSpan == q->size();
                if (obs.displayedRank > 0 && isCandCorr(*shownTop) &&
                    isExact(sentence)) {
                    if (!sp_) {
                        if (!isAuxBacktrackCandidate(*shownTop)) {
                            obs.rejectedOps =
                                extractSentenceOps(segs_, *shownTop);
                        } else {
                            const auto rejPy =
                                q->candidateFullPinyin(*shownTop);
                            if (rejPy.find('\'') == std::string::npos) {
                                if (auto op = extractCorrectionOp(obs.rawInput,
                                                                  rejPy)) {
                                    obs.rejectedOps.push_back(*op);
                                }
                            }
                        }
                        for (const auto *n : shownTop->sentence()) {
                            if (auto it = auxCorrOps_.find(n);
                                it != auxCorrOps_.end()) {
                                obs.rejectedOps.push_back(it->second);
                            }
                        }
                    }
                    if (fullSelection) {
                        obs.correctionFeedback =
                            PinyinCorrectionFeedback::Rejected;
                    }
                } else if (fullSelection && obs.wasCorrection) {
                    if (obs.displayedRank > 0 && isExact(*shownTop)) {
                        obs.correctionFeedback =
                            PinyinCorrectionFeedback::Selected;
                    } else if (obs.displayedRank == 0) {
                        const bool hasExactAlternative = displaySnapshot_.valid
                            ? std::ranges::any_of(
                                  displaySnapshot_.displayToCandidateIdx,
                                  [&](int index) {
                                      return index >= 0 &&
                                             static_cast<size_t>(index) <
                                                 activeCands.size() &&
                                             isExact(activeCands[index]);
                                  })
                            : std::ranges::any_of(activeCands, isExact);
                        if (hasExactAlternative) {
                            obs.correctionFeedback =
                                PinyinCorrectionFeedback::Accepted;
                        }
                    }
                }
            }
        }
#endif
        auto offset = q->selectedLength();
#ifdef MIO_ENABLE_SMART_LEARNING
        const size_t totalEffEnd = effectiveCandidateEnd(sentence);
        pendingObs_.push_back(std::move(obs));
        selectHelper([offset, totalEffEnd, &sentence,
#else
        selectHelper([offset, &sentence,
#endif
                      this](std::vector<SelectedPinyin> &selection) {
#ifdef MIO_ENABLE_SMART_LEARNING
            const size_t nNodes = sentence.sentence().size();
            for (size_t idx = 0; idx < nNodes; ++idx) {
                const auto &p = sentence.sentence()[idx];
                const size_t nodeEnd =
                    (idx + 1 == nNodes)
                        ? totalEffEnd
                        : std::min(p->to()->index(), totalEffEnd);
#else
            for (const auto &p : sentence.sentence()) {
#endif
                selection.emplace_back(
#ifdef MIO_ENABLE_SMART_LEARNING
                    offset + nodeEnd,
#else
                    offset + p->to()->index(),
#endif
                    PinyinWordNode{
                        {p->word(), p->as<PinyinLatticeNode>().encodedPinyin()},
                        ime_->model()->index(p->word())},

                    SelectedPinyinType::Normal);
            }
        });
    }

    void selectCustom(size_t inputLength, std::string_view segment,
#ifdef MIO_ENABLE_SMART_LEARNING
                      std::string_view encodedPinyin,
                      SelectedPinyinType type = SelectedPinyinType::Custom) {
#else
                      std::string_view encodedPinyin) {
#endif
        FCITX_Q();
#ifdef MIO_ENABLE_SMART_LEARNING
        pendingObs_.emplace_back();
#endif
        auto offset = q->selectedLength();
        selectHelper([this, offset, &segment, inputLength,
#ifdef MIO_ENABLE_SMART_LEARNING
                      &encodedPinyin, type](std::vector<SelectedPinyin> &selection) {
#else
                      &encodedPinyin](std::vector<SelectedPinyin> &selection) {
#endif
            auto index = ime_->model()->index(segment);
            selection.emplace_back(
                offset + inputLength,
                PinyinWordNode{{segment, encodedPinyin}, index},
#ifdef MIO_ENABLE_SMART_LEARNING
                type);
#else
                SelectedPinyinType::Custom);
#endif
        });
    }

#ifdef MIO_ENABLE_SMART_LEARNING
    std::tuple<LearnWordResult, std::string, std::string, std::string>
    learnWord() {
#else
    std::tuple<LearnWordResult, std::string> learnWord() {
#endif
        std::string ss;
        std::string pinyin;
        if (selected_.empty()) {
#ifdef MIO_ENABLE_SMART_LEARNING
            return {LearnWordResult::Ignored, "", "", ""};
#else
            return {LearnWordResult::Ignored, ""};
#endif
        }
        // don't learn existing word.
#ifdef MIO_ENABLE_SMART_LEARNING
        if (selected_.size() == 1 && selected_[0].size() == 1 &&
            selected_[0][0].type_ != SelectedPinyinType::PersonalPhrase) {
            return {LearnWordResult::Ignored, "", "", ""};
#else
        if (selected_.size() == 1 && selected_[0].size() == 1) {
            return {LearnWordResult::Ignored, ""};
#endif
        }
        // Validate the learning word.
#ifdef MIO_ENABLE_SMART_LEARNING
        // Allow 2..6 syllables for composite phrases (routed via L3 Staging),
        // or all-single / custom selections.
#else
        // All single || custom || length <= 4
#endif
        bool hasCustom = false;
        size_t totalPinyinLength = 0;
        bool isAllSingleWord = true;
        for (auto &s : selected_) {
            isAllSingleWord =
                isAllSingleWord &&
                (s.empty() || (s.size() == 1 &&
                               (s[0].type_ == SelectedPinyinType::Separator ||
                                s[0].encodedPinyin().size() == 2)));
            for (auto &item : s) {
                if (item.type_ == SelectedPinyinType::Separator) {
                    continue;
                }
                if (item.type_ == SelectedPinyinType::Custom) {
                    hasCustom = true;
                }
                // We can't learn non pinyin word.
                if (item.encodedPinyin().empty() ||
                    item.encodedPinyin().size() % 2 != 0) {
#ifdef MIO_ENABLE_SMART_LEARNING
                    return {LearnWordResult::Ignored, "", "", ""};
#else
                    return {LearnWordResult::Ignored, ""};
#endif
                }
                totalPinyinLength += item.encodedPinyin().size() / 2;
            }
        }

#ifndef MIO_ENABLE_SMART_LEARNING
        FCITX_Q();
        if (!hasCustom) {
            if ((!isAllSingleWord && totalPinyinLength > 4)) {
                return {LearnWordResult::Ignored, ""};
            }
            if (ime_->model()->containsNonUnigram(q->selectedWords())) {
                return {LearnWordResult::Ignored, ""};
            }
        }

#endif
        for (auto &s : selected_) {
            for (auto &item : s) {
                if (item.type_ == SelectedPinyinType::Separator) {
                    continue;
                }
                assert(!item.encodedPinyin().empty());
                assert(item.encodedPinyin().size() % 2 == 0);
                ss += item.word_.word();
                if (!pinyin.empty()) {
                    pinyin.push_back('\'');
                }
                pinyin += PinyinEncoder::decodeFullPinyin(item.encodedPinyin());
            }
        }

#ifdef MIO_ENABLE_SMART_LEARNING
        FCITX_Q();
        const bool isMultiSelection = (selected_.size() >= 2);
        const bool isStagedPhrase =
            !hasCustom && ime_->adaptiveCandidateLearning() &&
            ime_->personalProfile().hasStagingPhrase(pinyin, ss);
        if (!hasCustom) {
            if (!isAllSingleWord && totalPinyinLength > 6) {
                return {LearnWordResult::Ignored, "", "", ""};
            }
            if (!isMultiSelection && !isStagedPhrase &&
                ime_->model()->containsNonUnigram(q->selectedWords())) {
                return {LearnWordResult::Ignored, "", "", ""};
            }
        }

#endif
        if (auto opt = ime_->dict()->lookupWord(PinyinDictionary::UserDict,
                                                pinyin, ss)) {
#ifdef MIO_ENABLE_SMART_LEARNING
            return {LearnWordResult::Ignored, "", "", ""};
        }

        // L3 Staging Buffer: require 2 confirmations before graduating normal
        // composite phrases into permanent UserDict (prevents 1-time typo pollution
        // while enabling 2..6 syllable names/terms to graduate cleanly).
        // When candidate learning is disabled, never bypass staging into UserDict.
        // When active app is isolated, keep composite phrases scoped in staging /
        // habits / UserTwin instead of leaking them into the global UserDict!
        if (!hasCustom) {
            if (!ime_->adaptiveCandidateLearning()) {
                return {LearnWordResult::Ignored, "", "", ""};
            }
            if (ime_->personalProfile().isActiveAppIsolated()) {
                if (!ime_->personalProfile().hasStagingPhrase(pinyin, ss)) {
                    ime_->personalProfile().observeCompositePhrase(pinyin, ss);
                }
                return {LearnWordResult::Ignored, "", pinyin, ss};
            }
            const bool shouldPromote =
                ime_->personalProfile().observeCompositePhrase(pinyin, ss);
            if (!shouldPromote) {
                return {LearnWordResult::Ignored, "", pinyin, ss};
            }
#else
            return {LearnWordResult::Ignored, ""};
#endif
        }

        ime_->dict()->addWord(PinyinDictionary::UserDict, pinyin, ss,
                              hasCustom ? -1 : 0);

        auto encodedPinyin = PinyinEncoder::encodeFullPinyinWithFlags(
            pinyin, PinyinFuzzyFlag::VE_UE);

        return {hasCustom ? LearnWordResult::Custom : LearnWordResult::Normal,
#ifdef MIO_ENABLE_SMART_LEARNING
                std::string(encodedPinyin.data(), encodedPinyin.size()),
                pinyin, ss};
#else
                std::string(encodedPinyin.data(), encodedPinyin.size())};
#endif
    }
};

void matchPinyinCase(std::string_view ref, std::string &actualPinyin) {
    if (ref.size() != fcitx::utf8::length(actualPinyin)) {
        return;
    }

    auto iter = fcitx::utf8::MakeUTF8CharIterator(actualPinyin.begin(),
                                                  actualPinyin.end());
    for (size_t i = 0; i < ref.size(); ++i, ++iter) {
        if (fcitx::charutils::isupper(ref[i])) {
            auto charRange = iter.charRange();
            if (iter.charLength() == 1 &&
                fcitx::charutils::islower(iter.view()[0])) {
                *charRange.first = fcitx::charutils::toupper(*charRange.first);
            } else if (*iter == 0x00fc) {
                *charRange.first = 0xc3;
                *std::next(charRange.first) = 0x9c;
            }
        }
    }
}

PinyinContext::PinyinContext(PinyinIME *ime)
    : InputBuffer(fcitx::InputBufferOption::AsciiOnly),
      d_ptr(std::make_unique<PinyinContextPrivate>(this, ime)) {
    FCITX_D();
    d->conn_.emplace_back(
#ifdef MIO_ENABLE_SMART_LEARNING
        ime->connect<PinyinIME::optionChanged>([this]() {
            FCITX_D();
            clear();
            // Ordinary edits may keep trie caches. Changing a correction
            // layout, fuzzy flags or shuangpin mapping invalidates them too.
            d->matchState_.clear();
        }));
#else
        ime->connect<PinyinIME::optionChanged>([this]() { clear(); }));
#endif
    d->conn_.emplace_back(
        ime->dict()->connect<PinyinDictionary::dictionaryChanged>(
            [this](size_t) {
                FCITX_D();
                d->matchState_.clear();
            }));
}

PinyinContext::~PinyinContext() {}

void PinyinContext::setUseShuangpin(bool sp) {
    FCITX_D();
    d->sp_ = sp;
    d->matchState_.clear();
}

bool PinyinContext::useShuangpin() const {
    FCITX_D();
    return d->sp_;
}

#ifdef MIO_ENABLE_SMART_LEARNING
void PinyinContext::setSensitiveField(bool sensitive) {
    FCITX_D();
    if (d->sensitiveField_ != sensitive) {
        d->sensitiveField_ = sensitive;
        if (sensitive) d->ime_->personalProfile().living().endSession();
        d->clearCandidates();
        d->lattice_.clear();
        d->matchState_.clear();
        d->segs_ = SegmentGraph();
        if (!empty()) {
            update();
        }
    }
}

bool PinyinContext::sensitiveField() const {
    FCITX_D();
    return d->sensitiveField_;
}

void PinyinContext::clearBacktrackState() {
    FCITX_D();
    d->backtrackPeakRaw_.clear();
    d->backtrackPeakCandidates_.clear();
    d->backtrackStartOffset_ = 0;
    d->backtracking_ = false;
}

#endif
void PinyinContext::setMaxSentenceLength(int length) {
    FCITX_D();
    d->maxSentenceLength_ = length;
    d->matchState_.clear();
}

int PinyinContext::maxSentenceLength() const {
    FCITX_D();
    return d->maxSentenceLength_;
}

bool PinyinContext::typeImpl(const char *s, size_t length) {
    FCITX_D();
#ifdef MIO_ENABLE_SMART_LEARNING
    // Hard byte-length cap to prevent unbounded input growth (e.g. long
    // non-pinyin/ASCII runs where candidates_ is empty or bulk paste) from
    // stalling the decoder or exhausting memory.
    const size_t maxInputBytes =
        d->maxSentenceLength_ > 0
            ? std::max<size_t>(128,
                               static_cast<size_t>(d->maxSentenceLength_) * 4)
            : 256;
    if (size() + length > maxInputBytes) {
        return false;
    }
#endif
    if (d->maxSentenceLength_ > 0 && !d->candidates_.empty()) {
        auto size = 0;
        for (const auto &s : d->candidates_[0].sentence()) {
            // This is pinyin length + 1
            auto segLength = s->path().size();
            size +=
                std::max(static_cast<decltype(segLength)>(1), segLength) - 1;
        }
        if (size > d->maxSentenceLength_) {
            return false;
        }
    }
    auto changed = cancelTill(cursor());
#ifdef MIO_ENABLE_SMART_LEARNING
    const size_t prevSize = size();
    const size_t insertPos = std::min(cursor(), d->tapHints_.size());
#endif
    changed = InputBuffer::typeImpl(s, length) || changed;
#ifdef MIO_ENABLE_SMART_LEARNING
    const auto hintToInsert =
        (d->queuedTapHint_ && length == 1) ? *d->queuedTapHint_ : PinyinTapHint{};
    d->queuedTapHint_.reset();
#endif
    if (changed) {
#ifdef MIO_ENABLE_SMART_LEARNING
        if (size() == prevSize + length && length > 0) {
            d->tapHints_.insert(d->tapHints_.begin() + insertPos, length,
                                hintToInsert);
        }
        if (d->tapHints_.size() != size()) {
            d->tapHints_.resize(size());
        }
        // If user extended their previous peak raw string as a strict prefix
        // (e.g. "nihao" -> "nihaoma"), clear stale backtrack tracking so
        // normal continuation editing never records as a typo backtrack.
        if (d->backtracking_ && !d->backtrackPeakRaw_.empty() &&
            selectedLength() == d->backtrackStartOffset_ &&
            size() > d->backtrackStartOffset_) {
            const auto curUnselected =
                std::string_view(userInput()).substr(d->backtrackStartOffset_);
            if (curUnselected.size() > d->backtrackPeakRaw_.size() &&
                curUnselected.starts_with(d->backtrackPeakRaw_)) {
                clearBacktrackState();
            }
        }
#endif
        update();
    }
    return changed;
}

void PinyinContext::erase(size_t from, size_t to) {
    if (from == to) {
        return;
    }

#ifdef MIO_ENABLE_SMART_LEARNING
    FCITX_D();
    const size_t curSelLen = selectedLength();
    const size_t totalLen = size();
    const bool isExplicitClearAll =
        (from == 0 && to >= totalLen &&
         ((to - from) > 1 || !d->selected_.empty()));

    if (isExplicitClearAll) {
        d->backtrackPeakRaw_.clear();
        d->backtrackPeakCandidates_.clear();
        d->backtrackStartOffset_ = 0;
        d->backtracking_ = false;
    } else if (!d->sp_ && from >= curSelLen && totalLen > curSelLen) {
        auto unselected = std::string_view(userInput()).substr(curSelLen);
        if (!d->backtracking_ || curSelLen != d->backtrackStartOffset_ ||
            unselected.size() > d->backtrackPeakRaw_.size()) {
            d->backtrackPeakRaw_.assign(unselected);
            d->backtrackStartOffset_ = curSelLen;
            d->backtrackPeakCandidates_.clear();
            const size_t snapN = std::min<size_t>(d->candidates_.size(), 8);
            d->backtrackPeakCandidates_.reserve(snapN);
            for (size_t ci = 0; ci < snapN; ++ci) {
                d->backtrackPeakCandidates_.push_back(
                    d->candidates_[ci].toString());
            }
        }
        d->backtracking_ = true;
    }

#endif
    // check if erase everything
    if (from == 0 && to >= size()) {
#ifndef MIO_ENABLE_SMART_LEARNING
        FCITX_D();
#endif
        d->clearCandidates();
        d->selected_.clear();
#ifdef MIO_ENABLE_SMART_LEARNING
        d->pendingObs_.clear();
        d->tapHints_.clear();
        d->queuedTapHint_.reset();
#endif
        d->lattice_.clear();
#ifdef MIO_ENABLE_SMART_LEARNING
        d->matchState_.clearPaths();
#else
        d->matchState_.clear();
#endif
        d->segs_ = SegmentGraph();
    } else {
        cancelTill(from);
#ifdef MIO_ENABLE_SMART_LEARNING
        const size_t cFrom = std::min(from, d->tapHints_.size());
        const size_t cTo = std::min(to, d->tapHints_.size());
        if (cFrom < cTo) {
            d->tapHints_.erase(d->tapHints_.begin() + cFrom,
                               d->tapHints_.begin() + cTo);
        }
#endif
    }
    InputBuffer::erase(from, to);
#ifdef MIO_ENABLE_SMART_LEARNING
    if (d->tapHints_.size() != size()) {
        d->tapHints_.resize(size());
    }
#endif

    if (!empty()) {
        update();
    }
}

void PinyinContext::setCursor(size_t pos) {
    FCITX_D();
    auto oldCursor = cursor();
    auto cancelled = cancelTill(pos);
    InputBuffer::setCursor(pos);
    if (cancelled) {
        update();
    } else {
        if (cursor() != oldCursor) {
            d->candidatesToCursorNeedUpdate_ = true;
        }
    }
}

int PinyinContext::pinyinBeforeCursor() const {
    FCITX_D();
    auto len = selectedLength();
    auto c = cursor();
    if (c < len) {
        return -1;
    }
    c -= len;
    if (!d->candidates_.empty()) {
#ifdef MIO_ENABLE_SMART_LEARNING
        const auto &topCand = d->candidates_[0];
        const bool isRemappedOrSwapAux =
            !topCand.sentence().empty() &&
            (d->auxFullSpanEnd_.contains(topCand.sentence().back()) ||
             std::ranges::any_of(topCand.sentence(), [d](const LatticeNode *n) {
                 auto it = d->auxCorrOps_.find(n);
                 return it != d->auxCorrOps_.end() &&
                        it->second.type == PinyinCorrectionOpType::Swap;
             }));
        if (isRemappedOrSwapAux) {
            return c > 0 ? static_cast<int>(len) : -1;
        }
        for (const auto &s : topCand.sentence()) {
#else
        for (const auto &s : d->candidates_[0].sentence()) {
#endif
            for (auto iter = s->path().begin(),
                      end = std::prev(s->path().end());
                 iter < end; iter++) {
                auto from = (*iter)->index();
                auto to = (*std::next(iter))->index();
                if (to >= c) {
                    return from + len;
                }
            }
        }
    }
    return -1;
}

int PinyinContext::pinyinAfterCursor() const {
    FCITX_D();
    auto len = selectedLength();
    auto c = cursor();
    if (c < len) {
        return -1;
    }
    c -= len;
    if (!d->candidates_.empty()) {
#ifdef MIO_ENABLE_SMART_LEARNING
        const auto &topCand = d->candidates_[0];
        const bool isRemappedOrSwapAux =
            !topCand.sentence().empty() &&
            (d->auxFullSpanEnd_.contains(topCand.sentence().back()) ||
             std::ranges::any_of(topCand.sentence(), [d](const LatticeNode *n) {
                 auto it = d->auxCorrOps_.find(n);
                 return it != d->auxCorrOps_.end() &&
                        it->second.type == PinyinCorrectionOpType::Swap;
             }));
        if (isRemappedOrSwapAux) {
            return (len + c < size()) ? static_cast<int>(size()) : -1;
        }
        for (const auto &s : topCand.sentence()) {
#else
        for (const auto &s : d->candidates_[0].sentence()) {
#endif
            for (auto iter = s->path().begin(),
                      end = std::prev(s->path().end());
                 iter < end; iter++) {
                auto to = (*std::next(iter))->index();
                if (to > c) {
                    return to + len;
                }
            }
        }
    }
    return -1;
}

const std::vector<SentenceResult> &PinyinContext::candidates() const {
    FCITX_D();
    return d->candidates_;
}

const std::unordered_set<std::string> &PinyinContext::candidateSet() const {
    FCITX_D();
    return d->candidatesSet_;
}

const std::vector<SentenceResult> &PinyinContext::candidatesToCursor() const {
    FCITX_D();
    if (!d->needCandidatesToCursor()) {
        return d->candidates_;
    }
    d->updateCandidatesToCursor();
    return d->candidatesToCursor_;
}

const std::unordered_set<std::string> &
PinyinContext::candidatesToCursorSet() const {
    FCITX_D();
    if (!d->needCandidatesToCursor()) {
        return d->candidatesSet_;
    }
    d->updateCandidatesToCursor();
    return d->candidatesToCursorSet_;
}

void PinyinContext::select(size_t idx) {
    FCITX_D();
    const auto &candidates = this->candidates();
    assert(idx < candidates.size());
    d->select(candidates[idx]);
}

void PinyinContext::selectCandidatesToCursor(size_t idx) {
    FCITX_D();
    const auto &candidates = this->candidatesToCursor();
    assert(idx < candidates.size());
    d->select(candidates[idx]);
}

void PinyinContext::selectCustom(size_t inputLength, std::string_view segment,
                                 std::string_view encodedPinyin) {
    FCITX_D();
#ifdef MIO_ENABLE_SMART_LEARNING
    if (inputLength == 0 || selectedLength() + inputLength > size()) {
#else
    if (inputLength == 0 && selectedLength() + inputLength > size()) {
#endif
        throw std::out_of_range("Invalid input length");
    }
    if (encodedPinyin.size() % 2 != 0) {
        throw std::invalid_argument("Invalid encoded pinyin");
    }
    d->selectCustom(inputLength, segment, encodedPinyin);
}

#ifdef MIO_ENABLE_SMART_LEARNING
void PinyinContext::selectPersonalPhrase(size_t inputLength, std::string_view word,
                                         std::string_view encodedPinyin, bool scoped) {
    FCITX_D();
    if (inputLength == 0 || inputLength != size() - selectedLength() ||
        encodedPinyin.empty() || encodedPinyin.size() % 2 != 0) {
        return;
    }
    PinyinContextPrivate::PendingPersonalObs personalObs;
    if (!scoped && d->ime_->adaptiveCandidateLearning()) {
        personalObs.prevWord = d->currentLeadingPrevWord();
        personalObs.chosenWord.assign(word);
        personalObs.rawInput =
            std::string(std::string_view(userInput()).substr(selectedLength(),
                                                             inputLength));
        personalObs.targetPinyin =
            PinyinEncoder::decodeFullPinyin(encodedPinyin);
        if (d->displaySnapshot_.valid &&
            !d->displaySnapshot_.displayedTopWord.empty() &&
            d->displaySnapshot_.displayedTopWord != word) {
            personalObs.displayedRank = 1;
            personalObs.skippedTopWord = d->displaySnapshot_.displayedTopWord;
            personalObs.skippedTopPinyin =
                d->displaySnapshot_.displayedTopPinyin;
        } else {
            personalObs.displayedRank = 0;
        }
    }
    d->selectCustom(inputLength, word, encodedPinyin,
                    scoped ? SelectedPinyinType::ScopedRecall
                           : SelectedPinyinType::PersonalPhrase);
    if (!scoped && !personalObs.chosenWord.empty() && !d->pendingObs_.empty()) {
        d->pendingObs_.back() = std::move(personalObs);
    }
}

#endif
bool PinyinContext::cancelTill(size_t pos) {
    bool cancelled = false;
    while (selectedLength() > pos) {
        cancel();
        cancelled = true;
    }
    return cancelled;
}

void PinyinContext::cancel() {
    FCITX_D();
    if (!d->selected_.empty()) {
        d->selected_.pop_back();
#ifdef MIO_ENABLE_SMART_LEARNING
        if (d->pendingObs_.size() > d->selected_.size()) {
            d->pendingObs_.pop_back();
        }
        if (selectedLength() < d->backtrackStartOffset_) {
            d->backtrackPeakRaw_.clear();
            d->backtrackStartOffset_ = 0;
            d->backtracking_ = false;
        }
#endif

        // There is no point to reuse any existing matching state.
        // For example, cancel from (tao zi) tao zi to  tao zi tao zi.
        // Even if they share the same prefix, the start state won't be same.
        d->lattice_.clear();
#ifdef MIO_ENABLE_SMART_LEARNING
        d->matchState_.clearPaths();
#else
        d->matchState_.clear();
#endif
        d->segs_ = SegmentGraph();
    }
    update();
}

State PinyinContext::state() const {
    FCITX_D();
    auto *model = d->ime_->model();
    State state = model->nullState();
    for (const auto &word : d->contextWords_) {
        State temp;
        model->score(state, word, temp);
        state = std::move(temp);
    }
    for (const auto &s : d->selected_) {
        for (const auto &item : s) {
            if (item.word_.word().empty()) {
                continue;
            }
            State temp;
            model->score(state, item.word_, temp);
            state = std::move(temp);
        }
    }
    return state;
}

void PinyinContext::update() {
    FCITX_D();
#ifdef MIO_ENABLE_SMART_LEARNING
    d->displaySnapshot_ = {};
#endif
    if (empty()) {
        clear();
        return;
    }

    if (selected()) {
        d->clearCandidates();
    } else {
#ifdef MIO_ENABLE_SMART_LEARNING
        const auto &personalForUpdate = d->ime_->personalProfile();
        const std::string leadingPrevWord = d->currentLeadingPrevWord();
        const auto scoringBatch = personalForUpdate.beginScoringBatch(
            leadingPrevWord, d->sensitiveField_);
        const uint64_t curScoringRev = personalForUpdate.scoringRevision();
        const bool ctxPrevChanged =
            personalForUpdate.hasEncodedContextualPrefs() &&
            leadingPrevWord != d->lastLeadingPrevWord_;
        if (curScoringRev != d->lastScoringRevision_ || ctxPrevChanged) {
            d->lattice_.clear();
            d->matchState_.clear();
            d->segs_ = SegmentGraph();
            d->lastScoringRevision_ = curScoringRev;
            d->lastLeadingPrevWord_ = leadingPrevWord;
        }

#endif
        size_t start = 0;
        State state = this->state();
        if (!d->selected_.empty()) {
            start = d->selected_.back().back().offset_;
        }
#ifdef MIO_ENABLE_SMART_LEARNING
        const auto corrProf = d->ime_->correctionProfile();
        const bool hasSmartFlags = d->ime_->fuzzyFlags().testAny(PinyinFuzzyFlags{
            PinyinFuzzyFlag::Correction,
            PinyinFuzzyFlag::SmartCorrection,
            PinyinFuzzyFlag::SmartCorrectionFar,
            PinyinFuzzyFlag::SmartCorrectionAmbiguous,
            PinyinFuzzyFlag::SmartCorrectionSwap,
            PinyinFuzzyFlag::SmartCorrectionInsert,
            PinyinFuzzyFlag::SmartCorrectionOmit,
            PinyinFuzzyFlag::SmartCorrectionOmitInitialAmbiguous});
        const bool useSmartFst =
            !d->sp_ && corrProf && corrProf->isSmart() && hasSmartFlags;

#endif
        SegmentGraph newGraph;
#ifdef MIO_ENABLE_SMART_LEARNING
        PhoneticEdgeArcMap newArcs;
        const bool hadSmartArcs = !d->matchState_.phoneticArcs().empty();
        const bool allowPersonalRead = !d->sensitiveField_;
#endif
        if (auto spProfile = d->matchState_.shuangpinProfile()) {
            newGraph = PinyinEncoder::parseUserShuangpin(
                userInput().substr(start), *spProfile, d->ime_->fuzzyFlags());
#ifdef MIO_ENABLE_SMART_LEARNING
        } else if (useSmartFst) {
            newGraph = buildSmartPhoneticGraph(
                userInput().substr(start), corrProf.get(),
                d->ime_->fuzzyFlags(), d->activeTapHintsSub(start),
                allowPersonalRead ? &d->ime_->personalProfile() : nullptr,
                allowPersonalRead && d->ime_->adaptiveCorrectionLearning(),
                &newArcs);
#endif
        } else {
            newGraph = PinyinEncoder::parseUserPinyin(
#ifdef MIO_ENABLE_SMART_LEARNING
                userInput().substr(start), corrProf.get(),
                d->ime_->fuzzyFlags(), d->activeTapHintsSub(start),
                (allowPersonalRead && d->ime_->adaptiveCorrectionLearning())
                    ? &d->ime_->personalProfile()
                    : nullptr);
#else
                userInput().substr(start), d->ime_->correctionProfile().get(),
                d->ime_->fuzzyFlags());
#endif
        }
        d->segs_.merge(
            newGraph,
            [d](const std::unordered_set<const SegmentGraphNode *> &nodes) {
                d->lattice_.discardNode(nodes);
                d->matchState_.discardNode(nodes);
            });
        auto &graph = d->segs_;

#ifdef MIO_ENABLE_SMART_LEARNING
        // Maintain 100% incremental cache soundness when surviving prefix
        // edges change their FST arc sets (e.g. single-syllable -> multi-syllable
        // transition or broken-span status update).
        if (useSmartFst) {
            if (hadSmartArcs) {
                const auto &oldArcs = d->matchState_.phoneticArcs();
                size_t minChangedIdx = graph.size() + 1;
                for (size_t i = 0; i < graph.size() && i < minChangedIdx; ++i) {
                    for (const auto &node : graph.nodes(i)) {
                        for (const auto &nxt : node.nexts()) {
                            const size_t to = nxt.index();
                            if (to >= minChangedIdx) {
                                continue;
                            }
                            const uint64_t key = packSegmentEdgeKey(i, to);
                            const auto oldIt = oldArcs.find(key);
                            const auto newIt = newArcs.find(key);
                            const bool oldHas = (oldIt != oldArcs.end());
                            const bool newHas = (newIt != newArcs.end());
                            if (oldHas != newHas ||
                                (oldHas &&
                                 !arcListsEqual(oldIt->second, newIt->second))) {
                                minChangedIdx = std::min(minChangedIdx, to);
                            }
                        }
                    }
                }
                if (minChangedIdx <= graph.size()) {
                    std::unordered_set<const SegmentGraphNode *> staleNodes;
                    for (size_t idx = minChangedIdx; idx <= graph.size(); ++idx) {
                        for (const auto &node : graph.nodes(idx)) {
                            staleNodes.insert(&node);
                        }
                    }
                    if (!staleNodes.empty()) {
                        d->lattice_.discardNode(staleNodes);
                        d->matchState_.discardNode(staleNodes);
                    }
                }
            } else {
                d->lattice_.clear();
                d->matchState_.clearPaths();
            }
            d->matchState_.setPhoneticArcs(std::move(newArcs));
        } else {
            if (hadSmartArcs) {
                d->lattice_.clear();
                d->matchState_.clearPaths();
                d->matchState_.clearPhoneticArcs();
            }
        }

        const bool isSmartQwerty = hasSmartFlags;
        const size_t effectiveNBest =
            isSmartQwerty ? std::max<size_t>(d->ime_->nbest(), 3)
                          : d->ime_->nbest();
        const float effectiveMaxDistance =
            isSmartQwerty ? std::max(d->ime_->maxDistance(), 2.2F)
                          : d->ime_->maxDistance();
        const size_t effectiveBeamSize =
            isSmartQwerty ? std::max<size_t>(d->ime_->beamSize(), 12)
                          : d->ime_->beamSize();
        const size_t effectiveFrameSize =
            isSmartQwerty ? std::max<size_t>(d->ime_->frameSize(), 18)
                          : d->ime_->frameSize();

        d->ime_->decoder()->decode(d->lattice_, d->segs_, effectiveNBest, state,
                                   effectiveMaxDistance, d->ime_->minPath(),
                                   effectiveBeamSize, effectiveFrameSize,
                                   &d->matchState_);
#else
        d->ime_->decoder()->decode(d->lattice_, d->segs_, d->ime_->nbest(),
                                   state, d->ime_->maxDistance(),
                                   d->ime_->minPath(), d->ime_->beamSize(),
                                   d->ime_->frameSize(), &d->matchState_);
#endif

        d->clearCandidates();

        // Add n-best result.
        for (size_t i = 0, e = d->lattice_.sentenceSize(); i < e; i++) {
            d->candidates_.push_back(d->lattice_.sentence(i));
        }

        const auto *bos = &graph.start();
#ifdef MIO_ENABLE_SMART_LEARNING
        const size_t fullEndSpan = graph.size();

        // Tier 0: Active Backtrack Injection — when raw input matches a
        // previously backtracked typo (even 2-3 char exact-syllable typos like
        // "nu" -> "ni"), actively decode the recorded targetPinyin directly!
        if (allowPersonalRead && !d->sp_ &&
            d->ime_->adaptiveBackspaceLearning() &&
            d->ime_->personalProfile().backtrackCount() > 0) {
            const auto btRaw = std::string_view(userInput()).substr(start);
            if (btRaw.size() >= 2 && btRaw.size() <= 24) {
                auto btInjections =
                    d->ime_->personalProfile().backtrackMatchesForRaw(btRaw, 2);
                if (!btInjections.empty()) {
                    PinyinFuzzyFlags btFlags = d->ime_->fuzzyFlags();
                    btFlags = btFlags.unset(PinyinFuzzyFlag::SmartCorrection);
                    btFlags = btFlags.unset(PinyinFuzzyFlag::SmartCorrectionSwap);
                    btFlags = btFlags.unset(PinyinFuzzyFlag::SmartCorrectionInsert);
                    btFlags = btFlags.unset(PinyinFuzzyFlag::SmartCorrectionOmit);
                    btFlags = btFlags.unset(
                        PinyinFuzzyFlag::SmartCorrectionOmitInitialAmbiguous);
                    PinyinMatchState btMatchState(this);
                    for (const auto &bt : btInjections) {
                        std::string strippedPy;
                        strippedPy.reserve(bt.targetPinyin.size());
                        for (char ch : bt.targetPinyin) {
                            if (ch >= 'a' && ch <= 'z') {
                                strippedPy.push_back(ch);
                            } else if (ch >= 'A' && ch <= 'Z') {
                                strippedPy.push_back(
                                    static_cast<char>(ch - 'A' + 'a'));
                            }
                        }
                        if (strippedPy.size() < 2 || strippedPy == btRaw) {
                            continue;
                        }
                        SegmentGraph btG = PinyinEncoder::parseUserPinyin(
                            strippedPy, nullptr, btFlags);
                        if (btG.size() != strippedPy.size()) {
                            continue;
                        }
                        d->auxGraphs_.push_back({std::move(btG)});
                        d->auxLattices_.emplace_back();
                        auto &btGraph = d->auxGraphs_.back().graph;
                        auto &btLattice = d->auxLattices_.back();
                        d->overrideTapHints_ =
                            std::span<const PinyinTapHint>{};
                        btMatchState.clearPaths();
                        d->ime_->decoder()->decode(
                            btLattice, btGraph, /*nbest=*/2, state,
                            effectiveMaxDistance, d->ime_->minPath(), 8, 8,
                            &btMatchState);
                        d->overrideTapHints_.reset();
                        bool keptBt = false;
                        for (size_t bk = 0, be = btLattice.sentenceSize();
                             bk < be; ++bk) {
                            SentenceResult cand = btLattice.sentence(bk);
                            if (!isFullSpan(&btGraph.start(), btGraph.size(),
                                            cand)) {
                                continue;
                            }
                            cand.adjustScore(-0.35F);
                            d->auxFullSpanEnd_[cand.sentence().back()] =
                                fullEndSpan;
                            d->candidates_.push_back(std::move(cand));
                            keptBt = true;
                        }
                        if (!keptBt) {
                            d->auxLattices_.pop_back();
                            d->auxGraphs_.pop_back();
#else

        auto beginSize = d->candidates_.size();
        for (size_t i = graph.size(); i > 0; i--) {
            float min = 0;
            float max = -std::numeric_limits<float>::max();
            auto distancePenalty = d->ime_->model()->unknownPenalty() /
                                   PINYIN_DISTANCE_PENALTY_FACTOR;

            // Enumerate over all the lattice node, if from == bos, this is
            // a dictionary word match.
            // Add all words that does not contain pinyin correction.
            for (const auto &graphNode : graph.nodes(i)) {
                auto distance = graph.distanceToEnd(graphNode);
                auto adjust = static_cast<float>(distance) * distancePenalty;
                for (const auto &latticeNode : d->lattice_.nodes(&graphNode)) {
                    if (latticeNode.from() == bos &&
                        !static_cast<const PinyinLatticeNode &>(latticeNode)
                             .isCorrection()) {
                        if (!d->ime_->model()->isNodeUnknown(latticeNode)) {
                            min = std::min(latticeNode.score(), min);
                            max = std::max(latticeNode.score(), max);
#endif
                        }
#ifndef MIO_ENABLE_SMART_LEARNING
                        d->candidates_.push_back(
                            latticeNode.toSentenceResult(adjust));
#endif
                    }
#ifdef MIO_ENABLE_SMART_LEARNING
                } else if (btRaw.size() >= 5) {
                    // Tier 0a: Sub-word Backtrack Rescue (prefix/mid/suffix)
                    // e.g. learned "womne" -> "women" rescues "womnequ" -> "我们去".
                    auto subRewrites =
                        d->ime_->personalProfile().backtrackSubstringRewrites(
                            btRaw, 2);
                    if (!subRewrites.empty()) {
                        PinyinFuzzyFlags btFlags = d->ime_->fuzzyFlags();
                        btFlags =
                            btFlags.unset(PinyinFuzzyFlag::SmartCorrection);
                        btFlags =
                            btFlags.unset(PinyinFuzzyFlag::SmartCorrectionSwap);
                        btFlags = btFlags.unset(
                            PinyinFuzzyFlag::SmartCorrectionInsert);
                        btFlags =
                            btFlags.unset(PinyinFuzzyFlag::SmartCorrectionOmit);
                        btFlags = btFlags.unset(
                            PinyinFuzzyFlag::SmartCorrectionOmitInitialAmbiguous);
                        PinyinMatchState btMatchState(this);
                        for (const auto &rw : subRewrites) {
                            SegmentGraph btG = PinyinEncoder::parseUserPinyin(
                                rw.rewrittenRaw, nullptr, btFlags);
                            if (btG.size() != rw.rewrittenRaw.size()) {
                                continue;
                            }
                            d->auxGraphs_.push_back({std::move(btG)});
                            d->auxLattices_.emplace_back();
                            auto &btGraph = d->auxGraphs_.back().graph;
                            auto &btLattice = d->auxLattices_.back();
                            d->overrideTapHints_ =
                                std::span<const PinyinTapHint>{};
                            btMatchState.clearPaths();
                            d->ime_->decoder()->decode(
                                btLattice, btGraph, /*nbest=*/2, state,
                                effectiveMaxDistance, d->ime_->minPath(), 8, 8,
                                &btMatchState);
                            d->overrideTapHints_.reset();
                            bool keptRw = false;
                            for (size_t bk = 0, be = btLattice.sentenceSize();
                                 bk < be; ++bk) {
                                SentenceResult cand = btLattice.sentence(bk);
                                if (!isFullSpan(&btGraph.start(),
                                                btGraph.size(), cand)) {
                                    continue;
                                }
                                if (cand.toString().find(rw.word) ==
                                    std::string::npos) {
                                    continue;
                                }
                                cand.adjustScore(-0.45F);
                                d->auxFullSpanEnd_[cand.sentence().back()] =
                                    fullEndSpan;
                                d->candidates_.push_back(std::move(cand));
                                keptRw = true;
                            }
                            if (!keptRw) {
                                d->auxLattices_.pop_back();
                                d->auxGraphs_.pop_back();
                            }
#else
                }
            }

            // Filter correction word based on score
            for (const auto &graphNode : graph.nodes(i)) {
                auto distance = graph.distanceToEnd(graphNode);
                auto adjust = static_cast<float>(distance) * distancePenalty;
                for (const auto &latticeNode : d->lattice_.nodes(&graphNode)) {
                    if (latticeNode.from() == bos &&
                        static_cast<const PinyinLatticeNode &>(latticeNode)
                            .isCorrection()) {
                        if ((latticeNode.score() > min &&
                             latticeNode.score() + d->ime_->maxDistance() >
                                 max) ||
                            static_cast<const PinyinLatticeNode &>(latticeNode)
                                    .encodedPinyin()
                                    .size() <= 2) {
                            d->candidates_.push_back(
                                latticeNode.toSentenceResult(adjust));
#endif
                        }
                    }
                }
            }
#ifdef MIO_ENABLE_SMART_LEARNING
        }
#endif

#ifdef MIO_ENABLE_SMART_LEARNING
        // Tier 0b: Proactive Zero-Shot Jianpin Synthesis — when typing 2..5
        // lowercase initials that are NOT a complete single Mandarin syllable
        // (so exact syllables like "ni", "wo", "wang" are NEVER hijacked),
        // synthesize and boost durable full-pinyin HPYP phrases (e.g. "mtj" ->
        // "明天见") even on the very first time the user tries Jianpin!
        std::unordered_map<std::string, float> proactiveJianpinBonus;
        if (allowPersonalRead && !d->sp_ &&
            d->ime_->adaptiveCandidateLearning() && start == 0 &&
            personalForUpdate.userTwin().enabled()) {
            const std::string_view jpRaw(userInput());
            bool allLower = (jpRaw.size() >= 2 && jpRaw.size() <= 5);
            for (size_t k = 0; allLower && k < jpRaw.size(); ++k) {
                allLower = (jpRaw[k] >= 'a' && jpRaw[k] <= 'z');
            }
            if (allLower) {
                const auto &sylTrie = PinyinSyllableTrie::instance();
                const int16_t tid = sylTrie.findNode(jpRaw);
                const bool isExactCompleteSingleSyl =
                    (tid >= 0 && sylTrie.node(tid).isTerminal);
                // Also skip whenever raw input already parses cleanly as full
                // complete syllables (e.g. "mama" -> ma'ma, "nihao" -> ni'hao),
                // so proactive Jianpin has 0% chance of hijacking full pinyin!
                bool hasCompleteFullPinyinParse = isExactCompleteSingleSyl;
                if (!hasCompleteFullPinyinParse) {
                    for (const auto &ec : d->candidates_) {
                        if (hasCorrection(ec) ||
                            !isFullSpan(bos, fullEndSpan, ec,
                                        d->effectiveCandidateEnd(ec))) {
                            continue;
                        }
                        bool allComplete = !ec.sentence().empty();
                        for (const auto *n : ec.sentence()) {
                            if (d->ime_->model()->isNodeUnknown(*n)) {
                                allComplete = false;
                                break;
                            }
                            const auto &path = n->path();
                            for (size_t pk = 0; pk + 1 < path.size(); ++pk) {
                                const size_t sf = path[pk]->index();
                                const size_t st = path[pk + 1]->index();
                                if (sf >= st || st > graph.size()) {
                                    allComplete = false;
                                    break;
                                }
                                const auto seg = graph.segment(sf, st);
                                const int16_t sid = sylTrie.findNode(seg);
                                if (sid < 0 || !sylTrie.node(sid).isTerminal) {
                                    allComplete = false;
                                    break;
                                }
                            }
                            if (!allComplete) {
                                break;
                            }
                        }
                        if (allComplete) {
                            hasCompleteFullPinyinParse = true;
                            break;
                        }
                    }
                }
                if (!hasCompleteFullPinyinParse) {
                    auto jpMatches =
                        personalForUpdate.userTwin().proactiveJianpinMatches(
                            jpRaw, 2);
                    if (!jpMatches.empty()) {
                        PinyinFuzzyFlags jpFlags = d->ime_->fuzzyFlags();
                        jpFlags =
                            jpFlags.unset(PinyinFuzzyFlag::SmartCorrection);
                        jpFlags =
                            jpFlags.unset(PinyinFuzzyFlag::SmartCorrectionSwap);
                        jpFlags = jpFlags.unset(
                            PinyinFuzzyFlag::SmartCorrectionInsert);
                        jpFlags =
                            jpFlags.unset(PinyinFuzzyFlag::SmartCorrectionOmit);
                        jpFlags = jpFlags.unset(
                            PinyinFuzzyFlag::SmartCorrectionOmitInitialAmbiguous);
                        PinyinMatchState jpMatchState(this);
                        for (const auto &jp : jpMatches) {
                            const float bonus = std::clamp(
                                0.65F + jp.score * 0.45F, 0.65F, 1.85F);
                            proactiveJianpinBonus[jp.word] = bonus;
                            bool alreadyPresent = false;
                            for (const auto &ec : d->candidates_) {
                                if (ec.toString() == jp.word &&
                                    isFullSpan(bos, fullEndSpan, ec,
                                               d->effectiveCandidateEnd(ec))) {
                                    alreadyPresent = true;
                                    break;
                                }
                            }
                            if (alreadyPresent) {
                                continue;
                            }
                            std::string strippedPy;
                            strippedPy.reserve(jp.pinyin.size());
                            for (char ch : jp.pinyin) {
                                if (ch >= 'a' && ch <= 'z') {
                                    strippedPy.push_back(ch);
                                } else if (ch >= 'A' && ch <= 'Z') {
                                    strippedPy.push_back(
                                        static_cast<char>(ch - 'A' + 'a'));
                                }
                            }
                            if (strippedPy.size() < 2) {
                                continue;
                            }
                            SegmentGraph jpG = PinyinEncoder::parseUserPinyin(
                                strippedPy, nullptr, jpFlags);
                            if (jpG.size() != strippedPy.size()) {
                                continue;
                            }
                            d->auxGraphs_.push_back({std::move(jpG)});
                            d->auxLattices_.emplace_back();
                            auto &jpGraph = d->auxGraphs_.back().graph;
                            auto &jpLattice = d->auxLattices_.back();
                            d->overrideTapHints_ =
                                std::span<const PinyinTapHint>{};
                            jpMatchState.clearPaths();
                            d->ime_->decoder()->decode(
                                jpLattice, jpGraph, /*nbest=*/3, state,
                                effectiveMaxDistance, d->ime_->minPath(), 8, 8,
                                &jpMatchState);
                            d->overrideTapHints_.reset();
                            bool keptJp = false;
                            for (size_t jk = 0, je = jpLattice.sentenceSize();
                                 jk < je; ++jk) {
                                SentenceResult cand = jpLattice.sentence(jk);
                                if (!isFullSpan(&jpGraph.start(),
                                                jpGraph.size(), cand) ||
                                    cand.toString() != jp.word) {
                                    continue;
                                }
                                const auto *lastNode = cand.sentence().back();
                                d->auxFullSpanEnd_[lastNode] = fullEndSpan;
                                d->auxJianpinNodes_.insert(lastNode);
                                d->candidates_.push_back(std::move(cand));
                                keptJp = true;
                                break;
                            }
                            if (!keptJp) {
                                d->auxLattices_.pop_back();
                                d->auxGraphs_.pop_back();
                            }
                        }
                    }
                }
            }
        }

        const bool useCandLearn =
            allowPersonalRead && d->ime_->adaptiveCandidateLearning();
        const bool useBacktrackLearn =
            allowPersonalRead && d->ime_->adaptiveBackspaceLearning() && !d->sp_;
        const auto &personal = personalForUpdate;

        // Precompute distanceToEnd for every graph node in O(V) instead of
        // walking nexts().front() repeatedly in O(N^2).
        std::unordered_map<const SegmentGraphNode *, size_t> distToEndMap;
        distToEndMap.reserve(graph.size() * 2 + 4);
        for (const auto &endNode : graph.nodes(graph.size())) {
            distToEndMap[&endNode] = 0;
        }
        for (size_t idx = graph.size(); idx-- > 0;) {
            for (const auto &gNode : graph.nodes(idx)) {
                size_t dist = 0;
                auto nexts = gNode.nexts();
                if (!nexts.empty()) {
                    const auto &nxt = nexts.front();
                    auto it = distToEndMap.find(&nxt);
                    dist = (it != distToEndMap.end()) ? (it->second + 1)
                                                      : graph.distanceToEnd(gNode);
                }
                distToEndMap[&gNode] = dist;
            }
        }
        auto getDistToEnd = [&](const SegmentGraphNode &gNode) -> size_t {
            auto it = distToEndMap.find(&gNode);
            return it != distToEndMap.end() ? it->second
                                            : graph.distanceToEnd(gNode);
        };

        auto beginSize = d->candidates_.size();
        for (size_t i = graph.size(); i > 0; i--) {
            bool hasExactWord = false;
            float min = std::numeric_limits<float>::max();
            float max = -std::numeric_limits<float>::max();
            auto distancePenalty = d->ime_->model()->unknownPenalty() /
                                   PINYIN_DISTANCE_PENALTY_FACTOR;

            // Enumerate over all the lattice node, if from == bos, this is
            // a dictionary word match.
            // Add all words that does not contain pinyin correction.
            for (const auto &graphNode : graph.nodes(i)) {
                auto distance = getDistToEnd(graphNode);
                auto adjust = static_cast<float>(distance) * distancePenalty;
                for (const auto &latticeNode : d->lattice_.nodes(&graphNode)) {
                    if (latticeNode.from() == bos &&
#else
            // This part is the phrase that's constructable from lattice.
            for (const auto &graphNode : graph.nodes(i)) {
                auto distance = graph.distanceToEnd(graphNode);
                auto adjust = static_cast<float>(distance) * distancePenalty;
                for (const auto &latticeNode : d->lattice_.nodes(&graphNode)) {
                    if (latticeNode.from() != bos &&
                        latticeNode.score() > min &&
                        latticeNode.score() + d->ime_->maxDistance() > max &&
#endif
                        !static_cast<const PinyinLatticeNode &>(latticeNode)
#ifdef MIO_ENABLE_SMART_LEARNING
                             .isCorrection()) {
                        if (!d->ime_->model()->isNodeUnknown(latticeNode)) {
                            hasExactWord = true;
                            min = std::min(latticeNode.score(), min);
                            max = std::max(latticeNode.score(), max);
                        }
#else
                             .anyCorrectionOnPath()) {
#endif
                        d->candidates_.push_back(
                            latticeNode.toSentenceResult(adjust));
                    }
                }
            }
#ifdef MIO_ENABLE_SMART_LEARNING

            // Filter correction word based on score and single-syllable cap.
            // Never pollute a valid partial-span exact prefix (e.g. "fou" in
            // "fouding" or "ni" in "nihc") with unrequested partial-span typos.
            std::vector<SentenceResult> singleSylPlainCorr;
            if (i == graph.size() || !hasExactWord) {
                for (const auto &graphNode : graph.nodes(i)) {
                    auto distance = getDistToEnd(graphNode);
                    auto adjust = static_cast<float>(distance) * distancePenalty;
                    const auto spanRaw = graph.segment(0, i);
                    for (const auto &latticeNode :
                         d->lattice_.nodes(&graphNode)) {
                        const auto &pyNode =
                            static_cast<const PinyinLatticeNode &>(latticeNode);
                        if (latticeNode.from() == bos &&
                            pyNode.isCorrection()) {
                            const bool backtrackRescued =
                                useBacktrackLearn && i == graph.size() &&
                                personal.backtrackMatchStrength(
                                    spanRaw, latticeNode.word()) >= 0.4F;
                            const bool isSingleSyl =
                                pyNode.encodedPinyin().size() == 2;
                            bool candPrefRescued = false;
                            if (useCandLearn && isSingleSyl) {
                                // Only rescue single-syllable corrections via
                                // raw-input preference (never global pinyin
                                // frequency, which would let common words like
                                // "的" hijack unrelated typos).
                                candPrefRescued =
                                    personal.rawPreferenceHits(
                                        spanRaw, latticeNode.word()) >= 1.2F;
                            }
                            const bool passesScore =
                                !hasExactWord || backtrackRescued ||
                                candPrefRescued ||
                                (latticeNode.score() > min &&
                                 latticeNode.score() + effectiveMaxDistance >
                                     max);
                            if (!passesScore) {
                                continue;
                            }
                            if (hasExactWord && isSingleSyl &&
                                !backtrackRescued && !candPrefRescued) {
                                singleSylPlainCorr.push_back(
                                    latticeNode.toSentenceResult(adjust));
                            } else {
                                d->candidates_.push_back(
                                    latticeNode.toSentenceResult(adjust));
                            }
                        }
                    }
                }
            }
            if (!singleSylPlainCorr.empty()) {
                constexpr size_t kMaxSingleSyllableCorrectionPerSpan = 3;
                if (singleSylPlainCorr.size() >
                    kMaxSingleSyllableCorrectionPerSpan) {
                    std::partial_sort(
                        singleSylPlainCorr.begin(),
                        singleSylPlainCorr.begin() +
                            kMaxSingleSyllableCorrectionPerSpan,
                        singleSylPlainCorr.end(), std::greater<>());
                    singleSylPlainCorr.resize(
                        kMaxSingleSyllableCorrectionPerSpan);
                }
                for (auto &cand : singleSylPlainCorr) {
                    d->candidates_.push_back(std::move(cand));
                }
            }

            // This part is the phrase that's constructable from lattice.
            if (hasExactWord || i < graph.size()) {
                for (const auto &graphNode : graph.nodes(i)) {
                    auto distance = getDistToEnd(graphNode);
                    auto adjust = static_cast<float>(distance) * distancePenalty;
                    for (const auto &latticeNode : d->lattice_.nodes(&graphNode)) {
                        if (latticeNode.from() != bos &&
                            latticeNode.score() > min &&
                            latticeNode.score() + effectiveMaxDistance > max &&
                            ((isSmartQwerty && i == graph.size()) ||
                             !static_cast<const PinyinLatticeNode &>(latticeNode)
                                  .anyCorrectionOnPath())) {
                            d->candidates_.push_back(
                                latticeNode.toSentenceResult(adjust));
                        }
                    }
                }
            } else {
                // Full-span multi-word sentence with no single-node dictionary
                // match (`min == FLT_MAX`): anchor on the best multi-node
                // lattice path so post-lattice reranking receives up to 10
                // viable full-span hypotheses instead of starving at 1..4 A*.
                float maxMulti = -std::numeric_limits<float>::max();
                std::vector<const LatticeNode *> multiNodes;
                for (const auto &graphNode : graph.nodes(i)) {
                    for (const auto &latticeNode : d->lattice_.nodes(&graphNode)) {
                        if (latticeNode.from() == bos) {
                            continue;
                        }
                        if (!isSmartQwerty &&
                            static_cast<const PinyinLatticeNode &>(latticeNode)
                                .anyCorrectionOnPath()) {
                            continue;
                        }
                        maxMulti = std::max(maxMulti, latticeNode.score());
                        multiNodes.push_back(&latticeNode);
                    }
                }
                if (!multiNodes.empty()) {
                    std::vector<const LatticeNode *> eligible;
                    eligible.reserve(multiNodes.size());
                    for (const auto *ln : multiNodes) {
                        if (ln->score() + effectiveMaxDistance > maxMulti) {
                            eligible.push_back(ln);
                        }
                    }
                    constexpr size_t kMaxFullSpanMultiNode = 10;
                    if (eligible.size() > kMaxFullSpanMultiNode) {
                        std::partial_sort(
                            eligible.begin(),
                            eligible.begin() + kMaxFullSpanMultiNode,
                            eligible.end(),
                            [](const LatticeNode *a, const LatticeNode *b) {
                                return a->score() > b->score();
                            });
                        eligible.resize(kMaxFullSpanMultiNode);
                    }
                    for (const auto *ln : eligible) {
                        d->candidates_.push_back(ln->toSentenceResult(0.0F));
                    }
                }
            }
        }

        // Living supplies complete word arcs before deduplication, scoring and
        // the decoder's candidate quota. No additional full-pinyin beam searches.
        const auto &opts = personal.habits().options();
        const bool useSequence = useCandLearn && opts.enabled &&
                                 personal.activeInputRole() != InputRole::SearchQuery;
        const bool useLiving = useSequence && opts.livingModel && personal.living().isReady();
        std::unordered_map<std::string, float> recalled;
        const std::string_view raw(userInput());
        if (useLiving && !d->sp_ && start == 0 && raw.size() >= 2 && raw.size() <= 36 &&
            std::ranges::all_of(raw, [](char c) { return c >= 'a' && c <= 'z'; })) {
            // Protect all exact spellings, including multi-syllable input like mama.
            const auto &trie = PinyinSyllableTrie::instance();
            std::array<bool, 7> complete{true};
            for (size_t end = 1; raw.size() <= 6 && end <= raw.size(); ++end) {
                for (size_t from = 0; from < end; ++from) {
                    if (!complete[from]) continue;
                    const auto id = trie.findNode(raw.substr(from, end - from));
                    if (id >= 0 && trie.node(id).isTerminal) {
                        complete[end] = true;
                        break;
                    }
                }
            }
            const bool initials = raw.size() <= 6 && !complete[raw.size()];
            const auto proposals = initials
                ? personal.living().recallInitials(personal.livingContext(), contextWords(), raw)
                : personal.living().recallSpelling(personal.livingContext(), raw);
            if (!proposals.empty()) {
                std::unordered_set<std::string> existing;
                for (const auto &c : d->candidates_) {
                    if (isFullSpan(bos, fullEndSpan, c, d->effectiveCandidateEnd(c)) &&
                        !d->isCandidateCorrection(c)) existing.insert(c.toString());
                }
                for (const auto &p : proposals) {
                    std::vector<char> code;
                    try {
                        code = PinyinEncoder::encodeFullPinyin(p.pinyin);
                    } catch (const std::invalid_argument &) {
                        continue;
                    }
                    if (code.empty() || (initials && code.size() != 2 * raw.size())) continue;
                    if (!initials && existing.contains(p.word)) continue;
                    recalled.emplace(p.word, p.prob);
                    if (!existing.insert(p.word).second) continue;
                    d->auxGraphs_.push_back({SegmentGraph(std::string(raw))});
                    auto &g = d->auxGraphs_.back().graph;
                    SegmentGraphPath path{&g.start()};
                    // Full spelling uses real syllable boundaries. Initials
                    // consume one key per syllable.
                    size_t offset = 0;
                    for (size_t i = 0; i < code.size() / 2; ++i) {
                        size_t end = offset + 1;
                        if (!initials) {
                            const auto sep = p.pinyin.find('\'', offset + i);
                            end = sep == std::string::npos ? raw.size() : sep - i;
                        }
                        if (end <= offset || end > raw.size()) break;
                        g.addNext(offset, end);
                        path.push_back(&g.ensureNode(end));
                        offset = end;
                    }
                    if (offset != raw.size() || code.size() != 2 * (path.size() - 1)) continue;
                    auto data = std::make_unique<PinyinLatticeNodePrivate>(
                        std::string_view(code.data(), code.size()), false);
                    auto node = std::make_unique<PinyinLatticeNode>(
                        p.word, d->ime_->model()->index(p.word), path, state,
                        0.0F, std::move(data));
                    const float score = d->ime_->model()->score(state, *node, node->state());
                    node->setScore(score);
                    d->candidates_.emplace_back(SentenceResult::Sentence{node.get()}, score);
                    d->livingNodes_.push_back(std::move(node));
                }
            }
        }

        const bool hasEphemeral =
            useCandLearn && personal.ephemeralEntityCount() > 0;
        const bool hasTwinSignal =
            personal.userTwin().enabled() &&
            (personal.userTwin().personaCount() > 0 ||
             personal.userTwin().semanticVocabSize() > 0);
        const bool hasAnyPersonalCand =
            hasEphemeral || (useCandLearn && hasTwinSignal) ||
            (useCandLearn && personal.candidatePrefCount() > 0) ||
            (useCandLearn && !proactiveJianpinBonus.empty()) ||
            (useBacktrackLearn && personal.backtrackCount() > 0);
        const bool hasCtxPrefs =
            useCandLearn && personal.hasEncodedContextualPrefs();
        std::vector<float> candPersonalScores(d->candidates_.size(), 0.0F);
        std::vector<float> candCtxScores(d->candidates_.size(), 0.0F);
        if (hasAnyPersonalCand) {
            for (size_t ci = 0; ci < d->candidates_.size(); ++ci) {
                auto &cand = d->candidates_[ci];
                if (cand.sentence().empty()) {
                    continue;
                }
                const auto rawSeg = candidateRawSegment(
                    graph, cand, d->effectiveCandidateEnd(cand));
                const auto candText = cand.toString();
                const auto fullPy = candidateFullPinyin(cand);
                const bool isSingleNode = (cand.sentence().size() == 1);
                float alreadyAppliedLattice = 0.0F;
                float alreadyAppliedCtxY = 0.0F;
                float contextualScore = 0.0F;
                float nodeTwinResidual = 0.0F;
                if (useCandLearn) {
                    const auto &sent = cand.sentence();
                    const bool checkNodeTwin =
                        !isSingleNode && hasTwinSignal;
                    const uint64_t twinNow =
                        checkNodeTwin ? personal.twinContext().now : 0ULL;
                    for (size_t ni = 0; ni < sent.size(); ++ni) {
                        const auto &pn = sent[ni]->as<PinyinLatticeNode>();
                        const float nodeLatBoost = pn.latticePersonalBoost();
                        alreadyAppliedLattice += nodeLatBoost;
                        if (hasCtxPrefs && !pn.encodedPinyin().empty()) {
                            const std::string_view prevW =
                                (ni == 0) ? std::string_view(leadingPrevWord)
                                          : std::string_view(
                                                sent[ni - 1]->word());
                            if (!prevW.empty()) {
                                const float ctxY =
                                    personal.scoreNodeContextualEncoded(
                                        prevW, pn.encodedPinyin(), pn.word());
                                alreadyAppliedLattice += ctxY;
                                alreadyAppliedCtxY += ctxY;
                                const auto nodePy =
                                    PinyinEncoder::decodeFullPinyin(
                                        pn.encodedPinyin());
                                contextualScore +=
                                    personal.scoreContextualCandidate(
                                        prevW, nodePy, pn.word());
                            }
                        }
                        if (checkNodeTwin && !pn.word().empty() &&
                            fcitx::utf8::length(pn.word()) >= 2) {
                            const float fullTwin =
                                personal.userTwin()
                                    .scoreCandidateTwin(pn.word(), twinNow)
                                    .total;
                            if (fullTwin > 0.01F) {
                                // Only add the portion not already baked into
                                // `nodeLatBoost` (handles both the 0.85 lattice
                                // factor and cached nodes created prior to a
                                // context pulse).
                                const float bakedTwin =
                                    nodeLatBoost > 1e-4F
                                        ? std::min(nodeLatBoost,
                                                   fullTwin * 0.85F)
                                        : 0.0F;
                                nodeTwinResidual +=
                                    std::max(0.0F, fullTwin - bakedTwin);
                            }
                        }
                    }
                    if (nodeTwinResidual > 0.0F) {
                        nodeTwinResidual =
                            1.45F * std::tanh(nodeTwinResidual / 1.45F);
                    }
                    if (hasCtxPrefs && !isSingleNode &&
                        !leadingPrevWord.empty()) {
                        contextualScore = std::max(
                            contextualScore,
                            personal.scoreContextualCandidate(
                                leadingPrevWord, fullPy, candText));
                    }
                    contextualScore = std::clamp(contextualScore, 0.0F, 2.65F);
                    candCtxScores[ci] = contextualScore;
                }
                auto unified = personal.scoreUnifiedCandidate(
                    rawSeg, fullPy, candText, useCandLearn, useBacktrackLearn,
                    alreadyAppliedLattice, isSingleNode, contextualScore,
                    alreadyAppliedCtxY, nodeTwinResidual,
                    cand.sentence().size());
                float extraJp = 0.0F;
                if (!proactiveJianpinBonus.empty() &&
                    isFullSpan(bos, fullEndSpan, cand,
                               d->effectiveCandidateEnd(cand))) {
                    if (auto jpIt = proactiveJianpinBonus.find(candText);
                        jpIt != proactiveJianpinBonus.end()) {
                        extraJp = jpIt->second;
                    }
                }
                candPersonalScores[ci] = unified.total + extraJp;
                const float totalDelta = unified.postLatticeDelta + extraJp;
                if (totalDelta != 0.0F) {
                    cand.adjustScore(totalDelta);
                }
            }
        }

        const size_t fullEnd = graph.size();
        auto isCandFullSpan = [d, bos, fullEnd](const SentenceResult &cand) {
            return isFullSpan(bos, fullEnd, cand,
                              d->effectiveCandidateEnd(cand));
        };
        {
            WordNode eosNode("", d->ime_->model()->endSentence());
            State eosOut;
            for (size_t idx = beginSize; idx < d->candidates_.size(); ++idx) {
                auto &cand = d->candidates_[idx];
                if (isCandFullSpan(cand) && !cand.sentence().empty()) {
                    const float eosScore = d->ime_->model()->score(
                        cand.sentence().back()->state(), eosNode, eosOut);
                    cand.adjustScore(eosScore);
                }
            }
        }
        if (!recalled.empty()) {
            float anchor = -std::numeric_limits<float>::infinity();
            for (const auto &c : d->candidates_) {
                if (isCandFullSpan(c)) anchor = std::max(anchor, c.score());
            }
            for (auto &c : d->candidates_) {
                if (!isCandFullSpan(c) || d->isCandidateCorrection(c)) continue;
                const auto found = recalled.find(c.toString());
                if (found != recalled.end()) {
                    const float offset = 0.25F + 0.65F * std::log10(std::max(1e-5F, found->second));
                    c.setScore(std::max(c.score(), anchor + offset));
                }
            }
#endif
        }
#ifdef MIO_ENABLE_SMART_LEARNING
        struct RankedCandidate {
            SentenceResult cand;
            bool fromNBest = false;
            float personalScore = 0.0F;
            float ctxScore = 0.0F;
            bool exact = false;
            float topic = 0;
        };
        std::vector<RankedCandidate> ranked;
        ranked.reserve(d->candidates_.size());
        for (size_t idx = 0; idx < d->candidates_.size(); ++idx) {
            ranked.push_back({std::move(d->candidates_[idx]), idx < beginSize,
                              candPersonalScores[idx], candCtxScores[idx],
                              false});
        }
        std::stable_sort(ranked.begin(), ranked.end(),
                         [&isCandFullSpan](const RankedCandidate &a,
                                           const RankedCandidate &b) {
                             const bool aFull = isCandFullSpan(a.cand);
                             const bool bFull = isCandFullSpan(b.cand);
                             if (aFull != bFull) {
                                 return aFull > bFull;
                             }
                             return a.cand > b.cand;
                         });

        auto hasStrongPersonalPref = [&](const SentenceResult &cand) {
            if (cand.sentence().empty()) {
                return false;
            }
            const auto rawSeg = candidateRawSegment(
                graph, cand, d->effectiveCandidateEnd(cand));
            const auto text = cand.toString();
            if (useCandLearn && personal.scoreEphemeralEntity(text) >= 0.6F) {
                return true;
            }
            if (useBacktrackLearn &&
                personal.backtrackMatchStrength(rawSeg, text) >= 0.4F) {
                return true;
            }
            if (useCandLearn &&
                personal.rawPreferenceHits(rawSeg, text) >= 1.5F) {
                return true;
            }
            return false;
        };

        auto isCandCorrection = [d](const SentenceResult &cand) {
            return d->isCandidateCorrection(cand);
        };
        auto candAbsCorrCost = [d](const SentenceResult &cand) -> float {
            const float c = std::abs(sentenceCorrCost(cand));
            return d->isAuxBacktrackCandidate(cand) ? std::max(1.20F, c) : c;
        };

        bool hasExactFullSpan = false;
        bool hasTrueExact = false;
        bool hasSingleSylExact = false;
        float bestExactFullScore = -std::numeric_limits<float>::max();
        size_t bestExactNodeCount = 1;
        const auto corrProfForRank = d->ime_->correctionProfile();
        auto hasOnlyTrueExactSegs = [&](const SentenceResult &cand) -> bool {
            if (d->isAuxBacktrackCandidate(cand)) {
                return false;
            }
            for (const auto *n : cand.sentence()) {
                const auto &path = n->path();
                for (size_t pk = 0; pk + 1 < path.size(); ++pk) {
                    const size_t segFrom = path[pk]->index();
                    const size_t segTo = path[pk + 1]->index();
                    if (segFrom > segTo || segTo > graph.size()) {
                        return false;
                    }
                    auto seg = graph.segment(segFrom, segTo);
                    if (seg == "'") {
                        continue;
                    }
                    if (d->sp_) {
                        if (seg.size() != 2) {
                            return false;
                        }
                        continue;
                    }
                    if (seg.size() <= 1 && seg != "a" && seg != "e" &&
                        seg != "o") {
                        return false;
                    }
                    if (corrProfForRank &&
                        !corrProfForRank->isValidExactSyllable(seg)) {
                        return false;
                    }
                }
            }
            return true;
        };
        // Deduplicate BEFORE sequence/scene rerank, exact-protection & Top-5
        // slot quota so raw trie order and N-best/lattice duplicates can never
        // starve top-48 full-span homophones or distort Top-5 slot accounting.
        {
            std::unordered_set<CandidateDedupByPinyin,
                               CandidateDedupByPinyinHash>
                seenByPinyin;
            std::unordered_set<CandidateDedupBySelectRange,
                               CandidateDedupBySelectRangeHash>
                seenByRange;
            std::erase_if(
                ranked,
                [d, &seenByPinyin, &seenByRange,
                 &isCandCorrection](const RankedCandidate &rc) {
                    auto byPinyin = candidateDedupByPinyin(rc.cand);
                    if (seenByPinyin.contains(byPinyin)) {
                        return true;
                    }
                    auto byRange = candidateDedupBySelectRange(
                        rc.cand, d->effectiveCandidateEnd(rc.cand));
                    if (seenByRange.contains(byRange) &&
                        isCandCorrection(rc.cand)) {
                        return true;
                    }
                    seenByPinyin.insert(std::move(byPinyin));
                    seenByRange.insert(std::move(byRange));
                    return false;
                });
        }

        auto fullEndIt = std::find_if(
            ranked.begin(), ranked.end(), [&](const RankedCandidate &rc) {
                return !isCandFullSpan(rc.cand);
            });

        // Batch sequence & dynamic scene rerank (AdaptiveOrder 2..6-gram +
        // T-trigram backoff + 5-scene classifier + 128d semantic scene) on the
        // TOP 48 deduplicated full-span composing candidates.
        if (useSequence && ranked.begin() != fullEndIt) {
            std::vector<std::string> seqCtxWords;
            seqCtxWords.reserve(d->contextWords_.size() + d->selected_.size());
            for (const auto &cw : d->contextWords_) {
                if (!cw.word().empty()) seqCtxWords.push_back(cw.word());
            }
            const auto committedCount = seqCtxWords.size();
            for (const auto &sw : selectedWords()) {
                if (!sw.empty()) seqCtxWords.push_back(sw);
            }
            auto hctx = personal.habitContext();
            std::string before;
            if (!seqCtxWords.empty()) {
                hctx.previous = seqCtxWords.back();
                if (seqCtxWords.size() >= 2) {
                    hctx.penultimate = seqCtxWords[seqCtxWords.size() - 2];
                }
                const size_t bStart =
                    seqCtxWords.size() > 6 ? (seqCtxWords.size() - 6) : 0;
                for (size_t k = bStart; k < seqCtxWords.size(); ++k) {
                    before += seqCtxWords[k];
                }
            }
            if (!before.empty() || personal.habits().options().scenes || useLiving) {
                constexpr size_t kMaxSeqBatch = 48;
                const size_t fullCount = static_cast<size_t>(
                    std::distance(ranked.begin(), fullEndIt));
                const size_t bn = std::min(kMaxSeqBatch, fullCount);
                std::vector<std::string> batchTexts;
                std::vector<std::string> batchPinyins;
                batchTexts.reserve(bn);
                batchPinyins.reserve(bn);
                for (size_t k = 0; k < bn; ++k) {
                    batchTexts.push_back(ranked[k].cand.toString());
                    batchPinyins.push_back(
                        candidateFullPinyin(ranked[k].cand));
                }
                std::array<std::string_view, kMaxSeqBatch> wordViews{};
                std::array<std::string_view, kMaxSeqBatch> pyViews{};
                std::array<float, kMaxSeqBatch> seqBonuses{};
                std::array<uint8_t, kMaxSeqBatch> seqOrders{};
                for (size_t k = 0; k < bn; ++k) {
                    wordViews[k] = batchTexts[k];
                    pyViews[k] = batchPinyins[k];
                }
                personal.habits().scoreCandidatesBatch(
                    hctx, before,
                    std::span<const std::string_view>(wordViews.data(), bn),
                    std::span<const std::string_view>(pyViews.data(), bn),
                    std::span<float>(seqBonuses.data(), bn),
                    std::span<uint8_t>(seqOrders.data(), bn));
                // Reuse the same full-span candidate batch for both Living signals.
                std::array<float, kMaxSeqBatch> livingLifts{};
                if (useLiving && !seqCtxWords.empty()) {
                    personal.living().scoreCandidatesBatch(
                        personal.livingContext(), seqCtxWords,
                        std::span<const std::string_view>(wordViews.data(), bn),
                        std::span<float>(livingLifts.data(), bn), committedCount);
                }
                std::array<float, kMaxSeqBatch> style{};
                if (useLiving && recalled.empty()) {
                    personal.living().scoreStyleBatch(
                        personal.livingContext(), seqCtxWords.empty(),
                        std::span(wordViews).first(bn), std::span(style).first(bn));
                }
                if (useLiving && bn > 3) {
                    std::array<float, kMaxSeqBatch> topic{};
                    personal.living().scoreTopicsBatch(
                        personal.livingContext(), std::span(wordViews).first(bn),
                        std::span(pyViews).first(bn), std::span(topic).first(bn));
                    for (size_t k = 0; k < bn; ++k) {
                        if (topic[k] > 0 && !isCandCorrection(ranked[k].cand)) {
                            ranked[k].topic = topic[k];
                        }
                    }
                }
                const float wSeqCompose = personal.userTwin().rerankWeight(
                    PinyinUserTwin::RerankMode::Compose,
                    PinyinUserTwin::RerankChannel::Sequence);
                const uint8_t activeScene =
                    personal.habits().activeSceneId(hctx);
                bool anyLifted = false;
                for (size_t k = 0; k < bn; ++k) {
                    float lift = seqBonuses[k] * wSeqCompose;
                    if (lift > 0.01F) {
                        if (seqOrders[k] == 2) {
                            lift = std::max(0.0F, lift - ranked[k].ctxScore);
                        } else if (seqOrders[k] >= 3) {
                            const float order2Overlap =
                                std::min(0.45F, ranked[k].ctxScore * 0.20F);
                            lift = std::max(0.0F, lift - order2Overlap);
                        }
                    }
                    if (activeScene > 0 && lift < 0.05F) {
                        const float semScene =
                            personal.userTwin().scoreSceneSemantic(
                                activeScene, batchTexts[k], false);
                        if (semScene > lift) {
                            lift = semScene;
                        }
                    }
                    // Blend Living v2 neural + L1 composing lift without
                    // double-counting strong Habits sequence matches.
                    if (livingLifts[k] > 0.02F) {
                        const float liv = livingLifts[k] * wSeqCompose;
                        lift = std::max(lift, liv) +
                               0.25F * std::min(lift, liv);
                    }
                    if (style[k] > 0 && !isCandCorrection(ranked[k].cand)) {
                        lift += 0.15F * style[k];
                    }
                    if (lift > 0.01F) {
                        ranked[k].cand.adjustScore(lift);
                        ranked[k].personalScore += lift;
                        anyLifted = true;
                    }
                }
                if (anyLifted) {
                    std::stable_sort(ranked.begin(), fullEndIt,
                                     [](const RankedCandidate &a,
                                        const RankedCandidate &b) {
                                         return a.cand > b.cand;
                                     });
                }
            }
        }
        for (auto it = ranked.begin(); it != fullEndIt; ++it) {
            const auto &cand = it->cand;
            if (isCandCorrection(cand) ||
                std::ranges::any_of(cand.sentence(), [d](const LatticeNode *n) {
                    return d->ime_->model()->isNodeUnknown(*n);
                })) {
                continue;
            }
            hasExactFullSpan = true;
            const bool single = isFullSpanSingleSyllableExact(bos, fullEnd, cand);
            if (single || hasOnlyTrueExactSegs(cand)) {
                it->exact = true;
                hasTrueExact = true;
                hasSingleSylExact |= single;
                if (cand.score() > bestExactFullScore) {
                    bestExactFullScore = cand.score();
                    bestExactNodeCount = cand.sentence().size();
                }
            }
        }

        if (hasTrueExact && ranked.begin() != fullEndIt) {
            // Single-authority touch-uncertainty-calibrated exact protection
            // and strict Top-5 candidate bar slot quota.
            const float toleranceAdj = std::clamp(
                d->ime_->exactCorrectionMargin() - 1.45F +
                    personal.userTwin().exactProtectMarginDelta(),
                -0.45F, 0.45F);
            const auto curTapHints = d->activeTapHintsSub(start);
            const bool hasTouchSpatialHints =
                curTapHints.size() == graph.size() &&
                std::ranges::any_of(curTapHints, [](const PinyinTapHint &h) {
                    return h.hasNormPos || h.hasSpatial;
                });
            auto requiredCorrMargin = [hasSingleSylExact, bestExactNodeCount,
                                       hasTouchSpatialHints, toleranceAdj](
                                          float absCorr,
                                          size_t candNodeCount) -> float {
                // When the exact reading is a fragmented multi-node
                // concatenation (e.g. "我司+你", "我+么", "水平+那么") while
                // the correction is a single cohesive dictionary word ("我爱你",
                // "我们", "什么") that already paid its full acoustic/omission
                // penalty, only require a light tie-break margin.
                if (!hasSingleSylExact && bestExactNodeCount >= 2 &&
                    candNodeCount == 1) {
                    return std::clamp(0.05F + 0.30F * toleranceAdj, 0.02F,
                                      0.35F);
                }
                float base = 0.0F;
                if (absCorr <= 0.70F) {
                    base = 0.12F;
                } else if (absCorr <= 1.85F) {
                    const float t = (absCorr - 0.70F) / 1.15F;
                    base = 0.12F + t * (1.05F - 0.12F);
                } else {
                    const float t = std::min(1.0F, (absCorr - 1.85F) / 0.65F);
                    base = 1.05F + t * 0.15F;
                }
                if (!hasTouchSpatialHints && absCorr >= 1.50F) {
                    // Non-touch / physical keyboard input has no border-tap
                    // ambiguity; keep stronger protection for cohesive exact
                    // words (e.g. "主导"), slightly lighter for fragmented
                    // multi-node exact sequences (e.g. "我司+你").
                    base = std::max(base,
                                    bestExactNodeCount == 1 ? 1.55F : 1.20F);
                }
                if (hasSingleSylExact) {
                    base += 0.65F;
                }
                return std::clamp(base + toleranceAdj, 0.05F, 2.20F);
            };

            auto bestCorrIt = std::find_if(
                ranked.begin(), fullEndIt, [&](const RankedCandidate &rc) {
                    return isCandCorrection(rc.cand);
                });
            if (bestCorrIt != fullEndIt) {
                d->effectiveExactProtectMargin_ = requiredCorrMargin(
                    candAbsCorrCost(bestCorrIt->cand),
                    bestCorrIt->cand.sentence().size());
            } else {
                d->effectiveExactProtectMargin_ =
                    requiredCorrMargin(2.20F, 2);
            }

            // Step 1: Decide Top-1 with continuous spatial-uncertainty margin.
            bool corrWonTop1 = false;
            if (isCandCorrection(ranked[0].cand)) {
                const float absCorr = candAbsCorrCost(ranked[0].cand);
                const float reqMargin =
                    requiredCorrMargin(absCorr, ranked[0].cand.sentence().size());
                const bool strongWin =
                    (ranked[0].cand.score() - bestExactFullScore >= reqMargin) ||
                    hasStrongPersonalPref(ranked[0].cand);
                if (strongWin) {
                    corrWonTop1 = true;
                    d->effectiveExactProtectMargin_ = reqMargin;
                } else {
                    auto firstExact = std::find_if(
                        std::next(ranked.begin()), fullEndIt,
                        [](const RankedCandidate &rc) { return rc.exact; });
                    if (firstExact != fullEndIt) {
                        std::rotate(ranked.begin(), firstExact,
                                    std::next(firstExact));
                    }
                }
            }

            // Step 2: Strict Top-5 Candidate Bar Slot Quota.
            // - Correction won Top-1 -> exact leader guaranteed at Top-2, and
            //   no 2nd correction allowed to flood Top-5.
            // - Exact won Top-1 -> single-syllable guarantees Top-3 all exact;
            //   multi-syllable allows at most 1 genuinely competitive
            //   correction in Top-5, rotating weak centered typos past slot 4.
            const size_t fullCount =
                static_cast<size_t>(std::distance(ranked.begin(), fullEndIt));
            const size_t topBarLimit = std::min<size_t>(5, fullCount);
            size_t corrInTopBar = corrWonTop1 ? 1 : 0;
            for (size_t pos = 1; pos < topBarLimit; ++pos) {
                auto it = ranked.begin() + static_cast<ptrdiff_t>(pos);
                if (!isCandCorrection(it->cand)) {
                    continue;
                }
                const bool strongPers = hasStrongPersonalPref(it->cand);
                const float absCorr = candAbsCorrCost(it->cand);
                const bool mustBeExact =
                    (corrWonTop1 && pos == 1) ||
                    (!corrWonTop1 && hasSingleSylExact && pos < 3);
                const bool competitiveForTop5 =
                    strongPers || absCorr <= 1.75F ||
                    (it->cand.score() >= bestExactFullScore - 1.35F);
                const bool beatsExactLeader =
                    it->cand.score() > bestExactFullScore;
                const bool allowHere =
                    !mustBeExact &&
                    ((corrInTopBar < 1 && competitiveForTop5) ||
                     (corrInTopBar < 2 && beatsExactLeader && pos < 3) ||
                     strongPers);
                if (allowHere) {
                    corrInTopBar++;
                    continue;
                }
                auto nextExact = std::find_if(
                    std::next(it), fullEndIt,
                    [](const RankedCandidate &rc) { return rc.exact; });
                if (nextExact == fullEndIt) {
                    // No more exact full-span words left: if this excess
                    // correction lost to exact, yield its Top-5 slot to an
                    // exact prefix candidate so Top-3 never gets flooded by
                    // 2+ losing guesses (e.g. huanjin(以旧), fouding, Shuangpin).
                    if (it->cand.score() < bestExactFullScore - 0.75F ||
                        absCorr >= 2.0F) {
                        auto nextExactPrefix = std::find_if(
                            fullEndIt, ranked.end(),
                            [&](const RankedCandidate &rc) {
                                return !isCandCorrection(rc.cand);
                            });
                        if (nextExactPrefix != ranked.end()) {
                            std::rotate(it, nextExactPrefix,
                                        std::next(nextExactPrefix));
                            ++fullEndIt;
                            continue;
                        }
                    }
                    break;
                }
                std::rotate(it, nextExact, std::next(nextExact));
            }
        } else {
            d->effectiveExactProtectMargin_ = d->ime_->exactCorrectionMargin();
        }

        // Only compete for the third slot, after exact/correction protection.
        // Move whole ranked records so text, selection range and learning agree.
        if (useLiving && ranked.size() > 3 && isCandFullSpan(ranked[2].cand)) {
            const size_t n = std::min<size_t>(16, ranked.size());
            size_t winner = 2;
            constexpr float topicWeight = 2.0F;
            float best = ranked[2].cand.score() + topicWeight * ranked[2].topic;
            for (size_t i = 3; i < n; ++i) {
                if (ranked[i].topic <= 0) continue;
                const float score =
                    ranked[i].cand.score() + topicWeight * ranked[i].topic;
                if (score > best) {
                    best = score;
                    winner = i;
                }
            }
            if (winner > 2 && !hasStrongPersonalPref(ranked[2].cand)) {
                std::rotate(ranked.begin() + 2, ranked.begin() + winner,
                            ranked.begin() + winner + 1);
            }
        }

        d->candidates_.clear();
        std::vector<bool> candFromNBest;
        std::vector<float> rankedPersonalScores;
        candFromNBest.reserve(ranked.size());
        rankedPersonalScores.reserve(ranked.size());
        for (auto &rc : ranked) {
            d->candidates_.push_back(std::move(rc.cand));
            candFromNBest.push_back(rc.fromNBest);
            rankedPersonalScores.push_back(rc.personalScore);
        }

#else
        std::sort(d->candidates_.begin() + beginSize, d->candidates_.end(),
                  std::greater<>());
#endif
        {
            size_t index = 0;
#ifdef MIO_ENABLE_SMART_LEARNING
            size_t exactWordCount = 0;
            size_t corrWordCount = 0;
            size_t totalCorrCount = 0;
#else
            size_t count = 0;
#endif
            const auto limit = d->ime_->wordCandidateLimit();
#ifdef MIO_ENABLE_SMART_LEARNING
            const size_t corrBudget =
                (limit > 0 && hasExactFullSpan)
                    ? std::max<size_t>(1, std::min<size_t>(3, limit / 4))
                    : limit;
            const size_t totalCorrCap =
                hasTrueExact ? (limit > 0 ? std::max<size_t>(2, corrBudget) : 4)
                             : std::numeric_limits<size_t>::max();
#endif
            std::unordered_set<CandidateDedupByPinyin,
                               CandidateDedupByPinyinHash>
                duplicateByPinyin;
            std::unordered_set<CandidateDedupBySelectRange,
                               CandidateDedupBySelectRangeHash>
                duplicateByRange;
#ifdef MIO_ENABLE_SMART_LEARNING
            size_t protectedRecallCount = 0;
            constexpr size_t kProtectedRecallQuota = 4;
#endif
            auto &candidatesSet = d->candidatesSet_;
            candidatesSet.clear();
#ifdef MIO_ENABLE_SMART_LEARNING
            std::vector<float> keptPersonalScores;
            keptPersonalScores.reserve(rankedPersonalScores.size());
#endif
            std::erase_if(
                d->candidates_,
#ifdef MIO_ENABLE_SMART_LEARNING
                [d, &candidatesSet, &duplicateByPinyin, &duplicateByRange,
                 &index, &exactWordCount, &corrWordCount, &totalCorrCount,
                 &protectedRecallCount, &candFromNBest, &rankedPersonalScores,
                 &keptPersonalScores, &isCandCorrection,
                 &hasStrongPersonalPref, limit, corrBudget,
                 totalCorrCap](const SentenceResult &candidate) {
                    const size_t curIdx = index++;
                    const bool fromNBest = candFromNBest[curIdx];
#else
                [&candidatesSet, &duplicateByPinyin, &duplicateByRange, &index,
                 &count, beginSize, limit](const SentenceResult &candidate) {
                    bool beforeBeginSize = index++ < beginSize;
#endif
                    auto byPinyin = candidateDedupByPinyin(candidate);
                    if (duplicateByPinyin.contains(byPinyin)) {
                        return true;
                    }
#ifdef MIO_ENABLE_SMART_LEARNING
                    auto byRange = candidateDedupBySelectRange(
                        candidate, d->effectiveCandidateEnd(candidate));
                    const bool isCorr = isCandCorrection(candidate);
                    if (duplicateByRange.contains(byRange) && isCorr) {
#else
                    auto byRange = candidateDedupBySelectRange(candidate);
                    if (duplicateByRange.contains(byRange) &&
                        hasCorrection(candidate)) {
#endif
                        return true;
                    }
#ifdef MIO_ENABLE_SMART_LEARNING
                    const bool strongPers =
                        isCorr ? hasStrongPersonalPref(candidate) : false;

                    // Global correction cap across BOTH n-best and single-syl
                    // candidates whenever a true exact reading exists.
                    if (isCorr && totalCorrCount >= totalCorrCap) {
                        if (strongPers &&
                            protectedRecallCount < kProtectedRecallQuota) {
                            protectedRecallCount++;
                        } else {
                            return true;
                        }
                    }
#endif

#ifdef MIO_ENABLE_SMART_LEARNING
                    if (!fromNBest && limit) {
#else
                    if (!beforeBeginSize && limit) {
#endif
                        const bool isSinglePinyinWord =
                            candidate.sentence().size() == 1 &&
                            candidate.sentence()
                                    .front()
                                    ->as<PinyinLatticeNode>()
                                    .encodedPinyin()
                                    .size() == 2;
                        if (!isSinglePinyinWord) {
#ifdef MIO_ENABLE_SMART_LEARNING
                            const bool sp =
                                isCorr ? strongPers
                                       : hasStrongPersonalPref(candidate);
                            if (exactWordCount + corrWordCount >= limit) {
                                if (sp &&
                                    protectedRecallCount <
                                        kProtectedRecallQuota) {
                                    protectedRecallCount++;
                                } else {
                                    return true;
                                }
                            } else if (isCorr) {
                                if (corrWordCount >= corrBudget) {
                                    if (sp &&
                                        protectedRecallCount <
                                            kProtectedRecallQuota) {
                                        protectedRecallCount++;
                                    } else {
                                        return true;
                                    }
                                } else {
                                    corrWordCount++;
                                }
                            } else {
                                exactWordCount++;
#else
                            if (count >= limit) {
                                return true;
#endif
                            }
#ifndef MIO_ENABLE_SMART_LEARNING
                            count++;
#endif
                        }
                    }

#ifdef MIO_ENABLE_SMART_LEARNING
                    if (isCorr) {
                        totalCorrCount++;
                    }
#endif
                    candidatesSet.insert(byPinyin.text_);
                    duplicateByPinyin.insert(std::move(byPinyin));
                    duplicateByRange.insert(std::move(byRange));
#ifdef MIO_ENABLE_SMART_LEARNING
                    keptPersonalScores.push_back(rankedPersonalScores[curIdx]);
#endif
                    return false;
                });
#ifdef MIO_ENABLE_SMART_LEARNING
            d->cachedCandidatePersonalScores_ = std::move(keptPersonalScores);
#endif
        }

        d->candidatesToCursorNeedUpdate_ = true;
    }

    if (cursor() < selectedLength()) {
        setCursor(selectedLength());
    }
}

bool PinyinContext::selected() const {
    FCITX_D();
    if (userInput().empty()) {
        return false;
    }

    if (!d->selected_.empty()) {
        if (d->selected_.back().back().offset_ == size()) {
            return true;
        }
    }

    return false;
}

std::string PinyinContext::selectedSentence() const {
    FCITX_D();
    std::string ss;
    for (const auto &s : d->selected_) {
        for (const auto &item : s) {
            ss += item.word_.word();
        }
    }
    return ss;
}

size_t PinyinContext::selectedLength() const {
    FCITX_D();
    if (!d->selected_.empty()) {
        return d->selected_.back().back().offset_;
    }
    return 0;
}

std::string PinyinContext::preedit() const {
    return preedit(ime()->preeditMode());
}

std::pair<std::string, size_t> PinyinContext::preeditWithCursor() const {
    return preeditWithCursor(ime()->preeditMode());
}

std::string PinyinContext::preedit(PinyinPreeditMode mode) const {
    return preeditWithCursor(mode).first;
}

std::pair<std::string, size_t>
PinyinContext::preeditWithCursor(PinyinPreeditMode mode) const {
    FCITX_D();
    std::string ss = selectedSentence();
    const auto len = selectedLength();
    auto c = cursor();
    size_t actualCursor = ss.size();
    // should not happen
    c = std::max(c, len);

    auto resultSize = ss.size();

    if (!d->candidates_.empty()) {
#ifdef MIO_ENABLE_SMART_LEARNING
        const auto &topCand = d->candidates_[0];
        const bool isRemappedAux =
            !topCand.sentence().empty() &&
            d->auxFullSpanEnd_.contains(topCand.sentence().back());
        const bool isAuxCand = std::ranges::any_of(
            topCand.sentence(),
            [d](const LatticeNode *n) { return d->auxCorrOps_.contains(n); });
        const bool isAuxSwap =
            isAuxCand &&
            std::ranges::any_of(topCand.sentence(), [d](const LatticeNode *n) {
                auto it = d->auxCorrOps_.find(n);
                return it != d->auxCorrOps_.end() &&
                       it->second.type == PinyinCorrectionOpType::Swap;
            });
        const bool hasStructuralOp = std::ranges::any_of(
            topCand.sentence(), [](const LatticeNode *n) {
                for (const auto &op :
                     n->as<PinyinLatticeNode>().correctionOps()) {
                    if (op.type == PinyinCorrectionOpType::Insert ||
                        op.type == PinyinCorrectionOpType::Swap) {
                        return true;
                    }
#else
        bool first = true;
        for (const auto &node : d->candidates_[0].sentence()) {
            for (auto iter = node->path().begin(),
                      end = std::prev(node->path().end());
                 iter < end; iter++) {
                if (!first) {
                    ss += " ";
                    resultSize += 1;
                } else {
                    first = false;
#endif
                }
#ifdef MIO_ENABLE_SMART_LEARNING
                return false;
            });
        if (isRemappedAux || isAuxSwap || hasStructuralOp) {
            // Never replace, split, or rewrite the user's original typed pinyin
            // (e.g. "niqhao" -> "niq hao" or "nhiao" -> "nh iao") when a
            // structural deletion/swap candidate leads; preserve raw bytes & cursor.
            const auto raw = d->segs_.data();
            const size_t relCursor = std::min(c - len, raw.size());
            actualCursor = resultSize + relCursor;
            ss.append(raw.data(), raw.size());
            resultSize += raw.size();
        } else {
            bool first = true;
            size_t coveredEnd = 0;
            for (const auto &node : topCand.sentence()) {
                const bool nodeIsCorrected =
                    isAuxCand || node->as<PinyinLatticeNode>().isCorrection();
                for (auto iter = node->path().begin(),
                          end = std::prev(node->path().end());
                     iter < end; iter++) {
                    auto from = (*iter)->index();
                    auto to = (*std::next(iter))->index();
                    if (to > d->segs_.size() || from > to) {
                        continue;
                    }
                    if (!first) {
                        ss += " ";
                        resultSize += 1;
                    } else {
                        first = false;
                    }
                    coveredEnd = std::max(coveredEnd, to);
                    size_t cursorInPinyin = c - from - len;
                    const size_t startPivot = resultSize;
                    auto pinyin = d->segs_.segment(from, to);
                    MatchedPinyinSyllables syls;
                    if (mode == PinyinPreeditMode::Pinyin &&
                        (useShuangpin() || !nodeIsCorrected)) {
                        // The reason that we don't use fuzzy flag from option is
                        // that we'd like to keep the preedit as is. Otherwise,
                        // "qign" would be displayed as "qing", which would be
                        // confusing to user about what is actually being typed.
                        syls = useShuangpin()
                                   ? PinyinEncoder::shuangpinToSyllables(
                                         pinyin, *ime()->shuangpinProfile(),
                                         PinyinFuzzyFlag::None)
                                   : PinyinEncoder::stringToSyllables(
                                         pinyin, PinyinFuzzyFlag::None);
                    }
                    std::string actualPinyin;
                    if (!syls.empty() && !syls.front().second.empty()) {
                        std::string_view candidatePinyin =
                            node->as<PinyinLatticeNode>().encodedPinyin();
                        auto nthPinyin =
                            std::distance(node->path().begin(), iter);
                        PinyinInitial bestInitial = syls[0].first;
                        PinyinFinal bestFinal = syls[0].second[0].first;

                        // Try to match the candidate syllables from all possible
                        // none-fuzzy possible syls.
                        if (static_cast<size_t>((nthPinyin * 2) + 2) <=
                            candidatePinyin.size()) {
                            auto candidateInitial = static_cast<PinyinInitial>(
                                candidatePinyin[nthPinyin * 2]);
                            auto candidateFinal = static_cast<PinyinFinal>(
                                candidatePinyin[(nthPinyin * 2) + 1]);

                            bool found = false;
                            for (const auto &initial : syls) {
                                for (const auto &[final, fuzzy] :
                                     initial.second) {
                                    if (fuzzy) {
                                        continue;
                                    }
                                    if (candidateInitial == initial.first &&
                                        (final == PinyinFinal::Invalid ||
                                         candidateFinal == final)) {
                                        bestInitial = initial.first;
                                        if (final != PinyinFinal::Invalid) {
                                            bestFinal = final;
                                        }
                                        found = true;
                                        break;
#else
                auto from = (*iter)->index();
                auto to = (*std::next(iter))->index();
                size_t cursorInPinyin = c - from - len;
                const size_t startPivot = resultSize;
                auto pinyin = d->segs_.segment(from, to);
                MatchedPinyinSyllables syls;
                if (mode == PinyinPreeditMode::Pinyin) {
                    // The reason that we don't use fuzzy flag from option is
                    // that we'd like to keep the preedit as is. Otherwise,
                    // "qign" would be displayed as "qing", which would be
                    // confusing to user about what is actually being typed.
                    syls = useShuangpin()
                               ? PinyinEncoder::shuangpinToSyllables(
                                     pinyin, *ime()->shuangpinProfile(),
                                     PinyinFuzzyFlag::None)
                               : PinyinEncoder::stringToSyllables(
                                     pinyin, PinyinFuzzyFlag::None);
                }
                std::string actualPinyin;
                if (!syls.empty() && !syls.front().second.empty()) {
                    std::string_view candidatePinyin =
                        node->as<PinyinLatticeNode>().encodedPinyin();
                    auto nthPinyin = std::distance(node->path().begin(), iter);
                    PinyinInitial bestInitial = syls[0].first;
                    PinyinFinal bestFinal = syls[0].second[0].first;

                    // Try to match the candidate syllables from all possible
                    // none-fuzzy possible syls.
                    if (static_cast<size_t>((nthPinyin * 2) + 2) <=
                        candidatePinyin.size()) {
                        auto candidateInitial = static_cast<PinyinInitial>(
                            candidatePinyin[nthPinyin * 2]);
                        auto candidateFinal = static_cast<PinyinFinal>(
                            candidatePinyin[(nthPinyin * 2) + 1]);

                        bool found = false;
                        for (const auto &initial : syls) {
                            for (const auto &[final, fuzzy] : initial.second) {
                                if (fuzzy) {
                                    continue;
                                }
                                if (candidateInitial == initial.first &&
                                    (final == PinyinFinal::Invalid ||
                                     candidateFinal == final)) {
                                    bestInitial = initial.first;
                                    if (final != PinyinFinal::Invalid) {
                                        bestFinal = final;
#endif
                                    }
#ifdef MIO_ENABLE_SMART_LEARNING
                                }
                                if (found) {
#else
                                    found = true;
#endif
                                    break;
                                }
                            }
#ifndef MIO_ENABLE_SMART_LEARNING
                            if (found) {
                                break;
                            }
#endif
                        }
#ifndef MIO_ENABLE_SMART_LEARNING
                    }
#endif

#ifdef MIO_ENABLE_SMART_LEARNING
                        actualPinyin =
                            PinyinEncoder::initialFinalToPinyinString(
                                bestInitial, bestFinal);
                        if (!useShuangpin()) {
                            matchPinyinCase(pinyin, actualPinyin);
                        }
#else
                    actualPinyin = PinyinEncoder::initialFinalToPinyinString(
                        bestInitial, bestFinal);
                    if (!useShuangpin()) {
                        matchPinyinCase(pinyin, actualPinyin);
#endif
                    }
#ifdef MIO_ENABLE_SMART_LEARNING
                    if (!actualPinyin.empty()) {
                        if (c > from + len && c <= to + len) {
                            if (useShuangpin()) {
                                switch (cursorInPinyin) {
                                case 0:
                                    break;
                                case 1:
                                    if (pinyin.size() == 2 &&
                                        syls[0].first == PinyinInitial::Zero) {
                                        actualPinyin =
                                            fcitx::stringutils::concat(
                                                "_", actualPinyin);
                                    }
                                    // Zero case, we just append one.
                                    if (syls[0].first != PinyinInitial::Zero) {
                                        cursorInPinyin =
                                            PinyinEncoder::initialToString(
                                                syls[0].first)
                                                .size();
                                    }
                                    break;
                                default:
                                    cursorInPinyin = actualPinyin.size();
                                    break;
#else
                }
                if (!actualPinyin.empty()) {
                    if (c > from + len && c <= to + len) {
                        if (useShuangpin()) {
                            switch (cursorInPinyin) {
                            case 0:
                                break;
                            case 1:
                                if (pinyin.size() == 2 &&
                                    syls[0].first == PinyinInitial::Zero) {
                                    actualPinyin = fcitx::stringutils::concat(
                                        "_", actualPinyin);
                                }
                                // Zero case, we just append one.
                                if (syls[0].first != PinyinInitial::Zero) {
                                    cursorInPinyin =
                                        PinyinEncoder::initialToString(
                                            syls[0].first)
                                            .size();
#endif
                                }
#ifdef MIO_ENABLE_SMART_LEARNING
                            } else {
                                cursorInPinyin = std::min(actualPinyin.size(),
                                                          cursorInPinyin);
                                cursorInPinyin = fcitx::utf8::ncharByteLength(
                                    actualPinyin.begin(), cursorInPinyin);
#else
                                break;
                            default:
                                cursorInPinyin = actualPinyin.size();
                                break;
#endif
                            }
#ifndef MIO_ENABLE_SMART_LEARNING
                        } else {
                            cursorInPinyin =
                                std::min(actualPinyin.size(), cursorInPinyin);
                            cursorInPinyin = fcitx::utf8::ncharByteLength(
                                actualPinyin.begin(), cursorInPinyin);
#endif
                        }
#ifdef MIO_ENABLE_SMART_LEARNING
                        ss.append(actualPinyin);
                        resultSize += actualPinyin.size();
                    } else {
                        ss.append(pinyin.data(), pinyin.size());
                        resultSize += pinyin.size();
#endif
                    }
#ifdef MIO_ENABLE_SMART_LEARNING
                    if (c > from + len && c <= to + len) {
                        actualCursor = startPivot + cursorInPinyin;
                    }
                }
            }
            if (coveredEnd < d->segs_.size()) {
                if (!first) {
                    ss += " ";
                    resultSize += 1;
#else
                    ss.append(actualPinyin);
                    resultSize += actualPinyin.size();
                } else {
                    ss.append(pinyin.data(), pinyin.size());
                    resultSize += pinyin.size();
#endif
                }
#ifdef MIO_ENABLE_SMART_LEARNING
                const auto tail = d->segs_.data().substr(coveredEnd);
                const size_t startPivot = resultSize;
                ss.append(tail.data(), tail.size());
                resultSize += tail.size();
                if (c > coveredEnd + len) {
                    const size_t rel =
                        std::min(c - coveredEnd - len, tail.size());
                    actualCursor = startPivot + rel;
#else
                if (c > from + len && c <= to + len) {
                    actualCursor = startPivot + cursorInPinyin;
#endif
                }
            }
        }
#ifdef MIO_ENABLE_SMART_LEARNING
    } else if (!d->segs_.data().empty()) {
        const auto raw = d->segs_.data();
        const size_t relCursor = std::min(c - len, raw.size());
        actualCursor = resultSize + relCursor;
        ss.append(raw.data(), raw.size());
        resultSize += raw.size();
#endif
    }
    if (c == size()) {
        actualCursor = resultSize;
    }
    return {ss, actualCursor};
}

std::vector<std::string> PinyinContext::selectedWords() const {
    FCITX_D();
    std::vector<std::string> newSentence;
    for (const auto &s : d->selected_) {
        for (const auto &item : s) {
            if (item.type_ != SelectedPinyinType::Separator) {
                newSentence.push_back(item.word_.word());
            }
        }
    }
    return newSentence;
}

std::vector<HistoryBigram::WordWithCode>
PinyinContext::selectedWordsWithPinyin() const {
    FCITX_D();
    std::vector<HistoryBigram::WordWithCode> newSentence;
    for (const auto &s : d->selected_) {
        for (const auto &item : s) {
            if (item.type_ != SelectedPinyinType::Separator) {
                newSentence.emplace_back(item.word_.word(),
                                         item.encodedPinyin());
            }
        }
    }
    return newSentence;
}

std::string PinyinContext::selectedFullPinyin() const {
    FCITX_D();
    std::string pinyin;
    for (const auto &s : d->selected_) {
        for (const auto &item : s) {
            if (!item.encodedPinyin().empty()) {
                if (!pinyin.empty()) {
                    pinyin.push_back('\'');
                }
                pinyin += PinyinEncoder::decodeFullPinyin(item.encodedPinyin());
            }
        }
    }
    return pinyin;
}

std::string PinyinContext::candidateFullPinyin(size_t idx) const {
    FCITX_D();
    return candidateFullPinyin(d->candidates_[idx]);
}

std::string
PinyinContext::candidateFullPinyin(const SentenceResult &candidate) const {
    std::string pinyin;
    for (const auto &node : candidate.sentence()) {
        if (!node->as<PinyinLatticeNode>().encodedPinyin().empty()) {
            if (!pinyin.empty()) {
                pinyin.push_back('\'');
            }
            pinyin += PinyinEncoder::decodeFullPinyin(
                node->as<PinyinLatticeNode>().encodedPinyin());
        }
    }
    return pinyin;
}

void PinyinContext::learn() {
    FCITX_D();
#ifdef MIO_ENABLE_SMART_LEARNING
    d->lastLearnRecord_ = {};
#endif
    if (!selected()) {
        return;
    }

#ifdef MIO_ENABLE_SMART_LEARNING
    auto &personal = d->ime_->personalProfile();
    const bool hasBacktrackCandidate =
        d->ime_->adaptiveBackspaceLearning() && !d->sp_ &&
        !d->backtrackPeakRaw_.empty() &&
        d->backtrackStartOffset_ < userInput().size();
    if (!d->pendingObs_.empty() || hasBacktrackCandidate) {
        personal.beginCommitTick();
    }

    PinyinContext::LastLearnRecord learnRecord;
    learnRecord.rawInput = userInput();
    learnRecord.targetPinyin = selectedFullPinyin();
    learnRecord.committedWord = sentence();
    learnRecord.appId = personal.resolvedActiveApp();
    learnRecord.inputRole = personal.activeInputRole();
    if (!d->contextWords_.empty()) {
        learnRecord.prevContextWord = d->contextWords_.back().word();
        if (d->contextWords_.size() >= 2) {
            auto prev2It = std::prev(d->contextWords_.end(), 2);
            learnRecord.prev2ContextWord = prev2It->word();
        }
    }
    if (d->tapHints_.size() == userInput().size()) {
        learnRecord.tapHints = d->tapHints_;
    }
    // A synthetic continuation is learned by the scoped memory only. It was
    // not decoded from these taps and must not graduate into the global
    // dictionary, train touch positions, or bias unrelated applications.
    // Still reinforce Typed-Slot / session semantic context so slot chips
    // properly credit channel 4 and warm the active semantic field.
    if (d->selected_.size() == 1 && d->selected_.front().size() == 1 &&
        d->selected_.front().front().type_ == SelectedPinyinType::ScopedRecall) {
        if (d->ime_->adaptiveCandidateLearning() &&
            !learnRecord.committedWord.empty()) {
            personal.userTwin().reinforceSlotSelection(
                personal.twinContext(), d->pendingTwinBeforeText_,
                learnRecord.committedWord, learnRecord.targetPinyin,
                /*isExplicitSelection=*/true);
        }
        d->pendingTwinBeforeText_.clear();
        d->pendingTwinChooseLatencyMs_ = 0.0F;
        d->pendingTwinSelfInfo_ = 0.0F;
        learnRecord.scopedRecall = true;
        learnRecord.valid = true;
        d->lastLearnRecord_ = std::move(learnRecord);
        d->pendingObs_.clear();
        return;
    }

    std::string firstSkippedTopWord;
    std::string firstRunnerUpWord;
    float preChosenPrefScore = 0.0F;
    float preCompPrefScore = 0.0F;
    float preChosenSeqScore = 0.0F;
    float preCompSeqScore = 0.0F;
    float preChosenEphScore = 0.0F;
    float preCompEphScore = 0.0F;
    if (d->pendingObs_.size() == 1 && d->ime_->adaptiveCandidateLearning()) {
        // Sample pre-commit external channel features (Pref / Seq / Ephemeral)
        // BEFORE recordCandidateSelection mutates candidatePrefs_ so the online
        // pairwise rerank weight learner observes unbiased pre-update signals.
        // Only run on single-selection commits so `obs.chosenWord` aligns 1:1
        // with `twinObs.word` and `compWord`!
        const auto &obs = d->pendingObs_.front();
        const std::string_view compWord =
            (obs.displayedRank > 0 && !obs.skippedTopWord.empty() &&
             obs.skippedTopWord != obs.chosenWord)
                ? std::string_view(obs.skippedTopWord)
                : ((obs.displayedRank == 0 && !obs.runnerUpWord.empty() &&
                    obs.runnerUpWord != obs.chosenWord)
                       ? std::string_view(obs.runnerUpWord)
                       : std::string_view{});
        if (!obs.chosenWord.empty() && !compWord.empty()) {
            const std::string_view compPy =
                (obs.displayedRank > 0 && !obs.skippedTopPinyin.empty())
                    ? std::string_view(obs.skippedTopPinyin)
                    : std::string_view(obs.targetPinyin);
            auto evalPrefFeature = [&](std::string_view py,
                                       std::string_view word,
                                       float &outCtx) -> float {
                const float sP =
                    personal.scoreCandidate({}, py, word, false, true);
                const float sR =
                    personal.scoreCandidate(obs.rawInput, {}, word, true, false);
                outCtx = std::clamp(
                    personal.scoreContextualCandidate(obs.prevWord, py, word),
                    0.0F, 2.65F);
                return std::max(sP, sR) + 0.20F * std::min(sP, sR) + outCtx;
            };
            float chosenCtx = 0.0F;
            float compCtx = 0.0F;
            preChosenPrefScore =
                evalPrefFeature(obs.targetPinyin, obs.chosenWord, chosenCtx);
            preCompPrefScore = evalPrefFeature(compPy, compWord, compCtx);
            preChosenEphScore = personal.scoreEphemeralEntity(obs.chosenWord);
            preCompEphScore = personal.scoreEphemeralEntity(compWord);
            if (personal.habits().options().enabled &&
                personal.activeInputRole() != InputRole::SearchQuery) {
                auto hctx = personal.habitContext();
                std::string before;
                if (!d->contextWords_.empty()) {
                    hctx.previous = d->contextWords_.back().word();
                    if (d->contextWords_.size() >= 2) {
                        hctx.penultimate =
                            std::prev(d->contextWords_.end(), 2)->word();
                    }
                    const size_t skip =
                        d->contextWords_.size() > 6
                            ? (d->contextWords_.size() - 6)
                            : 0;
                    auto it = std::next(d->contextWords_.begin(),
                                        static_cast<ptrdiff_t>(skip));
                    for (; it != d->contextWords_.end(); ++it) {
                        before += it->word();
                    }
                }
                if (!before.empty() || personal.habits().options().scenes) {
                    const std::array<std::string_view, 2> wv{obs.chosenWord,
                                                             compWord};
                    const std::array<std::string_view, 2> pv{obs.targetPinyin,
                                                             compPy};
                    std::array<float, 2> sb{};
                    std::array<uint8_t, 2> so{};
                    personal.habits().scoreCandidatesBatch(hctx, before, wv, pv,
                                                           sb, so);
                    auto deductCtxOverlap = [](float rawSeq, uint8_t ord,
                                               float ctxS) {
                        if (rawSeq <= 0.01F) return 0.0F;
                        if (ord == 2) return std::max(0.0F, rawSeq - ctxS);
                        if (ord >= 3) {
                            return std::max(
                                0.0F, rawSeq - std::min(0.45F, ctxS * 0.20F));
                        }
                        return rawSeq;
                    };
                    preChosenSeqScore =
                        deductCtxOverlap(sb[0], so[0], chosenCtx);
                    preCompSeqScore = deductCtxOverlap(sb[1], so[1], compCtx);
                }
            }
        }
    }
    if (!d->pendingObs_.empty()) {
        const bool learnCorr = d->ime_->adaptiveCorrectionLearning();
        const bool learnCand = d->ime_->adaptiveCandidateLearning();
        for (const auto &obs : d->pendingObs_) {
            if (firstSkippedTopWord.empty() && !obs.skippedTopWord.empty()) {
                firstSkippedTopWord = obs.skippedTopWord;
            }
            if (firstRunnerUpWord.empty() && !obs.runnerUpWord.empty()) {
                firstRunnerUpWord = obs.runnerUpWord;
            }
            if (!obs.chosenWord.empty()) {
                learnRecord.partials.push_back(PartialLearnEntry{
                    obs.rawInput, obs.targetPinyin, obs.chosenWord,
                    obs.wasCorrection, obs.prevWord});
            }
            if (obs.wasCorrection) {
                learnRecord.wasCorrection = true;
                learnRecord.correctionOps.insert(
                    learnRecord.correctionOps.end(), obs.confirmedOps.begin(),
                    obs.confirmedOps.end());
            }
            if (obs.displayedRank > learnRecord.displayedRank) {
                learnRecord.displayedRank = obs.displayedRank;
            }
            if (obs.displayedRank > 0) {
                personal.recordStageLoss(
                    obs.rerankPromotedTop
                        ? PinyinPersonalProfile::LossStage::Rerank
                        : PinyinPersonalProfile::LossStage::Lattice);
            }
            if (learnCorr) {
                personal.recordCorrection(
                    obs.confirmedOps, obs.rejectedOps, obs.correctionFeedback,
                    obs.displayedRank > 0 ? 1.0F : 0.35F);
            }
            if (learnCand && !obs.chosenWord.empty()) {
                const bool rerankAcceptedTop =
                    (obs.displayedRank == 0 && obs.rerankPromotedTop);
                if (!rerankAcceptedTop) {
                    personal.recordCandidateSelection(
                        obs.rawInput, obs.targetPinyin, obs.chosenWord,
                        obs.skippedTopWord, obs.skippedTopPinyin,
                        obs.wasCorrection, obs.skippedTopWasCorrection,
                        obs.prevWord);
                }
                for (const auto &ip : obs.intraNodePairs) {
                    personal.recordContextualCandidatePair(
                        ip.prevWord, ip.targetPinyin, ip.chosenWord,
                        ip.skippedWord);
                }
                if (!obs.skippedRunners.empty()) {
                    personal.recordSkippedCandidates(
                        obs.rawInput, obs.skippedRunners, obs.prevWord);
                }
            }
        }
        d->pendingObs_.clear();
    }

    if (d->ime_->adaptiveCandidateLearning()) {
        personal.recordCommitStats(learnRecord.appId, learnRecord.committedWord,
                                   learnRecord.displayedRank);
        for (const auto &w : selectedWords()) {
            if (!w.empty()) {
                personal.observeMixedWord(w);
            }
        }
    }

    const bool willObserveTwinCommit =
        d->ime_->adaptiveCandidateLearning() &&
        !learnRecord.committedWord.empty();

    // Closed-loop supervised spatial touch update: use the final confirmed
    // target pinyin (full, abbreviated initials, or shuangpin) to adapt per-key
    // 2x2 Gaussians, directional transition drift, and device graze baseline.
    // For Shuangpin, defer recordTouchCommit until AFTER observeCommit(twinObs)
    // so observeAlignedTaps attaches its motor undo snapshot onto lastUndo
    // instead of being overwritten by observeCommit!
    const bool twinMotorViaTouchCommit =
        d->sp_ && d->ime_->adaptiveCorrectionLearning() &&
        d->tapHints_.size() == userInput().size();
    const bool shouldRecordTouch =
        d->ime_->adaptiveCorrectionLearning() &&
        (!learnRecord.targetPinyin.empty() || d->sp_) &&
        d->tapHints_.size() == userInput().size();
    if (shouldRecordTouch &&
        !(willObserveTwinCommit && twinMotorViaTouchCommit)) {
        personal.recordTouchCommit(
            userInput(), learnRecord.targetPinyin, d->tapHints_, d->sp_,
            learnRecord.wasCorrection,
            /*skipTwinMotor=*/willObserveTwinCommit && !twinMotorViaTouchCommit,
            d->matchState_.shuangpinProfile().get());
    }

    // Mio-HBT Hierarchical Bayesian User Twin unified commit observation.
    if (willObserveTwinCommit) {
        float avgDt = 0.0F;
        int dtCount = 0;
        for (size_t i = 1; i < d->tapHints_.size(); ++i) {
            const float dt = d->tapHints_[i].dtMs;
            if (dt >= 25.0F && dt <= 800.0F) {
                avgDt += dt;
                ++dtCount;
            }
        }
        if (dtCount > 0) {
            avgDt /= static_cast<float>(dtCount);
        }
        std::string beforeText = std::move(d->pendingTwinBeforeText_);
        if (beforeText.empty() && !learnRecord.prevContextWord.empty()) {
            beforeText = learnRecord.prev2ContextWord +
                         learnRecord.prevContextWord;
        }
        const auto segWordStrings = selectedWords();
        std::vector<std::string_view> segWordViews;
        if (segWordStrings.size() >= 2) {
            segWordViews.reserve(segWordStrings.size());
            for (const auto &sw : segWordStrings) {
                if (!sw.empty()) {
                    segWordViews.push_back(sw);
                }
            }
        }
        PinyinUserTwin::CommitObservation twinObs;
        twinObs.ctx = personal.twinContext();
        twinObs.beforeText = beforeText;
        twinObs.word = learnRecord.committedWord;
        twinObs.targetPinyin = learnRecord.targetPinyin;
        twinObs.rawInput = learnRecord.rawInput;
        twinObs.skippedTopWord = firstSkippedTopWord;
        twinObs.runnerUpWord = firstRunnerUpWord;
        twinObs.segmentWords = segWordViews;
        twinObs.tapHints =
            (d->ime_->adaptiveCorrectionLearning() &&
             !twinMotorViaTouchCommit &&
             d->tapHints_.size() == userInput().size())
                ? std::span<const PinyinTapHint>(d->tapHints_)
                : std::span<const PinyinTapHint>{};
        twinObs.displayedRank = learnRecord.displayedRank;
        twinObs.wasCorrection = learnRecord.wasCorrection;
        twinObs.isPrediction = false;
        twinObs.isShuangpin = d->sp_;
        twinObs.isLandscape =
            (personal.touchPosture() == TouchPosture::Landscape);
        twinObs.chooseLatencyMs = d->pendingTwinChooseLatencyMs_;
        twinObs.avgKeyDtMs = avgDt;
        twinObs.selfInfo = d->pendingTwinSelfInfo_;
        twinObs.chosenPrefScore = preChosenPrefScore;
        twinObs.competitorPrefScore = preCompPrefScore;
        twinObs.chosenSeqScore = preChosenSeqScore;
        twinObs.competitorSeqScore = preCompSeqScore;
        twinObs.chosenEphScore = preChosenEphScore;
        twinObs.competitorEphScore = preCompEphScore;
        personal.userTwin().observeCommit(twinObs);
        if (shouldRecordTouch && twinMotorViaTouchCommit) {
            personal.recordTouchCommit(
                userInput(), learnRecord.targetPinyin, d->tapHints_, d->sp_,
                learnRecord.wasCorrection,
                /*skipTwinMotor=*/false,
                d->matchState_.shuangpinProfile().get());
        }
        d->pendingTwinChooseLatencyMs_ = 0.0F;
        d->pendingTwinSelfInfo_ = 0.0F;
    } else {
        d->pendingTwinBeforeText_.clear();
        d->pendingTwinChooseLatencyMs_ = 0.0F;
        d->pendingTwinSelfInfo_ = 0.0F;
    }

    if (hasBacktrackCandidate) {
        learnRecord.backtrackFailedRaw = d->backtrackPeakRaw_;
        const auto finalTailRaw =
            std::string_view(userInput()).substr(d->backtrackStartOffset_);
        std::string tailWord;
        std::string tailPinyin;
        for (const auto &selGroup : d->selected_) {
            if (selGroup.empty() ||
                selGroup.back().offset_ <= d->backtrackStartOffset_) {
                continue;
            }
            for (const auto &item : selGroup) {
                if (item.type_ == SelectedPinyinType::Separator) {
                    continue;
                }
                tailWord += item.word_.word();
                if (!item.encodedPinyin().empty()) {
                    if (!tailPinyin.empty()) {
                        tailPinyin.push_back('\'');
                    }
                    tailPinyin +=
                        PinyinEncoder::decodeFullPinyin(item.encodedPinyin());
                }
            }
        }
        d->ime_->personalProfile().recordBacktrackCorrection(
            d->backtrackPeakRaw_, finalTailRaw, tailPinyin, tailWord,
            d->ime_->adaptiveCorrectionLearning());
        if (d->ime_->adaptiveCorrectionLearning() && !d->sp_ &&
            !tailPinyin.empty() && !tailWord.empty()) {
            d->ime_->personalProfile().userTwin().observeBacktrackPhonology(
                d->backtrackPeakRaw_, tailPinyin, tailWord,
                d->ime_->personalProfile().twinContext().day);
        }
        // Complete Stage-Loss Attribution for Graph vs Trie vs Lattice on backtrack
        if (!tailWord.empty()) {
            const bool wasInPeakTop =
                std::ranges::find(d->backtrackPeakCandidates_, tailWord) !=
                d->backtrackPeakCandidates_.end();
            if (wasInPeakTop) {
                if (learnRecord.displayedRank == 0) {
                    personal.recordStageLoss(
                        PinyinPersonalProfile::LossStage::Lattice);
                }
            } else {
                const bool inDict =
                    !tailPinyin.empty() &&
                    (d->ime_->dict()->lookupWord(PinyinDictionary::SystemDict,
                                                 tailPinyin, tailWord) ||
                     d->ime_->dict()->lookupWord(PinyinDictionary::UserDict,
                                                 tailPinyin, tailWord));
                personal.recordStageLoss(
                    inDict ? PinyinPersonalProfile::LossStage::Graph
                           : PinyinPersonalProfile::LossStage::Trie);
            }
        }
    }
    d->backtrackPeakRaw_.clear();
    d->backtrackPeakCandidates_.clear();
    d->backtrackStartOffset_ = 0;
    d->backtracking_ = false;

#endif
    std::vector<HistoryBigram::WordWithCode> newSentence;
#ifdef MIO_ENABLE_SMART_LEARNING
    if (auto [result, encodedWordPinyin, stPy, stWord] = d->learnWord();
#else
    if (auto [result, encodedWordPinyin] = d->learnWord();
#endif
        result != LearnWordResult::Ignored) {
#ifdef MIO_ENABLE_SMART_LEARNING
        learnRecord.addedToUserDict = true;
        learnRecord.addedUserDictPinyin = stPy;
        learnRecord.addedUserDictWord = stWord;
#endif
        // Do not insert custom to history for the first time.
        if (result == LearnWordResult::Normal) {
            // Create new sentence with the whole new learned word.
            newSentence.push_back({sentence(), encodedWordPinyin});
        } else {
#ifdef MIO_ENABLE_SMART_LEARNING
            learnRecord.valid = true;
            d->lastLearnRecord_ = std::move(learnRecord);
#endif
            return;
        }
    } else {
#ifdef MIO_ENABLE_SMART_LEARNING
        if (!stPy.empty() && !stWord.empty()) {
            learnRecord.wasStagingCandidate = true;
            learnRecord.stagingPinyin = std::move(stPy);
            learnRecord.stagingWord = std::move(stWord);
        }
#endif
        newSentence = selectedWordsWithPinyin();
    }

#ifdef MIO_ENABLE_SMART_LEARNING
    // Always finalize lastLearnRecord_ BEFORE returning on non-pinyin segments
    // so Spell/Custom/mixed Chinese+English commits still support Undo,
    // Tap-to-Revert, and clean Habit chain transitions.
    learnRecord.valid = true;
#endif
    if (std::ranges::any_of(newSentence, [](const auto &word) {
            return word.second.empty();
        })) {
#ifdef MIO_ENABLE_SMART_LEARNING
        d->lastLearnRecord_ = std::move(learnRecord);
#else
        // Don't add to history if there is any non-pinyin word.
#endif
        return;
    }

    auto context = contextWordsWithPinyin();
#ifdef MIO_ENABLE_SMART_LEARNING
    learnRecord.sentence = newSentence;
    d->lastLearnRecord_ = learnRecord;
    d->ime_->model()->history().addWithContext(context,
#else
    d->ime_->model()->history().addWithContext(contextWordsWithPinyin(),
#endif
                                               std::move(newSentence));
}

void PinyinContext::setContextWords(
    const std::vector<std::string> &contextWords) {
    FCITX_D();
    d->contextWords_.clear();
    appendContextWords(contextWords);
}

void PinyinContext::clearContextWords() {
    FCITX_D();
    d->contextWords_.clear();
}

void PinyinContext::appendContextWords(
    const std::vector<std::string> &contextWords) {
    FCITX_D();

    size_t needed = LanguageModel::maxOrder() - 1;

    for (const auto &word :
         std::span{contextWords}.last(std::min(contextWords.size(), needed))) {
        d->contextWords_.push_back(
            PinyinWordNode({word, ""}, d->ime_->model()->index(word)));
    }
    while (d->contextWords_.size() > needed) {
        d->contextWords_.pop_front();
    }
}

std::vector<std::string> PinyinContext::contextWords() const {
    FCITX_D();
    std::vector<std::string> words;
    words.reserve(d->contextWords_.size());
    for (const auto &word : d->contextWords_) {
        words.push_back(word.word());
    }
    return words;
}

void PinyinContext::setContextWordsWithPinyin(
    const std::vector<HistoryBigram::WordWithCode> &contextWordsWithPinyin) {
    FCITX_D();
    d->contextWords_.clear();
    appendContextWordsWithPinyin(contextWordsWithPinyin);
}

void PinyinContext::appendContextWordsWithPinyin(
    const std::vector<HistoryBigram::WordWithCode> &contextWordsWithPinyin) {
    FCITX_D();

    size_t needed = LanguageModel::maxOrder() - 1;

    for (const auto &word : std::span{contextWordsWithPinyin}.last(
             std::min(contextWordsWithPinyin.size(), needed))) {
        d->contextWords_.push_back(
            PinyinWordNode(word, d->ime_->model()->index(word.first)));
    }
    while (d->contextWords_.size() > needed) {
        d->contextWords_.pop_front();
    }
}

std::vector<HistoryBigram::WordWithCode>
PinyinContext::contextWordsWithPinyin() const {
    FCITX_D();
    std::vector<HistoryBigram::WordWithCode> words;
    words.reserve(d->contextWords_.size());
    for (const auto &word : d->contextWords_) {
        words.push_back({word.word(), word.encodedPinyin()});
    }
    return words;
}

bool PinyinContext::learnWord() { return false; }

PinyinIME *PinyinContext::ime() const {
    FCITX_D();
    return d->ime_;
}
#ifdef MIO_ENABLE_SMART_LEARNING

bool PinyinContext::typeWithTapHint(std::string_view s,
                                    const PinyinTapHint &hint) {
    FCITX_D();
    d->queuedTapHint_ = hint;
    const bool res = type(s);
    d->queuedTapHint_.reset();
    return res;
}

std::span<const PinyinTapHint> PinyinContext::activeTapHints() const {
    FCITX_D();
    if (d->overrideTapHints_) {
        return *d->overrideTapHints_;
    }
    return d->activeTapHintsSub(selectedLength());
}

void PinyinContext::seedBacktrackFailedRaw(std::string_view raw) {
    FCITX_D();
    if (raw.empty() || d->sp_) {
        return;
    }
    d->backtrackPeakRaw_.assign(raw);
    d->backtrackStartOffset_ = 0;
    d->backtracking_ = true;
}

const PinyinContext::LastLearnRecord &
PinyinContext::lastLearnRecord() const {
    FCITX_D();
    return d->lastLearnRecord_;
}

bool PinyinContext::unlearnCommit(const LastLearnRecord &record) {
    FCITX_D();
    if (!record.valid) {
        return false;
    }
    if (record.scopedRecall) {
        d->lastLearnRecord_ = {};
        return true;
    }
    if (!record.sentence.empty()) {
        d->ime_->model()->history().undoLatest(record.sentence);
    }
    auto &personal = d->ime_->personalProfile();
    const bool corrFlag =
        record.wasCorrection && d->ime_->adaptiveCorrectionLearning();
    const bool wasTop1 = (record.displayedRank == 0);
    if (record.partials.size() > 1) {
        for (const auto &part : record.partials) {
            personal.unlearnPartialCandidate(part.rawInput, part.targetPinyin,
                                             part.committedWord, part.prevWord);
        }
        personal.unlearnCommit(record.rawInput, record.targetPinyin,
                               record.committedWord, corrFlag,
                               record.correctionOps, wasTop1,
                               record.backtrackFailedRaw,
                               record.prevContextWord);
    } else {
        personal.unlearnCommit(record.rawInput, record.targetPinyin,
                               record.committedWord, corrFlag,
                               record.correctionOps, wasTop1,
                               record.backtrackFailedRaw,
                               record.prevContextWord);
    }
    if (record.wasStagingCandidate && !record.stagingPinyin.empty() &&
        !record.stagingWord.empty()) {
        personal.rejectStagingPhrase(record.stagingPinyin, record.stagingWord);
    }
    if (record.addedToUserDict && !record.addedUserDictPinyin.empty() &&
        !record.addedUserDictWord.empty()) {
        d->ime_->dict()->removeWord(PinyinDictionary::UserDict,
                                    record.addedUserDictPinyin,
                                    record.addedUserDictWord);
    }
    if (d->lastLearnRecord_.valid &&
        d->lastLearnRecord_.committedWord == record.committedWord &&
        d->lastLearnRecord_.rawInput == record.rawInput) {
        d->lastLearnRecord_.valid = false;
    }
    return true;
}

void PinyinContext::setDisplayRerankSnapshot(DisplayRerankSnapshot snapshot) {
    FCITX_D();
    d->displaySnapshot_ = std::move(snapshot);
}

void PinyinContext::clearDisplayRerankSnapshot() {
    FCITX_D();
    d->displaySnapshot_ = {};
}

void PinyinContext::setPendingTwinMeta(std::string beforeText,
                                       float chooseLatencyMs, float selfInfo) {
    FCITX_D();
    d->pendingTwinBeforeText_ = std::move(beforeText);
    d->pendingTwinChooseLatencyMs_ = chooseLatencyMs;
    d->pendingTwinSelfInfo_ = selfInfo;
}

bool PinyinContext::candidateIsCorrection(size_t idx) const {
    FCITX_D();
    const auto &cands = candidatesToCursor();
    if (idx >= cands.size()) {
        return false;
    }
    return d->isCandidateCorrection(cands[idx]);
}

bool PinyinContext::candidateIsUserDict(size_t idx) const {
    FCITX_D();
    const auto &cands = candidatesToCursor();
    if (idx >= cands.size() || cands[idx].sentence().empty()) {
        return false;
    }
    if (d->sensitiveField_) {
        return false;
    }
    const auto &cand = cands[idx];
    if (cand.sentence().size() == 1) {
        const auto py = candidateFullPinyin(cand);
        if (!py.empty() &&
            d->ime_->dict()->lookupWord(PinyinDictionary::UserDict, py,
                                        cand.toString())) {
            return true;
        }
    }
    return false;
}

float PinyinContext::candidatePersonalScore(size_t idx) const {
    FCITX_D();
    if (!d->needCandidatesToCursor() &&
        idx < d->cachedCandidatePersonalScores_.size() &&
        d->cachedCandidatePersonalScores_.size() == d->candidates_.size()) {
        return d->cachedCandidatePersonalScores_[idx];
    }
    const auto &cands = candidatesToCursor();
    if (idx >= cands.size() || cands[idx].sentence().empty()) {
        return 0.0F;
    }
    if (d->sensitiveField_) {
        return 0.0F;
    }
    const auto &cand = cands[idx];
    const auto &personal = d->ime_->personalProfile();
    const std::string leadingPrevWord = d->currentLeadingPrevWord();
    const auto scoringBatch = personal.beginScoringBatch(leadingPrevWord);
    const auto rawSeg =
        candidateRawSegment(d->segs_, cand, d->effectiveCandidateEnd(cand));
    const auto fullPy = candidateFullPinyin(cand);
    const auto word = cand.toString();
    const bool isSingleNode = (cand.sentence().size() == 1);
    float alreadyAppliedLattice = 0.0F;
    float alreadyAppliedCtxY = 0.0F;
    float contextualScore = 0.0F;
    float nodeTwinResidual = 0.0F;
    if (d->ime_->adaptiveCandidateLearning()) {
        const bool hasCtx = personal.hasEncodedContextualPrefs();
        const bool hasTwin = personal.userTwin().enabled() &&
                             (personal.userTwin().personaCount() > 0 ||
                              personal.userTwin().semanticVocabSize() > 0);
        const uint64_t twinNow =
            (!isSingleNode && hasTwin) ? personal.twinContext().now : 0ULL;
        const auto &sent = cand.sentence();
        for (size_t ni = 0; ni < sent.size(); ++ni) {
            const auto &pn = sent[ni]->as<PinyinLatticeNode>();
            const float nodeLatBoost = pn.latticePersonalBoost();
            alreadyAppliedLattice += nodeLatBoost;
            if (hasCtx && !pn.encodedPinyin().empty()) {
                const std::string_view prevW =
                    (ni == 0) ? std::string_view(leadingPrevWord)
                              : std::string_view(sent[ni - 1]->word());
                if (!prevW.empty()) {
                    const float ctxY = personal.scoreNodeContextualEncoded(
                        prevW, pn.encodedPinyin(), pn.word());
                    alreadyAppliedLattice += ctxY;
                    alreadyAppliedCtxY += ctxY;
                    const auto nodePy =
                        PinyinEncoder::decodeFullPinyin(pn.encodedPinyin());
                    contextualScore += personal.scoreContextualCandidate(
                        prevW, nodePy, pn.word());
                }
            }
            if (!isSingleNode && hasTwin && !pn.word().empty() &&
                fcitx::utf8::length(pn.word()) >= 2) {
                const float fullTwin =
                    personal.userTwin()
                        .scoreCandidateTwin(pn.word(), twinNow)
                        .total;
                if (fullTwin > 0.01F) {
                    const float bakedTwin =
                        nodeLatBoost > 1e-4F
                            ? std::min(nodeLatBoost, fullTwin * 0.85F)
                            : 0.0F;
                    nodeTwinResidual += std::max(0.0F, fullTwin - bakedTwin);
                }
            }
        }
        if (nodeTwinResidual > 0.0F) {
            nodeTwinResidual = 1.45F * std::tanh(nodeTwinResidual / 1.45F);
        }
        if (hasCtx && !isSingleNode && !leadingPrevWord.empty()) {
            contextualScore = std::max(
                contextualScore,
                personal.scoreContextualCandidate(leadingPrevWord, fullPy,
                                                  word));
        }
        contextualScore = std::clamp(contextualScore, 0.0F, 2.65F);
    }
    return personal
        .scoreUnifiedCandidate(
            rawSeg, fullPy, word, d->ime_->adaptiveCandidateLearning(),
            d->ime_->adaptiveBackspaceLearning() && !d->sp_,
            alreadyAppliedLattice, isSingleNode, contextualScore,
            alreadyAppliedCtxY, nodeTwinResidual, cand.sentence().size())
        .total;
}

size_t PinyinContext::candidateSelectLength(size_t idx) const {
    FCITX_D();
    const auto &cands = candidatesToCursor();
    if (idx >= cands.size()) {
        return 0;
    }
    return d->effectiveCandidateEnd(cands[idx]);
}

float PinyinContext::effectiveExactProtectMargin() const {
    FCITX_D();
    return d->effectiveExactProtectMargin_;
}
#endif
} // namespace libime
