/*
 * SPDX-FileCopyrightText: 2017-2017 CSSlayer <wengxt@gmail.com>
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include "libime/pinyin/pinyindecoder.h"
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include "libime/core/languagemodel.h"
#include "libime/core/lattice.h"
#include "libime/core/segmentgraph.h"
#include "pinyindecoder_p.h"
#ifdef MIO_ENABLE_SMART_LEARNING
#include "pinyinime.h"
#include "pinyinpersonalprofile.h"
#endif

namespace libime {

PinyinLatticeNode::PinyinLatticeNode(
    std::string_view word, WordIndex idx, SegmentGraphPath path,
    const State &state, float cost,
    std::unique_ptr<PinyinLatticeNodePrivate> data)
    : LatticeNode(word, idx, std::move(path), state, cost),
      d_ptr(std::move(data)) {}

PinyinLatticeNode::~PinyinLatticeNode() = default;

const std::string &PinyinLatticeNode::encodedPinyin() const {
    static const std::string empty;
    if (!d_ptr) {
        return empty;
    }
    return d_ptr->encodedPinyin_;
}

bool PinyinLatticeNode::isCorrection() const {
    if (!d_ptr) {
        return false;
    }
    return d_ptr->isCorrection_;
}

#ifdef MIO_ENABLE_SMART_LEARNING
bool PinyinLatticeNode::isSoftPhonology() const {
    if (!d_ptr) {
        return false;
    }
    return d_ptr->isSoftPhonology_;
}

#endif
bool PinyinLatticeNode::anyCorrectionOnPath() const {
    const auto *pivot = this;
    while (pivot) {
        if (pivot->isCorrection()) {
            return true;
        }
        pivot = static_cast<PinyinLatticeNode *>(pivot->prev());
    }
    return false;
}

#ifdef MIO_ENABLE_SMART_LEARNING
float PinyinLatticeNode::corrCost() const {
    if (!d_ptr) {
        return 0.0F;
    }
    return d_ptr->corrCost_;
}

float PinyinLatticeNode::latticePersonalBoost() const {
    if (!d_ptr) {
        return 0.0F;
    }
    return d_ptr->latticePersonalBoost_;
}

std::span<const PinyinCorrectionOp> PinyinLatticeNode::correctionOps() const {
    if (!d_ptr || d_ptr->opCount_ == 0) {
        return {};
    }
    return {d_ptr->ops_.data(),
            std::min<size_t>(d_ptr->opCount_, d_ptr->ops_.size())};
}

#endif
LatticeNode *PinyinDecoder::createLatticeNodeImpl(
    const SegmentGraphBase &graph, const LanguageModelBase *model,
    std::string_view word, WordIndex idx, SegmentGraphPath path,
    const State &state, float cost, std::unique_ptr<LatticeNodeData> data,
    bool onlyPath) const {
    std::unique_ptr<PinyinLatticeNodePrivate> pinyinData(
        static_cast<PinyinLatticeNodePrivate *>(data.release()));
    if (model->isUnknown(idx, word)) {
        // we don't really care about a lot of unknown single character
        // which is not used for candidates
        if ((pinyinData && pinyinData->encodedPinyin_.size() == 2) &&
            path.front() != &graph.start() && !onlyPath) {
            return nullptr;
        }
    }

#ifdef MIO_ENABLE_SMART_LEARNING
    // Continuous spatial + key-op correction costs are already computed ONCE
    // per segment edge in PinyinDictionary; here we inject encoded-pinyin
    // preference + word-level Mio-HBT UserTwin + L0 ephemeral entity rescue
    // directly into the lattice so multi-word sentences rescue homophones too.
    if (ime_ && pinyinData && !word.empty() &&
        ime_->adaptiveCandidateLearning() &&
        !pinyinData->encodedPinyin_.empty()) {
        const float nodeBoost = ime_->personalProfile().scoreNodeLatticeBoost(
            pinyinData->encodedPinyin_, word);
        pinyinData->latticePersonalBoost_ = nodeBoost;
        cost += nodeBoost;
    }

#endif
    return new PinyinLatticeNode(word, idx, std::move(path), state, cost,
                                 std::move(pinyinData));
}
#ifdef MIO_ENABLE_SMART_LEARNING

bool PinyinDecoder::isExactNode(const LatticeNode *node) const {
    return !static_cast<const PinyinLatticeNode *>(node)->anyCorrectionOnPath();
}

bool PinyinDecoder::hasTransitionBonus() const {
    return ime_ && ime_->adaptiveCandidateLearning() &&
           ime_->personalProfile().hasEncodedContextualPrefs();
}

float PinyinDecoder::transitionBonus(const LatticeNode *prev,
                                     const LatticeNode *cur) const {
    if (!ime_ || !prev || !cur || !cur->to() || cur->word().empty() ||
        !ime_->adaptiveCandidateLearning()) {
        return 0.0F;
    }
    const auto &pyCur = cur->as<PinyinLatticeNode>();
    if (pyCur.encodedPinyin().empty()) {
        return 0.0F;
    }
    const auto &profile = ime_->personalProfile();
    const std::string_view prevWord =
        prev->word().empty() ? profile.batchLeadingPrevWord() : prev->word();
    if (prevWord.empty()) {
        return 0.0F;
    }
    return profile.scoreNodeContextualEncoded(prevWord, pyCur.encodedPinyin(),
                                              cur->word());
}
#endif
} // namespace libime
