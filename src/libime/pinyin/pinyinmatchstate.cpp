/*
 * SPDX-FileCopyrightText: 2017-2017 CSSlayer <wengxt@gmail.com>
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include "libime/pinyin/pinyinmatchstate.h"
#include <cstddef>
#include <memory>
#include <unordered_set>
#include <fcitx-utils/macros.h>
#include "libime/pinyin/pinyinencoder.h"
#include "pinyincontext.h"
#include "pinyinime.h"
#include "pinyinmatchstate_p.h"

namespace libime {

PinyinMatchState::PinyinMatchState(PinyinContext *context)
    : d_ptr(std::make_unique<PinyinMatchStatePrivate>(context)) {}
PinyinMatchState::~PinyinMatchState() {}

void PinyinMatchState::clear() {
    FCITX_D();
    d->matchedPaths_.clear();
    d->nodeCacheMap_.clear();
    d->matchCacheMap_.clear();
#ifdef MIO_ENABLE_SMART_LEARNING
    d->phoneticArcs_.clear();
}

void PinyinMatchState::clearPaths() {
    FCITX_D();
    d->matchedPaths_.clear();
    d->phoneticArcs_.clear();
#endif
}

void PinyinMatchState::discardNode(
    const std::unordered_set<const SegmentGraphNode *> &nodes) {
    FCITX_D();
    for (const auto *node : nodes) {
        d->matchedPaths_.erase(node);
    }
    for (auto &p : d->matchedPaths_) {
        auto &l = p.second;
        auto iter = l.begin();
        while (iter != l.end()) {
            if (nodes.contains(iter->path_.front())) {
                iter = l.erase(iter);
            } else {
                iter++;
            }
        }
    }
}

PinyinFuzzyFlags PinyinMatchState::fuzzyFlags() const {
    FCITX_D();
    return d->context_->ime()->fuzzyFlags();
}

std::shared_ptr<const ShuangpinProfile>
PinyinMatchState::shuangpinProfile() const {
    FCITX_D();
    if (d->context_->useShuangpin()) {
        return d->context_->ime()->shuangpinProfile();
    }
    return {};
}

std::shared_ptr<const PinyinCorrectionProfile>
PinyinMatchState::correctionProfile() const {
    FCITX_D();
#ifdef MIO_ENABLE_SMART_LEARNING
    if (d->context_->ime()->fuzzyFlags().testAny(PinyinFuzzyFlags{
            PinyinFuzzyFlag::Correction,
            PinyinFuzzyFlag::SmartCorrection,
            PinyinFuzzyFlag::SmartCorrectionFar,
            PinyinFuzzyFlag::SmartCorrectionAmbiguous,
            PinyinFuzzyFlag::SmartCorrectionSwap,
            PinyinFuzzyFlag::SmartCorrectionInsert,
            PinyinFuzzyFlag::SmartCorrectionOmit,
            PinyinFuzzyFlag::SmartCorrectionOmitInitialAmbiguous})) {
#else
    if (d->context_->ime()->fuzzyFlags().test(PinyinFuzzyFlag::Correction)) {
#endif
        return d->context_->ime()->correctionProfile();
    }
    return {};
}

size_t PinyinMatchState::partialLongWordLimit() const {
    FCITX_D();
    return d->context_->ime()->partialLongWordLimit();
}

#ifdef MIO_ENABLE_SMART_LEARNING
std::span<const PinyinTapHint> PinyinMatchState::tapHints() const {
    FCITX_D();
    return d->context_->activeTapHints();
}

const PinyinPersonalProfile *PinyinMatchState::personalProfile() const {
    FCITX_D();
    return &d->context_->ime()->personalProfile();
}

bool PinyinMatchState::adaptiveCorrectionLearning() const {
    FCITX_D();
    return d->context_->ime()->adaptiveCorrectionLearning();
}

void PinyinMatchState::setPhoneticArcs(PhoneticEdgeArcMap arcs) {
    FCITX_D();
    d->phoneticArcs_ = std::move(arcs);
}

void PinyinMatchState::clearPhoneticArcs() {
    FCITX_D();
    d->phoneticArcs_.clear();
}

const PhoneticEdgeArcMap &PinyinMatchState::phoneticArcs() const {
    FCITX_D();
    return d->phoneticArcs_;
}

#endif
void PinyinMatchState::discardDictionary(size_t idx) {
    FCITX_D();
    d->matchCacheMap_.erase(d->context_->ime()->dict()->trie(idx));
    d->nodeCacheMap_.erase(d->context_->ime()->dict()->trie(idx));
}
} // namespace libime
