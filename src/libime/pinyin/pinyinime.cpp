/*
 * SPDX-FileCopyrightText: 2017-2017 CSSlayer <wengxt@gmail.com>
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#include "pinyinime.h"
#ifdef MIO_ENABLE_SMART_LEARNING
#include <algorithm>
#endif
#include <cstddef>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <fcitx-utils/connectableobject.h>
#include <fcitx-utils/macros.h>
#include "libime/core/decoder.h"
#include "libime/core/lattice.h"
#include "libime/core/userlanguagemodel.h"
#include "libime/pinyin/pinyincorrectionprofile.h"
#include "libime/pinyin/pinyindecoder.h"
#include "libime/pinyin/pinyindecoder_p.h"
#include "libime/pinyin/pinyinencoder.h"

namespace libime {

class PinyinIMEPrivate : fcitx::QPtrHolder<PinyinIME> {
public:
    PinyinIMEPrivate(PinyinIME *q, std::unique_ptr<PinyinDictionary> dict,
                     std::unique_ptr<UserLanguageModel> model)
        : fcitx::QPtrHolder<PinyinIME>(q), dict_(std::move(dict)),
          model_(std::move(model)),
          decoder_(std::make_unique<PinyinDecoder>(dict_.get(), model_.get())) {
#ifdef MIO_ENABLE_SMART_LEARNING
        decoder_->setIME(q);
#endif
        model_->setCodeExtractor([](const WordNode *node) -> std::string {
            if (const auto *pinyinNode =
                    dynamic_cast<const PinyinLatticeNode *>(node)) {
                return pinyinNode->encodedPinyin();
            }
            if (const auto *wordNode =
                    dynamic_cast<const PinyinWordNode *>(node)) {
                return wordNode->encodedPinyin();
            }
            return "";
        });
    }

    FCITX_DEFINE_SIGNAL_PRIVATE(PinyinIME, optionChanged);

    PinyinFuzzyFlags flags_;
    std::unique_ptr<PinyinDictionary> dict_;
    std::unique_ptr<UserLanguageModel> model_;
    std::unique_ptr<PinyinDecoder> decoder_;
    std::shared_ptr<const ShuangpinProfile> spProfile_;
    std::shared_ptr<const PinyinCorrectionProfile> correctionProfile_;
    size_t nbest_ = 1;
    size_t beamSize_ = Decoder::beamSizeDefault;
    size_t frameSize_ = Decoder::frameSizeDefault;
    size_t partialLongWordLimit_ = 0;
    size_t wordCandidateLimit_ = 15;
    float maxDistance_ = std::numeric_limits<float>::max();
    float minPath_ = -std::numeric_limits<float>::max();
    PinyinPreeditMode preeditMode_ = PinyinPreeditMode::RawText;
#ifdef MIO_ENABLE_SMART_LEARNING
    bool adaptiveCorrectionLearning_ = true;
    bool adaptiveCandidateLearning_ = true;
    bool adaptiveBackspaceLearning_ = true;
    PinyinPersonalProfile personalProfile_;
#endif
};

PinyinIME::PinyinIME(std::unique_ptr<PinyinDictionary> dict,
                     std::unique_ptr<UserLanguageModel> model)
    : d_ptr(std::make_unique<PinyinIMEPrivate>(this, std::move(dict),
#ifdef MIO_ENABLE_SMART_LEARNING
                                               std::move(model))) {
    d_ptr->personalProfile_.bindHistory(d_ptr->model_->history());
}
#else
                                               std::move(model))) {}
#endif

PinyinIME::~PinyinIME() {}

PinyinFuzzyFlags PinyinIME::fuzzyFlags() const {
    FCITX_D();
    return d->flags_;
}

void PinyinIME::setFuzzyFlags(PinyinFuzzyFlags flags) {
    FCITX_D();
    d->flags_ = flags;
    emit<PinyinIME::optionChanged>();
}

PinyinDictionary *PinyinIME::dict() {
    FCITX_D();
    return d->dict_.get();
}

const PinyinDictionary *PinyinIME::dict() const {
    FCITX_D();
    return d->dict_.get();
}

const PinyinDecoder *PinyinIME::decoder() const {
    FCITX_D();
    return d->decoder_.get();
}

UserLanguageModel *PinyinIME::model() {
    FCITX_D();
    return d->model_.get();
}

const UserLanguageModel *PinyinIME::model() const {
    FCITX_D();
    return d->model_.get();
}

size_t PinyinIME::nbest() const {
    FCITX_D();
    return d->nbest_;
}

void PinyinIME::setNBest(size_t n) {
    FCITX_D();
    if (d->nbest_ != n) {
        d->nbest_ = n;
        emit<PinyinIME::optionChanged>();
    }
}

size_t PinyinIME::beamSize() const {
    FCITX_D();
    return d->beamSize_;
}

void PinyinIME::setBeamSize(size_t n) {
    FCITX_D();
    if (d->beamSize_ != n) {
        d->beamSize_ = n;
        emit<PinyinIME::optionChanged>();
    }
}

size_t PinyinIME::frameSize() const {
    FCITX_D();
    return d->frameSize_;
}

void PinyinIME::setFrameSize(size_t n) {
    FCITX_D();
    if (d->frameSize_ != n) {
        d->frameSize_ = n;
        emit<PinyinIME::optionChanged>();
    }
}

size_t PinyinIME::partialLongWordLimit() const {
    FCITX_D();
    return d->partialLongWordLimit_;
}

void PinyinIME::setPartialLongWordLimit(size_t n) {
    FCITX_D();
    if (d->partialLongWordLimit_ != n) {
        d->partialLongWordLimit_ = n;
        emit<PinyinIME::optionChanged>();
    }
}

size_t PinyinIME::wordCandidateLimit() const {
    FCITX_D();
    return d->wordCandidateLimit_;
}

void PinyinIME::setWordCandidateLimit(size_t n) {
    FCITX_D();
    if (d->wordCandidateLimit_ != n) {
        d->wordCandidateLimit_ = n;
        emit<PinyinIME::optionChanged>();
    }
}

void PinyinIME::setPreeditMode(PinyinPreeditMode mode) {
    FCITX_D();
    if (d->preeditMode_ != mode) {
        d->preeditMode_ = mode;
        emit<PinyinIME::optionChanged>();
    }
}

PinyinPreeditMode PinyinIME::preeditMode() const {
    FCITX_D();
    return d->preeditMode_;
}

void PinyinIME::setScoreFilter(float maxDistance, float minPath) {
    FCITX_D();
    if (d->maxDistance_ != maxDistance || d->minPath_ != minPath) {
        d->maxDistance_ = maxDistance;
        d->minPath_ = minPath;
        emit<PinyinIME::optionChanged>();
    }
}

float PinyinIME::maxDistance() const {
    FCITX_D();
    return d->maxDistance_;
}

float PinyinIME::minPath() const {
    FCITX_D();
    return d->minPath_;
}

void PinyinIME::setShuangpinProfile(
    std::shared_ptr<const ShuangpinProfile> profile) {
    FCITX_D();
    if (d->spProfile_ != profile) {
        d->spProfile_ = std::move(profile);
        emit<PinyinIME::optionChanged>();
    }
}

std::shared_ptr<const ShuangpinProfile> PinyinIME::shuangpinProfile() const {
    FCITX_D();
    return d->spProfile_;
}

void PinyinIME::setCorrectionProfile(
    std::shared_ptr<const PinyinCorrectionProfile> profile) {
    FCITX_D();
    if (d->correctionProfile_ != profile) {
        d->correctionProfile_ = std::move(profile);
        emit<PinyinIME::optionChanged>();
    }
}

std::shared_ptr<const PinyinCorrectionProfile>
PinyinIME::correctionProfile() const {
    FCITX_D();
    return d->correctionProfile_;
}

#ifdef MIO_ENABLE_SMART_LEARNING
void PinyinIME::setAdaptiveCorrectionLearning(bool enabled) {
    FCITX_D();
    if (d->adaptiveCorrectionLearning_ != enabled) {
        d->adaptiveCorrectionLearning_ = enabled;
        emit<PinyinIME::optionChanged>();
    }
}

bool PinyinIME::adaptiveCorrectionLearning() const {
    FCITX_D();
    return d->adaptiveCorrectionLearning_;
}

float PinyinIME::exactCorrectionMargin() const {
    constexpr float baseMargin = 1.45F;
    return adaptiveCorrectionLearning()
               ? std::clamp(baseMargin - personalProfile().corrToleranceBias() *
                                             0.75F,
                            0.50F, 2.20F)
               : baseMargin;
}

void PinyinIME::setAdaptiveCandidateLearning(bool enabled) {
    FCITX_D();
    d->personalProfile_.setCandidateLearningEnabled(enabled);
    if (d->adaptiveCandidateLearning_ != enabled) {
        d->adaptiveCandidateLearning_ = enabled;
        emit<PinyinIME::optionChanged>();
    }
}

bool PinyinIME::adaptiveCandidateLearning() const {
    FCITX_D();
    return d->adaptiveCandidateLearning_;
}

void PinyinIME::setAdaptiveBackspaceLearning(bool enabled) {
    FCITX_D();
    if (d->adaptiveBackspaceLearning_ != enabled) {
        d->adaptiveBackspaceLearning_ = enabled;
        emit<PinyinIME::optionChanged>();
    }
}

bool PinyinIME::adaptiveBackspaceLearning() const {
    FCITX_D();
    return d->adaptiveBackspaceLearning_;
}

PinyinPersonalProfile &PinyinIME::personalProfile() {
    FCITX_D();
    return d->personalProfile_;
}

const PinyinPersonalProfile &PinyinIME::personalProfile() const {
    FCITX_D();
    return d->personalProfile_;
}

bool PinyinIME::loadPersonalProfile(std::istream &in) {
    FCITX_D();
    return d->personalProfile_.load(in);
}

void PinyinIME::savePersonalProfile(std::ostream &out) const {
    FCITX_D();
    d->personalProfile_.save(out);
}

void PinyinIME::clearPersonalProfile() {
    FCITX_D();
    d->personalProfile_.clear();
}

void PinyinIME::forgetPersonalWord(std::string_view word) {
    FCITX_D();
    d->personalProfile_.forgetWord(word);
}

#endif
} // namespace libime
