/*
 * SPDX-FileCopyrightText: 2023-2023 CSSlayer <wengxt@gmail.com>
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#ifndef _FCITX_LIBIME_PINYIN_PREDICTION_H_
#define _FCITX_LIBIME_PINYIN_PREDICTION_H_

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#ifdef MIO_ENABLE_SMART_LEARNING
#include <span>
#include <tuple>
#endif
#include <utility>
#include <vector>
#include <fcitx-utils/macros.h>
#include <libime/core/languagemodel.h>
#include <libime/core/prediction.h>
#include <libime/pinyin/libimepinyin_export.h>
#include <libime/pinyin/pinyindictionary.h>
#ifdef MIO_ENABLE_SMART_LEARNING
#include <libime/pinyin/pinyinhabits.h>
#endif
#include "libime/core/historybigram.h"

namespace libime {

#ifdef MIO_ENABLE_SMART_LEARNING
class PinyinPersonalProfile;
#endif
class PinyinPredictionPrivate;

enum class PinyinPredictionSource { Model, Dictionary };

/**
 * This is a prediction class that allows to predict against both model and
 * pinyin dictionary.
 */
class LIBIMEPINYIN_EXPORT PinyinPrediction : public Prediction {
public:
    PinyinPrediction();
    virtual ~PinyinPrediction();

    /**
     * Set the pinyin dictionary used for prediction.
     */
    void setPinyinDictionary(const PinyinDictionary *dict);

#ifdef MIO_ENABLE_SMART_LEARNING
    /**
     * Optionally attach personal profile (Mio-HBT UserTwin + L0 ephemeral
     * entities) so next-word predictions benefit from Persona + 24-dim Topic
     * + HPYP reranking.
     */
    void setPersonalProfile(const PinyinPersonalProfile *profile);

    using Candidates = std::vector<std::pair<std::string, PinyinPredictionSource>>;
    using ScoredCandidates =
        std::vector<std::tuple<std::string, float, PinyinPredictionSource>>;
    /// Offer one optional multi-word candidate without displacing the top three.
    static bool blendContinuation(ScoredCandidates &candidates, std::string tail,
                                  size_t limit);
    static void blendHabitsScored(ScoredCandidates &candidates,
                                  PinyinHabitMemory::Exposure &exposure,
                                  size_t limit, bool livingActive = false);
    static bool isEchoCandidate(std::span<const std::string> sentence,
                                std::string_view candidate,
                                bool isDictSuffix = false);
    static bool isLegalReduplication(std::string_view prev,
                                     std::string_view candidate,
                                     std::string_view prev2 = {});
    static bool isInvalidTarget(std::string_view candidate);

    /**
     * Predict from model and pinyin dictionary, preserving calibrated log10
     * scores alongside prediction source metadata.
     */
    ScoredCandidates
    predictWithScore(const State &state,
                     const std::vector<std::string> &sentence,
                     std::string_view lastEncodedPinyin, size_t maxSize = 0);

    ScoredCandidates
    predictWithScore(
        const State &state,
        const std::vector<libime::HistoryBigram::WordWithCode> &sentence,
        size_t maxSize = 0);

#endif
    /**
     * Predict from model and pinyin dictionary for the last sentnce being type.
     */
    std::vector<std::pair<std::string, PinyinPredictionSource>>
    predict(const State &state, const std::vector<std::string> &sentence,
            std::string_view lastEncodedPinyin, size_t maxSize = 0);

    /**
     * Predict from model and pinyin dictionary for the last sentnce being type.
     *
     * @since 1.1.14
     */
    std::vector<std::pair<std::string, PinyinPredictionSource>>
    predict(const State &state,
            const std::vector<libime::HistoryBigram::WordWithCode> &sentence,
            size_t maxSize = 0);

    /**
     * Same as the Prediction::predict with the same signature.
     */
    std::vector<std::string>
    predict(const std::vector<std::string> &sentence = {}, size_t maxSize = 0);

private:
    std::unique_ptr<PinyinPredictionPrivate> d_ptr;
    FCITX_DECLARE_PRIVATE(PinyinPrediction);
};

} // namespace libime

#endif // _LIBIM_LIBIME_CORE_PREDICTION_H_
