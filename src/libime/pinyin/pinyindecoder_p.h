/*
 * SPDX-FileCopyrightText: 2017-2017 CSSlayer <wengxt@gmail.com>
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#ifndef _FCITX_LIBIME_PINYIN_PINYINDECODER_P_H_
#define _FCITX_LIBIME_PINYIN_PINYINDECODER_P_H_

#ifdef MIO_ENABLE_SMART_LEARNING
#include <array>
#include <cstdint>
#endif
#include <string>
#include <string_view>
#include <libime/core/historybigram.h>
#include <libime/core/languagemodel.h>
#include <libime/core/lattice.h>
#ifdef MIO_ENABLE_SMART_LEARNING
#include <libime/pinyin/pinyinpersonalprofile.h>
#endif

namespace libime {

class PinyinLatticeNodePrivate : public LatticeNodeData {
public:
#ifdef MIO_ENABLE_SMART_LEARNING
    PinyinLatticeNodePrivate(std::string_view encodedPinyin, bool isCorrection,
                             bool = false, float corrCost = 0.0F,
                             std::array<PinyinCorrectionOp, 2> ops = {},
                             uint8_t opCount = 0, bool isSoftPhonology = false)
        : encodedPinyin_(encodedPinyin), isCorrection_(isCorrection),
          isSoftPhonology_(isSoftPhonology), corrCost_(corrCost), ops_(ops),
          opCount_(opCount) {}
#else
    PinyinLatticeNodePrivate(std::string_view encodedPinyin, bool isCorrection)
        : encodedPinyin_(encodedPinyin), isCorrection_(isCorrection) {}
#endif

    std::string encodedPinyin_;
    bool isCorrection_ = false;
#ifdef MIO_ENABLE_SMART_LEARNING
    bool isSoftPhonology_ = false;
    float corrCost_ = 0.0F;
    float latticePersonalBoost_ = 0.0F;
    std::array<PinyinCorrectionOp, 2> ops_{};
    uint8_t opCount_ = 0;
#endif
};

class PinyinWordNode : public WordNode {
public:
    PinyinWordNode(const HistoryBigram::WordWithCodeView &word, WordIndex idx)
        : WordNode(word.first, idx), encodedPinyin_(word.second) {}
    const std::string &encodedPinyin() const { return encodedPinyin_; }

private:
    std::string encodedPinyin_;
};

} // namespace libime

#endif // _FCITX_LIBIME_PINYIN_PINYINDECODER_P_H_
