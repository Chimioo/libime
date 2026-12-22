/*
 * SPDX-FileCopyrightText: 2017-2017 CSSlayer <wengxt@gmail.com>
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#ifndef _FCITX_LIBIME_PINYIN_PINYINDECODER_H_
#define _FCITX_LIBIME_PINYIN_PINYINDECODER_H_

#include <memory>
#ifdef MIO_ENABLE_SMART_LEARNING
#include <span>
#endif
#include <string>
#include <string_view>
#include <libime/core/decoder.h>
#include <libime/core/languagemodel.h>
#include <libime/core/lattice.h>
#include <libime/core/segmentgraph.h>
#include <libime/pinyin/libimepinyin_export.h>
#include <libime/pinyin/pinyindictionary.h>
#ifdef MIO_ENABLE_SMART_LEARNING
#include <libime/pinyin/pinyinpersonalprofile.h>
#include <libime/pinyin/pinyintap.h>
#endif

namespace libime {

#ifdef MIO_ENABLE_SMART_LEARNING
class PinyinIME;
#endif
class PinyinLatticeNodePrivate;

class LIBIMEPINYIN_EXPORT PinyinLatticeNode : public LatticeNode {
public:
    PinyinLatticeNode(std::string_view word, WordIndex idx,
                      SegmentGraphPath path, const State &state, float cost,
                      std::unique_ptr<PinyinLatticeNodePrivate> data);
    virtual ~PinyinLatticeNode();

    const std::string &encodedPinyin() const;
    bool isCorrection() const;
#ifdef MIO_ENABLE_SMART_LEARNING
    bool isSoftPhonology() const;
#endif
    bool anyCorrectionOnPath() const;
#ifdef MIO_ENABLE_SMART_LEARNING
    float corrCost() const;
    float latticePersonalBoost() const;
    std::span<const PinyinCorrectionOp> correctionOps() const;
#endif

private:
    std::unique_ptr<PinyinLatticeNodePrivate> d_ptr;
};

class LIBIMEPINYIN_EXPORT PinyinDecoder : public Decoder {
public:
    PinyinDecoder(const PinyinDictionary *dict, const LanguageModelBase *model)
        : Decoder(dict, model) {}

#ifdef MIO_ENABLE_SMART_LEARNING
    void setIME(const PinyinIME *ime) { ime_ = ime; }

#endif
protected:
    LatticeNode *createLatticeNodeImpl(const SegmentGraphBase &graph,
                                       const LanguageModelBase *model,
                                       std::string_view word, WordIndex idx,
                                       SegmentGraphPath path,
                                       const State &state, float cost,
                                       std::unique_ptr<LatticeNodeData> data,
                                       bool onlyPath) const override;
#ifdef MIO_ENABLE_SMART_LEARNING

    bool isExactNode(const LatticeNode *node) const override;
    bool hasTransitionBonus() const override;
    float transitionBonus(const LatticeNode *prev,
                          const LatticeNode *cur) const override;

private:
    const PinyinIME *ime_ = nullptr;
#endif
};
} // namespace libime

#endif // _FCITX_LIBIME_PINYIN_PINYINDECODER_H_
