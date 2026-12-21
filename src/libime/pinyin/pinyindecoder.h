/*
 * SPDX-FileCopyrightText: 2017-2017 CSSlayer <wengxt@gmail.com>
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#ifndef _FCITX_LIBIME_PINYIN_PINYINDECODER_H_
#define _FCITX_LIBIME_PINYIN_PINYINDECODER_H_

#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <libime/core/decoder.h>
#include <libime/core/languagemodel.h>
#include <libime/core/lattice.h>
#include <libime/core/segmentgraph.h>
#include <libime/pinyin/libimepinyin_export.h>
#include <libime/pinyin/pinyindictionary.h>
#include <libime/pinyin/pinyinpersonalprofile.h>
#include <libime/pinyin/pinyintap.h>

namespace libime {

class PinyinIME;
class PinyinLatticeNodePrivate;

class LIBIMEPINYIN_EXPORT PinyinLatticeNode : public LatticeNode {
public:
    PinyinLatticeNode(std::string_view word, WordIndex idx,
                      SegmentGraphPath path, const State &state, float cost,
                      std::unique_ptr<PinyinLatticeNodePrivate> data);
    virtual ~PinyinLatticeNode();

    const std::string &encodedPinyin() const;
    bool isCorrection() const;
    bool isSoftPhonology() const;
    bool anyCorrectionOnPath() const;
    float corrCost() const;
    float latticePersonalBoost() const;
    std::span<const PinyinCorrectionOp> correctionOps() const;

private:
    std::unique_ptr<PinyinLatticeNodePrivate> d_ptr;
};

class LIBIMEPINYIN_EXPORT PinyinDecoder : public Decoder {
public:
    PinyinDecoder(const PinyinDictionary *dict, const LanguageModelBase *model)
        : Decoder(dict, model) {}

    void setIME(const PinyinIME *ime) { ime_ = ime; }

protected:
    LatticeNode *createLatticeNodeImpl(const SegmentGraphBase &graph,
                                       const LanguageModelBase *model,
                                       std::string_view word, WordIndex idx,
                                       SegmentGraphPath path,
                                       const State &state, float cost,
                                       std::unique_ptr<LatticeNodeData> data,
                                       bool onlyPath) const override;

    bool isExactNode(const LatticeNode *node) const override;
    bool hasTransitionBonus() const override;
    float transitionBonus(const LatticeNode *prev,
                          const LatticeNode *cur) const override;

private:
    const PinyinIME *ime_ = nullptr;
};
} // namespace libime

#endif // _FCITX_LIBIME_PINYIN_PINYINDECODER_H_
