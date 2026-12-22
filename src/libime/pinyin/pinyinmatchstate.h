/*
 * SPDX-FileCopyrightText: 2017-2017 CSSlayer <wengxt@gmail.com>
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#ifndef _FCITX_LIBIME_PINYIN_PINYINMATCHSTATE_H_
#define _FCITX_LIBIME_PINYIN_PINYINMATCHSTATE_H_

#include <cstddef>
#include <memory>
#ifdef MIO_ENABLE_SMART_LEARNING
#include <span>
#endif
#include <unordered_set>
#include <fcitx-utils/macros.h>
#include <libime/pinyin/libimepinyin_export.h>
#include <libime/pinyin/pinyinencoder.h>
#ifdef MIO_ENABLE_SMART_LEARNING
#include <libime/pinyin/pinyinsyllablefst.h>
#include <libime/pinyin/pinyintap.h>
#endif

namespace libime {

class PinyinMatchStatePrivate;
class SegmentGraphNode;
class ShuangpinProfile;
class PinyinContext;
#ifdef MIO_ENABLE_SMART_LEARNING
class PinyinPersonalProfile;
#endif

// Provides caching mechanism used by PinyinContext.
class LIBIMEPINYIN_EXPORT PinyinMatchState {
    friend class PinyinMatchContext;

public:
    PinyinMatchState(PinyinContext *context);
    ~PinyinMatchState();

    // Invalidate everything in the state.
    void clear();

#ifdef MIO_ENABLE_SMART_LEARNING
    // Invalidate graph-bound matched paths while preserving string-keyed
    // trie/match LRU caches across graph resets.
    void clearPaths();

#endif
    // Invalidate a set of node, usually caused by the change of user input.
    void discardNode(const std::unordered_set<const SegmentGraphNode *> &node);

    // Invalidate a whole dictionary, usually caused by the change to the
    // dictionary.
    void discardDictionary(size_t idx);

    PinyinFuzzyFlags fuzzyFlags() const;
    std::shared_ptr<const ShuangpinProfile> shuangpinProfile() const;
    std::shared_ptr<const PinyinCorrectionProfile> correctionProfile() const;
    size_t partialLongWordLimit() const;
#ifdef MIO_ENABLE_SMART_LEARNING
    std::span<const PinyinTapHint> tapHints() const;
    const PinyinPersonalProfile *personalProfile() const;
    bool adaptiveCorrectionLearning() const;

    void setPhoneticArcs(PhoneticEdgeArcMap arcs);
    void clearPhoneticArcs();
    const PhoneticEdgeArcMap &phoneticArcs() const;
#endif

private:
    std::unique_ptr<PinyinMatchStatePrivate> d_ptr;
    FCITX_DECLARE_PRIVATE(PinyinMatchState);
};
} // namespace libime

#endif // _FCITX_LIBIME_PINYIN_PINYINMATCHSTATE_H_
