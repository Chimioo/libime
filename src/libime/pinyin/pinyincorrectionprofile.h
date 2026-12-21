/*
 * SPDX-FileCopyrightText: 2024-2024 CSSlayer <wengxt@gmail.com>
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#ifndef _FCITX_LIBIME_PINYIN_PINYINCORRECTIONPROFILE_H_
#define _FCITX_LIBIME_PINYIN_PINYINCORRECTIONPROFILE_H_

#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <fcitx-utils/macros.h>
#include <libime/pinyin/libimepinyin_export.h>
#include <libime/pinyin/pinyindata.h>

namespace libime {

/**
 * Built-in pinyin profile mapping
 *
 * @since 1.1.7
 */
enum class BuiltinPinyinCorrectionProfile {
    /**
     * Pinyin correction based on qwerty keyboard
     */
    Qwerty,
    /**
     * Spatial-driven smart correction based on 2D QWERTY geometry with
     * compact ranked typo index and continuous touch-likelihood scoring.
     *
     * @since 1.1.18
     */
    SmartQwerty,
};

enum class SmartTypoKind : uint8_t {
    CloseSub = 1,
    Swap = 2,
    Double = 3,
    FarSub = 4,
    Omit = 5,
    OmitInitialAmbiguous = 6,
    Insert = 7,
};

struct LIBIMEPINYIN_EXPORT SmartSyllableEntry {
    PinyinInitial initial = PinyinInitial::Invalid;
    PinyinFinal final = PinyinFinal::Invalid;
    PinyinFuzzyFlags flags{PinyinFuzzyFlag::None};
    SmartTypoKind kind = SmartTypoKind::CloseSub;
    uint8_t rank = 0;
};

class PinyinCorrectionProfilePrivate;

/**
 * Class that holds updated Pinyin correction mapping based on correction
 * mapping.
 * @since 1.1.7
 */
class LIBIMEPINYIN_EXPORT PinyinCorrectionProfile {
public:
    /**
     * Construct the profile based on builtin layout.
     *
     * @param profile built-in profile
     */
    explicit PinyinCorrectionProfile(BuiltinPinyinCorrectionProfile profile);

    /**
     * Construct the profile based on customized mapping.
     *
     * E.g. w may be corrected to q,e, the mapping will contain {'w': ['q',
     * 'e']}.
     *
     * @param mapping pinyin character and the corresponding possible wrong key.
     */
    explicit PinyinCorrectionProfile(
        const std::unordered_map<char, std::vector<char>> &mapping);

    virtual ~PinyinCorrectionProfile();

    /**
     * Return the updated pinyin map.
     *
     * For SmartQwerty, this remains compact (standard PinyinMap) while typo
     * candidates live in the ranked, deduplicated smartTypoEntries() index.
     *
     * @see getPinyinMapV2
     */
    const PinyinMap &pinyinMap() const;

    /**
     * Return the correction mapping.
     *
     * E.g. w may be corrected to q,e, the mapping will contain {'w': ['q',
     * 'e']}.
     */
    const std::unordered_map<char, std::vector<char>> &correctionMap() const;

    /**
     * Return ranked, deduplicated smart typo syllable candidates for raw
     * segment `pinyin` (zero-allocation lookup). Empty for non-Smart profiles.
     */
    std::span<const SmartSyllableEntry>
    smartTypoEntries(std::string_view pinyin) const;

    /**
     * Fast check whether `pinyin` has at least one smart typo candidate allowed
     * by `flags`.
     */
    bool hasSmartTypo(std::string_view pinyin, PinyinFuzzyFlags flags) const;

    /**
     * Return whether pinyin is a valid standard complete syllable (ignoring
     * fuzzy/typo expansions).
     */
    bool isValidExactSyllable(std::string_view pinyin) const;

    /**
     * Return whether two lowercase ASCII keys are close 2D neighbors on this
     * profile's keyboard geometry.
     */
    bool isCloseNeighbor(char a, char b) const;

    /**
     * Return whether two lowercase ASCII keys are close or far 2D neighbors.
     */
    bool isNeighbor(char a, char b) const;

    /**
     * Return whether this profile uses SmartQwerty spatial-driven scoring.
     */
    bool isSmart() const;

private:
    FCITX_DECLARE_PRIVATE(PinyinCorrectionProfile);
    std::unique_ptr<PinyinCorrectionProfilePrivate> d_ptr;
};

} // namespace libime

#endif
