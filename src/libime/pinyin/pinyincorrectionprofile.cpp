/*
 * SPDX-FileCopyrightText: 2024-2024 CSSlayer <wengxt@gmail.com>
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#include "pinyincorrectionprofile.h"
#ifdef MIO_ENABLE_SMART_LEARNING
#include <algorithm>
#include <array>
#include <cmath>
#endif
#include <cstddef>
#ifdef MIO_ENABLE_SMART_LEARNING
#include <cstdint>
#endif
#include <memory>
#include <string>
#ifdef MIO_ENABLE_SMART_LEARNING
#include <string_view>
#endif
#include <unordered_map>
#ifdef MIO_ENABLE_SMART_LEARNING
#include <unordered_set>
#endif
#include <utility>
#include <vector>
#include <fcitx-utils/macros.h>
#include "pinyindata.h"
#include "pinyinencoder.h"
#ifdef MIO_ENABLE_SMART_LEARNING
#include "pinyintap.h"
#endif

namespace libime {

namespace {

#ifdef MIO_ENABLE_SMART_LEARNING
struct TransparentStringHash {
    using is_transparent = void;
    size_t operator()(std::string_view sv) const noexcept {
        return std::hash<std::string_view>{}(sv);
    }
    size_t operator()(const std::string &s) const noexcept {
        return std::hash<std::string_view>{}(s);
    }
};

struct TransparentStringEqual {
    using is_transparent = void;
    bool operator()(std::string_view a, std::string_view b) const noexcept {
        return a == b;
    }
};

enum class NeighborTier { Close, Far };

using WeightedNeighborMap =
    std::unordered_map<char, std::vector<std::pair<char, NeighborTier>>>;

WeightedNeighborMap smartQwertyNeighbors() {
    WeightedNeighborMap result;
    for (char c1 = 'a'; c1 <= 'z'; ++c1) {
        auto p1 = canonicalQwertyPos(c1);
        if (!p1) {
            continue;
        }
        for (char c2 = 'a'; c2 <= 'z'; ++c2) {
            if (c1 == c2) {
                continue;
            }
            auto p2 = canonicalQwertyPos(c2);
            if (!p2) {
                continue;
            }
            const float dx = p1->x - p2->x;
            const float dy = p1->y - p2->y;
            if (std::abs(dy) > 1.01F) {
                continue;
            }
            const float dist = std::sqrt(dx * dx + dy * dy);
            if (dist <= 1.15F) {
                result[c1].emplace_back(c2, NeighborTier::Close);
            } else if (dist <= 1.50F) {
                result[c1].emplace_back(c2, NeighborTier::Far);
            }
        }
    }
    return result;
}

#else
/*
 * Helper function to create mapping based on keyboard rows.
 * Function assume that the key can only be corrected to the key adjcent to it.
 */
#endif
std::unordered_map<char, std::vector<char>>
mappingFromRows(const std::vector<std::string> &rows) {
    std::unordered_map<char, std::vector<char>> result;
    for (const auto &row : rows) {
        for (size_t i = 0; i < row.size(); i++) {
            std::vector<char> items;
            if (i > 0) {
                items.push_back(row[i - 1]);
            }
            if (i + 1 < row.size()) {
                items.push_back(row[i + 1]);
            }
            result[row[i]] = std::move(items);
        }
    }
    return result;
}

std::unordered_map<char, std::vector<char>>
getProfileMapping(BuiltinPinyinCorrectionProfile profile) {
    switch (profile) {
    case BuiltinPinyinCorrectionProfile::Qwerty:
        return mappingFromRows({"qwertyuiop", "asdfghjkl", "zxcvbnm"});
#ifdef MIO_ENABLE_SMART_LEARNING
    case BuiltinPinyinCorrectionProfile::SmartQwerty:
        break;
#endif
    }
#ifndef MIO_ENABLE_SMART_LEARNING

#endif
    return {};
}
#ifdef MIO_ENABLE_SMART_LEARNING

#endif
} // namespace

class PinyinCorrectionProfilePrivate {
public:
#ifdef MIO_ENABLE_SMART_LEARNING
    bool isSmart_ = false;
#endif
    PinyinMap pinyinMap_;
    std::unordered_map<char, std::vector<char>> correctionMap_;
#ifdef MIO_ENABLE_SMART_LEARNING
    std::unordered_set<std::string, TransparentStringHash,
                       TransparentStringEqual>
        validExactPinyins_;
    std::unordered_map<std::string, std::vector<SmartSyllableEntry>,
                       TransparentStringHash, TransparentStringEqual>
        smartTypoMap_;
    std::array<uint32_t, 26> closeNeighborMask_{};
    std::array<uint32_t, 26> allNeighborMask_{};

    void markNeighbor(char a, char b, bool close) {
        if (a < 'a' || a > 'z' || b < 'a' || b > 'z') {
            return;
        }
        const uint32_t bit = 1U << static_cast<uint32_t>(b - 'a');
        allNeighborMask_[static_cast<size_t>(a - 'a')] |= bit;
        if (close) {
            closeNeighborMask_[static_cast<size_t>(a - 'a')] |= bit;
        }
    }
#endif
};

#ifdef MIO_ENABLE_SMART_LEARNING
namespace {
void populateExactSet(
    std::unordered_set<std::string, TransparentStringHash,
                       TransparentStringEqual> &exactSet) {
    const auto &base = getPinyinMapV2();
    exactSet.reserve(512);
    for (const auto &item : base) {
        if (item.flags() == PinyinFuzzyFlag::None ||
            item.flags() == PinyinFuzzyFlag::VE_UE) {
            exactSet.insert(item.pinyin());
        }
    }
}
} // namespace

#endif
PinyinCorrectionProfile::PinyinCorrectionProfile(
    BuiltinPinyinCorrectionProfile profile)
#ifdef MIO_ENABLE_SMART_LEARNING
    : d_ptr(std::make_unique<PinyinCorrectionProfilePrivate>()) {
    FCITX_D();
    populateExactSet(d->validExactPinyins_);
    if (profile == BuiltinPinyinCorrectionProfile::Qwerty) {
        auto mapping = getProfileMapping(profile);
        d->correctionMap_ = mapping;
        for (const auto &[chr, neighbors] : mapping) {
            for (char sub : neighbors) {
                d->markNeighbor(chr, sub, true);
            }
        }
        d->pinyinMap_ = getPinyinMapV2();
        if (mapping.empty()) {
            return;
        }
        std::vector<PinyinEntry> newEntries;
        for (const auto &item : d->pinyinMap_) {
            for (size_t i = 0; i < item.pinyin().size(); i++) {
                auto chr = item.pinyin()[i];
                auto swap = mapping.find(chr);
                if (swap == mapping.end() || swap->second.empty()) {
                    continue;
                }
                auto newEntry = item.pinyin();
                for (auto sub : swap->second) {
                    newEntry[i] = sub;
                    newEntries.emplace_back(
                        newEntry.data(), item.initial(), item.final(),
                        item.flags() | PinyinFuzzyFlag::Correction);
                    newEntry[i] = chr;
                }
            }
        }
        for (const auto &newEntry : newEntries) {
            d->pinyinMap_.insert(newEntry);
        }
        return;
    }

    // Keep standard PinyinMap compact (~410 exact syllables + standard fuzzy).
    // SmartQwerty no longer pre-expands an 8K static typo map: all dynamic
    // spatial/timing/phonetic hypotheses are generated on-demand by the
    // L1-resident PinyinSyllableTrie FST in pinyinsyllablefst.cpp.
    d->pinyinMap_ = getPinyinMapV2();
    if (profile != BuiltinPinyinCorrectionProfile::SmartQwerty) {
        return;
    }

    d->isSmart_ = true;
    auto weighted = smartQwertyNeighbors();
    for (const auto &[chr, neighbors] : weighted) {
        auto &vec = d->correctionMap_[chr];
        for (const auto &[sub, tier] : neighbors) {
            vec.push_back(sub);
            d->markNeighbor(chr, sub, tier == NeighborTier::Close);
        }
    }
}
#else
    : PinyinCorrectionProfile(getProfileMapping(profile)) {}
#endif

PinyinCorrectionProfile::PinyinCorrectionProfile(
    const std::unordered_map<char, std::vector<char>> &mapping)
    : d_ptr(std::make_unique<PinyinCorrectionProfilePrivate>()) {
    FCITX_D();
#ifdef MIO_ENABLE_SMART_LEARNING
    populateExactSet(d->validExactPinyins_);
#endif
    d->correctionMap_ = mapping;
#ifdef MIO_ENABLE_SMART_LEARNING
    for (const auto &[chr, neighbors] : mapping) {
        for (char sub : neighbors) {
            d->markNeighbor(chr, sub, true);
        }
    }
#else
    // Fill with the original pinyin map.
#endif
    d->pinyinMap_ = getPinyinMapV2();
    if (mapping.empty()) {
        return;
    }
#ifndef MIO_ENABLE_SMART_LEARNING
    // Re-map all entry with the correction mapping.
#endif
    std::vector<PinyinEntry> newEntries;
    for (const auto &item : d->pinyinMap_) {
        for (size_t i = 0; i < item.pinyin().size(); i++) {
            auto chr = item.pinyin()[i];
            auto swap = mapping.find(chr);
            if (swap == mapping.end() || swap->second.empty()) {
                continue;
            }
            auto newEntry = item.pinyin();
            for (auto sub : swap->second) {
                newEntry[i] = sub;
                newEntries.push_back(
                    PinyinEntry(newEntry.data(), item.initial(), item.final(),
                                item.flags() | PinyinFuzzyFlag::Correction));
                newEntry[i] = chr;
            }
        }
    }
    for (const auto &newEntry : newEntries) {
        d->pinyinMap_.insert(newEntry);
    }
}

PinyinCorrectionProfile::~PinyinCorrectionProfile() = default;

const PinyinMap &PinyinCorrectionProfile::pinyinMap() const {
    FCITX_D();
    return d->pinyinMap_;
}

const std::unordered_map<char, std::vector<char>> &
PinyinCorrectionProfile::correctionMap() const {
    FCITX_D();
    return d->correctionMap_;
}
#ifdef MIO_ENABLE_SMART_LEARNING

std::span<const SmartSyllableEntry>
PinyinCorrectionProfile::smartTypoEntries(std::string_view pinyin) const {
    FCITX_D();
    if (!d->isSmart_ || pinyin.empty() || pinyin.size() > 7) {
        return {};
    }
    auto it = d->smartTypoMap_.find(pinyin);
    if (it == d->smartTypoMap_.end()) {
        return {};
    }
    return it->second;
}

bool PinyinCorrectionProfile::hasSmartTypo(std::string_view pinyin,
                                           PinyinFuzzyFlags flags) const {
    const auto entries = smartTypoEntries(pinyin);
    for (const auto &e : entries) {
        if (flags.test(e.flags)) {
            return true;
        }
    }
    return false;
}

bool PinyinCorrectionProfile::isValidExactSyllable(
    std::string_view pinyin) const {
    FCITX_D();
    return d->validExactPinyins_.contains(pinyin);
}

bool PinyinCorrectionProfile::isCloseNeighbor(char a, char b) const {
    FCITX_D();
    if (a < 'a' || a > 'z' || b < 'a' || b > 'z') {
        return false;
    }
    return (d->closeNeighborMask_[static_cast<size_t>(a - 'a')] &
            (1U << static_cast<uint32_t>(b - 'a'))) != 0;
}

bool PinyinCorrectionProfile::isNeighbor(char a, char b) const {
    FCITX_D();
    if (a < 'a' || a > 'z' || b < 'a' || b > 'z') {
        return false;
    }
    return (d->allNeighborMask_[static_cast<size_t>(a - 'a')] &
            (1U << static_cast<uint32_t>(b - 'a'))) != 0;
}

bool PinyinCorrectionProfile::isSmart() const {
    FCITX_D();
    return d->isSmart_;
}

#endif
} // namespace libime
