/*
 * SPDX-FileCopyrightText: 2026 Chimioo
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#ifndef _FCITX_LIBIME_PINYIN_PINYINTAP_H_
#define _FCITX_LIBIME_PINYIN_PINYINTAP_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <libime/pinyin/libimepinyin_export.h>

namespace libime {

struct LIBIMEPINYIN_EXPORT CanonicalKeyPos {
    float x = 0.0F;
    float y = 0.0F;
};

/// Canonical mobile QWERTY key-unit coordinates matching 10 / 9(+0.5) / 7(+1.5)
/// layout so normalized touch coordinates stay invariant across screen sizes,
/// aspect ratios, and floating keyboards.
inline std::optional<CanonicalKeyPos> canonicalQwertyPos(char c) {
    if (c >= 'A' && c <= 'Z') {
        c = static_cast<char>(c - 'A' + 'a');
    }
    if (c < 'a' || c > 'z') {
        return std::nullopt;
    }
    static constexpr std::array<CanonicalKeyPos, 26> kPos = []() {
        std::array<CanonicalKeyPos, 26> table{};
        const char *row0 = "qwertyuiop";
        const char *row1 = "asdfghjkl";
        const char *row2 = "zxcvbnm";
        for (int i = 0; row0[i] != '\0'; ++i) {
            table[static_cast<size_t>(row0[i] - 'a')] = {
                static_cast<float>(i), 0.0F};
        }
        for (int i = 0; row1[i] != '\0'; ++i) {
            table[static_cast<size_t>(row1[i] - 'a')] = {
                static_cast<float>(i) + 0.5F, 1.0F};
        }
        for (int i = 0; row2[i] != '\0'; ++i) {
            table[static_cast<size_t>(row2[i] - 'a')] = {
                static_cast<float>(i) + 1.5F, 2.0F};
        }
        return table;
    }();
    return kPos[static_cast<size_t>(c - 'a')];
}

struct LIBIMEPINYIN_EXPORT PinyinTapCandidate {
    char ch = '\0';
    float deltaCost = 0.0F;
};

struct LIBIMEPINYIN_EXPORT PinyinTapHint {
    static constexpr size_t MaxCandidates = 4;

    std::array<PinyinTapCandidate, MaxCandidates> candidates{};
    uint8_t candidateCount = 0;
    float dtMs = 200.0F;
    bool overlapWithPrev = false;
    float relDx = 0.0F;
    float relDy = 0.0F;
    bool hasSpatial = false;
    // Normalized touch-down position in canonical QWERTY key units.
    float normX = 0.0F;
    float normY = 0.0F;
    bool hasNormPos = false;
    // Physical accidental-touch / graze signals from MotionEvent.
    float dwellMs = 80.0F;
    float touchSize = 0.0F;
    float moveDist = 0.0F;
    bool hasPhysical = false;

    /// Returns accidental-touch / graze confidence in [0.0, 1.0] combining
    /// brief press duration, multi-thumb overlap, edge-key proximity, touch
    /// contact area, and lift-off drag. Returns 0.0 for normal intentional taps.
    float accidentalGrazeScore(char primaryCh) const {
        const char lc = (primaryCh >= 'A' && primaryCh <= 'Z')
                            ? static_cast<char>(primaryCh - 'A' + 'a')
                            : primaryCh;
        const bool isEdgeKey =
            (lc == 'q' || lc == 'a' || lc == 'z' || lc == 'p' || lc == 'l' ||
             lc == 'm');
        float score = 0.0F;
        if (overlapWithPrev && dtMs < 75.0F) {
            score += 0.45F;
        } else if (overlapWithPrev || dtMs < 95.0F) {
            score += 0.22F;
        }
        if (hasPhysical) {
            if (dwellMs > 0.0F && dwellMs < 28.0F) {
                score += 0.45F;
            } else if (dwellMs > 0.0F && dwellMs < 42.0F) {
                score += 0.20F;
            }
            if (touchSize > 0.16F) {
                score += 0.25F;
            }
            if (moveDist > 0.45F) {
                score += 0.20F;
            }
            if (isEdgeKey && (score > 0.15F || std::abs(relDx) > 0.35F)) {
                score += 0.20F;
            }
        } else if (isEdgeKey && (overlapWithPrev || dtMs < 85.0F)) {
            score += 0.18F;
        }
        return score > 1.0F ? 1.0F : score;
    }

    std::optional<float> deltaCostFor(char c) const {
        if (!hasSpatial) {
            return std::nullopt;
        }
        const char lower =
            (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
        for (uint8_t i = 0; i < candidateCount && i < MaxCandidates; ++i) {
            if (candidates[i].ch == lower) {
                return candidates[i].deltaCost;
            }
        }
        return std::nullopt;
    }

    /// True if tap has spatial data and landed confidently near the primary
    /// key center (no alternate key within `borderThreshold`).
    bool isDeadCenter(char primaryCh, float borderThreshold = 1.15F) const {
        if (!hasSpatial) {
            return false;
        }
        const char lower = (primaryCh >= 'A' && primaryCh <= 'Z')
                               ? static_cast<char>(primaryCh - 'A' + 'a')
                               : primaryCh;
        for (uint8_t i = 0; i < candidateCount && i < MaxCandidates; ++i) {
            if (candidates[i].ch != lower &&
                candidates[i].deltaCost < borderThreshold) {
                return false;
            }
        }
        return true;
    }

    /// Quantized spatial signature for cache-friendly Trie node reuse without
    /// bypassing LRU caches. Distinguishes normalized touch position, timing
    /// regimes (<100 / <120 / <300 / >=300ms), and physical graze state.
    uint16_t spatialCacheTag(char primaryCh) const {
        if (!hasSpatial && !hasNormPos && !overlapWithPrev && dtMs >= 130.0F &&
            dtMs <= 300.0F && !hasPhysical) {
            return 0;
        }
        const char lower = (primaryCh >= 'A' && primaryCh <= 'Z')
                               ? static_cast<char>(primaryCh - 'A' + 'a')
                               : primaryCh;
        uint16_t tag = 1;
        // 2-bit timing bucket: 0=normal(120..300), 1=fast(<100 or overlap),
        // 2=brisk(100..120), 3=slow(>300)
        uint16_t dtBucket = 0;
        if (overlapWithPrev || dtMs < 100.0F) {
            dtBucket = 1;
        } else if (dtMs < 120.0F) {
            dtBucket = 2;
        } else if (dtMs > 300.0F) {
            dtBucket = 3;
        }
        tag |= static_cast<uint16_t>(dtBucket << 14);
        if (hasPhysical &&
            ((dwellMs > 0.0F && dwellMs < 42.0F) || touchSize > 0.16F ||
             moveDist > 0.45F)) {
            tag |= 0x2000U;
        }
        if (hasNormPos) {
            // Prefer continuous normalized touch offset so adapted 2D Gaussians
            // never collide across distinct aiming offsets on the same key.
            auto pos = canonicalQwertyPos(lower);
            const float dx = pos ? (normX - pos->x) : 0.0F;
            const float dy = pos ? (normY - pos->y) : 0.0F;
            const uint16_t qx = static_cast<uint16_t>(
                std::clamp(static_cast<int>(std::lround((dx + 1.0F) * 15.0F)),
                           0, 31));
            const uint16_t qy = static_cast<uint16_t>(
                std::clamp(static_cast<int>(std::lround((dy + 1.0F) * 15.0F)),
                           0, 31));
            tag |= static_cast<uint16_t>(0x1000U | (qx << 6) | (qy << 1));
        } else if (hasSpatial) {
            char altCh = 0;
            float altDelta = 9.9F;
            for (uint8_t i = 0; i < candidateCount && i < MaxCandidates; ++i) {
                if (candidates[i].ch != lower &&
                    candidates[i].deltaCost < altDelta) {
                    altCh = candidates[i].ch;
                    altDelta = candidates[i].deltaCost;
                }
            }
            if (altCh >= 'a' && altCh <= 'z' && altDelta < 1.8F) {
                const uint16_t bucket = static_cast<uint16_t>(
                    std::min(7, static_cast<int>(altDelta * 4.0F)));
                tag |= static_cast<uint16_t>(
                    (static_cast<uint16_t>(altCh - 'a' + 1) << 4) |
                    (bucket & 0x7U));
            }
        }
        return tag;
    }
};

} // namespace libime

#endif // _FCITX_LIBIME_PINYIN_PINYINTAP_H_
