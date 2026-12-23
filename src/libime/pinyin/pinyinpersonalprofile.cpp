/*
 * SPDX-FileCopyrightText: 2026 Chimioo
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#include "pinyinpersonalprofile.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <iomanip>
#include <sstream>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "libime/core/historybigram.h"
#include "pinyinencoder.h"
#include "shuangpinprofile.h"

namespace libime {

namespace {

constexpr std::string_view kFileMagicV1 = "LIBIME_PERSONAL_V1";
constexpr std::string_view kFileMagicV2 = "LIBIME_PERSONAL_V2";
constexpr std::string_view kFileMagicV3 = "LIBIME_PERSONAL_V3";
constexpr std::string_view kFileMagicV4 = "LIBIME_PERSONAL_V4";
constexpr std::string_view kFileMagicV5 = "LIBIME_PERSONAL_V5";
constexpr std::string_view kFileMagicV6 = "LIBIME_PERSONAL_V6";
constexpr std::string_view kFileMagicV7 = "LIBIME_PERSONAL_V7";
constexpr std::string_view kFileMagicV8 = "LIBIME_PERSONAL_V8";

constexpr size_t kMaxMixedCaseWords = 512;
constexpr size_t kMaxKeyOps = 512;
constexpr size_t kMaxCandidatePrefs = 8192;
constexpr size_t kMaxBacktrackPrefs = 512;
constexpr size_t kMaxEphemeralEntities = 96;
constexpr size_t kMaxAppProfiles = 32;
constexpr size_t kMaxStagingPhrases = 512;

constexpr float kMinOpScore = -4.0F;
constexpr float kMaxOpScore = 6.0F;
constexpr float kMaxLongTermScore = 24.0F;
constexpr float kMaxRecentScore = 8.0F;
constexpr float kMaxBacktrackScore = 6.0F;
constexpr float kMinBacktrackSimilarity = 0.65F;
constexpr int kMaxBacktrackEditDist = 2;

constexpr float kLongTermTauTicks = 6000.0F;
constexpr float kRecentTauTicks = 300.0F;
constexpr float kOpTauTicks = 1500.0F;
constexpr float kBacktrackTauTicks = 500.0F;
constexpr float kStagingTauTicks = 4000.0F;

constexpr float kLongTermTauHours = 1440.0F; // ~60 days
constexpr float kRecentTauHours = 72.0F;     // ~3 days
constexpr float kOpTauHours = 720.0F;        // ~30 days
constexpr float kBacktrackTauHours = 240.0F; // ~10 days
constexpr float kStagingTauHours = 720.0F;   // ~30 days

// Prior 2D key touch variance in key-width / key-height units.
constexpr float kPriorSigmaX = 0.42F;
constexpr float kPriorSigmaY = 0.48F;
constexpr float kPriorVarX = kPriorSigmaX * kPriorSigmaX;
constexpr float kPriorVarY = kPriorSigmaY * kPriorSigmaY;
constexpr float kMinVar = 0.075F;
constexpr float kMaxVar = 0.45F;
constexpr float kMaxKeyMeanShift = 0.42F;
constexpr float kMaxSpatialSamples = 80.0F;

constexpr float kMinCorrToleranceBias = -0.85F;
constexpr float kMaxCorrToleranceBias = 0.95F;
constexpr float kMaxCorrectionSamples = 5.0F;
constexpr float kMinCorrectionSamples = 2.0F;

uint64_t nowEpochSec() {
    using namespace std::chrono;
    const auto sec =
        duration_cast<seconds>(system_clock::now().time_since_epoch()).count();
    return sec > 0 ? static_cast<uint64_t>(sec) : 0ULL;
}

std::string makeScopeWordKey(std::string_view scope, std::string_view word) {
    std::string key;
    key.reserve(scope.size() + word.size() + 1);
    key.append(scope);
    key.push_back('\t');
    key.append(word);
    return key;
}

std::string escapeJson(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\b':
            out += "\\b";
            break;
        case '\f':
            out += "\\f";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x",
                              static_cast<unsigned int>(c));
                out += buf;
            } else {
                out.push_back(static_cast<char>(c));
            }
            break;
        }
    }
    return out;
}

size_t inputRoleIndex(InputRole r) {
    const auto idx = static_cast<size_t>(r);
    return idx < static_cast<size_t>(InputRole::Count) ? idx : 0;
}

size_t postureIndex(TouchPosture p) {
    const auto idx = static_cast<size_t>(p);
    return idx < static_cast<size_t>(TouchPosture::Count) ? idx : 0;
}

std::string normalizeAppId(std::string_view raw) {
    std::string out;
    out.reserve(std::min<size_t>(raw.size(), 96));
    for (unsigned char c : raw) {
        if (c <= 0x20 || c >= 0x7F) {
            continue;
        }
        out.push_back(static_cast<char>(c));
        if (out.size() >= 96) {
            break;
        }
    }
    return out;
}

size_t utf8CodePointCount(std::string_view s) {
    size_t count = 0;
    for (unsigned char c : s) {
        if ((c & 0xC0) != 0x80) {
            ++count;
        }
    }
    return count;
}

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

bool isAsciiLower(char c) { return c >= 'a' && c <= 'z'; }

char toLowerAscii(char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

std::string normalizeAlphaLower(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char uc : s) {
        if (uc >= 'A' && uc <= 'Z') {
            out.push_back(static_cast<char>(uc + ('a' - 'A')));
        } else if (uc >= 'a' && uc <= 'z') {
            out.push_back(static_cast<char>(uc));
        }
    }
    return out;
}

std::string encodePinyinSilent(std::string_view targetPinyin) {
    if (targetPinyin.empty()) {
        return {};
    }
    try {
        auto encoded = PinyinEncoder::encodeFullPinyinWithFlags(
            targetPinyin, PinyinFuzzyFlag::VE_UE);
        return std::string(encoded.data(), encoded.size());
    } catch (...) {
        return {};
    }
}

struct BacktrackAnalysis {
    bool valid = false;
    float similarity = 0.0F;
    std::vector<PinyinCorrectionOp> ops;
};

BacktrackAnalysis analyzeBacktrackSimilarity(std::string_view failed,
                                             std::string_view target) {
    BacktrackAnalysis result;
    const size_t n = failed.size();
    const size_t m = target.size();
    if (n < 2 || m < 2 || failed == target) {
        return result;
    }
    const size_t lenDiff = n > m ? (n - m) : (m - n);
    if (lenDiff > static_cast<size_t>(kMaxBacktrackEditDist)) {
        return result;
    }
    if (n == 2 && m == 2) {
        const bool singleSub =
            (failed[0] == target[0]) != (failed[1] == target[1]);
        const bool swap2 =
            (failed[0] == target[1] && failed[1] == target[0]);
        if (!singleSub && !swap2) {
            return result;
        }
    }
    if (n > m && failed.starts_with(target)) {
        const bool trailingDouble =
            (n == m + 1 && n >= 2 && failed[n - 1] == failed[n - 2]);
        if (!trailingDouble) {
            return result;
        }
    }
    // Reject pure prefix extensions (e.g. "nihao" -> "nihaoma") so editing
    // and extending a word never poisons backtrack learning as a typo!
    if (n < m && target.starts_with(failed)) {
        return result;
    }

    const size_t cols = m + 1;
    std::vector<int> dp((n + 1) * cols, 0);
    auto at = [&](size_t i, size_t j) -> int & { return dp[i * cols + j]; };
    for (size_t i = 0; i <= n; i++) {
        at(i, 0) = static_cast<int>(i);
    }
    for (size_t j = 0; j <= m; j++) {
        at(0, j) = static_cast<int>(j);
    }
    for (size_t i = 1; i <= n; i++) {
        for (size_t j = 1; j <= m; j++) {
            const int subCost = (failed[i - 1] == target[j - 1]) ? 0 : 1;
            int best = std::min({at(i - 1, j) + 1, at(i, j - 1) + 1,
                                 at(i - 1, j - 1) + subCost});
            if (i > 1 && j > 1 && failed[i - 1] == target[j - 2] &&
                failed[i - 2] == target[j - 1]) {
                best = std::min(best, at(i - 2, j - 2) + 1);
            }
            at(i, j) = best;
        }
    }

    const int dist = at(n, m);
    if (dist < 1 || dist > kMaxBacktrackEditDist) {
        return result;
    }
    const float similarity =
        1.0F - static_cast<float>(dist) / static_cast<float>(std::max(n, m));
    const float minSim = (std::max(n, m) == 2 && dist == 1)
                             ? 0.50F
                             : kMinBacktrackSimilarity;
    if (similarity < minSim) {
        return result;
    }

    size_t i = n;
    size_t j = m;
    while (i > 0 || j > 0) {
        const int cur = at(i, j);
        if (i > 1 && j > 1 && failed[i - 1] == target[j - 2] &&
            failed[i - 2] == target[j - 1] &&
            cur == at(i - 2, j - 2) + 1) {
            result.ops.push_back(PinyinCorrectionOp{PinyinCorrectionOpType::Swap,
                                                    target[j - 2],
                                                    target[j - 1]});
            i -= 2;
            j -= 2;
            continue;
        }
        if (i > 0 && j > 0) {
            const int subCost = (failed[i - 1] == target[j - 1]) ? 0 : 1;
            if (cur == at(i - 1, j - 1) + subCost) {
                if (subCost == 1) {
                    result.ops.push_back(PinyinCorrectionOp{
                        PinyinCorrectionOpType::Sub, failed[i - 1],
                        target[j - 1]});
                }
                i--;
                j--;
                continue;
            }
        }
        if (i > 0 && cur == at(i - 1, j) + 1) {
            const char deleted = failed[i - 1];
            const bool isAdjacentDup =
                (i >= 2 && failed[i - 2] == deleted) ||
                (i < n && failed[i] == deleted);
            if (isAdjacentDup) {
                result.ops.push_back(PinyinCorrectionOp{
                    PinyinCorrectionOpType::Double, deleted, deleted});
            } else {
                const char anchor =
                    (j > 0 && isAsciiLower(target[j - 1]))
                        ? target[j - 1]
                        : ((j < m && isAsciiLower(target[j])) ? target[j]
                                                              : deleted);
                if (isAsciiLower(deleted) && isAsciiLower(anchor)) {
                    result.ops.push_back(PinyinCorrectionOp{
                        PinyinCorrectionOpType::Insert, deleted, anchor});
                }
            }
            i--;
            continue;
        }
        if (j > 0 && cur == at(i, j - 1) + 1) {
            const char omitted = target[j - 1];
            if (isAsciiLower(omitted)) {
                result.ops.push_back(PinyinCorrectionOp{
                    PinyinCorrectionOpType::Omit, omitted, omitted});
            }
        }
        j--;
    }

    result.valid = true;
    result.similarity = similarity;
    return result;
}

std::string makePrefKey(char ns, std::string_view scope,
                        std::string_view word) {
    std::string key;
    key.reserve(scope.size() + word.size() + 2);
    key.push_back(ns);
    key.append(scope);
    key.push_back('\t');
    key.append(word);
    return key;
}

std::string escapeField(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '\\') {
            out += "\\\\";
        } else if (c == '\t') {
            out += "\\t";
        } else if (c == '\n') {
            out += "\\n";
        } else if (c == '\r') {
            out += "\\r";
        } else {
            out.push_back(c);
        }
    }
    return out;
}

std::string unescapeField(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            char next = s[i + 1];
            if (next == '\\') {
                out.push_back('\\');
                i++;
                continue;
            }
            if (next == 't') {
                out.push_back('\t');
                i++;
                continue;
            }
            if (next == 'n') {
                out.push_back('\n');
                i++;
                continue;
            }
            if (next == 'r') {
                out.push_back('\r');
                i++;
                continue;
            }
        }
        out.push_back(s[i]);
    }
    return out;
}

template <typename Map>
void eraseEntriesWithSuffix(Map &map, std::string_view suffix) {
    for (auto it = map.begin(); it != map.end();) {
        if (it->first.size() > suffix.size() &&
            std::string_view(it->first).ends_with(suffix)) {
            it = map.erase(it);
        } else {
            ++it;
        }
    }
}

} // namespace

std::optional<PinyinCorrectionOp>
PinyinCorrectionOp::fromPackedKey(uint32_t key) {
    auto typeRaw = static_cast<uint8_t>((key >> 16) & 0xFF);
    if (typeRaw < static_cast<uint8_t>(PinyinCorrectionOpType::Sub) ||
        typeRaw > static_cast<uint8_t>(PinyinCorrectionOpType::Omit)) {
        return std::nullopt;
    }
    char typed = static_cast<char>((key >> 8) & 0xFF);
    char intended = static_cast<char>(key & 0xFF);
    if (!isAsciiLower(typed) || !isAsciiLower(intended)) {
        return std::nullopt;
    }
    return PinyinCorrectionOp{
        .type = static_cast<PinyinCorrectionOpType>(typeRaw),
        .typed = typed,
        .intended = intended,
    };
}

std::optional<PinyinCorrectionOp>
extractCorrectionOp(std::string_view rawSyl, std::string_view targetSyl) {
    if (rawSyl.empty() || targetSyl.empty() || rawSyl == targetSyl) {
        return std::nullopt;
    }
    if (rawSyl.size() == targetSyl.size()) {
        size_t diffCount = 0;
        size_t diffPos[2] = {0, 0};
        for (size_t i = 0; i < rawSyl.size(); i++) {
            if (rawSyl[i] != targetSyl[i]) {
                if (diffCount >= 2) {
                    return std::nullopt;
                }
                diffPos[diffCount++] = i;
            }
        }
        if (diffCount == 1) {
            char t = rawSyl[diffPos[0]];
            char d = targetSyl[diffPos[0]];
            if (isAsciiLower(t) && isAsciiLower(d)) {
                return PinyinCorrectionOp{PinyinCorrectionOpType::Sub, t, d};
            }
            return std::nullopt;
        }
        if (diffCount == 2 && diffPos[1] == diffPos[0] + 1 &&
            rawSyl[diffPos[0]] == targetSyl[diffPos[1]] &&
            rawSyl[diffPos[1]] == targetSyl[diffPos[0]]) {
            char a = targetSyl[diffPos[0]];
            char b = targetSyl[diffPos[1]];
            if (isAsciiLower(a) && isAsciiLower(b)) {
                return PinyinCorrectionOp{PinyinCorrectionOpType::Swap, a, b};
            }
        }
        return std::nullopt;
    }

    if (rawSyl.size() == targetSyl.size() + 1) {
        size_t mismatch = targetSyl.size();
        for (size_t i = 0; i < targetSyl.size(); i++) {
            if (rawSyl[i] != targetSyl[i]) {
                mismatch = i;
                break;
            }
        }
        char extra = rawSyl[mismatch];
        if (!isAsciiLower(extra)) {
            return std::nullopt;
        }
        if (rawSyl.substr(0, mismatch) != targetSyl.substr(0, mismatch) ||
            rawSyl.substr(mismatch + 1) != targetSyl.substr(mismatch)) {
            return std::nullopt;
        }
        bool isAdjacentDup =
            (mismatch > 0 && rawSyl[mismatch - 1] == extra) ||
            (mismatch + 1 < rawSyl.size() && rawSyl[mismatch + 1] == extra);
        if (isAdjacentDup) {
            return PinyinCorrectionOp{PinyinCorrectionOpType::Double, extra,
                                      extra};
        }
        char anchor = extra;
        if (mismatch > 0 && isAsciiLower(targetSyl[mismatch - 1])) {
            anchor = targetSyl[mismatch - 1];
        } else if (mismatch < targetSyl.size() &&
                   isAsciiLower(targetSyl[mismatch])) {
            anchor = targetSyl[mismatch];
        }
        return PinyinCorrectionOp{PinyinCorrectionOpType::Insert, extra,
                                  anchor};
    }

    if (rawSyl.size() + 1 == targetSyl.size()) {
        size_t mismatch = rawSyl.size();
        for (size_t i = 0; i < rawSyl.size(); i++) {
            if (rawSyl[i] != targetSyl[i]) {
                mismatch = i;
                break;
            }
        }
        char omitted = targetSyl[mismatch];
        if (!isAsciiLower(omitted)) {
            return std::nullopt;
        }
        if (rawSyl.substr(0, mismatch) == targetSyl.substr(0, mismatch) &&
            rawSyl.substr(mismatch) == targetSyl.substr(mismatch + 1)) {
            return PinyinCorrectionOp{PinyinCorrectionOpType::Omit, omitted,
                                      omitted};
        }
    }
    return std::nullopt;
}

class PinyinPersonalProfilePrivate {
public:
    struct OpEntry {
        float score = 0.0F;
        uint64_t lastTick = 0;
        uint64_t lastEpochSec = 0;
    };

    struct CandEntry {
        float longTerm = 0.0F;
        float recent = 0.0F;
        uint64_t lastTick = 0;
        uint64_t lastEpochSec = 0;
    };

    struct BacktrackEntry {
        std::string targetPinyin;
        float strength = 0.0F;
        uint64_t lastTick = 0;
        uint64_t lastEpochSec = 0;
    };

    struct StagingEntry {
        int confirmCount = 0;
        uint64_t lastTick = 0;
        uint64_t lastEpochSec = 0;
        uint64_t rejectedUntilTick = 0;
    };

    struct KeyGaussian {
        float meanDx = 0.0F;
        float meanDy = 0.0F;
        float varX = kPriorVarX;
        float varY = kPriorVarY;
        float covXY = 0.0F;
        float inv00 = 0.5F / kPriorVarX;
        float inv01 = 0.0F;
        float inv11 = 0.5F / kPriorVarY;
        float logDetTerm = 0.0F;
        float samples = 0.0F;

        void refreshDerived() {
            varX = std::clamp(varX, kMinVar, kMaxVar);
            varY = std::clamp(varY, kMinVar, kMaxVar);
            const float maxCov = 0.78F * std::sqrt(varX * varY);
            covXY = std::clamp(covXY, -maxCov, maxCov);
            const float det = std::max(1e-4F, varX * varY - covXY * covXY);
            inv00 = 0.5F * varY / det;
            inv11 = 0.5F * varX / det;
            inv01 = -0.5F * covXY / det;
            logDetTerm = 0.50F * std::log(det / (kPriorVarX * kPriorVarY));
        }

        float correlation() const {
            const float denom = std::sqrt(std::max(1e-6F, varX * varY));
            return std::clamp(covXY / denom, -0.99F, 0.99F);
        }
    };

    struct PhysicalCalibration {
        float dwellMean = 85.0F;
        float dwellVar = 900.0F;
        float sizeMean = 0.08F;
        float sizeVar = 0.0025F;
        float moveMean = 0.14F;
        float moveVar = 0.02F;
        float samples = 0.0F;
        float sizeSamples = 0.0F;

        void reset() { *this = PhysicalCalibration{}; }

        void observe(const PinyinTapHint &h) {
            if (!h.hasPhysical) {
                return;
            }
            const float eta = 1.0F / (std::min(samples, 60.0F) + 12.0F);
            if (h.dwellMs > 0.0F && h.dwellMs <= 800.0F) {
                const float d = h.dwellMs - dwellMean;
                dwellMean += eta * d;
                dwellVar = std::clamp(dwellVar * (1.0F - eta) + d * d * eta,
                                      64.0F, 40000.0F);
            }
            if (h.moveDist >= 0.0F && h.moveDist <= 3.0F) {
                const float m = h.moveDist - moveMean;
                moveMean += eta * m;
                moveVar = std::clamp(moveVar * (1.0F - eta) + m * m * eta,
                                     0.0025F, 1.0F);
            }
            if (h.touchSize > 0.001F && h.touchSize <= 1.0F) {
                const float sEta =
                    1.0F / (std::min(sizeSamples, 60.0F) + 10.0F);
                const float s = h.touchSize - sizeMean;
                sizeMean += sEta * s;
                sizeVar = std::clamp(sizeVar * (1.0F - sEta) + s * s * sEta,
                                     0.0002F, 0.25F);
                sizeSamples = std::min(120.0F, sizeSamples + 1.0F);
            }
            samples = std::min(120.0F, samples + 1.0F);
        }
    };

    struct EphemeralEntityEntry {
        float boost = 1.45F;
        uint64_t createdEpochSec = 0;
        uint64_t expireEpochSec = 0;
        std::string pinyin;
        std::string normPinyin;
        std::string initials;
    };

    struct SpatialSlot {
        std::array<KeyGaussian, 26> keyGaussians{};
        bool hasLearned = false;

        void reset() {
            for (auto &g : keyGaussians) {
                g = KeyGaussian{};
            }
            hasLearned = false;
        }
    };

    struct AppProfile {
        uint64_t commits = 0;
        uint64_t lastTick = 0;
        uint64_t lastEpochSec = 0;
        bool isolated = true;
        // Isolate Living predictions per app by default for privacy; users can
        // explicitly opt an app into the shared "*" pool via setPredictionIsolated.
        bool predictionIsolated = true;
        std::string mergedTarget;
        float searchRoleEma = 0.0F;
        float sendRoleEma = 0.0F;
        float avgCommitCharsEma = 2.0F;
    };

    struct MixedWordEntry {
        std::string preferred;
        float strength = 0.0F;
        uint64_t lastTick = 0;
        uint64_t lastEpochSec = 0;
    };

    struct TouchUndoSnapshot {
        bool valid = false;
        size_t postureIdx = 0;
        SpatialSlot beforeSlot;
        PhysicalCalibration beforePhysicalCal;
    };

    struct CommitCandDelta {
        std::string key;
        float addedRecent = 0.0F;
        float addedLong = 0.0F;
    };

    using CandMap = std::unordered_map<std::string, CandEntry,
                                       TransparentStringHash,
                                       TransparentStringEqual>;
    using BacktrackMap = std::unordered_map<std::string, BacktrackEntry,
                                            TransparentStringHash,
                                            TransparentStringEqual>;
    using StagingMap = std::unordered_map<std::string, StagingEntry,
                                          TransparentStringHash,
                                          TransparentStringEqual>;
    using EphemeralMap = std::unordered_map<std::string, EphemeralEntityEntry,
                                            TransparentStringHash,
                                            TransparentStringEqual>;
    using AppProfileMap = std::unordered_map<std::string, AppProfile,
                                             TransparentStringHash,
                                             TransparentStringEqual>;
    using MixedWordMap = std::unordered_map<std::string, MixedWordEntry,
                                            TransparentStringHash,
                                            TransparentStringEqual>;

    std::unordered_map<uint32_t, OpEntry> keyOps_;
    CandMap candidatePrefs_;
    CandMap encodedPinyinPrefs_;
    CandMap encodedContextPrefs_;
    BacktrackMap backtrackPrefs_;
    AppProfileMap appProfiles_;
    EphemeralMap ephemeralEntities_;
    StagingMap stagingPhrases_;
    std::unordered_map<std::string, std::vector<std::string>,
                       TransparentStringHash, TransparentStringEqual>
        stagingByNormPinyin_;
    PinyinHabitMemory habits_;
    PinyinUserTwin twin_;
    PinyinLivingModel living_;
    MixedWordMap mixedWords_;

    TouchUndoSnapshot lastTouchSnapshot_;
    std::vector<CommitCandDelta> lastCommitCandDeltas_;
    std::array<PhysicalCalibration, static_cast<size_t>(TouchPosture::Count)>
        physicalCals_{};
    std::array<SpatialSlot, static_cast<size_t>(TouchPosture::Count)>
        spatialSlots_{};

    std::string activeApp_;
    InputRole activeInputRole_ = InputRole::General;
    int livingPeer_ = 0;
    TouchPosture activePosture_ = TouchPosture::Portrait;
    bool candidateLearningEnabled_ = true;

    uint64_t tick_ = 0;
    float corrToleranceBias_ = 0.0F;
    float correctionSamples_ = 0.0F;
    uint64_t correctionLastTick_ = 0;
    uint64_t correctionLastEpochSec_ = 0;
    uint64_t scoringRevision_ = 0;

    mutable uint32_t scoringBatchDepth_ = 0;
    mutable uint64_t cachedNowSec_ = 0;
    mutable std::string_view batchLeadingPrevWord_;
    mutable bool batchSuppressPersonal_ = false;

    uint64_t totalCommits_ = 0;
    uint64_t top1Hits_ = 0;
    uint64_t postCommitUndos_ = 0;
    uint64_t stagingPromoted_ = 0;
    std::array<uint64_t, 5> stageLoss_{};

    uint64_t currentEpochSec() const {
        return scoringBatchDepth_ > 0 ? cachedNowSec_ : nowEpochSec();
    }

    SpatialSlot &activeSpatial() {
        return spatialSlots_[postureIndex(activePosture_)];
    }

    const SpatialSlot &activeSpatial() const {
        return spatialSlots_[postureIndex(activePosture_)];
    }

    PhysicalCalibration &activePhysicalCal() {
        return physicalCals_[postureIndex(activePosture_)];
    }

    const PhysicalCalibration &activePhysicalCal() const {
        return physicalCals_[postureIndex(activePosture_)];
    }

    void resetSpatialOnly() {
        for (auto &slot : spatialSlots_) {
            slot.reset();
        }
        for (auto &pc : physicalCals_) {
            pc.reset();
        }
        lastTouchSnapshot_.valid = false;
        scoringRevision_++;
    }

    void resetAllCountersAndSpatial() {
        resetSpatialOnly();
        corrToleranceBias_ = 0.0F;
        correctionSamples_ = 0.0F;
        correctionLastTick_ = 0;
        correctionLastEpochSec_ = 0;
        totalCommits_ = 0;
        top1Hits_ = 0;
        postCommitUndos_ = 0;
        stagingPromoted_ = 0;
        stageLoss_.fill(0);
    }

    static std::string_view stripScopePrefix(std::string_view s) {
        const auto sep = s.find(scopeSep);
        return sep == std::string_view::npos ? s : s.substr(sep + 1);
    }

    bool keyMatchesActiveScope(std::string_view key) const {
        if (prefPrefix_.empty()) {
            return key.find(scopeSep) == std::string_view::npos;
        }
        return key.starts_with(prefPrefix_);
    }

    void rebuildStagingIndex() {
        stagingByNormPinyin_.clear();
        for (const auto &[key, _] : stagingPhrases_) {
            const auto tab = key.find('\t');
            if (tab == std::string::npos) continue;
            auto norm = normalizeAlphaLower(
                stripScopePrefix(std::string_view(key.data(), tab)));
            if (norm.size() >= 2) {
                stagingByNormPinyin_[std::move(norm)].push_back(key);
            }
        }
    }

    void indexStagingKey(const std::string &key) {
        const auto tab = key.find('\t');
        if (tab == std::string::npos) return;
        auto norm = normalizeAlphaLower(
            stripScopePrefix(std::string_view(key.data(), tab)));
        if (norm.size() < 2) return;
        auto &vec = stagingByNormPinyin_[std::move(norm)];
        if (std::ranges::find(vec, key) == vec.end()) {
            vec.push_back(key);
        }
    }

    void unindexStagingKey(const std::string &key) {
        const auto tab = key.find('\t');
        if (tab == std::string::npos) return;
        auto norm = normalizeAlphaLower(
            stripScopePrefix(std::string_view(key.data(), tab)));
        auto it = stagingByNormPinyin_.find(norm);
        if (it == stagingByNormPinyin_.end()) return;
        std::erase(it->second, key);
        if (it->second.empty()) {
            stagingByNormPinyin_.erase(it);
        }
    }

    std::string resolveAppId(std::string_view appId) const {
        std::string cur = normalizeAppId(appId);
        if (cur.empty()) {
            return {};
        }
        for (int hop = 0; hop < 4; ++hop) {
            auto it = appProfiles_.find(cur);
            if (it == appProfiles_.end() || it->second.mergedTarget.empty() ||
                it->second.mergedTarget == cur) {
                break;
            }
            cur = it->second.mergedTarget;
        }
        return cur;
    }

    void pruneAppProfilesIfOverLimit() {
        const std::string resolvedActive = resolveAppId(activeApp_);
        while (appProfiles_.size() > kMaxAppProfiles) {
            auto victim = appProfiles_.end();
            bool victimIsolated = true;
            float worstScore = 1e30F;
            for (auto it = appProfiles_.begin(); it != appProfiles_.end();
                 ++it) {
                if (it->first == activeApp_ || it->first == resolvedActive ||
                    it->second.predictionIsolated ||
                    !it->second.mergedTarget.empty()) {
                    continue;
                }
                const float recency =
                    effectiveValue(1.0F, it->second.lastTick, kLongTermTauTicks,
                                   it->second.lastEpochSec, kLongTermTauHours);
                const float score =
                    std::log1p(static_cast<float>(it->second.commits)) +
                    recency * 2.0F;
                const bool isIso = it->second.isolated;
                if (victim == appProfiles_.end() ||
                    (!isIso && victimIsolated) ||
                    (isIso == victimIsolated && score < worstScore)) {
                    victim = it;
                    victimIsolated = isIso;
                    worstScore = score;
                }
            }
            if (victim == appProfiles_.end()) {
                // Fallback: prune oldest stale redirect stub if all excess
                // entries are merge redirects.
                uint64_t oldestTick = UINT64_MAX;
                for (auto it = appProfiles_.begin(); it != appProfiles_.end();
                     ++it) {
                    if (it->first == activeApp_ ||
                        it->first == resolvedActive) {
                        continue;
                    }
                    if (!it->second.mergedTarget.empty() &&
                        it->second.lastTick <= oldestTick) {
                        oldestTick = it->second.lastTick;
                        victim = it;
                    }
                }
                if (victim == appProfiles_.end()) {
                    break;
                }
            }
            const std::string victimApp = victim->first;
            if (history_) history_->clearScope(victimApp);
            transferPrefs(victimApp, nullptr);
            habits_.clearApp(victimApp);
            twin_.clearApp(victimApp);
            living_.clearApp(victimApp);
            appProfiles_.erase(victim);
        }
    }

    template <typename Map>
    void pruneMapFrecency(Map &map, size_t maxLimit, float tauTicks,
                          float tauHours) const {
        if (map.size() <= maxLimit) {
            return;
        }
        std::vector<std::pair<typename Map::key_type, float>> order;
        order.reserve(map.size());
        for (const auto &[k, v] : map) {
            float mag = 1.0F;
            if constexpr (requires { v.strength; }) {
                mag = std::abs(v.strength);
            } else if constexpr (requires { v.score; }) {
                mag = std::abs(v.score);
            } else if constexpr (requires { v.confirmCount; }) {
                mag = static_cast<float>(std::max(1, v.confirmCount));
            }
            const float eff =
                effectiveValue(std::max(0.1F, mag), v.lastTick, tauTicks,
                               v.lastEpochSec, tauHours);
            order.emplace_back(k, eff);
        }
        std::sort(order.begin(), order.end(),
                  [](const auto &a, const auto &b) {
                      return a.second < b.second;
                  });
        const size_t targetSize = maxLimit - maxLimit / 8;
        for (size_t i = 0; i < order.size() && map.size() > targetSize; i++) {
            map.erase(order[i].first);
        }
    }

    float effectiveValue(float val, uint64_t lastTick, float halfLifeTicks,
                         uint64_t lastEpochSec = 0,
                         float tauHours = 0.0F) const {
        if (val <= 0.0F) {
            return 0.0F;
        }
        float tickExp = 0.0F;
        if (tick_ > lastTick && halfLifeTicks > 0.0F) {
            tickExp = static_cast<float>(tick_ - lastTick) / halfLifeTicks;
        }
        float timeExp = 0.0F;
        if (lastEpochSec > 0 && tauHours > 0.0F) {
            const uint64_t now = currentEpochSec();
            if (now > lastEpochSec) {
                const float dtHours = std::min(
                    8760.0F,
                    static_cast<float>(now - lastEpochSec) / 3600.0F);
                timeExp = dtHours / tauHours;
            }
        }
        // Use dominant decay (max instead of sum) so active users do not
        // suffer double decay from simultaneous commit ticks and wall-clock time.
        const float exponent = std::max(tickExp, timeExp);
        if (exponent <= 0.0F) {
            return val;
        }
        if (exponent > 30.0F) {
            return 0.0F;
        }
        return val * std::exp(-exponent);
    }

    float effectiveSignedValue(float val, uint64_t lastTick,
                               float halfLifeTicks, uint64_t lastEpochSec = 0,
                               float tauHours = 0.0F) const {
        if (val == 0.0F) {
            return 0.0F;
        }
        float tickExp = 0.0F;
        if (tick_ > lastTick && halfLifeTicks > 0.0F) {
            tickExp = static_cast<float>(tick_ - lastTick) / halfLifeTicks;
        }
        float timeExp = 0.0F;
        if (lastEpochSec > 0 && tauHours > 0.0F) {
            const uint64_t now = currentEpochSec();
            if (now > lastEpochSec) {
                const float dtHours = std::min(
                    8760.0F,
                    static_cast<float>(now - lastEpochSec) / 3600.0F);
                timeExp = dtHours / tauHours;
            }
        }
        const float exponent = std::max(tickExp, timeExp);
        if (exponent <= 0.0F) {
            return val;
        }
        if (exponent > 30.0F) {
            return 0.0F;
        }
        return val * std::exp(-exponent);
    }

    float frecencyUtility(const CandEntry &entry) const {
        const float l = effectiveValue(entry.longTerm, entry.lastTick,
                                       kLongTermTauTicks, entry.lastEpochSec,
                                       kLongTermTauHours);
        const float r = effectiveValue(entry.recent, entry.lastTick,
                                       kRecentTauTicks, entry.lastEpochSec,
                                       kRecentTauHours);
        return std::log1p(l) * 0.85F + r * 0.50F;
    }

    // Persist the app prefix inside the existing scope field. Unprefixed
    // records (including legacy files) belong to the shared profile only.
    static constexpr char scopeSep = '\x1f';
    static constexpr char ctxSep = '\x1e';
    std::string prefPrefix_;
    HistoryBigram *history_ = nullptr; // Owned by the IME, outlives this profile.

    std::string prefixFor(std::string_view app) const {
        const auto it = appProfiles_.find(app);
        if (app.empty() || (it != appProfiles_.end() && !it->second.isolated)) {
            return {};
        }
        return std::string(app) + scopeSep;
    }

    void refreshPrefScope() {
        const auto app = resolveAppId(activeApp_);
        prefPrefix_ = prefixFor(app);
        if (history_) history_->setScope(prefPrefix_.empty() ? std::string{} : app);
        twin_.setActiveScope(app, !prefPrefix_.empty());
    }

    std::string prefKey(char ns, std::string_view scope,
                        std::string_view word) const {
        return makePrefKey(ns, prefPrefix_ + std::string(scope), word);
    }

    std::string ctxPrefKey(char ns, std::string_view prevWord,
                           std::string_view targetPinyin,
                           std::string_view word) const {
        std::string scope;
        scope.reserve(prefPrefix_.size() + prevWord.size() + 1 +
                      targetPinyin.size());
        scope.append(prefPrefix_);
        scope.append(prevWord);
        scope.push_back(ctxSep);
        scope.append(targetPinyin);
        return makePrefKey(ns, scope, word);
    }

    // Preserve allocation-free lookups during lattice decoding.
    template <typename Map>
    auto findPref(const Map &map, char ns, std::string_view scope,
                  std::string_view word) const {
        char buf[256];
        if (prefPrefix_.size() + scope.size() + word.size() + 2 > sizeof(buf)) {
            return map.find(prefKey(ns, ns == 'B' ? normalizeAlphaLower(scope)
                                                   : std::string(scope), word));
        }
        size_t pos = 0;
        buf[pos++] = ns;
        std::memcpy(buf + pos, prefPrefix_.data(), prefPrefix_.size());
        pos += prefPrefix_.size();
        if (ns == 'B') {
            for (char c : scope) {
                const char lc = toLowerAscii(c);
                if (isAsciiLower(lc)) buf[pos++] = lc;
            }
        } else {
            std::memcpy(buf + pos, scope.data(), scope.size());
            pos += scope.size();
        }
        buf[pos++] = '\t';
        std::memcpy(buf + pos, word.data(), word.size());
        return map.find(std::string_view(buf, pos + word.size()));
    }

    template <typename Map>
    auto findCtxPref(const Map &map, char ns, std::string_view prevWord,
                     std::string_view py, std::string_view word) const {
        char buf[320];
        const size_t total =
            1 + prefPrefix_.size() + prevWord.size() + 1 + py.size() + 1 +
            word.size();
        if (total > sizeof(buf)) {
            return map.find(ctxPrefKey(ns, prevWord, py, word));
        }
        size_t pos = 0;
        buf[pos++] = ns;
        std::memcpy(buf + pos, prefPrefix_.data(), prefPrefix_.size());
        pos += prefPrefix_.size();
        std::memcpy(buf + pos, prevWord.data(), prevWord.size());
        pos += prevWord.size();
        buf[pos++] = ctxSep;
        std::memcpy(buf + pos, py.data(), py.size());
        pos += py.size();
        buf[pos++] = '\t';
        std::memcpy(buf + pos, word.data(), word.size());
        return map.find(std::string_view(buf, pos + word.size()));
    }

    void syncActiveMirror(std::string_view py, std::string_view word,
                          const CandEntry *entry) {
        syncEncodedMirror(prefPrefix_ + std::string(py), word, entry);
    }

    void syncActiveContextMirror(std::string_view prevWord, std::string_view py,
                                 std::string_view word,
                                 const CandEntry *entry) {
        if (prevWord.empty() || py.empty() || word.empty()) {
            return;
        }
        std::string scope;
        scope.reserve(prefPrefix_.size() + prevWord.size() + 1 + py.size());
        scope.append(prefPrefix_);
        scope.append(prevWord);
        scope.push_back(ctxSep);
        scope.append(py);
        syncEncodedContextMirror(scope, word, entry);
    }

    void syncEncodedContextMirror(std::string_view scopedPrevAndPy,
                                  std::string_view word,
                                  const CandEntry *entry) {
        if (scopedPrevAndPy.empty() || word.empty()) {
            return;
        }
        const auto sep = scopedPrevAndPy.find(ctxSep);
        if (sep == std::string_view::npos || sep == 0 ||
            sep + 1 >= scopedPrevAndPy.size()) {
            return;
        }
        auto encoded = encodePinyinSilent(scopedPrevAndPy.substr(sep + 1));
        if (encoded.empty()) {
            return;
        }
        std::string scope;
        scope.reserve(sep + 1 + encoded.size());
        scope.append(scopedPrevAndPy.substr(0, sep + 1));
        scope.append(encoded);
        auto yKey = makePrefKey('Y', scope, word);
        if (entry) {
            encodedContextPrefs_[std::move(yKey)] = *entry;
        } else {
            encodedContextPrefs_.erase(yKey);
        }
    }

    void syncEncodedMirror(std::string_view targetPinyin, std::string_view word,
                           const CandEntry *entry) {
        if (targetPinyin.empty() || word.empty()) {
            return;
        }
        const auto start = targetPinyin.find(scopeSep) + 1;
        auto encoded = encodePinyinSilent(targetPinyin.substr(start));
        if (encoded.empty()) {
            return;
        }
        auto eKey = makePrefKey('E', std::string(targetPinyin.substr(0, start)) +
                                         encoded, word);
        if (entry) {
            encodedPinyinPrefs_[std::move(eKey)] = *entry;
        } else {
            encodedPinyinPrefs_.erase(eKey);
        }
    }

    void rebuildEncodedMirror() {
        encodedPinyinPrefs_.clear();
        encodedContextPrefs_.clear();
        for (const auto &[key, entry] : candidatePrefs_) {
            if (key.size() < 3) {
                continue;
            }
            if (key[0] == 'P') {
                std::string_view rest(key.data() + 1, key.size() - 1);
                auto tab = rest.find('\t');
                if (tab == std::string_view::npos) {
                    continue;
                }
                syncEncodedMirror(rest.substr(0, tab), rest.substr(tab + 1),
                                  &entry);
            } else if (key[0] == 'X') {
                std::string_view rest(key.data() + 1, key.size() - 1);
                auto tab = rest.find('\t');
                if (tab == std::string_view::npos) {
                    continue;
                }
                syncEncodedContextMirror(rest.substr(0, tab),
                                         rest.substr(tab + 1), &entry);
            }
        }
    }

    // Move private preferences on merge, or discard only this app on clear.
    // Merge decayed statistics additively instead of silently overwriting
    // target history when both scopes contain the same key.
    bool transferPrefs(const std::string &app, const std::string *target) {
        const auto prefix = app + scopeSep;
        auto transfer = [&](auto &map) {
            using Map = std::remove_reference_t<decltype(map)>;
            using Val = typename Map::mapped_type;
            Map moved;
            const auto dst = target ? prefixFor(*target) : std::string{};
            const auto count = std::erase_if(map, [&](const auto &item) {
                const auto &key = item.first;
                if (key.empty() || !std::string_view(key).substr(1).starts_with(prefix)) {
                    return false;
                }
                if (target) {
                    moved.emplace(key[0] + dst + key.substr(1 + prefix.size()),
                                  item.second);
                }
                return true;
            });
            for (const auto &[key, value] : moved) {
                auto [it, inserted] = map.try_emplace(key, value);
                if (!inserted) {
                    auto &cur = it->second;
                    if constexpr (std::is_same_v<Val, CandEntry>) {
                        const float lA = effectiveValue(
                            cur.longTerm, cur.lastTick, kLongTermTauTicks,
                            cur.lastEpochSec, kLongTermTauHours);
                        const float rA = effectiveValue(
                            cur.recent, cur.lastTick, kRecentTauTicks,
                            cur.lastEpochSec, kRecentTauHours);
                        const float lB = effectiveValue(
                            value.longTerm, value.lastTick, kLongTermTauTicks,
                            value.lastEpochSec, kLongTermTauHours);
                        const float rB = effectiveValue(
                            value.recent, value.lastTick, kRecentTauTicks,
                            value.lastEpochSec, kRecentTauHours);
                        cur.longTerm =
                            std::min(kMaxLongTermScore, lA + lB);
                        cur.recent = std::min(kMaxRecentScore, rA + rB);
                        cur.lastTick = std::max(cur.lastTick, value.lastTick);
                        cur.lastEpochSec =
                            std::max(cur.lastEpochSec, value.lastEpochSec);
                    } else if constexpr (std::is_same_v<Val, BacktrackEntry>) {
                        const float sA = effectiveValue(
                            cur.strength, cur.lastTick, kBacktrackTauTicks,
                            cur.lastEpochSec, kBacktrackTauHours);
                        const float sB = effectiveValue(
                            value.strength, value.lastTick, kBacktrackTauTicks,
                            value.lastEpochSec, kBacktrackTauHours);
                        cur.strength = std::min(kMaxBacktrackScore, sA + sB);
                        if (cur.targetPinyin.empty() ||
                            (value.lastTick > cur.lastTick &&
                             !value.targetPinyin.empty())) {
                            cur.targetPinyin = value.targetPinyin;
                        }
                        cur.lastTick = std::max(cur.lastTick, value.lastTick);
                        cur.lastEpochSec =
                            std::max(cur.lastEpochSec, value.lastEpochSec);
                    } else if (value.lastTick > cur.lastTick) {
                        cur = value;
                    }
                }
            }
            return count;
        };
        auto transferRawScoped = [&](auto &map) {
            using Map = std::remove_reference_t<decltype(map)>;
            using Val = typename Map::mapped_type;
            Map moved;
            const auto dst = target ? prefixFor(*target) : std::string{};
            const auto count = std::erase_if(map, [&](const auto &item) {
                const auto &key = item.first;
                if (!std::string_view(key).starts_with(prefix)) {
                    return false;
                }
                if (target) {
                    moved.emplace(dst + key.substr(prefix.size()), item.second);
                }
                return true;
            });
            for (const auto &[key, value] : moved) {
                auto [it, inserted] = map.try_emplace(key, value);
                if (!inserted) {
                    auto &cur = it->second;
                    if constexpr (std::is_same_v<Val, StagingEntry>) {
                        cur.confirmCount = std::min(
                            2, cur.confirmCount + value.confirmCount);
                        cur.lastTick = std::max(cur.lastTick, value.lastTick);
                        cur.lastEpochSec =
                            std::max(cur.lastEpochSec, value.lastEpochSec);
                        cur.rejectedUntilTick = std::max(
                            cur.rejectedUntilTick, value.rejectedUntilTick);
                    } else if constexpr (std::is_same_v<Val, MixedWordEntry>) {
                        const float sA = effectiveValue(
                            cur.strength, cur.lastTick, kLongTermTauTicks,
                            cur.lastEpochSec, kLongTermTauHours);
                        const float sB = effectiveValue(
                            value.strength, value.lastTick, kLongTermTauTicks,
                            value.lastEpochSec, kLongTermTauHours);
                        if (cur.preferred == value.preferred) {
                            cur.strength = std::min(12.0F, sA + sB);
                        } else if (sB > sA) {
                            cur.preferred = value.preferred;
                            cur.strength = sB;
                        }
                        cur.lastTick = std::max(cur.lastTick, value.lastTick);
                        cur.lastEpochSec =
                            std::max(cur.lastEpochSec, value.lastEpochSec);
                    } else if constexpr (std::is_same_v<Val,
                                                        EphemeralEntityEntry>) {
                        cur.boost = std::max(cur.boost, value.boost);
                        cur.createdEpochSec = std::max(cur.createdEpochSec,
                                                       value.createdEpochSec);
                        cur.expireEpochSec = std::max(cur.expireEpochSec,
                                                      value.expireEpochSec);
                        if (cur.pinyin.empty() && !value.pinyin.empty()) {
                            cur.pinyin = value.pinyin;
                            cur.normPinyin = value.normPinyin;
                            cur.initials = value.initials;
                        }
                    } else {
                        cur = value;
                    }
                }
            }
            return count;
        };
        const auto candidates = transfer(candidatePrefs_);
        if (candidates) rebuildEncodedMirror();
        const size_t movedStaging = transferRawScoped(stagingPhrases_);
        if (movedStaging > 0) {
            rebuildStagingIndex();
        }
        return (transfer(backtrackPrefs_) + candidates + movedStaging +
                transferRawScoped(ephemeralEntities_) +
                transferRawScoped(mixedWords_)) != 0;
    }

    void pruneCandMapIfOverLimit(CandMap &map, size_t maxLimit,
                                 bool syncMirrorOnErase = false) {
        if (map.size() <= maxLimit) {
            return;
        }
        std::vector<std::pair<std::string, float>> order;
        order.reserve(map.size());
        for (const auto &[k, v] : map) {
            order.emplace_back(k, frecencyUtility(v));
        }
        std::sort(order.begin(), order.end(),
                  [](const auto &a, const auto &b) {
                      return a.second < b.second;
                  });
        const size_t targetSize = maxLimit - maxLimit / 8;
        for (size_t i = 0; i < order.size() && map.size() > targetSize; i++) {
            const auto &key = order[i].first;
            if (syncMirrorOnErase && key.size() >= 3) {
                if (key[0] == 'P') {
                    std::string_view rest(key.data() + 1, key.size() - 1);
                    if (auto tab = rest.find('\t');
                        tab != std::string_view::npos) {
                        syncEncodedMirror(rest.substr(0, tab),
                                          rest.substr(tab + 1), nullptr);
                    }
                } else if (key[0] == 'X') {
                    std::string_view rest(key.data() + 1, key.size() - 1);
                    if (auto tab = rest.find('\t');
                        tab != std::string_view::npos) {
                        syncEncodedContextMirror(rest.substr(0, tab),
                                                 rest.substr(tab + 1), nullptr);
                    }
                }
            }
            map.erase(key);
        }
    }

    float keyNllSlot(const SpatialSlot &slot, char ch, float nx,
                     float ny) const {
        auto pos = canonicalQwertyPos(ch);
        if (!pos) {
            return 100.0F;
        }
        const size_t idx = static_cast<size_t>(toLowerAscii(ch) - 'a');
        const auto &g = slot.keyGaussians[idx];
        const auto &priorSlot = spatialSlots_[0];
        const bool useShrinkage = (&slot != &priorSlot) && priorSlot.hasLearned;

        float meanDx = g.meanDx;
        float meanDy = g.meanDy;
        float inv00 = g.inv00;
        float inv01 = g.inv01;
        float inv11 = g.inv11;
        float logDetTerm = g.logDetTerm;

        if (useShrinkage) {
            constexpr float kPostureShrinkM0 = 6.0F;
            const auto &pg = priorSlot.keyGaussians[idx];
            if (pg.samples > 0.0F) {
                const float w = g.samples / (g.samples + kPostureShrinkM0);
                meanDx = w * g.meanDx + (1.0F - w) * pg.meanDx;
                meanDy = w * g.meanDy + (1.0F - w) * pg.meanDy;
                inv00 = w * g.inv00 + (1.0F - w) * pg.inv00;
                inv01 = w * g.inv01 + (1.0F - w) * pg.inv01;
                inv11 = w * g.inv11 + (1.0F - w) * pg.inv11;
                logDetTerm = w * g.logDetTerm + (1.0F - w) * pg.logDetTerm;
            }
        }

        const float cx = pos->x + meanDx;
        const float cy = pos->y + meanDy;
        const float dx = nx - cx;
        const float dy = ny - cy;
        return dx * dx * inv00 + 2.0F * dx * dy * inv01 + dy * dy * inv11 +
               logDetTerm;
    }

    void observeSingleTap(char trueKey, float nx, float ny) {
        auto pos = canonicalQwertyPos(trueKey);
        if (!pos) {
            return;
        }
        const float obsDx = nx - pos->x;
        const float obsDy = ny - pos->y;
        if (std::abs(obsDx) > 1.35F || std::abs(obsDy) > 1.25F) {
            return;
        }
        auto &slot = activeSpatial();
        const size_t idx = static_cast<size_t>(trueKey - 'a');
        auto &g = slot.keyGaussians[idx];

        const float eta = 1.0F / (std::min(g.samples, 36.0F) + 4.0F);
        const float prevMeanDx = g.meanDx;
        const float prevMeanDy = g.meanDy;
        g.meanDx = std::clamp(prevMeanDx + eta * (obsDx - prevMeanDx),
                              -kMaxKeyMeanShift, kMaxKeyMeanShift);
        g.meanDy = std::clamp(prevMeanDy + eta * (obsDy - prevMeanDy),
                              -kMaxKeyMeanShift, kMaxKeyMeanShift);

        const float prevErrX = obsDx - prevMeanDx;
        const float prevErrY = obsDy - prevMeanDy;
        const float newErrX = obsDx - g.meanDx;
        const float newErrY = obsDy - g.meanDy;
        g.varX = std::clamp(g.varX * (1.0F - eta) + (prevErrX * newErrX) * eta,
                            kMinVar, kMaxVar);
        g.varY = std::clamp(g.varY * (1.0F - eta) + (prevErrY * newErrY) * eta,
                            kMinVar, kMaxVar);
        g.covXY = g.covXY * (1.0F - eta) +
                  0.5F * (prevErrX * newErrY + prevErrY * newErrX) * eta;
        g.refreshDerived();
        const float prevSamples = g.samples;
        g.samples = std::min(kMaxSpatialSamples, g.samples + 1.0F);
        slot.hasLearned = true;
        if (prevSamples == 0.0F || (static_cast<int>(g.samples) % 16) == 0) {
            scoringRevision_++;
        }
    }
};

PinyinPersonalProfile::PinyinPersonalProfile()
    : d_ptr(std::make_unique<PinyinPersonalProfilePrivate>()) {}

PinyinPersonalProfile::~PinyinPersonalProfile() = default;

PinyinPersonalProfile::ScoringBatchGuard::ScoringBatchGuard(
    const PinyinPersonalProfile &profile, std::string_view leadingPrevWord,
    bool suppressPersonal)
    : profile_(&profile) {
    auto *d = profile_->d_ptr.get();
    savedPrevWord_ = d->batchLeadingPrevWord_;
    savedSuppressPersonal_ = d->batchSuppressPersonal_;
    if (d->scoringBatchDepth_++ == 0) {
        d->cachedNowSec_ = nowEpochSec();
    }
    if (!leadingPrevWord.empty()) {
        d->batchLeadingPrevWord_ = leadingPrevWord;
    }
    if (suppressPersonal) {
        d->batchSuppressPersonal_ = true;
    }
}

PinyinPersonalProfile::ScoringBatchGuard::ScoringBatchGuard(
    ScoringBatchGuard &&other) noexcept
    : profile_(other.profile_), savedPrevWord_(other.savedPrevWord_),
      savedSuppressPersonal_(other.savedSuppressPersonal_) {
    other.profile_ = nullptr;
}

PinyinPersonalProfile::ScoringBatchGuard::~ScoringBatchGuard() {
    if (!profile_) {
        return;
    }
    auto *d = profile_->d_ptr.get();
    d->batchLeadingPrevWord_ = savedPrevWord_;
    d->batchSuppressPersonal_ = savedSuppressPersonal_;
    if (d->scoringBatchDepth_ > 0) {
        --d->scoringBatchDepth_;
    }
}

PinyinPersonalProfile::ScoringBatchGuard
PinyinPersonalProfile::beginScoringBatch(std::string_view leadingPrevWord,
                                         bool suppressPersonal) const {
    return ScoringBatchGuard(*this, leadingPrevWord, suppressPersonal);
}

std::string_view PinyinPersonalProfile::batchLeadingPrevWord() const {
    return d_ptr->batchLeadingPrevWord_;
}

bool PinyinPersonalProfile::batchPersonalSuppressed() const {
    return d_ptr->batchSuppressPersonal_;
}

void PinyinPersonalProfile::beginCommitTick() {
    d_ptr->tick_++;
    d_ptr->lastTouchSnapshot_.valid = false;
    d_ptr->lastCommitCandDeltas_.clear();
}

void PinyinPersonalProfile::recordCorrection(
    std::span<const PinyinCorrectionOp> confirmedOps,
    std::span<const PinyinCorrectionOp> rejectedOps,
    PinyinCorrectionFeedback feedback, float confirmationWeight) {
    if (confirmedOps.empty() && rejectedOps.empty() &&
        feedback == PinyinCorrectionFeedback::None) {
        return;
    }
    const uint64_t now = nowEpochSec();
    std::unordered_set<uint32_t> seen;
    auto updateOps = [&](std::span<const PinyinCorrectionOp> ops, float delta) {
        for (const auto &op : ops) {
            const auto key = op.packedKey();
            if (!seen.insert(key).second) {
                continue;
            }
            auto &entry = d_ptr->keyOps_[key];
            const auto previous = d_ptr->effectiveSignedValue(
                entry.score, entry.lastTick, kOpTauTicks, entry.lastEpochSec,
                kOpTauHours);
            entry.score =
                std::clamp(previous + delta, kMinOpScore, kMaxOpScore);
            entry.lastTick = d_ptr->tick_;
            entry.lastEpochSec = now;
        }
    };
    const bool undone = feedback == PinyinCorrectionFeedback::Undone;
    updateOps(confirmedOps, confirmationWeight);
    updateOps(rejectedOps, undone ? -1.8F : -1.25F);

    float delta = 0.0F;
    switch (feedback) {
    case PinyinCorrectionFeedback::Accepted:
        delta = 0.03F;
        break;
    case PinyinCorrectionFeedback::Selected:
        delta = 0.08F;
        break;
    case PinyinCorrectionFeedback::Rejected:
        delta = -0.12F;
        break;
    case PinyinCorrectionFeedback::Undone:
        delta = -0.20F;
        break;
    case PinyinCorrectionFeedback::None:
        break;
    }
    if (delta != 0.0F) {
        const auto tick = d_ptr->correctionLastTick_;
        const auto epoch = d_ptr->correctionLastEpochSec_;
        const auto bias = d_ptr->effectiveSignedValue(
            d_ptr->corrToleranceBias_, tick, kOpTauTicks, epoch, kOpTauHours);
        const auto samples = d_ptr->effectiveValue(
            d_ptr->correctionSamples_, tick, kOpTauTicks, epoch, kOpTauHours);
        d_ptr->corrToleranceBias_ = std::clamp(
            bias + delta, kMinCorrToleranceBias, kMaxCorrToleranceBias);
        d_ptr->correctionSamples_ =
            std::min(samples + 1.0F, kMaxCorrectionSamples);
        d_ptr->correctionLastTick_ = d_ptr->tick_;
        d_ptr->correctionLastEpochSec_ = now;
    }
    if (!rejectedOps.empty() || undone || std::abs(delta) >= 0.08F ||
        confirmationWeight >= 0.85F) {
        d_ptr->scoringRevision_++;
    }
    d_ptr->pruneMapFrecency(d_ptr->keyOps_, kMaxKeyOps, kOpTauTicks,
                            kOpTauHours);
}

float PinyinPersonalProfile::corrToleranceBias() const {
    const auto tick = d_ptr->correctionLastTick_;
    const auto epoch = d_ptr->correctionLastEpochSec_;
    const auto samples = d_ptr->effectiveValue(
        d_ptr->correctionSamples_, tick, kOpTauTicks, epoch, kOpTauHours);
    const auto confidence = std::clamp(
        (samples - kMinCorrectionSamples) /
            (kMaxCorrectionSamples - kMinCorrectionSamples),
        0.0F, 1.0F);
    return confidence * d_ptr->effectiveSignedValue(
                            d_ptr->corrToleranceBias_, tick, kOpTauTicks,
                            epoch, kOpTauHours);
}

float PinyinPersonalProfile::scoreCorrectionOp(
    const PinyinCorrectionOp &op) const {
    if (d_ptr->keyOps_.empty()) {
        return 0.0F;
    }
    auto it = d_ptr->keyOps_.find(op.packedKey());
    if (it == d_ptr->keyOps_.end()) {
        return 0.0F;
    }
    const float eff = d_ptr->effectiveSignedValue(
        it->second.score, it->second.lastTick, kOpTauTicks,
        it->second.lastEpochSec, kOpTauHours);
    return std::clamp(eff * 0.14F, -0.35F, 0.35F);
}

void PinyinPersonalProfile::recordCandidateSelection(
    std::string_view rawInput, std::string_view targetPinyin,
    std::string_view chosenWord, std::string_view skippedTopWord,
    std::string_view skippedTopPinyin, bool wasCorrection,
    bool /*skippedTopWasCorrection*/, std::string_view prevWord) {
    if (chosenWord.empty()) {
        return;
    }
    const bool userSkippedTop =
        !skippedTopWord.empty() && skippedTopWord != chosenWord;
    const bool validPrev =
        !prevWord.empty() && !targetPinyin.empty() &&
        utf8CodePointCount(prevWord) <= 6;
    // Residual Unigram Damping: when a user picks a non-top-1 homophone right
    // after a specific preceding word (e.g. "找" + "shijie" -> "师姐"), put the
    // primary boost into the context-conditioned 'X' table (prevWord, pinyin)
    // and damp the global unigram 'P' boost to 30% so neutral contexts
    // ("这个 shijie") are not hijacked, while repeated cross-context picks
    // still naturally promote the global preference.
    const bool dampUnigram = validPrev && userSkippedTop && !wasCorrection;
    const float gain = userSkippedTop ? 1.5F : 0.6F;
    const float unigramGain = dampUnigram ? 0.12F : gain;
    if (userSkippedTop) {
        d_ptr->scoringRevision_++;
    }

    const uint64_t now = nowEpochSec();
    auto addFrecency = [&](PinyinPersonalProfilePrivate::CandEntry &entry,
                           float amount) {
        if (entry.lastTick > 0 &&
            (d_ptr->tick_ > entry.lastTick || entry.lastEpochSec > 0)) {
            entry.longTerm = d_ptr->effectiveValue(
                entry.longTerm, entry.lastTick, kLongTermTauTicks,
                entry.lastEpochSec, kLongTermTauHours);
            entry.recent = d_ptr->effectiveValue(
                entry.recent, entry.lastTick, kRecentTauTicks,
                entry.lastEpochSec, kRecentTauHours);
        }
        entry.longTerm =
            std::min(kMaxLongTermScore, entry.longTerm + amount * 0.65F);
        entry.recent = std::min(kMaxRecentScore, entry.recent + amount);
        entry.lastTick = d_ptr->tick_;
        entry.lastEpochSec = now;
    };

    auto penalizeFrecency = [&](const std::string &key, float penalty,
                                std::string_view syncPy,
                                std::string_view syncWord,
                                std::string_view syncPrevWord = {}) {
        auto it = d_ptr->candidatePrefs_.find(key);
        if (it == d_ptr->candidatePrefs_.end()) {
            return;
        }
        auto &entry = it->second;
        if (entry.lastTick > 0 &&
            (d_ptr->tick_ > entry.lastTick || entry.lastEpochSec > 0)) {
            entry.longTerm = d_ptr->effectiveValue(
                entry.longTerm, entry.lastTick, kLongTermTauTicks,
                entry.lastEpochSec, kLongTermTauHours);
            entry.recent = d_ptr->effectiveValue(
                entry.recent, entry.lastTick, kRecentTauTicks,
                entry.lastEpochSec, kRecentTauHours);
            entry.lastTick = d_ptr->tick_;
            entry.lastEpochSec = now;
        }
        entry.recent = std::max(0.0F, entry.recent - penalty);
        entry.longTerm = std::max(0.0F, entry.longTerm - penalty * 0.35F);
        if (entry.longTerm < 0.05F && entry.recent < 0.05F) {
            d_ptr->candidatePrefs_.erase(it);
            if (!syncPrevWord.empty() && !syncPy.empty()) {
                d_ptr->syncActiveContextMirror(syncPrevWord, syncPy, syncWord,
                                               nullptr);
            } else if (!syncPy.empty()) {
                d_ptr->syncActiveMirror(syncPy, syncWord, nullptr);
            }
        } else if (!syncPrevWord.empty() && !syncPy.empty()) {
            d_ptr->syncActiveContextMirror(syncPrevWord, syncPy, syncWord,
                                           &entry);
        } else if (!syncPy.empty()) {
            d_ptr->syncActiveMirror(syncPy, syncWord, &entry);
        }
    };

    auto recordDelta = [&](const std::string &key, float addRec, float addLng) {
        for (auto &d : d_ptr->lastCommitCandDeltas_) {
            if (d.key == key) {
                d.addedRecent += addRec;
                d.addedLong += addLng;
                return;
            }
        }
        d_ptr->lastCommitCandDeltas_.push_back({key, addRec, addLng});
    };

    if (!targetPinyin.empty()) {
        const auto pKey = d_ptr->prefKey('P', targetPinyin, chosenWord);
        auto &entry = d_ptr->candidatePrefs_[pKey];
        addFrecency(entry, unigramGain);
        recordDelta(pKey, unigramGain, unigramGain * 0.65F);
        d_ptr->syncActiveMirror(targetPinyin, chosenWord, &entry);

        if (userSkippedTop && !skippedTopPinyin.empty()) {
            // Even under residual unigram damping, apply a gentle global 'P'
            // penalty to the skipped top-1 so repeated cross-context skips
            // eventually unseat a stale unigram favorite.
            const float pPen = dampUnigram ? 0.25F : 0.80F;
            penalizeFrecency(
                d_ptr->prefKey('P', skippedTopPinyin, skippedTopWord),
                pPen, skippedTopPinyin, skippedTopWord);
        }

        if (validPrev) {
            const auto xKey =
                d_ptr->ctxPrefKey('X', prevWord, targetPinyin, chosenWord);
            auto &ctxEntry = d_ptr->candidatePrefs_[xKey];
            const float ctxGain = userSkippedTop ? 2.15F : 0.70F;
            addFrecency(ctxEntry, ctxGain);
            recordDelta(xKey, ctxGain, ctxGain * 0.65F);
            d_ptr->syncActiveContextMirror(prevWord, targetPinyin, chosenWord,
                                           &ctxEntry);
            if (userSkippedTop && !skippedTopPinyin.empty()) {
                penalizeFrecency(
                    d_ptr->ctxPrefKey('X', prevWord, skippedTopPinyin,
                                      skippedTopWord),
                    1.15F, skippedTopPinyin, skippedTopWord, prevWord);
            }
        }
    }

    const bool rawDiffersFromPinyin =
        !rawInput.empty() &&
        (wasCorrection || targetPinyin.empty() ||
         normalizeAlphaLower(rawInput) != normalizeAlphaLower(targetPinyin));
    if (rawDiffersFromPinyin && (wasCorrection || userSkippedTop)) {
        const auto rKey = d_ptr->prefKey('R', rawInput, chosenWord);
        addFrecency(d_ptr->candidatePrefs_[rKey], gain);
        recordDelta(rKey, gain, gain * 0.65F);
        if (userSkippedTop) {
            penalizeFrecency(d_ptr->prefKey('R', rawInput, skippedTopWord), 1.0F,
                             {}, {});
        }
    } else if (rawDiffersFromPinyin) {
        auto existingKey = d_ptr->prefKey('R', rawInput, chosenWord);
        if (auto it = d_ptr->candidatePrefs_.find(existingKey);
            it != d_ptr->candidatePrefs_.end()) {
            addFrecency(it->second, 0.4F);
            recordDelta(existingKey, 0.4F, 0.4F * 0.65F);
        }
    }

    if (!rawInput.empty() && !d_ptr->backtrackPrefs_.empty()) {
        const auto normRaw = normalizeAlphaLower(rawInput);
        if (!normRaw.empty()) {
            std::string prefix;
            prefix.reserve(normRaw.size() + 2);
            prefix.push_back('B');
            prefix.append(d_ptr->prefPrefix_).append(normRaw);
            prefix.push_back('\t');
            for (auto it = d_ptr->backtrackPrefs_.begin();
                 it != d_ptr->backtrackPrefs_.end();) {
                if (it->first.starts_with(prefix) &&
                    std::string_view(it->first).substr(prefix.size()) !=
                        chosenWord) {
                    const float decayed = d_ptr->effectiveValue(
                        it->second.strength, it->second.lastTick,
                        kBacktrackTauTicks, it->second.lastEpochSec,
                        kBacktrackTauHours);
                    it->second.strength = std::max(0.0F, decayed - 1.0F);
                    it->second.lastTick = d_ptr->tick_;
                    it->second.lastEpochSec = now;
                    if (it->second.strength < 0.05F) {
                        it = d_ptr->backtrackPrefs_.erase(it);
                        continue;
                    }
                }
                ++it;
            }
        }
    }

    d_ptr->pruneCandMapIfOverLimit(d_ptr->candidatePrefs_, kMaxCandidatePrefs,
                                   /*syncMirrorOnErase=*/true);
}

void PinyinPersonalProfile::recordContextualCandidatePair(
    std::string_view prevWord, std::string_view targetPinyin,
    std::string_view chosenWord, std::string_view skippedWord) {
    if (prevWord.empty() || targetPinyin.empty() || chosenWord.empty() ||
        utf8CodePointCount(prevWord) > 6) {
        return;
    }
    const uint64_t now = nowEpochSec();
    auto &ctxEntry = d_ptr->candidatePrefs_[d_ptr->ctxPrefKey(
        'X', prevWord, targetPinyin, chosenWord)];
    if (ctxEntry.lastTick > 0 &&
        (d_ptr->tick_ > ctxEntry.lastTick || ctxEntry.lastEpochSec > 0)) {
        ctxEntry.longTerm = d_ptr->effectiveValue(
            ctxEntry.longTerm, ctxEntry.lastTick, kLongTermTauTicks,
            ctxEntry.lastEpochSec, kLongTermTauHours);
        ctxEntry.recent = d_ptr->effectiveValue(
            ctxEntry.recent, ctxEntry.lastTick, kRecentTauTicks,
            ctxEntry.lastEpochSec, kRecentTauHours);
    }
    const float gain =
        (!skippedWord.empty() && skippedWord != chosenWord) ? 1.80F : 0.70F;
    ctxEntry.longTerm =
        std::min(kMaxLongTermScore, ctxEntry.longTerm + gain * 0.65F);
    ctxEntry.recent = std::min(kMaxRecentScore, ctxEntry.recent + gain);
    ctxEntry.lastTick = d_ptr->tick_;
    ctxEntry.lastEpochSec = now;
    d_ptr->syncActiveContextMirror(prevWord, targetPinyin, chosenWord,
                                   &ctxEntry);

    if (!skippedWord.empty() && skippedWord != chosenWord) {
        const auto negKey =
            d_ptr->ctxPrefKey('X', prevWord, targetPinyin, skippedWord);
        if (auto it = d_ptr->candidatePrefs_.find(negKey);
            it != d_ptr->candidatePrefs_.end()) {
            auto &e = it->second;
            if (e.lastTick > 0 &&
                (d_ptr->tick_ > e.lastTick || e.lastEpochSec > 0)) {
                e.longTerm = d_ptr->effectiveValue(
                    e.longTerm, e.lastTick, kLongTermTauTicks, e.lastEpochSec,
                    kLongTermTauHours);
                e.recent = d_ptr->effectiveValue(
                    e.recent, e.lastTick, kRecentTauTicks, e.lastEpochSec,
                    kRecentTauHours);
            }
            e.recent = std::max(0.0F, e.recent - 1.0F);
            e.longTerm = std::max(0.0F, e.longTerm - 0.35F);
            e.lastTick = d_ptr->tick_;
            e.lastEpochSec = now;
            if (e.longTerm < 0.05F && e.recent < 0.05F) {
                d_ptr->candidatePrefs_.erase(it);
                d_ptr->syncActiveContextMirror(prevWord, targetPinyin,
                                               skippedWord, nullptr);
            } else {
                d_ptr->syncActiveContextMirror(prevWord, targetPinyin,
                                               skippedWord, &e);
            }
        }
    }
    d_ptr->scoringRevision_++;
    d_ptr->pruneCandMapIfOverLimit(d_ptr->candidatePrefs_, kMaxCandidatePrefs,
                                   /*syncMirrorOnErase=*/true);
}

void PinyinPersonalProfile::recordSkippedCandidates(
    std::string_view rawInput,
    std::span<const std::pair<std::string, std::string>> skippedPinyinWords,
    std::string_view prevWord) {
    if (skippedPinyinWords.empty()) {
        return;
    }
    const uint64_t now = nowEpochSec();
    const bool validPrev =
        !prevWord.empty() && utf8CodePointCount(prevWord) <= 6;
    const size_t maxApply = std::min<size_t>(skippedPinyinWords.size(), 3);
    bool modified = false;
    for (size_t idx = 0; idx < maxApply; ++idx) {
        const auto &[py, word] = skippedPinyinWords[idx];
        if (word.empty()) {
            continue;
        }
        const float blame = 0.45F / static_cast<float>(idx + 2);
        auto applyBlame = [&](const std::string &key, std::string_view syncPy,
                              std::string_view syncPrev = {}) {
            auto it = d_ptr->candidatePrefs_.find(key);
            if (it == d_ptr->candidatePrefs_.end()) {
                return;
            }
            auto &entry = it->second;
            if (entry.lastTick > 0 &&
                (d_ptr->tick_ > entry.lastTick || entry.lastEpochSec > 0)) {
                entry.longTerm = d_ptr->effectiveValue(
                    entry.longTerm, entry.lastTick, kLongTermTauTicks,
                    entry.lastEpochSec, kLongTermTauHours);
                entry.recent = d_ptr->effectiveValue(
                    entry.recent, entry.lastTick, kRecentTauTicks,
                    entry.lastEpochSec, kRecentTauHours);
            }
            entry.recent = std::max(0.0F, entry.recent - blame);
            entry.longTerm = std::max(0.0F, entry.longTerm - blame * 0.25F);
            entry.lastTick = d_ptr->tick_;
            entry.lastEpochSec = now;
            modified = true;
            if (entry.longTerm < 0.05F && entry.recent < 0.05F) {
                d_ptr->candidatePrefs_.erase(it);
                if (!syncPrev.empty() && !syncPy.empty()) {
                    d_ptr->syncActiveContextMirror(syncPrev, syncPy, word,
                                                   nullptr);
                } else if (!syncPy.empty()) {
                    d_ptr->syncActiveMirror(syncPy, word, nullptr);
                }
            } else if (!syncPrev.empty() && !syncPy.empty()) {
                d_ptr->syncActiveContextMirror(syncPrev, syncPy, word, &entry);
            } else if (!syncPy.empty()) {
                d_ptr->syncActiveMirror(syncPy, word, &entry);
            }
        };
        if (!py.empty()) {
            applyBlame(d_ptr->prefKey('P', py, word), py);
            if (validPrev) {
                applyBlame(d_ptr->ctxPrefKey('X', prevWord, py, word), py,
                           prevWord);
            }
        }
        if (!rawInput.empty()) {
            applyBlame(d_ptr->prefKey('R', rawInput, word), {});
        }
    }
    if (modified) {
        d_ptr->scoringRevision_++;
    }
}

float PinyinPersonalProfile::scoreNodePinyinPrefEncoded(
    std::string_view encodedPinyin, std::string_view word) const {
    if (d_ptr->batchSuppressPersonal_ || d_ptr->encodedPinyinPrefs_.empty() ||
        encodedPinyin.empty() || word.empty()) {
        return 0.0F;
    }
    auto it = d_ptr->findPref(d_ptr->encodedPinyinPrefs_, 'E', encodedPinyin, word);
    if (it == d_ptr->encodedPinyinPrefs_.end()) {
        return 0.0F;
    }
    const float l = d_ptr->effectiveValue(
        it->second.longTerm, it->second.lastTick, kLongTermTauTicks,
        it->second.lastEpochSec, kLongTermTauHours);
    const float r = d_ptr->effectiveValue(
        it->second.recent, it->second.lastTick, kRecentTauTicks,
        it->second.lastEpochSec, kRecentTauHours);
    return std::min(1.35F, std::log1p(l) * 0.50F + r * 0.25F);
}

bool PinyinPersonalProfile::hasEncodedContextualPrefs() const {
    return !d_ptr->encodedContextPrefs_.empty();
}

float PinyinPersonalProfile::scoreNodeContextualEncoded(
    std::string_view prevWord, std::string_view encodedPinyin,
    std::string_view word) const {
    if (d_ptr->batchSuppressPersonal_ || d_ptr->encodedContextPrefs_.empty() ||
        prevWord.empty() || encodedPinyin.empty() || word.empty()) {
        return 0.0F;
    }
    auto it = d_ptr->findCtxPref(d_ptr->encodedContextPrefs_, 'Y', prevWord,
                                 encodedPinyin, word);
    if (it == d_ptr->encodedContextPrefs_.end()) {
        return 0.0F;
    }
    const float l = d_ptr->effectiveValue(
        it->second.longTerm, it->second.lastTick, kLongTermTauTicks,
        it->second.lastEpochSec, kLongTermTauHours);
    const float r = d_ptr->effectiveValue(
        it->second.recent, it->second.lastTick, kRecentTauTicks,
        it->second.lastEpochSec, kRecentTauHours);
    const float wPref =
        d_ptr->twin_.enabled()
            ? d_ptr->twin_.rerankWeight(PinyinUserTwin::RerankMode::Compose,
                                        PinyinUserTwin::RerankChannel::Pref)
            : 1.0F;
    return std::min(2.15F, (std::log1p(l) * 0.85F + r * 0.52F) * wPref);
}

float PinyinPersonalProfile::scoreContextualCandidate(
    std::string_view prevWord, std::string_view targetPinyin,
    std::string_view word) const {
    if (d_ptr->candidatePrefs_.empty() || prevWord.empty() ||
        targetPinyin.empty() || word.empty()) {
        return 0.0F;
    }
    auto it = d_ptr->findCtxPref(d_ptr->candidatePrefs_, 'X', prevWord,
                                 targetPinyin, word);
    if (it == d_ptr->candidatePrefs_.end()) {
        return 0.0F;
    }
    const float l = d_ptr->effectiveValue(
        it->second.longTerm, it->second.lastTick, kLongTermTauTicks,
        it->second.lastEpochSec, kLongTermTauHours);
    const float r = d_ptr->effectiveValue(
        it->second.recent, it->second.lastTick, kRecentTauTicks,
        it->second.lastEpochSec, kRecentTauHours);
    return std::min(2.85F, std::log1p(l) * 1.05F + r * 0.72F);
}

float PinyinPersonalProfile::scoreNodeLatticeBoost(
    std::string_view encodedPinyin, std::string_view word) const {
    if (d_ptr->batchSuppressPersonal_ || word.empty()) {
        return 0.0F;
    }
    const float wPref =
        d_ptr->twin_.enabled()
            ? d_ptr->twin_.rerankWeight(PinyinUserTwin::RerankMode::Compose,
                                        PinyinUserTwin::RerankChannel::Pref)
            : 1.0F;
    const float wEph =
        d_ptr->twin_.enabled()
            ? d_ptr->twin_.rerankWeight(PinyinUserTwin::RerankMode::Compose,
                                        PinyinUserTwin::RerankChannel::Ephemeral)
            : 1.0F;
    float boost = scoreNodePinyinPrefEncoded(encodedPinyin, word) * wPref;
    // Multi-char words get word-level Mio-HBT UserTwin (Persona + 128-dim Topic
    // + HPYP) and L0 ephemeral entity rescue directly inside the Lattice!
    if (utf8CodePointCount(word) >= 2) {
        if (d_ptr->twin_.enabled()) {
            const float twinBoost = d_ptr->twin_.scoreCandidateTwinFast(
                word, d_ptr->currentEpochSec());
            if (twinBoost > 0.01F) {
                boost += twinBoost * 0.85F;
            }
        }
        if (!d_ptr->ephemeralEntities_.empty()) {
            const float eph = scoreEphemeralEntity(word) * wEph;
            if (eph > 0.01F) {
                boost += std::min(1.35F, eph * 0.75F);
            }
        }
    }
    return std::min(2.10F, boost);
}

float PinyinPersonalProfile::scoreCandidate(std::string_view rawInput,
                                            std::string_view targetPinyin,
                                            std::string_view word,
                                            bool includeRawPref,
                                            bool includePinyinPref) const {
    if (d_ptr->candidatePrefs_.empty() || word.empty()) {
        return 0.0F;
    }
    float boost = 0.0F;
    if (includePinyinPref && !targetPinyin.empty()) {
        auto it = d_ptr->findPref(d_ptr->candidatePrefs_, 'P', targetPinyin, word);
        if (it != d_ptr->candidatePrefs_.end()) {
            const float l = d_ptr->effectiveValue(
                it->second.longTerm, it->second.lastTick, kLongTermTauTicks,
                it->second.lastEpochSec, kLongTermTauHours);
            const float r = d_ptr->effectiveValue(
                it->second.recent, it->second.lastTick, kRecentTauTicks,
                it->second.lastEpochSec, kRecentTauHours);
            boost += std::min(2.60F, std::log1p(l) * 0.85F + r * 0.45F);
        }
    }
    if (includeRawPref && !rawInput.empty()) {
        auto it = d_ptr->findPref(d_ptr->candidatePrefs_, 'R', rawInput, word);
        if (it != d_ptr->candidatePrefs_.end()) {
            const float l = d_ptr->effectiveValue(
                it->second.longTerm, it->second.lastTick, kLongTermTauTicks,
                it->second.lastEpochSec, kLongTermTauHours);
            const float r = d_ptr->effectiveValue(
                it->second.recent, it->second.lastTick, kRecentTauTicks,
                it->second.lastEpochSec, kRecentTauHours);
            boost += std::min(3.00F, std::log1p(l) * 0.90F + r * 0.55F);
        }
    }
    return boost;
}

float PinyinPersonalProfile::rawPreferenceHits(std::string_view rawInput,
                                               std::string_view word) const {
    if (d_ptr->candidatePrefs_.empty() || rawInput.empty() || word.empty()) {
        return 0.0F;
    }
    auto it = d_ptr->findPref(d_ptr->candidatePrefs_, 'R', rawInput, word);
    if (it == d_ptr->candidatePrefs_.end()) {
        return 0.0F;
    }
    const float l = d_ptr->effectiveValue(
        it->second.longTerm, it->second.lastTick, kLongTermTauTicks,
        it->second.lastEpochSec, kLongTermTauHours);
    const float r = d_ptr->effectiveValue(
        it->second.recent, it->second.lastTick, kRecentTauTicks,
        it->second.lastEpochSec, kRecentTauHours);
    return std::log1p(l) * 0.85F + r;
}

float PinyinPersonalProfile::pinyinPreferenceHits(std::string_view targetPinyin,
                                                  std::string_view word) const {
    if (d_ptr->candidatePrefs_.empty() || targetPinyin.empty() ||
        word.empty()) {
        return 0.0F;
    }
    auto it = d_ptr->findPref(d_ptr->candidatePrefs_, 'P', targetPinyin, word);
    if (it == d_ptr->candidatePrefs_.end()) {
        return 0.0F;
    }
    const float l = d_ptr->effectiveValue(
        it->second.longTerm, it->second.lastTick, kLongTermTauTicks,
        it->second.lastEpochSec, kLongTermTauHours);
    const float r = d_ptr->effectiveValue(
        it->second.recent, it->second.lastTick, kRecentTauTicks,
        it->second.lastEpochSec, kRecentTauHours);
    return std::log1p(l) * 0.85F + r;
}

bool PinyinPersonalProfile::recordBacktrackCorrection(
    std::string_view failedRaw, std::string_view finalRaw,
    std::string_view targetPinyin, std::string_view chosenWord,
    bool learnKeyOps) {
    if (chosenWord.empty()) {
        return false;
    }
    const auto normFailed = normalizeAlphaLower(failedRaw);
    auto normTarget = normalizeAlphaLower(targetPinyin);
    if (normTarget.empty()) {
        normTarget = normalizeAlphaLower(finalRaw);
    }
    const auto analysis = analyzeBacktrackSimilarity(normFailed, normTarget);
    if (!analysis.valid) {
        return false;
    }

    const uint64_t now = nowEpochSec();
    if (learnKeyOps && !analysis.ops.empty()) {
        recordCorrection(analysis.ops, {}, PinyinCorrectionFeedback::None,
                         0.9F * analysis.similarity);
    }

    auto key = d_ptr->prefKey('B', normFailed, chosenWord);
    auto &entry = d_ptr->backtrackPrefs_[std::move(key)];
    if (!targetPinyin.empty()) {
        entry.targetPinyin.assign(targetPinyin);
    }
    if (entry.lastTick > 0 &&
        (d_ptr->tick_ > entry.lastTick || entry.lastEpochSec > 0)) {
        entry.strength = d_ptr->effectiveValue(
            entry.strength, entry.lastTick, kBacktrackTauTicks,
            entry.lastEpochSec, kBacktrackTauHours);
    }
    entry.strength = std::min(kMaxBacktrackScore,
                              entry.strength + 1.8F * analysis.similarity);
    entry.lastTick = d_ptr->tick_;
    entry.lastEpochSec = now;
    d_ptr->scoringRevision_++;
    d_ptr->pruneMapFrecency(d_ptr->backtrackPrefs_, kMaxBacktrackPrefs,
                            kBacktrackTauTicks, kBacktrackTauHours);
    return true;
}

float PinyinPersonalProfile::scoreBacktrackMatch(
    std::string_view rawInput, std::string_view targetPinyin,
    std::string_view word) const {
    if (d_ptr->backtrackPrefs_.empty() || rawInput.empty() || word.empty()) {
        return 0.0F;
    }
    auto it = d_ptr->findPref(d_ptr->backtrackPrefs_, 'B', rawInput, word);
    if (it == d_ptr->backtrackPrefs_.end()) {
        return 0.0F;
    }
    const float strength = d_ptr->effectiveValue(
        it->second.strength, it->second.lastTick, kBacktrackTauTicks,
        it->second.lastEpochSec, kBacktrackTauHours);
    if (strength <= 0.0F) {
        return 0.0F;
    }
    float multiplier = 1.90F;
    if (!it->second.targetPinyin.empty() && !targetPinyin.empty() &&
        it->second.targetPinyin != targetPinyin) {
        multiplier = 1.25F;
    }
    return std::min(4.20F, strength * multiplier);
}

float PinyinPersonalProfile::backtrackMatchStrength(
    std::string_view rawInput, std::string_view word) const {
    if (d_ptr->backtrackPrefs_.empty() || rawInput.empty() || word.empty()) {
        return 0.0F;
    }
    auto it = d_ptr->findPref(d_ptr->backtrackPrefs_, 'B', rawInput, word);
    if (it == d_ptr->backtrackPrefs_.end()) {
        return 0.0F;
    }
    return d_ptr->effectiveValue(it->second.strength, it->second.lastTick,
                                 kBacktrackTauTicks, it->second.lastEpochSec,
                                 kBacktrackTauHours);
}

std::vector<PinyinPersonalProfile::BacktrackInjection>
PinyinPersonalProfile::backtrackMatchesForRaw(std::string_view rawInput,
                                              size_t maxResults) const {
    std::vector<BacktrackInjection> out;
    if (maxResults == 0 || d_ptr->backtrackPrefs_.empty() ||
        rawInput.size() < 2) {
        return out;
    }
    const auto normRaw = normalizeAlphaLower(rawInput);
    if (normRaw.size() < 2) {
        return out;
    }
    std::string prefix;
    prefix.reserve(normRaw.size() + 2);
    prefix.push_back('B');
    prefix.append(d_ptr->prefPrefix_).append(normRaw);
    prefix.push_back('\t');
    for (const auto &[key, entry] : d_ptr->backtrackPrefs_) {
        if (!key.starts_with(prefix) || entry.targetPinyin.empty()) {
            continue;
        }
        const float eff = d_ptr->effectiveValue(
            entry.strength, entry.lastTick, kBacktrackTauTicks,
            entry.lastEpochSec, kBacktrackTauHours);
        if (eff < 0.35F) {
            continue;
        }
        out.push_back(BacktrackInjection{key.substr(prefix.size()),
                                         entry.targetPinyin,
                                         std::min(4.20F, eff * 1.90F)});
    }
    std::sort(out.begin(), out.end(), [](const auto &a, const auto &b) {
        return a.score != b.score ? a.score > b.score : a.word < b.word;
    });
    if (out.size() > maxResults) {
        out.resize(maxResults);
    }
    return out;
}

std::vector<PinyinPersonalProfile::BacktrackSubstringRewrite>
PinyinPersonalProfile::backtrackSubstringRewrites(std::string_view rawInput,
                                                  size_t maxResults) const {
    std::vector<BacktrackSubstringRewrite> out;
    if (maxResults == 0 || d_ptr->backtrackPrefs_.empty() ||
        rawInput.size() < 5 || rawInput.size() > 24) {
        return out;
    }
    const auto normRaw = normalizeAlphaLower(rawInput);
    if (normRaw.size() != rawInput.size() || normRaw.size() < 5) {
        return out;
    }
    std::string scopeStart;
    scopeStart.reserve(d_ptr->prefPrefix_.size() + 1);
    scopeStart.push_back('B');
    scopeStart.append(d_ptr->prefPrefix_);
    std::unordered_set<std::string> seenRewritten;
    for (const auto &[key, entry] : d_ptr->backtrackPrefs_) {
        if (entry.targetPinyin.empty() || !key.starts_with(scopeStart)) {
            continue;
        }
        std::string_view rest(key.data() + scopeStart.size(),
                              key.size() - scopeStart.size());
        if (d_ptr->prefPrefix_.empty() &&
            rest.find(PinyinPersonalProfilePrivate::scopeSep) !=
                std::string_view::npos) {
            continue;
        }
        const auto tab = rest.find('\t');
        if (tab == std::string_view::npos || tab < 4 ||
            tab >= normRaw.size()) {
            continue;
        }
        const std::string_view failedPart = rest.substr(0, tab);
        const std::string_view word = rest.substr(tab + 1);
        if (word.empty()) {
            continue;
        }
        const size_t pos = normRaw.find(failedPart);
        if (pos == std::string::npos) {
            continue;
        }
        const float eff = d_ptr->effectiveValue(
            entry.strength, entry.lastTick, kBacktrackTauTicks,
            entry.lastEpochSec, kBacktrackTauHours);
        if (eff < 0.65F) {
            continue;
        }
        const auto strippedTarget = normalizeAlphaLower(entry.targetPinyin);
        if (strippedTarget.size() < 2 || strippedTarget == failedPart) {
            continue;
        }
        std::string rewritten;
        rewritten.reserve(normRaw.size() - failedPart.size() +
                          strippedTarget.size());
        rewritten.append(normRaw.data(), pos);
        rewritten.append(strippedTarget);
        rewritten.append(normRaw.data() + pos + failedPart.size(),
                         normRaw.size() - pos - failedPart.size());
        if (rewritten == normRaw || !seenRewritten.insert(rewritten).second) {
            continue;
        }
        out.push_back(BacktrackSubstringRewrite{
            std::move(rewritten), std::string(word), entry.targetPinyin,
            std::min(3.60F, eff * 1.65F) +
                static_cast<float>(failedPart.size()) * 0.08F});
    }
    std::sort(out.begin(), out.end(), [](const auto &a, const auto &b) {
        return a.score != b.score ? a.score > b.score : a.word < b.word;
    });
    if (out.size() > maxResults) {
        out.resize(maxResults);
    }
    return out;
}

void PinyinPersonalProfile::recordEditorReplacement(std::string_view before,
                                                    std::string_view after,
                                                    std::string_view pinyin,
                                                    std::string_view prevWord) {
    if (before.empty() || after.empty() || before == after) {
        return;
    }
    // Always learn casing fixes (e.g. ios -> iOS) even without pinyin.
    observeMixedWord(after);
    // Only touch pinyin preferences or UserTwin persona when the caller
    // verified a shared pinyin reading (or pure ASCII case-only edit),
    // preventing non-homophone edits (e.g. 世界 -> 朋友) from polluting
    // candidatePrefs_ or current persona.
    if (pinyin.empty()) {
        bool asciiCaseOnly = (before.size() == after.size());
        for (size_t i = 0; asciiCaseOnly && i < before.size(); ++i) {
            const unsigned char b = static_cast<unsigned char>(before[i]);
            const unsigned char a = static_cast<unsigned char>(after[i]);
            if (b >= 0x80 || a >= 0x80 ||
                toLowerAscii(static_cast<char>(b)) !=
                    toLowerAscii(static_cast<char>(a))) {
                asciiCaseOnly = false;
            }
        }
        if (asciiCaseOnly) {
            d_ptr->twin_.observeEditorEdit(before, after);
            d_ptr->scoringRevision_++;
        }
        return;
    }
    d_ptr->twin_.observeEditorEdit(before, after);
    if (d_ptr->history_ &&
        d_ptr->history_->rawUnigramFrequency({before, ""}) == 1) {
        d_ptr->history_->forget(before);
    }
    const bool validPrev = !prevWord.empty() && utf8CodePointCount(prevWord) <= 6;
    const uint64_t now = nowEpochSec();
    auto &pos = d_ptr->candidatePrefs_[d_ptr->prefKey('P', pinyin, after)];
    if (pos.lastTick > 0 &&
        (d_ptr->tick_ > pos.lastTick || pos.lastEpochSec > 0)) {
        pos.longTerm = d_ptr->effectiveValue(
            pos.longTerm, pos.lastTick, kLongTermTauTicks, pos.lastEpochSec,
            kLongTermTauHours);
        pos.recent = d_ptr->effectiveValue(
            pos.recent, pos.lastTick, kRecentTauTicks, pos.lastEpochSec,
            kRecentTauHours);
    }
    pos.longTerm = std::min(kMaxLongTermScore,
                            pos.longTerm + (validPrev ? 0.40F : 0.90F));
    pos.recent =
        std::min(kMaxRecentScore, pos.recent + (validPrev ? 0.55F : 1.40F));
    pos.lastTick = d_ptr->tick_;
    pos.lastEpochSec = now;
    d_ptr->syncActiveMirror(pinyin, after, &pos);

    auto negKey = d_ptr->prefKey('P', pinyin, before);
    if (auto it = d_ptr->candidatePrefs_.find(negKey);
        it != d_ptr->candidatePrefs_.end()) {
        auto &old = it->second;
        old.recent = d_ptr->effectiveValue(old.recent, old.lastTick, kRecentTauTicks,
                                            old.lastEpochSec, kRecentTauHours);
        old.longTerm = d_ptr->effectiveValue(old.longTerm, old.lastTick, kLongTermTauTicks,
                                              old.lastEpochSec, kLongTermTauHours);
        it->second.recent =
            std::max(0.0F, it->second.recent - (validPrev ? 0.45F : 1.20F));
        it->second.longTerm =
            std::max(0.0F, it->second.longTerm - (validPrev ? 0.20F : 0.50F));
        it->second.lastTick = d_ptr->tick_;
        it->second.lastEpochSec = now;
        if (it->second.longTerm < 0.05F && it->second.recent < 0.05F) {
            d_ptr->candidatePrefs_.erase(it);
            d_ptr->syncActiveMirror(pinyin, before, nullptr);
        } else {
            d_ptr->syncActiveMirror(pinyin, before, &it->second);
        }
    }
    if (validPrev) {
        recordContextualCandidatePair(prevWord, pinyin, after, before);
    } else {
        d_ptr->pruneCandMapIfOverLimit(d_ptr->candidatePrefs_,
                                       kMaxCandidatePrefs,
                                       /*syncMirrorOnErase=*/true);
        d_ptr->scoringRevision_++;
    }
}

PinyinPersonalProfile::UnifiedPersonalScore
PinyinPersonalProfile::scoreUnifiedCandidate(
    std::string_view rawInput, std::string_view targetPinyin,
    std::string_view word, bool useCandLearn, bool useBacktrackLearn,
    float alreadyAppliedLatticeBoost, bool isSingleNode,
    float contextualScore, float alreadyAppliedCtxY,
    float nodeTwinResidual, size_t nodeCount) const {
    if (word.empty()) {
        return {};
    }
    float habit = 0.0F;
    float rescue = 0.0F;

    const float wPref =
        d_ptr->twin_.enabled()
            ? d_ptr->twin_.rerankWeight(PinyinUserTwin::RerankMode::Compose,
                                        PinyinUserTwin::RerankChannel::Pref)
            : 1.0F;
    const float wEph =
        d_ptr->twin_.enabled()
            ? d_ptr->twin_.rerankWeight(PinyinUserTwin::RerankMode::Compose,
                                        PinyinUserTwin::RerankChannel::Ephemeral)
            : 1.0F;

    if (useCandLearn && !d_ptr->ephemeralEntities_.empty()) {
        rescue = std::max(rescue, scoreEphemeralEntity(word) * wEph);
    }
    if (useCandLearn) {
        const float scoreP =
            scoreCandidate({}, targetPinyin, word, false, true);
        const float scoreR = scoreCandidate(rawInput, {}, word, true, false);
        // For multi-node sentences, `alreadyAppliedLatticeBoost` already
        // incorporates node-level 'Y' contextual scores (`alreadyAppliedCtxY`).
        // Add only the positive residual (full 'X' minus lattice 'Y') so
        // multi-node contextual transitions are never double-counted.
        const float clampedCtx = std::clamp(contextualScore, 0.0F, 2.65F);
        const float effectiveCtx =
            isSingleNode ? clampedCtx
                         : std::max(0.0F, clampedCtx - alreadyAppliedCtxY);
        const float rawHabit =
            (std::max(scoreP, scoreR) + 0.20F * std::min(scoreP, scoreR) +
             effectiveCtx) *
            wPref;
        habit = rawHabit <= 2.40F
                    ? rawHabit
                    : (2.40F + 0.55F * std::log1p(rawHabit - 2.40F));
        // Add Mio-HBT Hierarchical Bayesian Twin residual (Latent Persona BMA +
        // Private Semantic Field + HPYP prior), counterfactual-gated.
        // Skip single-character words so word-keyed HPYP priors never leak
        // across polyphone readings (e.g. "hui" -> "会" leaking into "kuai").
        if (utf8CodePointCount(word) >= 2) {
            const float wholeTwin =
                d_ptr->twin_.scoreCandidateTwin(word, d_ptr->currentEpochSec())
                    .total;
            const float effectiveTwin =
                isSingleNode ? wholeTwin
                             : std::max(wholeTwin, nodeTwinResidual);
            if (effectiveTwin > 0.01F) {
                habit += effectiveTwin;
            }
        }
    }
    if (useBacktrackLearn && !d_ptr->backtrackPrefs_.empty()) {
        rescue = std::max(
            rescue,
            std::min(2.40F,
                     scoreBacktrackMatch(rawInput, targetPinyin, word) * 0.85F));
    }
    const float rawTotal = habit + rescue;
    if (isSingleNode) {
        if (rawTotal <= 1e-4F) {
            return {0.0F, -alreadyAppliedLatticeBoost};
        }
        const float total = 3.40F * std::tanh(rawTotal / 3.40F);
        return {total, total - alreadyAppliedLatticeBoost};
    }
    // For multi-node sentences, preserve component node preferences already
    // applied in the lattice with a node-count-scaled ceiling so multi-word
    // personalized sentences are never penalized when rawTotal == 0.
    const float multiCap =
        3.40F + 0.65F * static_cast<float>(
                            std::min<size_t>(3, nodeCount > 1 ? nodeCount - 1 : 0));
    const float combinedRaw = alreadyAppliedLatticeBoost + rawTotal;
    if (combinedRaw <= 1e-4F) {
        return {0.0F, 0.0F};
    }
    float total = multiCap * std::tanh(combinedRaw / multiCap);
    const float floorPreserved = std::min(alreadyAppliedLatticeBoost, multiCap);
    if (total < floorPreserved) {
        total = floorPreserved;
    }
    return {total, total - alreadyAppliedLatticeBoost};
}

bool PinyinPersonalProfile::recordTouchCommit(
    std::string_view rawInput, std::string_view targetPinyin,
    std::span<const PinyinTapHint> tapHints, bool isShuangpin,
    bool wasCorrection, bool skipTwinMotor,
    const ShuangpinProfile *spProfile) {
    d_ptr->lastTouchSnapshot_.valid = false;
    if (rawInput.empty() || tapHints.size() != rawInput.size()) {
        return false;
    }
    std::vector<size_t> rawIdx;
    rawIdx.reserve(rawInput.size());
    std::string rawAlpha;
    rawAlpha.reserve(rawInput.size());
    for (size_t i = 0; i < rawInput.size(); ++i) {
        const char lc = toLowerAscii(rawInput[i]);
        const bool spValid =
            isShuangpin && spProfile && spProfile->validInput().contains(lc);
        if (isAsciiLower(lc) || spValid) {
            rawAlpha.push_back(lc);
            rawIdx.push_back(i);
        }
    }
    if (rawAlpha.empty()) {
        return false;
    }

    const size_t snapPostureIdx = postureIndex(d_ptr->activePosture_);
    PinyinPersonalProfilePrivate::TouchUndoSnapshot snap{
        false, snapPostureIdx, d_ptr->spatialSlots_[snapPostureIdx],
        d_ptr->physicalCals_[snapPostureIdx]};

    const bool useTwinSpatial =
        d_ptr->twin_.enabled() && d_ptr->twin_.channelEnabled("kalman");
    std::vector<PinyinUserTwin::AlignedTap> twinTaps;
    twinTaps.reserve(rawAlpha.size());

    bool observedAny = false;
    char lastIntendedCh = '\0';
    auto feedPair = [&](size_t alphaPos, char trueCh, bool confidentIntentional,
                        bool isSwap = false) {
        if (alphaPos >= rawIdx.size()) {
            return;
        }
        const size_t tapPos = rawIdx[alphaPos];
        const auto &h = tapHints[tapPos];
        const char prevCh = lastIntendedCh;
        if (isAsciiLower(trueCh)) {
            lastIntendedCh = trueCh;
        } else {
            lastIntendedCh = '\0';
        }
        if (h.hasNormPos && isAsciiLower(trueCh)) {
            if (!useTwinSpatial) {
                d_ptr->observeSingleTap(trueCh, h.normX, h.normY);
            }
            twinTaps.push_back(
                PinyinUserTwin::AlignedTap{trueCh, prevCh, h, isSwap});
            if (confidentIntentional && !wasCorrection && !isSwap) {
                auto pos = canonicalQwertyPos(trueCh);
                if (pos && std::abs(h.normX - pos->x) <= 0.85F &&
                    std::abs(h.normY - pos->y) <= 0.85F) {
                    d_ptr->activePhysicalCal().observe(h);
                }
            }
            observedAny = true;
        }
    };

    auto finishCommit = [&]() -> bool {
        if (observedAny) {
            snap.valid = true;
            d_ptr->lastTouchSnapshot_ = std::move(snap);
            if (!skipTwinMotor && !twinTaps.empty()) {
                d_ptr->twin_.observeAlignedTaps(
                    twinTaps,
                    d_ptr->activePosture_ == TouchPosture::Landscape,
                    /*recordUndoSnap=*/true,
                    /*evalCounterfactual=*/true);
            }
        }
        return observedAny;
    };

    if (isShuangpin) {
        // When Shuangpin correction occurred and ShuangpinProfile + targetPinyin
        // are available, reverse-map each target syllable to the intended
        // Shuangpin 2-key pair closest to rawAlpha so Gaussians train on the
        // *intended* key instead of the wrong typed key!
        std::string intendedSp;
        if (spProfile && !targetPinyin.empty() && rawAlpha.size() >= 2 &&
            (rawAlpha.size() % 2) == 0) {
            std::vector<std::string_view> syls;
            size_t p = 0;
            while (p < targetPinyin.size()) {
                const auto sep = targetPinyin.find('\'', p);
                const auto part = sep == std::string_view::npos
                                      ? targetPinyin.substr(p)
                                      : targetPinyin.substr(p, sep - p);
                if (!part.empty()) syls.push_back(part);
                if (sep == std::string_view::npos) break;
                p = sep + 1;
            }
            if (syls.size() * 2 == rawAlpha.size()) {
                bool allMapped = true;
                intendedSp.reserve(rawAlpha.size());
                const auto &tbl = spProfile->table();
                for (size_t s = 0; s < syls.size(); ++s) {
                    const char r0 = rawAlpha[s * 2];
                    const char r1 = rawAlpha[s * 2 + 1];
                    const auto exactSyls =
                        PinyinEncoder::stringToSyllablesWithFuzzyFlags(
                            syls[s], nullptr, PinyinFuzzyFlag::None);
                    PinyinInitial tInit = PinyinInitial::Invalid;
                    PinyinFinal tFin = PinyinFinal::Invalid;
                    for (const auto &[ini, fns] : exactSyls) {
                        for (const auto &[fn, fl] : fns) {
                            if (fl == PinyinFuzzyFlag::None) {
                                tInit = ini;
                                tFin = fn;
                                break;
                            }
                        }
                        if (tInit != PinyinInitial::Invalid) break;
                    }
                    if (tInit == PinyinInitial::Invalid) {
                        allMapped = false;
                        break;
                    }
                    const PinyinSyllable targetSyl(tInit, tFin);
                    std::string bestCode;
                    int bestDiff = 99;
                    for (const auto &[code, mapSyls] : tbl) {
                        if (code.size() != 2) continue;
                        bool exactHit = false;
                        for (auto [it, end] = mapSyls.equal_range(targetSyl);
                             it != end; ++it) {
                            if (it->second == PinyinFuzzyFlag::None) {
                                exactHit = true;
                                break;
                            }
                        }
                        if (!exactHit) continue;
                        const int diff =
                            (toLowerAscii(code[0]) != r0 ? 1 : 0) +
                            (toLowerAscii(code[1]) != r1 ? 1 : 0);
                        if (diff < bestDiff) {
                            bestDiff = diff;
                            bestCode = code;
                        }
                    }
                    if (bestCode.size() != 2) {
                        allMapped = false;
                        break;
                    }
                    intendedSp.push_back(toLowerAscii(bestCode[0]));
                    intendedSp.push_back(toLowerAscii(bestCode[1]));
                }
                if (!allMapped) {
                    intendedSp.clear();
                }
            }
        }

        // Never train wrong typed keys as ground truth when Shuangpin
        // correction occurred and reverse mapping to intendedSp failed!
        if (wasCorrection && intendedSp.empty()) {
            return false;
        }
        const float maxDist = 0.90F;
        for (size_t i = 0; i < rawAlpha.size(); ++i) {
            const auto &h = tapHints[rawIdx[i]];
            if (!h.hasNormPos) {
                continue;
            }
            const char trueCh =
                intendedSp.size() == rawAlpha.size() ? intendedSp[i] : rawAlpha[i];
            if (!isAsciiLower(trueCh)) {
                lastIntendedCh = '\0';
                continue;
            }
            auto pos = canonicalQwertyPos(trueCh);
            if (pos && std::abs(h.normX - pos->x) <= maxDist &&
                std::abs(h.normY - pos->y) <= maxDist) {
                feedPair(i, trueCh, trueCh == rawAlpha[i] && !wasCorrection);
            } else {
                lastIntendedCh = '\0';
            }
        }
        return finishCommit();
    }

    if (targetPinyin.empty()) {
        return false;
    }
    const std::string targetAlpha = normalizeAlphaLower(targetPinyin);
    if (targetAlpha.empty()) {
        return false;
    }

    const size_t n = rawAlpha.size();
    const size_t m = targetAlpha.size();
    if (n == m) {
        size_t diffs = 0;
        for (size_t i = 0; i < n; ++i) {
            if (rawAlpha[i] != targetAlpha[i]) {
                ++diffs;
            }
        }
        if (diffs > std::max<size_t>(2, n / 2)) {
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            if (i + 1 < n && rawAlpha[i] != targetAlpha[i] &&
                rawAlpha[i] == targetAlpha[i + 1] &&
                rawAlpha[i + 1] == targetAlpha[i]) {
                feedPair(i, targetAlpha[i + 1], false, /*isSwap=*/true);
                feedPair(i + 1, targetAlpha[i], false, /*isSwap=*/true);
                ++i;
                continue;
            }
            feedPair(i, targetAlpha[i], rawAlpha[i] == targetAlpha[i]);
        }
        return finishCommit();
    }

    if (n < m && n >= 2) {
        std::vector<std::string_view> syls;
        size_t pos = 0;
        while (pos < targetPinyin.size()) {
            const auto sep = targetPinyin.find('\'', pos);
            const auto part = sep == std::string_view::npos
                                  ? targetPinyin.substr(pos)
                                  : targetPinyin.substr(pos, sep - pos);
            if (!part.empty()) {
                syls.push_back(part);
            }
            if (sep == std::string_view::npos) break;
            pos = sep + 1;
        }
        if (syls.size() == n) {
            size_t diffs = 0;
            for (size_t i = 0; i < n; ++i) {
                if (rawAlpha[i] != toLowerAscii(syls[i][0])) {
                    ++diffs;
                }
            }
            if (diffs <= 1) {
                for (size_t i = 0; i < n; ++i) {
                    const char initCh = toLowerAscii(syls[i][0]);
                    feedPair(i, initCh, rawAlpha[i] == initCh);
                }
                return finishCommit();
            }
        } else if (!syls.empty() && syls.size() <= 12 && n >= syls.size()) {
            const size_t S = syls.size();
            std::vector<int8_t> choice((S + 1) * (n + 1), 0);
            choice[0] = 1;
            for (size_t si = 0; si < S; ++si) {
                const auto syl = syls[si];
                const char initCh = toLowerAscii(syl[0]);
                const bool hasDigraphInit =
                    syl.size() >= 2 && toLowerAscii(syl[1]) == 'h' &&
                    (initCh == 'z' || initCh == 'c' || initCh == 's');
                for (size_t ri = 0; ri < n; ++ri) {
                    if (choice[si * (n + 1) + ri] == 0) continue;
                    if (rawAlpha[ri] == initCh) {
                        choice[(si + 1) * (n + 1) + (ri + 1)] = 1;
                    }
                    if (hasDigraphInit && ri + 2 <= n &&
                        rawAlpha[ri] == initCh && rawAlpha[ri + 1] == 'h') {
                        choice[(si + 1) * (n + 1) + (ri + 2)] = 3;
                    }
                    if (ri + syl.size() <= n) {
                        bool fullMatch = true;
                        for (size_t k = 0; k < syl.size(); ++k) {
                            if (rawAlpha[ri + k] != toLowerAscii(syl[k])) {
                                fullMatch = false;
                                break;
                            }
                        }
                        if (fullMatch) {
                            choice[(si + 1) * (n + 1) + (ri + syl.size())] = 2;
                        }
                    }
                }
            }
            if (choice[S * (n + 1) + n] != 0) {
                std::vector<std::pair<size_t, char>> pairs;
                pairs.reserve(n);
                size_t ri = n;
                for (size_t si = S; si > 0; --si) {
                    const int8_t c = choice[si * (n + 1) + ri];
                    const auto syl = syls[si - 1];
                    if (c == 2 && ri >= syl.size()) {
                        ri -= syl.size();
                        for (size_t k = syl.size(); k > 0; --k) {
                            pairs.emplace_back(ri + k - 1,
                                               toLowerAscii(syl[k - 1]));
                        }
                    } else if (c == 3 && ri >= 2 && syl.size() >= 2) {
                        ri -= 2;
                        pairs.emplace_back(ri + 1, toLowerAscii(syl[1]));
                        pairs.emplace_back(ri, toLowerAscii(syl[0]));
                    } else if (c == 1 && ri >= 1) {
                        ri -= 1;
                        pairs.emplace_back(ri, toLowerAscii(syl[0]));
                    }
                }
                if (ri == 0 && !pairs.empty()) {
                    for (auto it = pairs.rbegin(); it != pairs.rend(); ++it) {
                        feedPair(it->first, it->second, true);
                    }
                    return finishCommit();
                }
            }
        }
    }

    if (n == m + 1) {
        size_t pref = 0;
        while (pref < m && rawAlpha[pref] == targetAlpha[pref]) {
            ++pref;
        }
        size_t suf = 0;
        while (suf < (m - pref) &&
               rawAlpha[n - 1 - suf] == targetAlpha[m - 1 - suf]) {
            ++suf;
        }
        if (pref + suf == m) {
            for (size_t i = 0; i < pref; ++i) {
                feedPair(i, targetAlpha[i], true);
            }
            for (size_t i = pref; i < m; ++i) {
                feedPair(i + 1, targetAlpha[i], true);
            }
            return finishCommit();
        }
    } else if (n + 1 == m) {
        size_t pref = 0;
        while (pref < n && rawAlpha[pref] == targetAlpha[pref]) {
            ++pref;
        }
        size_t suf = 0;
        while (suf < (n - pref) &&
               rawAlpha[n - 1 - suf] == targetAlpha[m - 1 - suf]) {
            ++suf;
        }
        if (pref + suf == n) {
            for (size_t i = 0; i < pref; ++i) {
                feedPair(i, targetAlpha[i], true);
            }
            for (size_t i = pref; i < n; ++i) {
                feedPair(i, targetAlpha[i + 1], true);
            }
            return finishCommit();
        }
    }

    return false;
}

float PinyinPersonalProfile::calibratedGrazeScore(const PinyinTapHint &hint,
                                                  char primaryCh) const {
    const float base = hint.accidentalGrazeScore(primaryCh);
    const auto &cal = d_ptr->activePhysicalCal();
    if (!hint.hasPhysical || cal.samples < 18.0F) {
        return base;
    }
    const char lc = toLowerAscii(primaryCh);
    const bool isEdgeKey =
        (lc == 'q' || lc == 'a' || lc == 'z' || lc == 'p' || lc == 'l' ||
         lc == 'm');
    float physEvidence = 0.0F;
    if (hint.dwellMs > 0.0F) {
        const float dwellStd = std::max(8.0F, std::sqrt(cal.dwellVar));
        const float zDwell = (cal.dwellMean - hint.dwellMs) / dwellStd;
        if (zDwell > 1.8F) {
            physEvidence += 0.44F;
        } else if (zDwell > 1.1F) {
            physEvidence += 0.22F;
        }
    }
    if (cal.sizeSamples >= 15.0F && hint.touchSize > 0.001F) {
        const float sizeStd = std::max(0.015F, std::sqrt(cal.sizeVar));
        const float zSize = (hint.touchSize - cal.sizeMean) / sizeStd;
        if (zSize > 1.8F) {
            physEvidence += 0.28F;
        } else if (zSize > 1.2F) {
            physEvidence += 0.14F;
        }
    }
    {
        const float moveStd = std::max(0.06F, std::sqrt(cal.moveVar));
        const float zMove = (hint.moveDist - cal.moveMean) / moveStd;
        if (zMove > 1.8F) {
            physEvidence += 0.22F;
        } else if (zMove > 1.2F) {
            physEvidence += 0.10F;
        }
    }
    float zScore = physEvidence;
    // Bare overlapWithPrev + fast dtMs is normal fast two-thumb rollover;
    // require corroborating abnormal dwell/size/move before treating it as
    // a high-confidence accidental graze.
    const bool hasPhysCorroboration = (physEvidence >= 0.14F);
    if (hint.overlapWithPrev && hint.dtMs < 75.0F) {
        zScore += hasPhysCorroboration ? 0.36F : 0.10F;
    } else if (hint.overlapWithPrev || hint.dtMs < 95.0F) {
        zScore += hasPhysCorroboration ? 0.16F : 0.05F;
    }
    if (isEdgeKey && (zScore > 0.15F || std::abs(hint.relDx) > 0.35F)) {
        zScore += 0.20F;
    }
    zScore = std::clamp(zScore, 0.0F, 1.0F);
    const float blend = std::clamp((cal.samples - 18.0F) / 24.0F, 0.0F, 1.0F);
    return std::clamp((1.0F - blend) * base + blend * zScore, 0.0F, 1.0F);
}

bool PinyinPersonalProfile::personalizedSpatialDeltas(
    const PinyinTapHint &hint, std::array<float, 26> &outDeltas,
    char prevCh) const {
    if (!hint.hasNormPos) {
        return false;
    }
    const bool isLandscape = (d_ptr->activePosture_ == TouchPosture::Landscape);
    if (d_ptr->twin_.personalizedSpatialDeltas(hint, prevCh, isLandscape,
                                               outDeltas)) {
        return true;
    }
    const auto &slot = d_ptr->activeSpatial();
    std::array<float, 26> rawNll{};
    std::array<bool, 26> inWindow{};
    float minNll = 1e9F;
    bool any = false;
    for (size_t ci = 0; ci < 26; ++ci) {
        const char c = static_cast<char>('a' + ci);
        auto p = canonicalQwertyPos(c);
        if (!p || std::abs(hint.normX - p->x) > 1.85F ||
            std::abs(hint.normY - p->y) > 1.55F) {
            continue;
        }
        const float nll = d_ptr->keyNllSlot(slot, c, hint.normX, hint.normY);
        rawNll[ci] = nll;
        inWindow[ci] = true;
        any = true;
        if (nll < minNll) {
            minNll = nll;
        }
    }
    if (!any) {
        return false;
    }
    for (size_t ci = 0; ci < 26; ++ci) {
        if (inWindow[ci]) {
            outDeltas[ci] = std::clamp(rawNll[ci] - minNll, 0.0F, 10.0F);
        }
    }
    return true;
}

std::optional<float> PinyinPersonalProfile::personalizedSpatialDelta(
    const PinyinTapHint &hint, char targetCh) const {
    const char lower = toLowerAscii(targetCh);
    if (!isAsciiLower(lower)) {
        return std::nullopt;
    }
    if (hint.hasNormPos) {
        const bool isLandscape =
            (d_ptr->activePosture_ == TouchPosture::Landscape);
        if (auto twinDelta = d_ptr->twin_.personalizedSpatialDelta(
                hint, lower, isLandscape)) {
            return twinDelta;
        }
        const auto &slot = d_ptr->activeSpatial();
        const float targetNll =
            d_ptr->keyNllSlot(slot, lower, hint.normX, hint.normY);
        float minNll = targetNll;
        for (char c = 'a'; c <= 'z'; ++c) {
            auto p = canonicalQwertyPos(c);
            if (!p || std::abs(hint.normX - p->x) > 1.85F ||
                std::abs(hint.normY - p->y) > 1.55F) {
                continue;
            }
            const float nll =
                d_ptr->keyNllSlot(slot, c, hint.normX, hint.normY);
            if (nll < minNll) {
                minNll = nll;
            }
        }
        return std::clamp(targetNll - minNll, 0.0F, 10.0F);
    }
    return hint.deltaCostFor(lower);
}

uint8_t PinyinPersonalProfile::personalizedTopKeys(
    const PinyinTapHint &hint,
    std::array<PinyinTapCandidate, PinyinTapHint::MaxCandidates> &out) const {
    if (!hint.hasNormPos) {
        const uint8_t count =
            std::min<uint8_t>(hint.candidateCount, PinyinTapHint::MaxCandidates);
        for (uint8_t i = 0; i < count; ++i) {
            out[i] = hint.candidates[i];
        }
        return count;
    }
    const bool isLandscape = (d_ptr->activePosture_ == TouchPosture::Landscape);
    if (uint8_t twinCount =
            d_ptr->twin_.personalizedTopKeys(hint, isLandscape, out);
        twinCount > 0) {
        return twinCount;
    }
    const auto &slot = d_ptr->activeSpatial();
    std::array<std::pair<char, float>, 26> scored{};
    size_t nScored = 0;
    float minNll = 1e9F;
    for (char c = 'a'; c <= 'z'; ++c) {
        auto p = canonicalQwertyPos(c);
        if (!p || std::abs(hint.normX - p->x) > 1.85F ||
            std::abs(hint.normY - p->y) > 1.55F) {
            continue;
        }
        const float nll = d_ptr->keyNllSlot(slot, c, hint.normX, hint.normY);
        if (nll < minNll) {
            minNll = nll;
        }
        scored[nScored++] = {c, nll};
    }
    if (nScored == 0) {
        return 0;
    }
    const size_t k = std::min<size_t>(PinyinTapHint::MaxCandidates, nScored);
    std::partial_sort(
        scored.begin(), scored.begin() + k, scored.begin() + nScored,
        [](const auto &a, const auto &b) { return a.second < b.second; });
    for (size_t i = 0; i < k; ++i) {
        out[i] = PinyinTapCandidate{
            scored[i].first,
            std::clamp(scored[i].second - minNll, 0.0F, 10.0F)};
    }
    return static_cast<uint8_t>(k);
}

bool PinyinPersonalProfile::hasLearnedSpatialModel() const {
    const bool isLandscape = (d_ptr->activePosture_ == TouchPosture::Landscape);
    return d_ptr->twin_.hasLearnedMotorModel(isLandscape) ||
           d_ptr->activeSpatial().hasLearned ||
           d_ptr->spatialSlots_[0].hasLearned;
}

std::pair<float, float> PinyinPersonalProfile::keyGaussianMean(char c) const {
    const char lc = toLowerAscii(c);
    if (!isAsciiLower(lc)) {
        return {0.0F, 0.0F};
    }
    const bool isLandscape = (d_ptr->activePosture_ == TouchPosture::Landscape);
    if (d_ptr->twin_.hasLearnedMotorModel(isLandscape)) {
        return d_ptr->twin_.motorKeyGaussianMean(lc, isLandscape);
    }
    const auto &g =
        d_ptr->activeSpatial().keyGaussians[static_cast<size_t>(lc - 'a')];
    return {g.meanDx, g.meanDy};
}

std::tuple<float, float, float>
PinyinPersonalProfile::keyGaussianCov(char c) const {
    const char lc = toLowerAscii(c);
    if (!isAsciiLower(lc)) {
        return {kPriorVarX, kPriorVarY, 0.0F};
    }
    const bool isLandscape = (d_ptr->activePosture_ == TouchPosture::Landscape);
    if (d_ptr->twin_.hasLearnedMotorModel(isLandscape)) {
        return d_ptr->twin_.motorKeyGaussianCov(lc, isLandscape);
    }
    const auto &g =
        d_ptr->activeSpatial().keyGaussians[static_cast<size_t>(lc - 'a')];
    return {g.varX, g.varY, g.covXY};
}

void PinyinPersonalProfile::setTouchPosture(TouchPosture posture) {
    const TouchPosture next =
        static_cast<TouchPosture>(postureIndex(posture));
    if (d_ptr->activePosture_ != next) {
        d_ptr->activePosture_ = next;
        d_ptr->twin_.notifyPostureChanged(next == TouchPosture::Landscape);
        d_ptr->scoringRevision_++;
    }
}

TouchPosture PinyinPersonalProfile::touchPosture() const {
    return d_ptr->activePosture_;
}

void PinyinPersonalProfile::resetSpatialModel() {
    d_ptr->resetSpatialOnly();
    d_ptr->twin_.resetMotorTwin();
}

PinyinHabitMemory &PinyinPersonalProfile::habits() { return d_ptr->habits_; }

const PinyinHabitMemory &PinyinPersonalProfile::habits() const {
    return d_ptr->habits_;
}

PinyinUserTwin &PinyinPersonalProfile::userTwin() { return d_ptr->twin_; }

const PinyinUserTwin &PinyinPersonalProfile::userTwin() const {
    return d_ptr->twin_;
}

PinyinLivingModel &PinyinPersonalProfile::living() { return d_ptr->living_; }

const PinyinLivingModel &PinyinPersonalProfile::living() const {
    return d_ptr->living_;
}

PinyinLivingModel::Context PinyinPersonalProfile::livingContext() const {
    auto hctx = habitContext();
    const int peer = d_ptr->livingPeer_;
    if (peer) return {activeApp(), hctx.role, hctx.now, peer};
    const auto it = d_ptr->appProfiles_.find(hctx.app);
    const bool predIso =
        (it == d_ptr->appProfiles_.end())
            ? true
            : (it->second.isolated && it->second.predictionIsolated);
    if (!predIso) {
        hctx.app = "*";
    }
    return {std::move(hctx.app), hctx.role, hctx.now, 0};
}

void PinyinPersonalProfile::setLivingPeer(int peer) {
    if (peer < 0 || peer > 6 || activeApp().empty()) peer = 0;
    if (peer == d_ptr->livingPeer_) return;
    d_ptr->living_.endSession();
    d_ptr->livingPeer_ = peer;
    ++d_ptr->scoringRevision_;
}

PinyinUserTwin::Context PinyinPersonalProfile::twinContext() const {
    const uint64_t now = d_ptr->currentEpochSec();
    const std::string resolved = d_ptr->resolveAppId(d_ptr->activeApp_);
    return PinyinUserTwin::Context{
        .app = resolved,
        .role = static_cast<int>(
            inferredAppInputRole(resolved, d_ptr->activeInputRole_)),
        .now = now,
        .day = static_cast<int>(now / 86400ULL),
        .timeBand = PinyinUserTwin::computeTimeBand(now),
        .isolated = isolateTransitions(),
    };
}

bool PinyinPersonalProfile::isolateTransitions() const {
    const auto app = resolvedActiveApp();
    if (app.empty()) return false;
    const auto it = d_ptr->appProfiles_.find(app);
    return it == d_ptr->appProfiles_.end() || it->second.isolated;
}

PinyinHabitMemory::Context PinyinPersonalProfile::habitContext() const {
    const uint64_t now =
        std::max(d_ptr->currentEpochSec(), d_ptr->habits_.latestEventSec());
    auto app = resolvedActiveApp();
    const InputRole effRole =
        inferredAppInputRole(d_ptr->activeApp_, d_ptr->activeInputRole_);
    if (!app.empty() && !isolateTransitions()) app = "*";
    return {std::move(app), static_cast<int>(effRole), now,
            static_cast<int>(now / 86400ULL), {}};
}

void PinyinPersonalProfile::observeMixedWord(std::string_view word) {
    if (word.size() < 2 || word.size() > 32) {
        return;
    }
    bool hasAlpha = false;
    bool hasUpper = false;
    bool allAsciiPrintable = true;
    std::string lower;
    lower.reserve(word.size());
    for (unsigned char c : word) {
        if (c >= 'A' && c <= 'Z') {
            hasAlpha = true;
            hasUpper = true;
            lower.push_back(static_cast<char>(c + ('a' - 'A')));
        } else if (c >= 'a' && c <= 'z') {
            hasAlpha = true;
            lower.push_back(static_cast<char>(c));
        } else if ((c >= '0' && c <= '9') || c == '_' || c == '-' || c == '+' ||
                   c == '.') {
            lower.push_back(static_cast<char>(c));
        } else {
            allAsciiPrintable = false;
            break;
        }
    }
    if (!allAsciiPrintable || !hasAlpha) {
        return;
    }
    const uint64_t now = nowEpochSec();
    const std::string mapKey = d_ptr->prefPrefix_ + lower;
    if (!hasUpper) {
        // All-lowercase commit decays any previously memorized mixed-case
        // preference (e.g. "linux" gradually relaxes "Linux") to prevent lock-in.
        auto it = d_ptr->mixedWords_.find(mapKey);
        if (it != d_ptr->mixedWords_.end()) {
            const float decayed = d_ptr->effectiveValue(
                it->second.strength, it->second.lastTick, kLongTermTauTicks,
                it->second.lastEpochSec, kLongTermTauHours);
            it->second.strength = std::max(0.0F, decayed - 0.75F);
            it->second.lastTick = d_ptr->tick_;
            it->second.lastEpochSec = now;
            if (it->second.strength < 0.50F) {
                d_ptr->mixedWords_.erase(it);
            }
        }
        return;
    }
    auto &entry = d_ptr->mixedWords_[mapKey];
    const float decayed = d_ptr->effectiveValue(
        entry.strength, entry.lastTick, kLongTermTauTicks, entry.lastEpochSec,
        kLongTermTauHours);
    if (entry.preferred == word) {
        entry.strength = std::min(12.0F, decayed + 1.0F);
    } else if (decayed <= 1.5F) {
        entry.preferred.assign(word);
        entry.strength = 1.0F;
    } else {
        entry.strength = std::max(0.0F, decayed - 1.0F);
    }
    entry.lastTick = d_ptr->tick_;
    entry.lastEpochSec = now;
    d_ptr->pruneMapFrecency(d_ptr->mixedWords_, kMaxMixedCaseWords,
                            kLongTermTauTicks, kLongTermTauHours);
}

std::string PinyinPersonalProfile::preferredMixedCase(
    std::string_view lowerAscii) const {
    if (lowerAscii.size() < 2 || d_ptr->mixedWords_.empty()) {
        return {};
    }
    std::string key;
    key.reserve(lowerAscii.size());
    for (unsigned char c : lowerAscii) {
        key.push_back(toLowerAscii(static_cast<char>(c)));
    }
    auto it = d_ptr->mixedWords_.find(d_ptr->prefPrefix_ + key);
    if (it == d_ptr->mixedWords_.end()) {
        return {};
    }
    const float eff = d_ptr->effectiveValue(
        it->second.strength, it->second.lastTick, kLongTermTauTicks,
        it->second.lastEpochSec, kLongTermTauHours);
    return eff >= 0.50F ? it->second.preferred : std::string{};
}

// --- L0 Zero-Shot Ephemeral Entity Priming ---
void PinyinPersonalProfile::primeEphemeralEntity(std::string_view word,
                                                 float boost,
                                                 uint64_t ttlSec) {
    primeEphemeralEntityWithPinyin(word, {}, boost, ttlSec);
}

void PinyinPersonalProfile::primeEphemeralEntityWithPinyin(
    std::string_view word, std::string_view pinyin, float boost,
    uint64_t ttlSec) {
    if (word.empty() || ttlSec == 0) {
        return;
    }
    const size_t cpLen = utf8CodePointCount(word);
    if (cpLen < 2 || cpLen > 12) {
        return;
    }
    const uint64_t now = nowEpochSec();
    const uint64_t clampedTtl = std::clamp<uint64_t>(ttlSec, 30, 900);
    const float clampedBoost = std::clamp(boost, 0.25F, 2.00F);

    for (auto it = d_ptr->ephemeralEntities_.begin();
         it != d_ptr->ephemeralEntities_.end();) {
        if (now >= it->second.expireEpochSec) {
            it = d_ptr->ephemeralEntities_.erase(it);
        } else {
            ++it;
        }
    }

    auto &entry =
        d_ptr->ephemeralEntities_[d_ptr->prefPrefix_ + std::string(word)];
    entry.boost = std::max(entry.boost, clampedBoost);
    entry.createdEpochSec = now;
    entry.expireEpochSec = now + clampedTtl;
    if (!pinyin.empty()) {
        entry.pinyin.assign(pinyin);
        entry.normPinyin = normalizeAlphaLower(pinyin);
        std::string inits;
        bool atStart = true;
        for (unsigned char uc : pinyin) {
            if (uc == '\'') {
                atStart = true;
                continue;
            }
            const char lc = toLowerAscii(static_cast<char>(uc));
            if (atStart && isAsciiLower(lc)) {
                inits.push_back(lc);
                atStart = false;
            }
        }
        entry.initials = std::move(inits);
    }

    if (d_ptr->ephemeralEntities_.size() > kMaxEphemeralEntities) {
        auto oldest = d_ptr->ephemeralEntities_.begin();
        for (auto it = d_ptr->ephemeralEntities_.begin();
             it != d_ptr->ephemeralEntities_.end(); ++it) {
            if (it->second.expireEpochSec < oldest->second.expireEpochSec) {
                oldest = it;
            }
        }
        if (oldest != d_ptr->ephemeralEntities_.end()) {
            d_ptr->ephemeralEntities_.erase(oldest);
        }
    }
    d_ptr->scoringRevision_++;
}

std::vector<PinyinPersonalProfile::EphemeralMatch>
PinyinPersonalProfile::matchEphemeralEntities(std::string_view strippedInput,
                                              size_t maxResults) const {
    std::vector<EphemeralMatch> out;
    if (maxResults == 0 || strippedInput.size() < 2 ||
        d_ptr->ephemeralEntities_.empty()) {
        return out;
    }
    const auto normIn = normalizeAlphaLower(strippedInput);
    if (normIn.size() < 2) {
        return out;
    }
    const uint64_t now = d_ptr->currentEpochSec();
    for (const auto &[key, entry] : d_ptr->ephemeralEntities_) {
        if (now >= entry.expireEpochSec || entry.pinyin.empty() ||
            !d_ptr->keyMatchesActiveScope(key)) {
            continue;
        }
        const auto word = PinyinPersonalProfilePrivate::stripScopePrefix(key);
        const bool exactFull = (entry.normPinyin == normIn);
        const bool exactInit =
            (!entry.initials.empty() && entry.initials == normIn &&
             normIn.size() >= 2);
        if (!exactFull && !exactInit) {
            continue;
        }
        const float b = scoreEphemeralEntity(word) * (exactFull ? 1.0F : 0.78F);
        if (b > 0.10F) {
            out.push_back(
                EphemeralMatch{std::string(word), entry.pinyin, b});
        }
    }
    std::sort(out.begin(), out.end(), [](const auto &a, const auto &b) {
        return a.boost != b.boost ? a.boost > b.boost : a.word < b.word;
    });
    if (out.size() > maxResults) {
        out.resize(maxResults);
    }
    return out;
}

bool PinyinPersonalProfile::isEphemeralEntity(std::string_view word) const {
    return scoreEphemeralEntity(word) > 0.05F;
}

float PinyinPersonalProfile::scoreEphemeralEntity(std::string_view word) const {
    if (d_ptr->ephemeralEntities_.empty() || word.empty()) {
        return 0.0F;
    }
    auto it =
        d_ptr->ephemeralEntities_.find(d_ptr->prefPrefix_ + std::string(word));
    if (it == d_ptr->ephemeralEntities_.end()) {
        return 0.0F;
    }
    const uint64_t now = d_ptr->currentEpochSec();
    if (now >= it->second.expireEpochSec) {
        return 0.0F;
    }
    const uint64_t totalTtl = std::max<uint64_t>(
        1, it->second.expireEpochSec - it->second.createdEpochSec);
    const uint64_t remain = it->second.expireEpochSec - now;
    const float frac =
        std::clamp(static_cast<float>(remain) / static_cast<float>(totalTtl),
                   0.15F, 1.0F);
    return it->second.boost * (0.45F + 0.55F * frac);
}

void PinyinPersonalProfile::clearEphemeralEntities() {
    if (!d_ptr->ephemeralEntities_.empty()) {
        d_ptr->ephemeralEntities_.clear();
        d_ptr->scoringRevision_++;
    }
}

size_t PinyinPersonalProfile::ephemeralEntityCount() const {
    const uint64_t now = nowEpochSec();
    size_t count = 0;
    for (const auto &[key, v] : d_ptr->ephemeralEntities_) {
        if (now < v.expireEpochSec && d_ptr->keyMatchesActiveScope(key)) {
            ++count;
        }
    }
    return count;
}

bool PinyinPersonalProfile::isKnownPersonalWord(std::string_view word) const {
    if (word.empty()) {
        return false;
    }
    if (scoreEphemeralEntity(word) > 0.0F) {
        return true;
    }
    return d_ptr->twin_.hasKnownWordInActiveScope(word);
}

void PinyinPersonalProfile::setCandidateLearningEnabled(bool enabled) {
    if (!enabled) d_ptr->living_.endSession();
    d_ptr->candidateLearningEnabled_ = enabled;
}

bool PinyinPersonalProfile::candidateLearningEnabled() const {
    return d_ptr->candidateLearningEnabled_;
}

// --- Lightweight Per-App Scoping & Input Role Metadata ---
void PinyinPersonalProfile::bindHistory(HistoryBigram &history) {
    d_ptr->history_ = &history;
    d_ptr->refreshPrefScope();
}

void PinyinPersonalProfile::setActiveApp(std::string_view appId) {
    const std::string norm = normalizeAppId(appId);
    const std::string prevResolved = d_ptr->resolveAppId(d_ptr->activeApp_);
    const std::string prevPrefix = d_ptr->prefPrefix_;
    if (d_ptr->activeApp_ == norm) {
        return;
    }
    d_ptr->living_.endSession();
    d_ptr->livingPeer_ = 0;
    d_ptr->activeApp_ = norm;
    const std::string nextResolved = d_ptr->resolveAppId(norm);
    d_ptr->refreshPrefScope();
    if (prevResolved != nextResolved) {
        habits().breakSequence();
        if (prevPrefix != d_ptr->prefPrefix_) {
            d_ptr->twin_.resetTopicContext();
        }
        d_ptr->scoringRevision_++;
    }
}

std::string PinyinPersonalProfile::activeApp() const {
    return d_ptr->activeApp_;
}

std::string PinyinPersonalProfile::resolvedActiveApp() const {
    return d_ptr->resolveAppId(d_ptr->activeApp_);
}

bool PinyinPersonalProfile::isActiveAppIsolated() const {
    return !d_ptr->prefPrefix_.empty();
}

void PinyinPersonalProfile::setActiveInputRole(InputRole role) {
    const InputRole next = static_cast<InputRole>(inputRoleIndex(role));
    if (d_ptr->activeInputRole_ != next) {
        habits().breakSequence();
        d_ptr->living_.endSession();
        d_ptr->twin_.resetTopicContext();
        d_ptr->activeInputRole_ = next;
        d_ptr->scoringRevision_++;
    }
}

InputRole PinyinPersonalProfile::activeInputRole() const {
    return d_ptr->activeInputRole_;
}

InputRole PinyinPersonalProfile::inferredAppInputRole(
    std::string_view appId, InputRole reportedRole) const {
    if (reportedRole == InputRole::SearchQuery) {
        return reportedRole;
    }
    const std::string resolved = d_ptr->resolveAppId(appId);
    if (resolved.empty()) {
        return reportedRole;
    }
    auto it = d_ptr->appProfiles_.find(resolved);
    if (it == d_ptr->appProfiles_.end() || it->second.commits < 12) {
        return reportedRole;
    }
    const auto &prof = it->second;
    if (reportedRole == InputRole::LongText && prof.sendRoleEma >= 0.55F &&
        prof.avgCommitCharsEma <= 3.6F && prof.searchRoleEma < 0.25F) {
        return InputRole::ShortMessage;
    }
    if (reportedRole == InputRole::General && prof.sendRoleEma >= 0.55F) {
        return InputRole::ShortMessage;
    }
    return reportedRole;
}

void PinyinPersonalProfile::recordCommitStats(std::string_view appId,
                                              std::string_view word,
                                              int displayedRank) {
    d_ptr->totalCommits_++;
    if (displayedRank == 0) {
        d_ptr->top1Hits_++;
    }
    const std::string resolved = d_ptr->resolveAppId(appId);
    if (resolved.empty() || word.empty()) {
        return;
    }
    auto &prof = d_ptr->appProfiles_[resolved];
    prof.commits++;
    prof.lastTick = d_ptr->tick_;
    prof.lastEpochSec = nowEpochSec();

    const float emaAlpha = prof.commits <= 10 ? 0.25F : 0.08F;
    const float isSearch =
        (d_ptr->activeInputRole_ == InputRole::SearchQuery) ? 1.0F : 0.0F;
    const float isSend =
        (d_ptr->activeInputRole_ == InputRole::ShortMessage) ? 1.0F : 0.0F;
    const float charLen = static_cast<float>(
        std::clamp<size_t>(utf8CodePointCount(word), 1, 24));
    prof.searchRoleEma += emaAlpha * (isSearch - prof.searchRoleEma);
    prof.sendRoleEma += emaAlpha * (isSend - prof.sendRoleEma);
    prof.avgCommitCharsEma += emaAlpha * (charLen - prof.avgCommitCharsEma);
    d_ptr->pruneAppProfilesIfOverLimit();
}

void PinyinPersonalProfile::setAppIsolated(std::string_view appId,
                                           bool isolated) {
    const std::string norm = normalizeAppId(appId);
    if (norm.empty()) {
        return;
    }
    auto &prof = d_ptr->appProfiles_[norm];
    // Switching scopes must leave private data intact. Only an explicit
    // merge may move preferences to another scope.
    prof.isolated = isolated;
    // An explicit request for full isolation also covers prediction.
    prof.predictionIsolated = isolated;
    if (!isolated) habits().setPeer(norm, false);
    d_ptr->refreshPrefScope();
    habits().breakSequence();
    d_ptr->living_.endSession();
    prof.lastTick = d_ptr->tick_;
    prof.lastEpochSec = nowEpochSec();
    d_ptr->pruneAppProfilesIfOverLimit();
    d_ptr->scoringRevision_++;
}

bool PinyinPersonalProfile::setPredictionIsolated(std::string_view appId,
                                                  bool isolated) {
    const auto app = normalizeAppId(appId);
    auto it = d_ptr->appProfiles_.find(app);
    if (it == d_ptr->appProfiles_.end() || !it->second.isolated ||
        !it->second.mergedTarget.empty()) return false;
    if (it->second.predictionIsolated == isolated) return true;
    it->second.predictionIsolated = isolated;
    if (resolvedActiveApp() == app) d_ptr->living_.endSession();
    ++d_ptr->scoringRevision_;
    return true;
}

bool PinyinPersonalProfile::setAppPeer(std::string_view appId, bool enabled) {
    const auto app = normalizeAppId(appId);
    auto it = d_ptr->appProfiles_.find(app);
    if (it == d_ptr->appProfiles_.end() || !it->second.isolated ||
        !it->second.mergedTarget.empty()) return false;
    return habits().setPeer(app, enabled);
}

bool PinyinPersonalProfile::mergeAppProfile(std::string_view sourceAppId,
                                            std::string_view targetAppId) {
    const std::string src = normalizeAppId(sourceAppId);
    if (src.empty()) {
        return false;
    }
    if (targetAppId.empty()) {
        auto it = d_ptr->appProfiles_.find(src);
        if (it == d_ptr->appProfiles_.end()) {
            return false;
        }
        it->second.mergedTarget.clear();
        d_ptr->refreshPrefScope();
        d_ptr->scoringRevision_++;
        return true;
    }
    const std::string resolvedTarget = d_ptr->resolveAppId(targetAppId);
    if (resolvedTarget.empty() || resolvedTarget == src) {
        return false;
    }
    auto &dstProf = d_ptr->appProfiles_[resolvedTarget];
    auto &srcProf = d_ptr->appProfiles_[src];
    const uint64_t totalCommits = dstProf.commits + srcProf.commits;
    if (totalCommits > 0 && srcProf.commits > 0) {
        const float wDst =
            static_cast<float>(dstProf.commits) / static_cast<float>(totalCommits);
        const float wSrc =
            static_cast<float>(srcProf.commits) / static_cast<float>(totalCommits);
        dstProf.searchRoleEma =
            dstProf.searchRoleEma * wDst + srcProf.searchRoleEma * wSrc;
        dstProf.sendRoleEma =
            dstProf.sendRoleEma * wDst + srcProf.sendRoleEma * wSrc;
        dstProf.avgCommitCharsEma =
            dstProf.avgCommitCharsEma * wDst + srcProf.avgCommitCharsEma * wSrc;
    }
    dstProf.commits = totalCommits;
    dstProf.lastTick = std::max(dstProf.lastTick, srcProf.lastTick);
    dstProf.lastEpochSec = std::max(dstProf.lastEpochSec, srcProf.lastEpochSec);

    srcProf.commits = 0;
    srcProf.mergedTarget = resolvedTarget;
    if (d_ptr->history_) {
        d_ptr->history_->mergeScope(src, dstProf.isolated ? resolvedTarget : std::string{});
    }
    d_ptr->transferPrefs(src, &resolvedTarget);
    d_ptr->refreshPrefScope();
    // A merge changes which records the target owns. Require fresh opt-in.
    habits().setPeer(resolvedTarget, false);
    habits().mergeApp(src, dstProf.isolated ? resolvedTarget : "*");
    d_ptr->twin_.mergeApp(src, resolvedTarget, dstProf.isolated);
    d_ptr->living_.mergeApp(src, dstProf.isolated ? resolvedTarget : "*");

    for (auto &[id, prof] : d_ptr->appProfiles_) {
        if (id != resolvedTarget && prof.mergedTarget == src) {
            prof.mergedTarget = resolvedTarget;
        }
    }
    d_ptr->scoringRevision_++;
    return true;
}

bool PinyinPersonalProfile::clearAppProfile(std::string_view appId) {
    const std::string norm = normalizeAppId(appId);
    if (norm.empty()) {
        return false;
    }
    const auto oldSize = habits().size();
    habits().clearApp(norm);
    d_ptr->twin_.clearApp(norm);
    d_ptr->living_.clearApp(norm);
    const bool historyRemoved = d_ptr->history_ && d_ptr->history_->clearScope(norm);
    const bool removed = d_ptr->transferPrefs(norm, nullptr) || historyRemoved ||
                         oldSize != habits().size();
    auto it = d_ptr->appProfiles_.find(norm);
    if (it == d_ptr->appProfiles_.end()) {
        if (removed) {
            d_ptr->scoringRevision_++;
        }
        return removed;
    }
    it->second.commits = 0;
    it->second.searchRoleEma = 0.0F;
    it->second.sendRoleEma = 0.0F;
    it->second.avgCommitCharsEma = 2.0F;
    d_ptr->scoringRevision_++;
    return true;
}

// --- L3 Staging Phrase Buffer ---
bool PinyinPersonalProfile::observeCompositePhrase(
    std::string_view targetPinyin, std::string_view word) {
    if (targetPinyin.empty() || word.empty()) {
        return false;
    }
    const uint64_t now = nowEpochSec();
    auto key = d_ptr->prefPrefix_ + makeScopeWordKey(targetPinyin, word);
    auto it = d_ptr->stagingPhrases_.find(key);
    if (it != d_ptr->stagingPhrases_.end()) {
        if (it->second.rejectedUntilTick > d_ptr->tick_) {
            return false;
        }
        const bool wasRejectedOrZero = (it->second.confirmCount <= 0);
        const float alive = d_ptr->effectiveValue(
            1.0F, it->second.lastTick, kStagingTauTicks,
            it->second.lastEpochSec, kStagingTauHours);
        if (alive < 0.15F) {
            it->second.confirmCount = 1;
            it->second.lastTick = d_ptr->tick_;
            it->second.lastEpochSec = now;
            if (wasRejectedOrZero) {
                d_ptr->indexStagingKey(it->first);
            }
            return false;
        }
        it->second.confirmCount++;
        it->second.lastTick = d_ptr->tick_;
        it->second.lastEpochSec = now;
        if (wasRejectedOrZero) {
            d_ptr->indexStagingKey(it->first);
        }
        if (it->second.confirmCount >= 2) {
            d_ptr->unindexStagingKey(it->first);
            d_ptr->stagingPhrases_.erase(it);
            d_ptr->stagingPromoted_++;
            d_ptr->scoringRevision_++;
            return true;
        }
        return false;
    }
    d_ptr->indexStagingKey(key);
    d_ptr->stagingPhrases_[std::move(key)] = {1, d_ptr->tick_, now, 0};
    const size_t beforePrune = d_ptr->stagingPhrases_.size();
    d_ptr->pruneMapFrecency(d_ptr->stagingPhrases_, kMaxStagingPhrases,
                            kStagingTauTicks, kStagingTauHours);
    if (d_ptr->stagingPhrases_.size() != beforePrune) {
        d_ptr->rebuildStagingIndex();
    }
    return false;
}

bool PinyinPersonalProfile::hasStagingPhrase(std::string_view targetPinyin,
                                             std::string_view word) const {
    if (targetPinyin.empty() || word.empty()) {
        return false;
    }
    auto it = d_ptr->stagingPhrases_.find(
        d_ptr->prefPrefix_ + makeScopeWordKey(targetPinyin, word));
    return it != d_ptr->stagingPhrases_.end() && it->second.confirmCount > 0 &&
           it->second.rejectedUntilTick <= d_ptr->tick_;
}

void PinyinPersonalProfile::rejectStagingPhrase(std::string_view targetPinyin,
                                                std::string_view word) {
    if (targetPinyin.empty() || word.empty()) {
        return;
    }
    auto key = d_ptr->prefPrefix_ + makeScopeWordKey(targetPinyin, word);
    d_ptr->unindexStagingKey(key);
    auto &entry = d_ptr->stagingPhrases_[std::move(key)];
    entry.confirmCount = 0;
    entry.lastTick = d_ptr->tick_;
    entry.lastEpochSec = nowEpochSec();
    entry.rejectedUntilTick = d_ptr->tick_ + 20;
}

bool PinyinPersonalProfile::removeStagingPhrase(std::string_view targetPinyin,
                                                std::string_view word) {
    if (targetPinyin.empty() || word.empty()) {
        return false;
    }
    auto key = d_ptr->prefPrefix_ + makeScopeWordKey(targetPinyin, word);
    d_ptr->unindexStagingKey(key);
    return d_ptr->stagingPhrases_.erase(key) > 0;
}

bool PinyinPersonalProfile::promoteStagingPhrase(std::string_view targetPinyin,
                                                 std::string_view word) {
    if (targetPinyin.empty() || word.empty()) {
        return false;
    }
    auto key = d_ptr->prefPrefix_ + makeScopeWordKey(targetPinyin, word);
    d_ptr->unindexStagingKey(key);
    bool erased = d_ptr->stagingPhrases_.erase(key) > 0;
    if (!erased) {
        // Dashboard exports staging phrases across scopes; if active scope did
        // not match, promote any matching (cleanPinyin, word) entry.
        const std::string targetPair = makeScopeWordKey(targetPinyin, word);
        for (auto it = d_ptr->stagingPhrases_.begin();
             it != d_ptr->stagingPhrases_.end(); ++it) {
            if (PinyinPersonalProfilePrivate::stripScopePrefix(it->first) ==
                targetPair) {
                d_ptr->unindexStagingKey(it->first);
                d_ptr->stagingPhrases_.erase(it);
                erased = true;
                break;
            }
        }
    }
    if (erased) {
        d_ptr->stagingPromoted_++;
        d_ptr->scoringRevision_++;
    }
    return erased;
}

std::optional<std::pair<std::string, std::string>>
PinyinPersonalProfile::stagingPhraseForInput(
    std::string_view strippedPinyin) const {
    if (strippedPinyin.size() < 2 || d_ptr->stagingByNormPinyin_.empty()) {
        return std::nullopt;
    }
    const auto normTarget = normalizeAlphaLower(strippedPinyin);
    if (normTarget.size() < 2) {
        return std::nullopt;
    }
    auto idxIt = d_ptr->stagingByNormPinyin_.find(normTarget);
    if (idxIt == d_ptr->stagingByNormPinyin_.end()) {
        return std::nullopt;
    }
    uint64_t bestTick = 0;
    std::string bestPy;
    std::string bestWord;
    for (const auto &key : idxIt->second) {
        if (!d_ptr->keyMatchesActiveScope(key)) {
            continue;
        }
        auto it = d_ptr->stagingPhrases_.find(key);
        if (it == d_ptr->stagingPhrases_.end()) {
            continue;
        }
        const auto &entry = it->second;
        if (entry.confirmCount <= 0 || entry.rejectedUntilTick > d_ptr->tick_) {
            continue;
        }
        const auto tab = key.find('\t');
        if (tab == std::string::npos) {
            continue;
        }
        const float alive = d_ptr->effectiveValue(
            1.0F, entry.lastTick, kStagingTauTicks, entry.lastEpochSec,
            kStagingTauHours);
        if (alive < 0.25F) {
            continue;
        }
        if (entry.lastTick >= bestTick) {
            bestTick = entry.lastTick;
            const auto pyView = PinyinPersonalProfilePrivate::stripScopePrefix(
                std::string_view(key.data(), tab));
            bestPy.assign(pyView.data(), pyView.size());
            bestWord.assign(key.data() + tab + 1, key.size() - tab - 1);
        }
    }
    if (bestWord.empty()) {
        return std::nullopt;
    }
    return std::make_pair(std::move(bestPy), std::move(bestWord));
}

size_t PinyinPersonalProfile::stagingPhraseCount() const {
    size_t count = 0;
    for (const auto &[_, v] : d_ptr->stagingPhrases_) {
        if (v.confirmCount > 0 && v.rejectedUntilTick <= d_ptr->tick_) {
            ++count;
        }
    }
    return count;
}

// --- Forget / Undo / Clear ---
void PinyinPersonalProfile::forgetWord(std::string_view word) {
    if (word.empty()) {
        return;
    }
    habits().forget(word);
    d_ptr->twin_.forgetWord(word);
    d_ptr->living_.forgetWord(word);
    std::string suffix;
    suffix.reserve(word.size() + 1);
    suffix.push_back('\t');
    suffix.append(word);
    eraseEntriesWithSuffix(d_ptr->candidatePrefs_, suffix);
    eraseEntriesWithSuffix(d_ptr->encodedPinyinPrefs_, suffix);
    eraseEntriesWithSuffix(d_ptr->encodedContextPrefs_, suffix);
    // Also remove contextual 'X'/'Y' rules whose preceding context word is `word`.
    auto eraseByCtxPrev = [word](auto &map, char ns) {
        for (auto it = map.begin(); it != map.end();) {
            if (it->first.size() > 3 && it->first[0] == ns) {
                const auto rest = std::string_view(it->first).substr(1);
                const auto tab = rest.find('\t');
                if (tab != std::string_view::npos) {
                    const auto cleanScope =
                        PinyinPersonalProfilePrivate::stripScopePrefix(
                            rest.substr(0, tab));
                    const auto sep =
                        cleanScope.find(PinyinPersonalProfilePrivate::ctxSep);
                    if (sep != std::string_view::npos &&
                        cleanScope.substr(0, sep) == word) {
                        it = map.erase(it);
                        continue;
                    }
                }
            }
            ++it;
        }
    };
    eraseByCtxPrev(d_ptr->candidatePrefs_, 'X');
    eraseByCtxPrev(d_ptr->encodedContextPrefs_, 'Y');
    eraseEntriesWithSuffix(d_ptr->backtrackPrefs_, suffix);
    eraseEntriesWithSuffix(d_ptr->stagingPhrases_, suffix);
    std::erase_if(d_ptr->ephemeralEntities_, [word](const auto &kv) {
        return PinyinPersonalProfilePrivate::stripScopePrefix(kv.first) ==
               word;
    });
    std::erase_if(d_ptr->mixedWords_,
                  [word](const auto &kv) { return kv.second.preferred == word; });
    d_ptr->rebuildStagingIndex();
    d_ptr->scoringRevision_++;
}

bool PinyinPersonalProfile::forgetContextualPref(std::string_view prevWord,
                                                 std::string_view pinyin,
                                                 std::string_view word) {
    if (prevWord.empty() || pinyin.empty() || word.empty()) {
        return false;
    }
    bool removed = false;
    // Remove matching 'X' contextual preference in active scope (or any scope
    // if invoked from the cross-scope dashboard view).
    auto activeKey = d_ptr->ctxPrefKey('X', prevWord, pinyin, word);
    if (d_ptr->candidatePrefs_.erase(activeKey) > 0) {
        d_ptr->syncActiveContextMirror(prevWord, pinyin, word, nullptr);
        removed = true;
    } else {
        for (auto it = d_ptr->candidatePrefs_.begin();
             it != d_ptr->candidatePrefs_.end();) {
            if (it->first.size() > 4 && it->first[0] == 'X') {
                std::string_view rest(it->first.data() + 1,
                                      it->first.size() - 1);
                const auto tab = rest.find('\t');
                if (tab != std::string_view::npos &&
                    rest.substr(tab + 1) == word) {
                    const auto cleanScope =
                        PinyinPersonalProfilePrivate::stripScopePrefix(
                            rest.substr(0, tab));
                    const auto sep =
                        cleanScope.find(PinyinPersonalProfilePrivate::ctxSep);
                    if (sep != std::string_view::npos &&
                        cleanScope.substr(0, sep) == prevWord &&
                        cleanScope.substr(sep + 1) == pinyin) {
                        d_ptr->syncEncodedContextMirror(rest.substr(0, tab),
                                                        word, nullptr);
                        it = d_ptr->candidatePrefs_.erase(it);
                        removed = true;
                        continue;
                    }
                }
            }
            ++it;
        }
    }
    if (removed) {
        d_ptr->scoringRevision_++;
    }
    return removed;
}

void PinyinPersonalProfile::unlearnPartialCandidate(
    std::string_view rawInput, std::string_view targetPinyin,
    std::string_view committedWord, std::string_view prevWord) {
    if (committedWord.empty()) {
        return;
    }
    const uint64_t now = nowEpochSec();
    auto lookupExactDelta = [&](const std::string &key, float &recentSub,
                                float &longSub) {
        for (auto it = d_ptr->lastCommitCandDeltas_.begin();
             it != d_ptr->lastCommitCandDeltas_.end(); ++it) {
            if (it->key == key) {
                recentSub = it->addedRecent;
                longSub = it->addedLong;
                d_ptr->lastCommitCandDeltas_.erase(it);
                return;
            }
        }
    };
    auto decayAndRemoveCand = [&](const std::string &key, float recentSub,
                                  float longSub, std::string_view syncPy,
                                  std::string_view syncPrevWord = {}) {
        lookupExactDelta(key, recentSub, longSub);
        auto it = d_ptr->candidatePrefs_.find(key);
        if (it == d_ptr->candidatePrefs_.end()) {
            return;
        }
        auto &entry = it->second;
        if (entry.lastTick > 0 &&
            (d_ptr->tick_ > entry.lastTick || entry.lastEpochSec > 0)) {
            entry.longTerm = d_ptr->effectiveValue(
                entry.longTerm, entry.lastTick, kLongTermTauTicks,
                entry.lastEpochSec, kLongTermTauHours);
            entry.recent = d_ptr->effectiveValue(
                entry.recent, entry.lastTick, kRecentTauTicks,
                entry.lastEpochSec, kRecentTauHours);
        }
        entry.lastTick = d_ptr->tick_;
        entry.lastEpochSec = now;
        entry.recent = std::max(0.0F, entry.recent - recentSub);
        entry.longTerm = std::max(0.0F, entry.longTerm - longSub);
        if (entry.longTerm < 0.05F && entry.recent < 0.05F) {
            d_ptr->candidatePrefs_.erase(it);
            if (!syncPrevWord.empty() && !syncPy.empty()) {
                d_ptr->syncActiveContextMirror(syncPrevWord, syncPy,
                                               committedWord, nullptr);
            } else if (!syncPy.empty()) {
                d_ptr->syncActiveMirror(syncPy, committedWord, nullptr);
            }
        } else if (!syncPrevWord.empty() && !syncPy.empty()) {
            d_ptr->syncActiveContextMirror(syncPrevWord, syncPy, committedWord,
                                           &entry);
        } else if (!syncPy.empty()) {
            d_ptr->syncActiveMirror(syncPy, committedWord, &entry);
        }
    };

    bool touched = false;
    if (!targetPinyin.empty()) {
        decayAndRemoveCand(d_ptr->prefKey('P', targetPinyin, committedWord), 1.5F,
                           1.0F, targetPinyin);
        if (!prevWord.empty()) {
            decayAndRemoveCand(
                d_ptr->ctxPrefKey('X', prevWord, targetPinyin, committedWord),
                1.85F, 1.25F, targetPinyin, prevWord);
        }
        touched = true;
    }
    if (!rawInput.empty()) {
        decayAndRemoveCand(d_ptr->prefKey('R', rawInput, committedWord), 1.5F,
                           1.0F, {});
        const auto normRaw = normalizeAlphaLower(rawInput);
        if (!normRaw.empty()) {
            auto bKey = d_ptr->prefKey('B', normRaw, committedWord);
            if (auto it = d_ptr->backtrackPrefs_.find(bKey);
                it != d_ptr->backtrackPrefs_.end()) {
                const float decayed = d_ptr->effectiveValue(
                    it->second.strength, it->second.lastTick,
                    kBacktrackTauTicks, it->second.lastEpochSec,
                    kBacktrackTauHours);
                it->second.strength = std::max(0.0F, decayed - 1.8F);
                it->second.lastTick = d_ptr->tick_;
                it->second.lastEpochSec = now;
                if (it->second.strength < 0.05F) {
                    d_ptr->backtrackPrefs_.erase(it);
                }
            }
        }
        touched = true;
    }
    if (touched) {
        d_ptr->scoringRevision_++;
    }
}

void PinyinPersonalProfile::unlearnCommit(
    std::string_view rawInput, std::string_view targetPinyin,
    std::string_view committedWord, bool wasCorrection,
    std::span<const PinyinCorrectionOp> correctionOps, bool wasTop1,
    std::string_view failedBacktrackRaw, std::string_view prevWord) {
    if (committedWord.empty()) {
        return;
    }
    d_ptr->postCommitUndos_++;
    d_ptr->stageLoss_[static_cast<size_t>(LossStage::Undo)]++;
    if (d_ptr->totalCommits_ > 0) {
        d_ptr->totalCommits_--;
    }
    if (wasTop1 && d_ptr->top1Hits_ > 0) {
        d_ptr->top1Hits_--;
    }
    const std::string resolvedAct = d_ptr->resolveAppId(d_ptr->activeApp_);
    if (!resolvedAct.empty()) {
        if (auto it = d_ptr->appProfiles_.find(resolvedAct);
            it != d_ptr->appProfiles_.end() && it->second.commits > 0) {
            it->second.commits--;
        }
    }
    if (d_ptr->lastTouchSnapshot_.valid) {
        const size_t pi = d_ptr->lastTouchSnapshot_.postureIdx;
        if (pi < d_ptr->spatialSlots_.size()) {
            d_ptr->spatialSlots_[pi] = d_ptr->lastTouchSnapshot_.beforeSlot;
            d_ptr->physicalCals_[pi] =
                d_ptr->lastTouchSnapshot_.beforePhysicalCal;
        }
        d_ptr->lastTouchSnapshot_.valid = false;
        d_ptr->scoringRevision_++;
    }
    unlearnPartialCandidate(rawInput, targetPinyin, committedWord, prevWord);
    // Also subtract backtrack strength using the actual `failedBacktrackRaw`
    // peak string (not final `rawInput`) when this commit followed a backtrack!
    if (!failedBacktrackRaw.empty() && failedBacktrackRaw != rawInput) {
        const auto normFailed = normalizeAlphaLower(failedBacktrackRaw);
        if (!normFailed.empty()) {
            auto bKey = d_ptr->prefKey('B', normFailed, committedWord);
            if (auto it = d_ptr->backtrackPrefs_.find(bKey);
                it != d_ptr->backtrackPrefs_.end()) {
                const float decayed = d_ptr->effectiveValue(
                    it->second.strength, it->second.lastTick,
                    kBacktrackTauTicks, it->second.lastEpochSec,
                    kBacktrackTauHours);
                it->second.strength = std::max(0.0F, decayed - 1.8F);
                it->second.lastTick = d_ptr->tick_;
                it->second.lastEpochSec = nowEpochSec();
                if (it->second.strength < 0.05F) {
                    d_ptr->backtrackPrefs_.erase(it);
                }
            }
        }
    }
    if (wasCorrection) {
        recordCorrection({}, correctionOps, PinyinCorrectionFeedback::Undone);
    }
    d_ptr->twin_.observeUndo(committedWord, wasCorrection);
}

void PinyinPersonalProfile::recordStageLoss(LossStage stage) {
    const size_t idx = static_cast<size_t>(stage);
    if (idx < d_ptr->stageLoss_.size()) {
        d_ptr->stageLoss_[idx]++;
    }
}

void PinyinPersonalProfile::clear() {
    habits().clear();
    d_ptr->twin_.clear();
    d_ptr->living_.clearUserState();
    d_ptr->keyOps_.clear();
    d_ptr->candidatePrefs_.clear();
    d_ptr->encodedPinyinPrefs_.clear();
    d_ptr->encodedContextPrefs_.clear();
    d_ptr->backtrackPrefs_.clear();
    d_ptr->appProfiles_.clear();
    d_ptr->refreshPrefScope();
    d_ptr->ephemeralEntities_.clear();
    d_ptr->stagingPhrases_.clear();
    d_ptr->stagingByNormPinyin_.clear();
    d_ptr->mixedWords_.clear();
    d_ptr->tick_ = 0;
    d_ptr->resetAllCountersAndSpatial();
    d_ptr->scoringRevision_++;
}

// --- Structured Visualization Export (JSON) ---
std::string PinyinPersonalProfile::exportDashboardJson() const {
    std::ostringstream os;
    os << std::fixed << std::setprecision(4);
    const uint64_t now = nowEpochSec();
    const float hitRate =
        d_ptr->totalCommits_ > 0
            ? static_cast<float>(d_ptr->top1Hits_) /
                  static_cast<float>(d_ptr->totalCommits_)
            : 0.0F;
    const std::string resolvedAct = d_ptr->resolveAppId(d_ptr->activeApp_);

    os << "{";
    os << "\"tick\":" << d_ptr->tick_ << ",";
    os << "\"activeApp\":\"" << escapeJson(d_ptr->activeApp_) << "\",";
    os << "\"resolvedActiveApp\":\"" << escapeJson(resolvedAct) << "\",";
    os << "\"activeInputRole\":" << inputRoleIndex(d_ptr->activeInputRole_)
       << ",";
    os << "\"activePosture\":" << postureIndex(d_ptr->activePosture_) << ",";
    os << "\"habits\":";
    habits().writeDashboard(os, habitContext());
    os << ",\"userTwin\":";
    d_ptr->twin_.writeDashboard(os, twinContext());
    const auto ls = d_ptr->living_.stats();
    os << ",\"living\":{\"ready\":" << (ls.ready ? "true" : "false")
       << ",\"loading\":" << (ls.loading ? "true" : "false")
       << ",\"scopes\":" << ls.scopes
       << ",\"episodes\":" << ls.episodes
       << ",\"updates\":" << ls.updates
       << ",\"bytes\":" << ls.bytes << "}";
    os << ",\"stats\":{";
    os << "\"totalCommits\":" << d_ptr->totalCommits_ << ",";
    os << "\"top1Hits\":" << d_ptr->top1Hits_ << ",";
    os << "\"top1HitRate\":" << hitRate << ",";
    os << "\"ephemeralEntityCount\":" << ephemeralEntityCount() << ",";
    os << "\"postCommitUndos\":" << d_ptr->postCommitUndos_ << ",";
    os << "\"stagingPromoted\":" << d_ptr->stagingPromoted_ << ",";
    os << "\"candidatePrefCount\":" << d_ptr->candidatePrefs_.size() << ",";
    os << "\"contextPrefCount\":" << contextualPrefCount() << ",";
    os << "\"backtrackCount\":" << d_ptr->backtrackPrefs_.size() << ",";
    os << "\"keyOpCount\":" << d_ptr->keyOps_.size() << ",";
    os << "\"appProfileCount\":" << d_ptr->appProfiles_.size() << ",";
    os << "\"stagingCount\":" << stagingPhraseCount() << ",";
    os << "\"learnedSpatialKeys\":" << learnedSpatialKeyCount();
    os << "},";

    os << "\"stageLoss\":{";
    os << "\"graph\":" << d_ptr->stageLoss_[0] << ",";
    os << "\"trie\":" << d_ptr->stageLoss_[1] << ",";
    os << "\"lattice\":" << d_ptr->stageLoss_[2] << ",";
    os << "\"rerank\":" << d_ptr->stageLoss_[3] << ",";
    os << "\"undo\":" << d_ptr->stageLoss_[4];
    os << "},";

    os << "\"weights\":{";
    os << "\"corrToleranceBias\":" << corrToleranceBias();
    os << "},";

    struct AppRow {
        std::string appId;
        const PinyinPersonalProfilePrivate::AppProfile *prof;
    };
    std::vector<AppRow> apps;
    apps.reserve(d_ptr->appProfiles_.size());
    for (const auto &[id, prof] : d_ptr->appProfiles_) {
        apps.push_back({id, &prof});
    }
    std::sort(apps.begin(), apps.end(), [](const AppRow &a, const AppRow &b) {
        if (a.prof->commits != b.prof->commits) {
            return a.prof->commits > b.prof->commits;
        }
        return a.prof->lastTick > b.prof->lastTick;
    });
    os << "\"appProfiles\":[";
    for (size_t i = 0; i < apps.size(); ++i) {
        if (i > 0) os << ",";
        const auto &id = apps[i].appId;
        const auto &prof = *apps[i].prof;
        os << "{\"appId\":\"" << escapeJson(id) << "\""
           << ",\"commits\":" << prof.commits
           << ",\"isolated\":" << (prof.isolated ? "true" : "false")
           << ",\"predictionIsolated\":" << (prof.predictionIsolated ? "true" : "false")
           << ",\"peer\":" << (habits().isPeer(id) ? "true" : "false")
           << ",\"closestPeer\":\"" << escapeJson(habits().closestPeer(id, now))
           << "\""
           << ",\"mergedTarget\":\"" << escapeJson(prof.mergedTarget) << "\""
           << ",\"searchRatio\":" << prof.searchRoleEma
           << ",\"sendRatio\":" << prof.sendRoleEma
           << ",\"avgChars\":" << prof.avgCommitCharsEma << "}";
    }
    os << "],";

    os << "\"spatialPostures\":[";
    for (size_t p = 0; p < d_ptr->spatialSlots_.size(); ++p) {
        if (p > 0) os << ",";
        const bool isLand = (p == static_cast<size_t>(TouchPosture::Landscape));
        const bool useTwin = d_ptr->twin_.hasLearnedMotorModel(isLand);
        const auto &slot = d_ptr->spatialSlots_[p];
        os << "{\"posture\":" << p
           << ",\"hasLearned\":" << ((useTwin || slot.hasLearned) ? "true" : "false")
           << ",\"keys\":[";
        for (size_t k = 0; k < 26; ++k) {
            if (k > 0) os << ",";
            const char ch = static_cast<char>('a' + k);
            if (useTwin) {
                const auto g = d_ptr->twin_.motorKeySnapshot(ch, isLand);
                const float corr = std::clamp(
                    g.covXY / std::sqrt(std::max(1e-6F, g.varX * g.varY)),
                    -0.99F, 0.99F);
                os << "{\"ch\":\"" << ch << "\""
                   << ",\"dx\":" << g.meanDx << ",\"dy\":" << g.meanDy
                   << ",\"sx\":" << std::sqrt(g.varX)
                   << ",\"sy\":" << std::sqrt(g.varY)
                   << ",\"corr\":" << corr
                   << ",\"samples\":" << g.samples << "}";
            } else {
                const auto &g = slot.keyGaussians[k];
                os << "{\"ch\":\"" << ch << "\""
                   << ",\"dx\":" << g.meanDx << ",\"dy\":" << g.meanDy
                   << ",\"sx\":" << std::sqrt(g.varX)
                   << ",\"sy\":" << std::sqrt(g.varY)
                   << ",\"corr\":" << g.correlation()
                   << ",\"samples\":" << g.samples << "}";
            }
        }
        os << "]}";
    }
    os << "],";

    struct WordRow {
        std::string pinyin;
        std::string word;
        float longTerm;
        float recent;
        float score;
    };
    std::vector<WordRow> topWords;
    topWords.reserve(d_ptr->candidatePrefs_.size());
    for (const auto &[key, entry] : d_ptr->candidatePrefs_) {
        if (key.size() < 3 || key[0] != 'P') continue;
        std::string_view rest(key.data() + 1, key.size() - 1);
        auto tab = rest.find('\t');
        if (tab == std::string_view::npos) continue;
        const float l = d_ptr->effectiveValue(
            entry.longTerm, entry.lastTick, kLongTermTauTicks,
            entry.lastEpochSec, kLongTermTauHours);
        const float r = d_ptr->effectiveValue(
            entry.recent, entry.lastTick, kRecentTauTicks, entry.lastEpochSec,
            kRecentTauHours);
        const float u = std::log1p(l) * 0.85F + r * 0.50F;
        if (u >= 0.05F) {
            auto py = PinyinPersonalProfilePrivate::stripScopePrefix(
                rest.substr(0, tab));
            topWords.push_back({std::string(py),
                                std::string(rest.substr(tab + 1)), l, r, u});
        }
    }
    std::sort(topWords.begin(), topWords.end(),
              [](const WordRow &a, const WordRow &b) {
                  return a.score > b.score;
              });
    if (topWords.size() > 40) topWords.resize(40);
    os << "\"topWords\":[";
    for (size_t i = 0; i < topWords.size(); ++i) {
        if (i > 0) os << ",";
        os << "{\"pinyin\":\"" << escapeJson(topWords[i].pinyin)
           << "\",\"word\":\"" << escapeJson(topWords[i].word)
           << "\",\"longTerm\":" << topWords[i].longTerm
           << ",\"recent\":" << topWords[i].recent
           << ",\"score\":" << topWords[i].score << "}";
    }
    os << "],";

    struct CtxRow {
        std::string prevWord;
        std::string pinyin;
        std::string word;
        float score;
    };
    std::vector<CtxRow> ctxPrefs;
    for (const auto &[key, entry] : d_ptr->candidatePrefs_) {
        if (key.size() < 4 || key[0] != 'X') continue;
        std::string_view rest(key.data() + 1, key.size() - 1);
        auto tab = rest.find('\t');
        if (tab == std::string_view::npos) continue;
        auto cleanScope = PinyinPersonalProfilePrivate::stripScopePrefix(
            rest.substr(0, tab));
        auto sep = cleanScope.find(PinyinPersonalProfilePrivate::ctxSep);
        if (sep == std::string_view::npos || sep == 0 ||
            sep + 1 >= cleanScope.size()) {
            continue;
        }
        const float l = d_ptr->effectiveValue(
            entry.longTerm, entry.lastTick, kLongTermTauTicks,
            entry.lastEpochSec, kLongTermTauHours);
        const float r = d_ptr->effectiveValue(
            entry.recent, entry.lastTick, kRecentTauTicks, entry.lastEpochSec,
            kRecentTauHours);
        const float u = std::log1p(l) * 0.95F + r * 0.58F;
        if (u >= 0.08F) {
            ctxPrefs.push_back({std::string(cleanScope.substr(0, sep)),
                                std::string(cleanScope.substr(sep + 1)),
                                std::string(rest.substr(tab + 1)), u});
        }
    }
    std::sort(ctxPrefs.begin(), ctxPrefs.end(),
              [](const CtxRow &a, const CtxRow &b) {
                  return a.score > b.score;
              });
    if (ctxPrefs.size() > 24) ctxPrefs.resize(24);
    os << "\"contextPrefs\":[";
    for (size_t i = 0; i < ctxPrefs.size(); ++i) {
        if (i > 0) os << ",";
        os << "{\"prevWord\":\"" << escapeJson(ctxPrefs[i].prevWord)
           << "\",\"pinyin\":\"" << escapeJson(ctxPrefs[i].pinyin)
           << "\",\"word\":\"" << escapeJson(ctxPrefs[i].word)
           << "\",\"score\":" << ctxPrefs[i].score << "}";
    }
    os << "],";

    struct StagingRow {
        std::string pinyin;
        std::string word;
        int confirmCount;
    };
    std::vector<StagingRow> stagings;
    for (const auto &[key, entry] : d_ptr->stagingPhrases_) {
        if (entry.confirmCount <= 0 || entry.rejectedUntilTick > d_ptr->tick_) {
            continue;
        }
        auto tab = key.find('\t');
        if (tab == std::string::npos) continue;
        // Strip internal appId\x1f scope prefix so Dashboard promote_staging
        // sends clean pinyin to promoteStagingPhrase() and UserDict!
        const auto cleanPy = PinyinPersonalProfilePrivate::stripScopePrefix(
            std::string_view(key.data(), tab));
        stagings.push_back(
            {std::string(cleanPy), key.substr(tab + 1), entry.confirmCount});
    }
    if (stagings.size() > 40) stagings.resize(40);
    os << "\"stagingPhrases\":[";
    for (size_t i = 0; i < stagings.size(); ++i) {
        if (i > 0) os << ",";
        os << "{\"pinyin\":\"" << escapeJson(stagings[i].pinyin)
           << "\",\"word\":\"" << escapeJson(stagings[i].word)
           << "\",\"confirmCount\":" << stagings[i].confirmCount << "}";
    }
    os << "],";

    struct OpRow {
        int type;
        char typed;
        char intended;
        float score;
    };
    std::vector<OpRow> ops;
    for (const auto &[key, entry] : d_ptr->keyOps_) {
        auto parsed = PinyinCorrectionOp::fromPackedKey(key);
        if (!parsed) continue;
        const float eff = d_ptr->effectiveSignedValue(
            entry.score, entry.lastTick, kOpTauTicks, entry.lastEpochSec,
            kOpTauHours);
        if (std::abs(eff) < 0.08F) continue;
        ops.push_back({static_cast<int>(parsed->type), parsed->typed,
                       parsed->intended, eff});
    }
    std::sort(ops.begin(), ops.end(), [](const OpRow &a, const OpRow &b) {
        return std::abs(a.score) > std::abs(b.score);
    });
    if (ops.size() > 20) ops.resize(20);
    os << "\"keyOps\":[";
    for (size_t i = 0; i < ops.size(); ++i) {
        if (i > 0) os << ",";
        os << "{\"type\":" << ops[i].type << ",\"typed\":\"" << ops[i].typed
           << "\",\"intended\":\"" << ops[i].intended
           << "\",\"score\":" << ops[i].score << "}";
    }
    os << "],";

    struct EphRow {
        std::string word;
        float score;
        uint64_t remainSec;
    };
    std::vector<EphRow> ephs;
    for (const auto &[rawKey, entry] : d_ptr->ephemeralEntities_) {
        if (now >= entry.expireEpochSec) continue;
        if (!d_ptr->keyMatchesActiveScope(rawKey)) continue;
        const auto cleanWord =
            PinyinPersonalProfilePrivate::stripScopePrefix(rawKey);
        const float sc = scoreEphemeralEntity(cleanWord);
        if (sc >= 0.05F) {
            ephs.push_back(
                {std::string(cleanWord), sc, entry.expireEpochSec - now});
        }
    }
    std::sort(ephs.begin(), ephs.end(), [](const EphRow &a, const EphRow &b) {
        return a.score > b.score;
    });
    if (ephs.size() > 24) ephs.resize(24);
    os << "\"ephemeralEntities\":[";
    for (size_t i = 0; i < ephs.size(); ++i) {
        if (i > 0) os << ",";
        os << "{\"word\":\"" << escapeJson(ephs[i].word)
           << "\",\"score\":" << ephs[i].score
           << ",\"remainSec\":" << ephs[i].remainSec << "}";
    }
    os << "]}";
    return os.str();
}

bool PinyinPersonalProfile::load(std::istream &in) {
    // Validate magic header BEFORE clearing existing in-memory state so a
    // corrupted or truncated stream never wipes live user data.
    std::string line;
    if (!std::getline(in, line) ||
        (line != kFileMagicV1 && line != kFileMagicV2 &&
         line != kFileMagicV3 && line != kFileMagicV4 &&
         line != kFileMagicV5 && line != kFileMagicV6 &&
         line != kFileMagicV7 && line != kFileMagicV8)) {
        return false;
    }
    clear();
    const bool isV3OrNewer =
        (line == kFileMagicV3 || line == kFileMagicV4 ||
         line == kFileMagicV5 || line == kFileMagicV6 ||
         line == kFileMagicV7 || line == kFileMagicV8);
    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }
        std::istringstream iss(line);
        std::string kind;
        if (!std::getline(iss, kind, '\t')) {
            continue;
        }
        if (kind == "H4") {
            if (line.size() < 4096) habits().loadRecord(iss);
        } else if (kind == "TW") {
            if (line.size() < 16384) d_ptr->twin_.loadRecord(iss);
        } else if (kind == "SL") {
            uint64_t g = 0, tr = 0, lt = 0, rr = 0, un = 0;
            if (iss >> g >> tr >> lt >> rr >> un) {
                d_ptr->stageLoss_ = {g, tr, lt, rr, un};
            }
        } else if (kind == "T") {
            uint64_t t = 0;
            if (iss >> t) {
                d_ptr->tick_ = t;
            }
        } else if (kind == "S") {
            uint64_t c = 0, h = 0, rh = 0, rr = 0, ps = 0, pu = 0, sp = 0;
            if (iss >> c >> h >> rh >> rr >> ps >> pu >> sp) {
                d_ptr->totalCommits_ = c;
                d_ptr->top1Hits_ = h;
                d_ptr->postCommitUndos_ = pu;
                d_ptr->stagingPromoted_ = sp;
            }
        } else if (kind == "PC" || kind == "PCS") {
            int p = 0;
            if (kind == "PCS" && !(iss >> p)) {
                continue;
            }
            if (p < 0 || p >= static_cast<int>(TouchPosture::Count)) {
                continue;
            }
            float dm = 85.0F, dv = 900.0F, sm = 0.08F, sv = 0.0025F,
                  mm = 0.14F, mv = 0.02F, cnt = 0.0F, scnt = 0.0F;
            if (iss >> dm >> dv >> sm >> sv >> mm >> mv >> cnt >> scnt) {
                auto &pc = d_ptr->physicalCals_[static_cast<size_t>(p)];
                pc.dwellMean = std::clamp(dm, 10.0F, 500.0F);
                pc.dwellVar = std::clamp(dv, 64.0F, 40000.0F);
                pc.sizeMean = std::clamp(sm, 0.0F, 1.0F);
                pc.sizeVar = std::clamp(sv, 0.0002F, 0.25F);
                pc.moveMean = std::clamp(mm, 0.0F, 3.0F);
                pc.moveVar = std::clamp(mv, 0.0025F, 1.0F);
                pc.samples = std::clamp(cnt, 0.0F, 120.0F);
                pc.sizeSamples = std::clamp(scnt, 0.0F, 120.0F);
            }
        } else if (kind == "O") {
            uint32_t key = 0;
            float score = 0.0F;
            uint64_t lastTick = 0;
            uint64_t lastEpoch = 0;
            if ((iss >> key >> score >> lastTick) &&
                PinyinCorrectionOp::fromPackedKey(key).has_value()) {
                iss >> lastEpoch;
                d_ptr->keyOps_[key] = {
                    std::clamp(score, kMinOpScore, kMaxOpScore), lastTick,
                    lastEpoch};
            }
        } else if (kind == "G") {
            std::string chStr;
            float mx = 0.0F, my = 0.0F, vx = kPriorVarX, vy = kPriorVarY,
                  samples = 0.0F;
            if ((iss >> chStr >> mx >> my >> vx >> vy >> samples) &&
                chStr.size() == 1 && isAsciiLower(chStr[0]) && samples > 0.0F) {
                auto &slot = d_ptr->spatialSlots_[0];
                auto &g =
                    slot.keyGaussians[static_cast<size_t>(chStr[0] - 'a')];
                g.meanDx = std::clamp(mx, -kMaxKeyMeanShift, kMaxKeyMeanShift);
                g.meanDy = std::clamp(my, -kMaxKeyMeanShift, kMaxKeyMeanShift);
                g.varX = std::clamp(vx, kMinVar, kMaxVar);
                g.varY = std::clamp(vy, kMinVar, kMaxVar);
                g.refreshDerived();
                g.samples = std::clamp(samples, 0.0F, kMaxSpatialSamples);
                slot.hasLearned = true;
            }
        } else if (kind == "GS") {
            int p = -1;
            std::string chStr;
            float mx = 0.0F, my = 0.0F, vx = kPriorVarX, vy = kPriorVarY,
                  samples = 0.0F, cov = 0.0F;
            if ((iss >> p >> chStr >> mx >> my >> vx >> vy >> samples) &&
                p >= 0 && p < static_cast<int>(TouchPosture::Count) &&
                chStr.size() == 1 && isAsciiLower(chStr[0]) && samples > 0.0F) {
                iss >> cov;
                auto &slot = d_ptr->spatialSlots_[static_cast<size_t>(p)];
                auto &g =
                    slot.keyGaussians[static_cast<size_t>(chStr[0] - 'a')];
                g.meanDx = std::clamp(mx, -kMaxKeyMeanShift, kMaxKeyMeanShift);
                g.meanDy = std::clamp(my, -kMaxKeyMeanShift, kMaxKeyMeanShift);
                g.varX = std::clamp(vx, kMinVar, kMaxVar);
                g.varY = std::clamp(vy, kMinVar, kMaxVar);
                g.covXY = cov;
                g.refreshDerived();
                g.samples = std::clamp(samples, 0.0F, kMaxSpatialSamples);
                slot.hasLearned = true;
            }
        } else if (kind == "W") {
            float corrBias = 0.0F, ignoredSpatial = 1.0F, ignoredPref = 1.0F;
            if (iss >> corrBias >> ignoredSpatial >> ignoredPref) {
                d_ptr->corrToleranceBias_ = std::clamp(
                    corrBias, kMinCorrToleranceBias, kMaxCorrToleranceBias);
                float samples = 0.0F;
                uint64_t lastTick = 0, lastEpoch = 0;
                if (iss >> samples >> lastTick >> lastEpoch) {
                    d_ptr->correctionSamples_ =
                        std::clamp(samples, 0.0F, kMaxCorrectionSamples);
                    d_ptr->correctionLastTick_ = lastTick;
                    d_ptr->correctionLastEpochSec_ = lastEpoch;
                } else if (corrBias != 0.0F) {
                    d_ptr->correctionSamples_ = kMaxCorrectionSamples;
                    d_ptr->correctionLastTick_ = d_ptr->tick_;
                    d_ptr->correctionLastEpochSec_ = nowEpochSec();
                }
            }
        } else if (kind == "P" || kind == "R" ||
                   (isV3OrNewer && kind == "X")) {
            if (!isV3OrNewer) {
                std::string scopeEsc, wordEsc, hitsStr, tickStr;
                if (!std::getline(iss, scopeEsc, '\t') ||
                    !std::getline(iss, wordEsc, '\t') ||
                    !std::getline(iss, hitsStr, '\t') ||
                    !std::getline(iss, tickStr, '\t')) {
                    continue;
                }
                try {
                    float hits = std::stof(hitsStr);
                    uint64_t lastTick = std::stoull(tickStr);
                    if (hits >= 0.05F) {
                        auto key = makePrefKey(kind[0], unescapeField(scopeEsc),
                                               unescapeField(wordEsc));
                        d_ptr->candidatePrefs_[std::move(key)] = {
                            std::min(kMaxLongTermScore, hits * 0.65F),
                            std::min(kMaxRecentScore, hits), lastTick, 0};
                    }
                } catch (...) {
                    continue;
                }
            } else {
                std::string scopeEsc, wordEsc, longStr, recentStr, tickStr,
                    epochStr;
                if (!std::getline(iss, scopeEsc, '\t') ||
                    !std::getline(iss, wordEsc, '\t') ||
                    !std::getline(iss, longStr, '\t') ||
                    !std::getline(iss, recentStr, '\t') ||
                    !std::getline(iss, tickStr, '\t')) {
                    continue;
                }
                try {
                    float longTerm = std::stof(longStr);
                    float recent = std::stof(recentStr);
                    uint64_t lastTick = std::stoull(tickStr);
                    uint64_t lastEpoch = 0;
                    if (std::getline(iss, epochStr, '\t') &&
                        !epochStr.empty()) {
                        lastEpoch = std::stoull(epochStr);
                    }
                    if (longTerm >= 0.05F || recent >= 0.05F) {
                        auto key = makePrefKey(kind[0], unescapeField(scopeEsc),
                                               unescapeField(wordEsc));
                        d_ptr->candidatePrefs_[std::move(key)] = {
                            std::clamp(longTerm, 0.0F, kMaxLongTermScore),
                            std::clamp(recent, 0.0F, kMaxRecentScore), lastTick,
                            lastEpoch};
                    }
                } catch (...) {
                    continue;
                }
            }
        } else if (kind == "B") {
            std::string scopeEsc, wordEsc, pinyinEsc, strengthStr, tickStr,
                epochStr;
            if (!std::getline(iss, scopeEsc, '\t') ||
                !std::getline(iss, wordEsc, '\t') ||
                !std::getline(iss, pinyinEsc, '\t') ||
                !std::getline(iss, strengthStr, '\t') ||
                !std::getline(iss, tickStr, '\t')) {
                continue;
            }
            try {
                float strength = std::stof(strengthStr);
                uint64_t lastTick = std::stoull(tickStr);
                uint64_t lastEpoch = 0;
                if (std::getline(iss, epochStr, '\t') && !epochStr.empty()) {
                    lastEpoch = std::stoull(epochStr);
                }
                if (strength >= 0.05F) {
                    auto key = makePrefKey('B', unescapeField(scopeEsc),
                                           unescapeField(wordEsc));
                    d_ptr->backtrackPrefs_[std::move(key)] = {
                        unescapeField(pinyinEsc),
                        std::min(kMaxBacktrackScore, strength), lastTick,
                        lastEpoch};
                }
            } catch (...) {
                continue;
            }
        } else if (kind == "AP") {
            std::string appEsc, commitsStr, wStr, manualStr, isoStr,
                mergedEsc, tickStr, epochStr, sEmaStr, sendEmaStr, multiEmaStr,
                charsEmaStr;
            if (!std::getline(iss, appEsc, '\t') ||
                !std::getline(iss, commitsStr, '\t') ||
                !std::getline(iss, wStr, '\t') ||
                !std::getline(iss, manualStr, '\t') ||
                !std::getline(iss, isoStr, '\t') ||
                !std::getline(iss, mergedEsc, '\t') ||
                !std::getline(iss, tickStr, '\t')) {
                continue;
            }
            try {
                const std::string appId =
                    normalizeAppId(unescapeField(appEsc));
                if (appId.empty()) {
                    continue;
                }
                auto &prof = d_ptr->appProfiles_[appId];
                prof.commits = std::stoull(commitsStr);
                prof.isolated = (std::stoi(isoStr) != 0);
                prof.mergedTarget = normalizeAppId(unescapeField(mergedEsc));
                if (prof.mergedTarget == appId) {
                    prof.mergedTarget.clear();
                }
                prof.lastTick = std::stoull(tickStr);
                if (std::getline(iss, epochStr, '\t') && !epochStr.empty()) {
                    prof.lastEpochSec = std::stoull(epochStr);
                }
                if (std::getline(iss, sEmaStr, '\t') && !sEmaStr.empty()) {
                    prof.searchRoleEma =
                        std::clamp(std::stof(sEmaStr), 0.0F, 1.0F);
                }
                if (std::getline(iss, sendEmaStr, '\t') &&
                    !sendEmaStr.empty()) {
                    prof.sendRoleEma =
                        std::clamp(std::stof(sendEmaStr), 0.0F, 1.0F);
                }
                std::getline(iss, multiEmaStr, '\t'); // legacy unused field
                if (std::getline(iss, charsEmaStr, '\t') &&
                    !charsEmaStr.empty()) {
                    prof.avgCommitCharsEma =
                        std::clamp(std::stof(charsEmaStr), 1.0F, 24.0F);
                }
                std::string predictionFlag;
                if (std::getline(iss, predictionFlag, '\t') &&
                    !predictionFlag.empty()) {
                    prof.predictionIsolated =
                        prof.isolated && (predictionFlag == "1");
                } else {
                    prof.predictionIsolated = prof.isolated;
                }
            } catch (...) {
                continue;
            }
        } else if (kind == "ST") {
            std::string pyEsc, wordEsc, cntStr, tickStr, epochStr, rejStr;
            if (!std::getline(iss, pyEsc, '\t') ||
                !std::getline(iss, wordEsc, '\t') ||
                !std::getline(iss, cntStr, '\t') ||
                !std::getline(iss, tickStr, '\t')) {
                continue;
            }
            try {
                int cnt = std::stoi(cntStr);
                uint64_t lastTick = std::stoull(tickStr);
                uint64_t lastEpoch = 0;
                uint64_t rejUntil = 0;
                if (std::getline(iss, epochStr, '\t') && !epochStr.empty()) {
                    lastEpoch = std::stoull(epochStr);
                }
                if (std::getline(iss, rejStr, '\t') && !rejStr.empty()) {
                    rejUntil = std::stoull(rejStr);
                }
                if (cnt > 0 || rejUntil > d_ptr->tick_) {
                    d_ptr->stagingPhrases_[makeScopeWordKey(
                        unescapeField(pyEsc), unescapeField(wordEsc))] = {
                        cnt, lastTick, lastEpoch, rejUntil};
                }
            } catch (...) {
                continue;
            }
        } else if (kind == "EN") {
            std::string lowerEsc, prefEsc, strStr, tickStr, epochStr;
            if (!std::getline(iss, lowerEsc, '\t') ||
                !std::getline(iss, prefEsc, '\t') ||
                !std::getline(iss, strStr, '\t') ||
                !std::getline(iss, tickStr, '\t')) {
                continue;
            }
            try {
                float strength = std::clamp(std::stof(strStr), 0.0F, 12.0F);
                uint64_t lastTick = std::stoull(tickStr);
                uint64_t lastEpoch = 0;
                if (std::getline(iss, epochStr, '\t') && !epochStr.empty()) {
                    lastEpoch = std::stoull(epochStr);
                }
                auto lowerKey = unescapeField(lowerEsc);
                auto pref = unescapeField(prefEsc);
                if (!lowerKey.empty() && !pref.empty() && strength >= 0.1F) {
                    d_ptr->mixedWords_[std::move(lowerKey)] = {
                        std::move(pref), strength, lastTick, lastEpoch};
                }
            } catch (...) {
                continue;
            }
        }
        // Legacy retired tags (C, NB, NT, CO, TC, AR, AB, OV, D, DS, PT, GW,
        // RW, DP) are intentionally skipped for seamless forward migration.
    }
    d_ptr->pruneMapFrecency(d_ptr->keyOps_, kMaxKeyOps, kOpTauTicks,
                            kOpTauHours);
    d_ptr->pruneCandMapIfOverLimit(d_ptr->candidatePrefs_, kMaxCandidatePrefs);
    d_ptr->pruneMapFrecency(d_ptr->backtrackPrefs_, kMaxBacktrackPrefs,
                            kBacktrackTauTicks, kBacktrackTauHours);
    d_ptr->pruneAppProfilesIfOverLimit();
    d_ptr->pruneMapFrecency(d_ptr->stagingPhrases_, kMaxStagingPhrases,
                            kStagingTauTicks, kStagingTauHours);
    d_ptr->pruneMapFrecency(d_ptr->mixedWords_, kMaxMixedCaseWords,
                            kLongTermTauTicks, kLongTermTauHours);
    d_ptr->rebuildStagingIndex();
    d_ptr->rebuildEncodedMirror();
    d_ptr->refreshPrefScope();
    d_ptr->scoringRevision_++;
    return !in.bad();
}

void PinyinPersonalProfile::save(std::ostream &out) const {
    out << kFileMagicV8 << '\n';
    habits().save(out);
    d_ptr->twin_.save(out);
    out << "T\t" << d_ptr->tick_ << '\n';
    out << "S\t" << d_ptr->totalCommits_ << ' ' << d_ptr->top1Hits_
        << " 0 0 0 " << d_ptr->postCommitUndos_ << ' '
        << d_ptr->stagingPromoted_ << " 0 0\n";
    out << "SL\t" << d_ptr->stageLoss_[0] << ' ' << d_ptr->stageLoss_[1] << ' '
        << d_ptr->stageLoss_[2] << ' ' << d_ptr->stageLoss_[3] << ' '
        << d_ptr->stageLoss_[4] << '\n';
    for (size_t p = 0; p < d_ptr->physicalCals_.size(); ++p) {
        const auto &pc = d_ptr->physicalCals_[p];
        if (pc.samples > 0.0F) {
            if (p == 0) {
                out << "PC\t";
            } else {
                out << "PCS\t" << p << ' ';
            }
            out << pc.dwellMean << ' ' << pc.dwellVar << ' ' << pc.sizeMean
                << ' ' << pc.sizeVar << ' ' << pc.moveMean << ' ' << pc.moveVar
                << ' ' << pc.samples << ' ' << pc.sizeSamples << '\n';
        }
    }
    if (d_ptr->correctionSamples_ > 0.0F) {
        out << "W\t" << d_ptr->corrToleranceBias_ << " 1 1 "
            << d_ptr->correctionSamples_ << ' ' << d_ptr->correctionLastTick_
            << ' ' << d_ptr->correctionLastEpochSec_ << '\n';
    }
    for (size_t p = 0; p < d_ptr->spatialSlots_.size(); ++p) {
        const auto &slot = d_ptr->spatialSlots_[p];
        if (!slot.hasLearned) {
            continue;
        }
        for (size_t i = 0; i < 26; ++i) {
            const auto &g = slot.keyGaussians[i];
            if (g.samples > 0.0F) {
                out << "GS\t" << p << ' ' << static_cast<char>('a' + i) << ' '
                    << g.meanDx << ' ' << g.meanDy << ' ' << g.varX << ' '
                    << g.varY << ' ' << g.samples << ' ' << g.covXY << '\n';
            }
        }
    }
    for (const auto &[key, entry] : d_ptr->keyOps_) {
        out << "O\t" << key << ' ' << entry.score << ' ' << entry.lastTick
            << ' ' << entry.lastEpochSec << '\n';
    }
    auto splitPrefKey = [](std::string_view key, char &ns,
                           std::string_view &scope,
                           std::string_view &word) -> bool {
        if (key.size() < 3) {
            return false;
        }
        ns = key[0];
        auto rest = key.substr(1);
        auto tabPos = rest.find('\t');
        if (tabPos == std::string_view::npos) {
            return false;
        }
        scope = rest.substr(0, tabPos);
        word = rest.substr(tabPos + 1);
        return true;
    };
    for (const auto &[key, entry] : d_ptr->candidatePrefs_) {
        char ns = '\0';
        std::string_view scope, word;
        if (splitPrefKey(key, ns, scope, word)) {
            out << ns << '\t' << escapeField(scope) << '\t' << escapeField(word)
                << '\t' << entry.longTerm << '\t' << entry.recent << '\t'
                << entry.lastTick << '\t' << entry.lastEpochSec << '\n';
        }
    }
    for (const auto &[key, entry] : d_ptr->backtrackPrefs_) {
        char ns = '\0';
        std::string_view scope, word;
        if (splitPrefKey(key, ns, scope, word)) {
            out << "B\t" << escapeField(scope) << '\t' << escapeField(word)
                << '\t' << escapeField(entry.targetPinyin) << '\t'
                << entry.strength << '\t' << entry.lastTick << '\t'
                << entry.lastEpochSec << '\n';
        }
    }
    for (const auto &[appId, prof] : d_ptr->appProfiles_) {
        out << "AP\t" << escapeField(appId) << '\t' << prof.commits
            << "\t0.75\t0\t" << (prof.isolated ? 1 : 0) << '\t'
            << escapeField(prof.mergedTarget) << '\t' << prof.lastTick << '\t'
            << prof.lastEpochSec << '\t' << prof.searchRoleEma << '\t'
            << prof.sendRoleEma << "\t0\t" << prof.avgCommitCharsEma << '\t'
            << (prof.predictionIsolated ? 1 : 0) << '\n';
    }
    for (const auto &[key, entry] : d_ptr->stagingPhrases_) {
        auto tab = key.find('\t');
        if (tab == std::string::npos) continue;
        out << "ST\t" << escapeField(std::string_view(key).substr(0, tab))
            << '\t' << escapeField(std::string_view(key).substr(tab + 1))
            << '\t' << entry.confirmCount << '\t' << entry.lastTick << '\t'
            << entry.lastEpochSec << '\t' << entry.rejectedUntilTick << '\n';
    }
    for (const auto &[lowerKey, e] : d_ptr->mixedWords_) {
        out << "EN\t" << escapeField(lowerKey) << '\t'
            << escapeField(e.preferred) << '\t' << e.strength << '\t'
            << e.lastTick << '\t' << e.lastEpochSec << '\n';
    }
}

size_t PinyinPersonalProfile::opCount() const { return d_ptr->keyOps_.size(); }

size_t PinyinPersonalProfile::candidatePrefCount() const {
    return d_ptr->candidatePrefs_.size();
}

size_t PinyinPersonalProfile::contextualPrefCount() const {
    return d_ptr->encodedContextPrefs_.size();
}

size_t PinyinPersonalProfile::backtrackCount() const {
    return d_ptr->backtrackPrefs_.size();
}

size_t PinyinPersonalProfile::learnedSpatialKeyCount() const {
    const bool isLandscape = (d_ptr->activePosture_ == TouchPosture::Landscape);
    if (d_ptr->twin_.hasLearnedMotorModel(isLandscape)) {
        return d_ptr->twin_.learnedMotorKeyCount(isLandscape);
    }
    size_t count = 0;
    for (const auto &g : d_ptr->activeSpatial().keyGaussians) {
        if (g.samples > 0.0F) {
            ++count;
        }
    }
    return count;
}

uint64_t PinyinPersonalProfile::scoringRevision() const {
    // Only invalidate the 1024-entry matchState_ LRU on structural/motor/
    // phonology/scope changes, NOT on every routine lexical UserTwin commit!
    return d_ptr->scoringRevision_ + d_ptr->twin_.motorRevision();
}

} // namespace libime
