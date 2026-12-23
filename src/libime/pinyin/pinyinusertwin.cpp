/*
 * SPDX-FileCopyrightText: 2026 Fcitx5 for Android Contributors
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#include "pinyinusertwin.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <deque>
#include <iomanip>
#include <istream>
#include <limits>
#include <map>
#include <ostream>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <fcitx-utils/utf8.h>
#include "pinyinsyllablefst.h"

namespace libime {

namespace {

// Keep the legacy projection (and scope token) in place for older readers.
// The optional, bounded tail stores the full signed vector in two hex digits
// per component. Even with 32 owners the row fits the 1024-byte TW limit.
#ifndef MIO_SEMANTIC_DIM
#define MIO_SEMANTIC_DIM 24
#endif
constexpr size_t kEmbedDim = MIO_SEMANTIC_DIM;
constexpr size_t kLegacyDim = 24;
static_assert(kEmbedDim == 24 || kEmbedDim == 64 || kEmbedDim == 128);
using Embedding = std::array<int8_t, kEmbedDim>;

// Dimension-adaptive geometry constants calibrated to 1/sqrt(kEmbedDim) random
// orthogonal noise floor (sigma: 24d=0.204, 64d=0.125, 128d=0.088).
constexpr float kTopicCosGate =
    (kEmbedDim == 24) ? 0.36F : (kEmbedDim == 64 ? 0.28F : 0.23F);
constexpr float kTopicEmbedGain =
    (kEmbedDim == 24) ? 1.25F : (kEmbedDim == 64 ? 1.18F : 1.12F);
constexpr float kPersonaCentGate =
    (kEmbedDim == 24) ? 0.34F : (kEmbedDim == 64 ? 0.26F : 0.22F);
constexpr float kPersonaCentMargin =
    (kEmbedDim == 24) ? 0.10F : (kEmbedDim == 64 ? 0.08F : 0.07F);
constexpr float kBeliefDiffGate = (kEmbedDim == 24) ? 0.05F : 0.035F;
constexpr float kBeliefTempScale =
    (kEmbedDim == 24) ? 1.0F : (kEmbedDim == 64 ? 1.15F : 1.30F);
constexpr float kSgdTemp =
    (kEmbedDim == 24) ? 2.0F : (kEmbedDim == 64 ? 1.9F : 1.85F);
constexpr int kSgdNegSamples = (kEmbedDim == 24) ? 3 : 4;
constexpr float kRecallCosGate =
    (kEmbedDim == 24) ? 0.45F : (kEmbedDim == 64 ? 0.36F : 0.30F);

int8_t quantize(float scaled) {
    // Inputs are normalized. Avoid a library call per component in SGD.
    scaled = std::clamp(scaled, -120.0F, 120.0F);
    return static_cast<int8_t>(scaled + std::copysign(0.5F, scaled));
}

float computeInvNorm(const Embedding &v) {
    int32_t sq = 0;
    for (size_t k = 0; k < kEmbedDim; ++k) {
        const int32_t x = v[k];
        sq += x * x;
    }
    return sq > 0 ? (1.0F / std::sqrt(static_cast<float>(sq))) : 0.0F;
}

// Per-vector dynamic max-abs int8 quantization: maps the largest coordinate to
// +/-120 regardless of kEmbedDim, boosting 128-dim per-coordinate resolution
// ~3.5x over fixed *120 and preventing small SGD gradients from rounding to 0.
void packDynamicInt8(const std::array<float, kEmbedDim> &src, Embedding &out,
                     float &outInvNorm) {
    float maxAbs = 0.0F;
    for (size_t k = 0; k < kEmbedDim; ++k) {
        maxAbs = std::max(maxAbs, std::abs(src[k]));
    }
    if (maxAbs <= 1e-6F) {
        out.fill(0);
        outInvNorm = 0.0F;
        return;
    }
    const float scale = 120.0F / maxAbs;
    int32_t sq = 0;
    for (size_t k = 0; k < kEmbedDim; ++k) {
        const int8_t q = quantize(src[k] * scale);
        out[k] = q;
        sq += static_cast<int32_t>(q) * static_cast<int32_t>(q);
    }
    outInvNorm = sq > 0 ? (1.0F / std::sqrt(static_cast<float>(sq))) : 0.0F;
}

// Pure integer int8 x int8 -> int32 dot product (auto-vectorizes to ARM64 NEON
// and x86 AVX2/SSE with 16-byte aligned 128-dim arrays), scaled once at the end.
inline float dotCosineInt8(const Embedding &a, float invNormA,
                           const Embedding &b, float invNormB) {
    if (invNormA <= 0.0F || invNormB <= 0.0F) {
        return 0.0F;
    }
    int32_t acc = 0;
    for (size_t k = 0; k < kEmbedDim; ++k) {
        acc += static_cast<int32_t>(a[k]) * static_cast<int32_t>(b[k]);
    }
    return static_cast<float>(acc) * (invNormA * invNormB);
}

void writeEmbedding(std::ostream &out, const Embedding &vec,
                    std::string_view scope = {}) {
    float scale = 1.0F;
    if constexpr (kEmbedDim > kLegacyDim) {
        int sq = 0;
        for (size_t i = 0; i < kLegacyDim; ++i) sq += vec[i] * vec[i];
        if (sq) scale = 120.0F / std::sqrt(static_cast<float>(sq));
    }
    for (size_t i = 0; i < kLegacyDim; ++i)
        out << ' ' << static_cast<int>(quantize(vec[i] * scale));
    if (!scope.empty()) out << ' ' << scope;
    if constexpr (kEmbedDim > kLegacyDim) {
        constexpr char digits[] = "0123456789abcdef";
        std::array<char, 2 * kEmbedDim> hex;
        size_t pos = 0;
        for (auto component : vec) {
            const int value = component + 120;
            hex[pos++] = digits[value >> 4];
            hex[pos++] = digits[value & 15];
        }
        out << " v" << kEmbedDim << '=';
        out.write(hex.data(), hex.size());
    }
}

bool readEmbedding(std::istream &in, Embedding &vec, std::string *scope = nullptr) {
    // Zero extension keeps existing dot products unchanged. New words use
    // all dimensions and gradually update the extra coordinates via SGD.
    vec.fill(0);
    for (size_t k = 0; k < kLegacyDim; ++k) {
        int value = 0;
        if (!(in >> value) || value < -120 || value > 120) return false;
        vec[k] = static_cast<int8_t>(value);
    }
    if (scope && !(in >> *scope)) {
        *scope = "S"; // Legacy records predating per-app membership.
        return true;
    }
    if constexpr (kEmbedDim == kLegacyDim) return true;
    std::string token;
    if (!(in >> token)) return true;
    std::string_view hex(token);
    if (hex.starts_with("v64=") && hex.size() == 4 + 128)
        hex.remove_prefix(4);
    else if (hex.starts_with("v128=") && hex.size() == 5 + 256)
        hex.remove_prefix(5);
    else
        return true; // Fall back to the validated projection.
    auto digit = [](char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        return -1;
    };
    Embedding decoded{};
    int sq = 0;
    for (size_t i = 0; i < hex.size() / 2; ++i) {
        int hi = digit(hex[2 * i]), lo = digit(hex[2 * i + 1]);
        if (hi < 0 || lo < 0 || hi * 16 + lo > 240) return true;
        if (i < kEmbedDim) {
            decoded[i] = static_cast<int8_t>(hi * 16 + lo - 120);
            sq += decoded[i] * decoded[i];
        }
    }
    if (hex.size() / 2 > kEmbedDim) {
        if (!sq) return true;
        const float scale = 120.0F / std::sqrt(static_cast<float>(sq));
        for (auto &v : decoded) v = quantize(v * scale);
    }
    vec = decoded;
    return true;
}

constexpr size_t kMaxHpypWords = 4096;
constexpr size_t kMaxSemanticVocab = (kEmbedDim == 128) ? 4096 : 2048;
constexpr size_t kMaxDirectCooc = 8;
constexpr size_t kMaxPersonaWords = 320;
constexpr size_t kMaxSlotPatterns = 256;
constexpr size_t kMaxSlotPerPattern = 8;
constexpr size_t kSessionWindowCap = 12;
constexpr size_t kPendingCoocCap = 256;

constexpr uint64_t kSessionWindowTtlSec = 600;
constexpr uint64_t kDaySec = 86400;

constexpr float kPriorSigmaX = 0.42F;
constexpr float kPriorSigmaY = 0.48F;
constexpr float kPriorVarX = kPriorSigmaX * kPriorSigmaX;
constexpr float kPriorVarY = kPriorSigmaY * kPriorSigmaY;
constexpr float kMinVar = 0.075F;
constexpr float kMaxVar = 0.45F;
constexpr float kMaxPermMeanShift = 0.40F;
constexpr float kMaxSessionDrift = 0.55F;
constexpr float kMaxCoartCoeff = 0.16F;

constexpr float kHpypDiscount = 0.65F;
constexpr float kHpypAlpha = 8.0F;

uint64_t nowEpochSec() {
    using namespace std::chrono;
    const auto sec =
        duration_cast<seconds>(system_clock::now().time_since_epoch()).count();
    return sec > 0 ? static_cast<uint64_t>(sec) : 0ULL;
}

uint64_t ageSec(uint64_t now, uint64_t then) {
    return now >= then ? (now - then) : 0ULL;
}

bool isLowerAscii(char c) { return c >= 'a' && c <= 'z'; }

char toLowerAscii(char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

bool isAsciiLetter(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

bool isHanCp(uint32_t cp) {
    return (cp >= 0x3400 && cp <= 0x9FFF) || (cp >= 0x20000 && cp <= 0x323AF);
}

size_t utf8Count(std::string_view s) {
    return s.empty() ? 0 : fcitx::utf8::lengthValidated(s);
}

bool containsHan(std::string_view s) {
    if (s.empty() || !fcitx::utf8::validate(s)) {
        return false;
    }
    for (uint32_t cp : fcitx::utf8::MakeUTF8CharRange(s)) {
        if (isHanCp(cp)) {
            return true;
        }
    }
    return false;
}

bool containsAsciiLetter(std::string_view s) {
    for (char c : s) {
        if (isAsciiLetter(c)) {
            return true;
        }
    }
    return false;
}

bool looksSensitiveOrJunk(std::string_view s) {
    if (s.empty() || s.size() > 64 || !fcitx::utf8::validate(s)) {
        return true;
    }
    if (s.find("http://") != std::string_view::npos ||
        s.find("https://") != std::string_view::npos ||
        s.find("www.") != std::string_view::npos ||
        s.find('@') != std::string_view::npos) {
        return true;
    }
    size_t digits = 0;
    size_t hex = 0;
    size_t alphaOrHan = 0;
    for (uint32_t cp : fcitx::utf8::MakeUTF8CharRange(s)) {
        if (cp < 0x20 || cp == 0x7F) {
            return true;
        }
        if (isHanCp(cp)) {
            ++alphaOrHan;
        } else if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) {
            ++alphaOrHan;
            if ((cp >= 'a' && cp <= 'f') || (cp >= 'A' && cp <= 'F')) {
                ++hex;
            }
        } else if (cp >= '0' && cp <= '9') {
            ++digits;
            ++hex;
        }
    }
    if (alphaOrHan == 0) {
        return true;
    }
    if (digits == s.size() || (s.size() >= 10 && hex == s.size())) {
        return true;
    }
    // Reject likely phone numbers, ID numbers, and API keys/tokens (e.g. "ghp_...", "手机138...").
    if (digits >= 8) {
        return true;
    }
    if (!containsHan(s) && s.size() >= 16 && digits >= 3 && alphaOrHan >= 4 &&
        (s.find('_') != std::string_view::npos || digits >= 6)) {
        return true;
    }
    return false;
}

bool isSafeToken(std::string_view s, size_t maxCp = 16) {
    if (looksSensitiveOrJunk(s)) {
        return false;
    }
    const size_t n = utf8Count(s);
    if (n == 0 || n > maxCp) {
        return false;
    }
    for (uint32_t cp : fcitx::utf8::MakeUTF8CharRange(s)) {
        if (isHanCp(cp)) {
            continue;
        }
        if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z') ||
            (cp >= '0' && cp <= '9') || cp == '+' || cp == '#' || cp == '-' ||
            cp == '_') {
            continue;
        }
        return false;
    }
    return true;
}

bool isCommonStopword(std::string_view w) {
    static const std::unordered_set<std::string_view> kStops = {
        "的",   "了",   "是",   "我",   "你",   "他",   "她",   "它",   "们",
        "在",   "和",   "就",   "都",   "这",   "那",   "个",   "一",   "不",
        "有",   "说",   "去",   "来",   "也",   "还",   "很",   "要",   "会",
        "能",   "啊",   "呢",   "吧",   "吗",   "呀",   "哦",   "嗯",   "哈",
        "到",   "上",   "下",   "中",   "里",   "人",   "把",   "被",   "给",
        "对",   "为",   "与",   "及",   "着",   "得",   "地",   "太",   "更",
        "最",   "没",   "好",   "大",   "小",   "多",   "少",   "我们", "你们",
        "他们", "什么", "怎么", "没有", "已经", "这个", "那个", "可以", "不是",
        "就是", "还是", "或者", "因为", "所以", "如果", "但是", "然后", "一下",
        "一点", "知道", "觉得", "现在", "今天", "明天", "一个", "一样", "这样",
        "那样", "自己", "时候", "东西", "地方", "问题", "应该", "可能", "其实",
        "真的", "感觉", "the",  "and",  "for",  "that", "this", "with", "from",
    };
    return kStops.contains(w);
}

bool isSalientWord(std::string_view w, float selfInfo) {
    if (!isSafeToken(w, 12)) {
        return false;
    }
    if (isCommonStopword(w)) {
        return false;
    }
    const bool hasHan = containsHan(w);
    const bool hasAsc = containsAsciiLetter(w);
    const size_t cpLen = utf8Count(w);
    if (hasHan && !hasAsc) {
        if (selfInfo > 0.0F) {
            return selfInfo >= 3.10F && cpLen >= 1;
        }
        return cpLen >= 2;
    }
    if (hasHan && hasAsc) {
        return cpLen >= 2;
    }
    // Pure ASCII / tech token
    return w.size() >= 2;
}

uint32_t fnv1a32(std::string_view s) {
    uint32_t h = 2166136261U;
    for (unsigned char c : s) {
        h ^= c;
        h *= 16777619U;
    }
    return h;
}

uint32_t fnv1a32NonZero(std::string_view s) {
    if (s.empty()) {
        return 0U;
    }
    const uint32_t h = fnv1a32(s);
    return h != 0U ? h : 1U;
}

// Membership is explicit. Reaching the app-profile limit never grants sharing.
struct ScopeTag {
    std::vector<uint32_t> isolatedOwners;
    bool shared = false;

    void mark(uint32_t appHash, bool isolated) {
        if (!isolated) {
            shared = true;
        } else if (appHash && isolatedOwners.size() < 32 &&
                   !visibleIn(appHash, true)) {
            isolatedOwners.push_back(appHash);
        }
    }

    bool visibleIn(uint32_t appHash, bool isolated) const {
        if (!isolated) return shared;
        return appHash && std::ranges::find(isolatedOwners, appHash) !=
                              isolatedOwners.end();
    }

    bool sharesVisibilityWith(const ScopeTag &other) const {
        if (shared && other.shared) {
            return true;
        }
        for (uint32_t owner : isolatedOwners) {
            if (std::ranges::find(other.isolatedOwners, owner) !=
                other.isolatedOwners.end()) {
                return true;
            }
        }
        return false;
    }

    bool removeOwner(uint32_t appHash) {
        return std::erase(isolatedOwners, appHash) && !shared &&
               isolatedOwners.empty();
    }

    void replaceOwner(uint32_t from, uint32_t to, bool isolated) {
        if (std::erase(isolatedOwners, from)) mark(to, isolated);
    }

    // Preserve old S and I: encodings. Mixed membership needs both bits.
    std::string serialize() const {
        if (isolatedOwners.empty() && shared) return "S";
        std::string out = shared ? "SI:" : "I:";
        for (size_t i = 0; i < isolatedOwners.size(); ++i) {
            if (i > 0) out.push_back(',');
            char buf[12];
            std::snprintf(buf, sizeof(buf), "%x", isolatedOwners[i]);
            out += buf;
        }
        return out;
    }

    static ScopeTag deserialize(std::string_view s) {
        ScopeTag tag;
        if (s.empty() || s == "S") {
            tag.shared = true;
            return tag;
        }
        if (s.starts_with("SI:")) {
            tag.shared = true;
            s.remove_prefix(1);
        }
        if (s.starts_with("I:")) {
            s.remove_prefix(2);
            while (!s.empty() && tag.isolatedOwners.size() < 32) {
                const size_t comma = s.find(',');
                const std::string_view part =
                    comma == std::string_view::npos ? s : s.substr(0, comma);
                uint32_t v = 0;
                bool ok = !part.empty() && part.size() <= 8;
                for (char c : part) {
                    v <<= 4U;
                    if (c >= '0' && c <= '9') {
                        v |= static_cast<uint32_t>(c - '0');
                    } else if (c >= 'a' && c <= 'f') {
                        v |= static_cast<uint32_t>(10 + (c - 'a'));
                    } else if (c >= 'A' && c <= 'F') {
                        v |= static_cast<uint32_t>(10 + (c - 'A'));
                    } else {
                        ok = false;
                        break;
                    }
                }
                if (ok && v != 0U) {
                    tag.mark(v, true);
                }
                if (comma == std::string_view::npos) break;
                s.remove_prefix(comma + 1);
            }
        }
        return tag;
    }
};

uint64_t splitmix64(uint64_t &x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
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

std::string initialsOfPinyin(std::string_view py) {
    std::string res;
    while (!py.empty()) {
        const auto pos = py.find('\'');
        const auto part = py.substr(0, pos);
        if (part.empty() || !isLowerAscii(toLowerAscii(part.front()))) {
            return {};
        }
        res.push_back(toLowerAscii(part.front()));
        if (pos == std::string_view::npos) {
            break;
        }
        py.remove_prefix(pos + 1);
    }
    return res;
}

bool spellsPrefixOrFull(std::string_view raw, std::string_view py) {
    if (raw.empty()) {
        return true;
    }
    if (py.empty() || raw.size() > 48) {
        return false;
    }
    char lowerBuf[48];
    for (size_t i = 0; i < raw.size(); ++i) {
        lowerBuf[i] = toLowerAscii(raw[i]);
    }
    const std::string_view lowRaw(lowerBuf, raw.size());
    const auto init = initialsOfPinyin(py);
    if (!init.empty() && init.starts_with(lowRaw)) {
        return true;
    }
    uint64_t states = 1ULL;
    std::string_view rem = py;
    while (!rem.empty() && states != 0) {
        const auto pos = rem.find('\'');
        const auto syl = rem.substr(0, pos);
        if (syl.empty()) {
            return false;
        }
        uint64_t next = 0;
        for (size_t i = 0; i < lowRaw.size(); ++i) {
            if (!(states & (1ULL << i))) {
                continue;
            }
            const size_t tailLen = lowRaw.size() - i;
            if (tailLen > 0 && tailLen < syl.size() &&
                syl.starts_with(lowRaw.substr(i))) {
                next |= (1ULL << lowRaw.size());
            }
            if (lowRaw[i] == toLowerAscii(syl.front())) {
                next |= (1ULL << (i + 1));
                if (syl.size() >= 2 &&
                    (toLowerAscii(syl[0]) == 'z' ||
                     toLowerAscii(syl[0]) == 'c' ||
                     toLowerAscii(syl[0]) == 's') &&
                    toLowerAscii(syl[1]) == 'h' &&
                    i + 2 <= lowRaw.size() &&
                    lowRaw[i + 1] == 'h') {
                    next |= (1ULL << (i + 2));
                }
                if (lowRaw.substr(i).starts_with(syl)) {
                    next |= (1ULL << (i + syl.size()));
                }
            }
        }
        // Allow prefix matching mid-phrase
        if ((next & (1ULL << lowRaw.size())) != 0) {
            return true;
        }
        states = next;
        if (pos == std::string_view::npos) {
            break;
        }
        rem.remove_prefix(pos + 1);
    }
    return (states & (1ULL << lowRaw.size())) != 0;
}

/// Normalize trailing text before cursor into a typed wildcard pattern
/// preserving non-Han slots (<NUM>, <ENG>, <TIME>, <DATE>, <MONEY>) where
/// PinyinHabitMemory truncates.
/// Returns empty if no typed wildcard is present (pure Han is handled by Habits).
std::string normalizeTypedSlotPattern(std::string_view beforeText) {
    if (beforeText.empty() || !fcitx::utf8::validate(beforeText)) {
        return {};
    }
    // Trim to last ~64 bytes at UTF-8 codepoint boundary.
    if (beforeText.size() > 72) {
        size_t i = beforeText.size() - 64;
        while (i < beforeText.size() &&
               (static_cast<unsigned char>(beforeText[i]) & 0xC0) == 0x80) {
            ++i;
        }
        beforeText = beforeText.substr(i);
    }

    enum class TokKind { None, Han, Num, Time, Date, Money, Eng, Break };
    struct Tok {
        TokKind kind;
        std::string text;
        std::string raw;
        bool hadSpaceAfter = false;
    };
    std::vector<Tok> toks;
    bool pendingCurrency = false;
    size_t idx = 0;
    while (idx < beforeText.size()) {
        uint32_t cp = 0;
        const char *nextPtr = fcitx::utf8::getNextChar(
            beforeText.data() + idx, beforeText.data() + beforeText.size(), &cp);
        const size_t charLen =
            static_cast<size_t>(nextPtr - (beforeText.data() + idx));
        if (charLen == 0) {
            break;
        }
        const std::string_view piece = beforeText.substr(idx, charLen);
        idx += charLen;
        const bool nextIsDigit =
            idx < beforeText.size() && beforeText[idx] >= '0' &&
            beforeText[idx] <= '9';

        if (cp == '$' || cp == 0x00A5 /* ¥ */ || cp == 0xFFE5 /* ￥ */ ||
            cp == 0x20AC /* € */) {
            pendingCurrency = true;
            continue;
        }

        TokKind k = TokKind::Break;
        if (isHanCp(cp)) {
            pendingCurrency = false;
            k = TokKind::Han;
        } else if (cp >= '0' && cp <= '9') {
            // Keep alphanumeric identifiers like "K8s", "v2", "H264" inside <ENG>.
            if (!pendingCurrency && !toks.empty() &&
                toks.back().kind == TokKind::Eng && !toks.back().hadSpaceAfter) {
                toks.back().raw.append(piece);
                continue;
            }
            k = TokKind::Num;
        } else if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) {
            pendingCurrency = false;
            k = TokKind::Eng;
        } else if (cp == ' ' || cp == '\t') {
            if (!toks.empty()) {
                toks.back().hadSpaceAfter = true;
            }
            continue; // ignore spaces between typed tokens
        } else if (cp == ':' && !toks.empty() && !toks.back().hadSpaceAfter &&
                   nextIsDigit &&
                   (toks.back().kind == TokKind::Num ||
                    toks.back().kind == TokKind::Time)) {
            toks.back().kind = TokKind::Time;
            toks.back().text = "<TIME>";
            toks.back().raw.push_back(':');
            continue;
        } else if ((cp == '-' || cp == '/') && !toks.empty() &&
                   !toks.back().hadSpaceAfter && nextIsDigit &&
                   (toks.back().kind == TokKind::Num ||
                    toks.back().kind == TokKind::Date)) {
            // Only classify as <DATE> for plausible date parts (e.g. 2026-12, 12/20),
            // not numeric ranges/ratios like "100-200" or "50/50".
            const auto &prevRaw = toks.back().raw;
            bool dateLike = (toks.back().kind == TokKind::Date);
            if (!dateLike && !prevRaw.empty() && prevRaw.size() <= 4) {
                int v = 0;
                bool allDigits = true;
                for (char ch : prevRaw) {
                    if (ch < '0' || ch > '9') {
                        allDigits = false;
                        break;
                    }
                    v = v * 10 + (ch - '0');
                }
                if (allDigits &&
                    ((prevRaw.size() == 4 && v >= 1900 && v <= 2199) ||
                     (prevRaw.size() <= 2 && v >= 1 && v <= 31))) {
                    dateLike = true;
                }
            }
            if (dateLike) {
                toks.back().kind = TokKind::Date;
                toks.back().text = "<DATE>";
                toks.back().raw.push_back(static_cast<char>(cp));
                continue;
            }
            toks.back().raw.push_back(static_cast<char>(cp));
            continue;
        } else if ((cp == '+' || cp == '#') && !toks.empty() &&
                   !toks.back().hadSpaceAfter &&
                   toks.back().kind == TokKind::Eng) {
            // Preserve tech tokens like "C++", "C#", "g++".
            toks.back().raw.push_back(static_cast<char>(cp));
            continue;
        } else if (cp == '.' || cp == '-' || cp == '_') {
            if (!toks.empty() && !toks.back().hadSpaceAfter &&
                (toks.back().kind == TokKind::Num ||
                 toks.back().kind == TokKind::Money ||
                 toks.back().kind == TokKind::Eng)) {
                toks.back().raw.push_back(static_cast<char>(cp));
                continue;
            }
            pendingCurrency = false;
            k = TokKind::Break;
        } else {
            pendingCurrency = false;
            k = TokKind::Break;
        }

        if (k == TokKind::Break) {
            toks.clear();
            continue;
        }
        if (k == TokKind::Num && !toks.empty() && !toks.back().hadSpaceAfter &&
            (toks.back().kind == TokKind::Num ||
             toks.back().kind == TokKind::Time ||
             toks.back().kind == TokKind::Date ||
             toks.back().kind == TokKind::Money)) {
            toks.back().raw.append(piece);
            continue;
        }
        if (!toks.empty() && toks.back().kind == k &&
            (k == TokKind::Han || !toks.back().hadSpaceAfter)) {
            if (k == TokKind::Han) {
                toks.back().text.append(piece);
                toks.back().hadSpaceAfter = false;
            } else {
                toks.back().raw.append(piece);
            }
        } else {
            if (k == TokKind::Han) {
                toks.push_back({k, std::string(piece), {}, false});
            } else if (k == TokKind::Num) {
                if (pendingCurrency) {
                    pendingCurrency = false;
                    toks.push_back(
                        {TokKind::Money, "<MONEY>", std::string(piece), false});
                } else {
                    toks.push_back(
                        {TokKind::Num, "<NUM>", std::string(piece), false});
                }
            } else if (k == TokKind::Eng) {
                toks.push_back(
                    {TokKind::Eng, "<ENG>", std::string(piece), false});
            }
        }
    }

    if (toks.empty()) {
        return {};
    }
    // Keep last up to 3 tokens, and require at least one typed wildcard.
    if (toks.size() > 3) {
        toks.erase(toks.begin(), toks.end() - 3);
    }
    bool hasWildcard = false;
    bool hasRichWildcard = false;
    bool hasHanAnchor = false;
    std::string pattern;
    for (auto &t : toks) {
        if (t.kind == TokKind::Time || t.kind == TokKind::Date ||
            t.kind == TokKind::Money) {
            hasWildcard = true;
            hasRichWildcard = true;
            pattern += t.text;
        } else if (t.kind == TokKind::Num || t.kind == TokKind::Eng) {
            hasWildcard = true;
            pattern += t.text;
        } else if (t.kind == TokKind::Han) {
            hasHanAnchor = true;
            // Keep at most last 4 Han chars of each Han segment
            const size_t n = utf8Count(t.text);
            if (n > 4) {
                size_t skip = n - 4;
                size_t pos = 0;
                while (pos < t.text.size() && skip > 0) {
                    const char *np = fcitx::utf8::nextChar(t.text.data() + pos);
                    pos = static_cast<size_t>(np - t.text.data());
                    --skip;
                }
                pattern += t.text.substr(pos);
            } else {
                pattern += t.text;
            }
        }
    }
    // Require either a Han anchor + wildcard (e.g. "明天<NUM>", "排查<ENG>"),
    // a rich semantic entity (<TIME>/<DATE>/<MONEY>), or >= 2 tokens.
    if (!hasWildcard) {
        return {};
    }
    if (!hasHanAnchor && !hasRichWildcard && toks.size() < 2) {
        return {};
    }
    return pattern;
}

/// Extract salient content words from freeform context text (editor/conversation).
/// When `knownLookup` is provided, performs longest-match (4->3->2 char) lookup
/// against known Twin vocabulary before falling back to non-overlapping 2-char
/// segmentation so continuous Chinese runs do not produce garbage cross-boundary
/// bigrams (e.g. "发版回滚" -> "版回").
template <typename KnownFn>
std::vector<std::string> extractContextWordsWithVocab(std::string_view text,
                                                      KnownFn &&isKnownWord,
                                                      size_t maxWords = 16) {
    std::vector<std::string> out;
    if (text.empty() || !fcitx::utf8::validate(text)) {
        return out;
    }
    if (text.size() > 512) {
        size_t i = text.size() - 512;
        while (i < text.size() &&
               (static_cast<unsigned char>(text[i]) & 0xC0) == 0x80) {
            ++i;
        }
        text = text.substr(i);
    }
    std::string curHan;
    std::string curAsc;
    auto flushAsc = [&]() {
        if (curAsc.size() >= 2 && curAsc.size() <= 16 &&
            isSalientWord(curAsc, 0.0F)) {
            out.push_back(curAsc);
        }
        curAsc.clear();
    };
    auto flushHan = [&]() {
        if (!curHan.empty()) {
            const size_t n = utf8Count(curHan);
            if (n >= 2 && n <= 4 && isKnownWord(curHan) &&
                isSalientWord(curHan, 0.0F)) {
                out.push_back(curHan);
            } else {
                std::vector<size_t> offs;
                offs.reserve(n + 1);
                size_t p = 0;
                while (p < curHan.size()) {
                    offs.push_back(p);
                    const char *np = fcitx::utf8::nextChar(curHan.data() + p);
                    p = static_cast<size_t>(np - curHan.data());
                }
                offs.push_back(curHan.size());
                const size_t startChar = n > 16 ? (n - 16) : 0;
                const size_t beforeOut = out.size();
                size_t pos = startChar;
                while (pos + 2 <= n) {
                    size_t matchedLen = 0;
                    const size_t maxL = std::min<size_t>(4, n - pos);
                    for (size_t l = maxL; l >= 2; --l) {
                        std::string_view cand(curHan.data() + offs[pos],
                                              offs[pos + l] - offs[pos]);
                        if (isKnownWord(cand)) {
                            if (isSalientWord(cand, 0.0F)) {
                                out.emplace_back(cand);
                            }
                            matchedLen = l;
                            break;
                        }
                    }
                    if (matchedLen > 0) {
                        pos += matchedLen;
                    } else {
                        ++pos;
                    }
                }
                // Fallback for unknown short spans: split on single-char
                // stopwords and emit 2..4-char salient chunks.
                if (out.size() == beforeOut) {
                    std::string chunk;
                    auto flushChunk = [&]() {
                        if (!chunk.empty()) {
                            const size_t cn = utf8Count(chunk);
                            if (cn >= 2 && cn <= 4 &&
                                isSalientWord(chunk, 0.0F)) {
                                out.push_back(chunk);
                            }
                            chunk.clear();
                        }
                    };
                    for (size_t ci = startChar; ci < n; ++ci) {
                        std::string_view ch(curHan.data() + offs[ci],
                                            offs[ci + 1] - offs[ci]);
                        if (isCommonStopword(ch)) {
                            flushChunk();
                        } else {
                            chunk.append(ch);
                        }
                    }
                    flushChunk();
                }
            }
            curHan.clear();
        }
    };

    size_t idx = 0;
    while (idx < text.size()) {
        uint32_t cp = 0;
        const char *nextPtr = fcitx::utf8::getNextChar(
            text.data() + idx, text.data() + text.size(), &cp);
        const size_t len = static_cast<size_t>(nextPtr - (text.data() + idx));
        if (len == 0) {
            break;
        }
        const std::string_view piece = text.substr(idx, len);
        idx += len;
        if (isHanCp(cp)) {
            flushAsc();
            curHan.append(piece);
        } else if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z') ||
                   (cp >= '0' && cp <= '9') || cp == '+' || cp == '#' ||
                   cp == '_' || cp == '-') {
            flushHan();
            curAsc.append(piece);
        } else {
            flushHan();
            flushAsc();
        }
    }
    flushHan();
    flushAsc();

    if (out.size() > maxWords) {
        out.erase(out.begin(), out.end() - static_cast<ptrdiff_t>(maxWords));
    }
    return out;
}

// =============================================================================
// Phonological Rule Catalog (32 Directed Mandarin & Dialectal Pairs)
// =============================================================================
struct PhonologyRuleSpec {
    uint16_t id;
    bool isInitial;
    PinyinInitial fromInit;
    PinyinInitial toInit;
    PinyinFinal fromFin;
    PinyinFinal toFin;
    const char *label;
    bool isCoupledHuF = false;
};

constexpr std::array<PhonologyRuleSpec, 32> kPhonologyCatalog = {{
    {1, true, PinyinInitial::Z, PinyinInitial::ZH, PinyinFinal::Invalid,
     PinyinFinal::Invalid, "z→zh", false},
    {2, true, PinyinInitial::ZH, PinyinInitial::Z, PinyinFinal::Invalid,
     PinyinFinal::Invalid, "zh→z", false},
    {3, true, PinyinInitial::C, PinyinInitial::CH, PinyinFinal::Invalid,
     PinyinFinal::Invalid, "c→ch", false},
    {4, true, PinyinInitial::CH, PinyinInitial::C, PinyinFinal::Invalid,
     PinyinFinal::Invalid, "ch→c", false},
    {5, true, PinyinInitial::S, PinyinInitial::SH, PinyinFinal::Invalid,
     PinyinFinal::Invalid, "s→sh", false},
    {6, true, PinyinInitial::SH, PinyinInitial::S, PinyinFinal::Invalid,
     PinyinFinal::Invalid, "sh→s", false},
    {7, true, PinyinInitial::N, PinyinInitial::L, PinyinFinal::Invalid,
     PinyinFinal::Invalid, "n→l", false},
    {8, true, PinyinInitial::L, PinyinInitial::N, PinyinFinal::Invalid,
     PinyinFinal::Invalid, "l→n", false},
    {9, true, PinyinInitial::F, PinyinInitial::H, PinyinFinal::Invalid,
     PinyinFinal::Invalid, "f→h", false},
    {10, true, PinyinInitial::H, PinyinInitial::F, PinyinFinal::Invalid,
     PinyinFinal::Invalid, "h→f", false},
    {11, true, PinyinInitial::R, PinyinInitial::L, PinyinFinal::Invalid,
     PinyinFinal::Invalid, "r→l", false},
    {12, true, PinyinInitial::L, PinyinInitial::R, PinyinFinal::Invalid,
     PinyinFinal::Invalid, "l→r", false},
    {13, false, PinyinInitial::Invalid, PinyinInitial::Invalid, PinyinFinal::AN,
     PinyinFinal::ANG, "an→ang", false},
    {14, false, PinyinInitial::Invalid, PinyinInitial::Invalid,
     PinyinFinal::ANG, PinyinFinal::AN, "ang→an", false},
    {15, false, PinyinInitial::Invalid, PinyinInitial::Invalid, PinyinFinal::EN,
     PinyinFinal::ENG, "en→eng", false},
    {16, false, PinyinInitial::Invalid, PinyinInitial::Invalid,
     PinyinFinal::ENG, PinyinFinal::EN, "eng→en", false},
    {17, false, PinyinInitial::Invalid, PinyinInitial::Invalid, PinyinFinal::IN,
     PinyinFinal::ING, "in→ing", false},
    {18, false, PinyinInitial::Invalid, PinyinInitial::Invalid,
     PinyinFinal::ING, PinyinFinal::IN, "ing→in", false},
    {19, false, PinyinInitial::Invalid, PinyinInitial::Invalid,
     PinyinFinal::IAN, PinyinFinal::IANG, "ian→iang", false},
    {20, false, PinyinInitial::Invalid, PinyinInitial::Invalid,
     PinyinFinal::IANG, PinyinFinal::IAN, "iang→ian", false},
    {21, false, PinyinInitial::Invalid, PinyinInitial::Invalid,
     PinyinFinal::UAN, PinyinFinal::UANG, "uan→uang", false},
    {22, false, PinyinInitial::Invalid, PinyinInitial::Invalid,
     PinyinFinal::UANG, PinyinFinal::UAN, "uang→uan", false},
    {23, false, PinyinInitial::Invalid, PinyinInitial::Invalid, PinyinFinal::U,
     PinyinFinal::V, "u→ü", false},
    {24, false, PinyinInitial::Invalid, PinyinInitial::Invalid, PinyinFinal::V,
     PinyinFinal::U, "ü→u", false},
    {25, false, PinyinInitial::Invalid, PinyinInitial::Invalid, PinyinFinal::UN,
     PinyinFinal::ONG, "un→ong", false},
    {26, false, PinyinInitial::Invalid, PinyinInitial::Invalid,
     PinyinFinal::ONG, PinyinFinal::UN, "ong→un", false},
    // Coupled medial-u hu<->f dialectal families (hua<->fa, huan<->fan,
    // hui<->fei, hun<->fen, huo<->fo) + eng<->ong + ve<->ue.
    {27, false, PinyinInitial::H, PinyinInitial::F, PinyinFinal::Invalid,
     PinyinFinal::Invalid, "hu→f", true},
    {28, false, PinyinInitial::F, PinyinInitial::H, PinyinFinal::Invalid,
     PinyinFinal::Invalid, "f→hu", true},
    {29, false, PinyinInitial::Invalid, PinyinInitial::Invalid,
     PinyinFinal::ENG, PinyinFinal::ONG, "eng→ong", false},
    {30, false, PinyinInitial::Invalid, PinyinInitial::Invalid,
     PinyinFinal::ONG, PinyinFinal::ENG, "ong→eng", false},
    {31, false, PinyinInitial::Invalid, PinyinInitial::Invalid, PinyinFinal::VE,
     PinyinFinal::UE, "ve→ue", false},
    {32, false, PinyinInitial::Invalid, PinyinInitial::Invalid, PinyinFinal::UE,
     PinyinFinal::VE, "ue→ve", false},
}};

/// Try applying a phonology rule to `(init, fin)` and verify Mandarin validity.
bool applyPhonologyRule(const PhonologyRuleSpec &spec, PinyinInitial init,
                        PinyinFinal fin, PinyinInitial &outInit,
                        PinyinFinal &outFin) {
    outInit = init;
    outFin = fin;
    if (spec.isCoupledHuF) {
        if (init != spec.fromInit) {
            return false;
        }
        outInit = spec.toInit;
        if (spec.fromInit == PinyinInitial::H) {
            switch (fin) {
            case PinyinFinal::UA:
                outFin = PinyinFinal::A;
                break;
            case PinyinFinal::UAN:
                outFin = PinyinFinal::AN;
                break;
            case PinyinFinal::UI:
                outFin = PinyinFinal::EI;
                break;
            case PinyinFinal::UN:
                outFin = PinyinFinal::EN;
                break;
            case PinyinFinal::UO:
                outFin = PinyinFinal::O;
                break;
            default:
                return false;
            }
        } else {
            switch (fin) {
            case PinyinFinal::A:
                outFin = PinyinFinal::UA;
                break;
            case PinyinFinal::AN:
                outFin = PinyinFinal::UAN;
                break;
            case PinyinFinal::EI:
                outFin = PinyinFinal::UI;
                break;
            case PinyinFinal::EN:
                outFin = PinyinFinal::UN;
                break;
            case PinyinFinal::O:
                outFin = PinyinFinal::UO;
                break;
            default:
                return false;
            }
        }
        return PinyinEncoder::isValidInitialFinal(outInit, outFin);
    }
    if (spec.isInitial) {
        if (spec.fromInit != init) {
            return false;
        }
        outInit = spec.toInit;
    } else {
        if (spec.fromFin != fin) {
            return false;
        }
        outFin = spec.toFin;
    }
    return PinyinEncoder::isValidInitialFinal(outInit, outFin);
}

std::pair<PinyinInitial, PinyinFinal>
parseExactSyllable(std::string_view syl) {
    const auto &trie = PinyinSyllableTrie::instance();
    const int16_t nid = trie.findNode(syl);
    if (nid < 0) {
        return {PinyinInitial::Invalid, PinyinFinal::Invalid};
    }
    const auto &nd = trie.node(nid);
    if (!nd.isTerminal) {
        return {PinyinInitial::Invalid, PinyinFinal::Invalid};
    }
    return {nd.initial, nd.final_};
}

std::vector<std::string_view> splitPinyinSyllables(std::string_view py) {
    std::vector<std::string_view> out;
    size_t pos = 0;
    while (pos < py.size()) {
        const auto sep = py.find('\'', pos);
        const auto part = sep == std::string_view::npos
                              ? py.substr(pos)
                              : py.substr(pos, sep - pos);
        if (!part.empty()) {
            out.push_back(part);
        }
        if (sep == std::string_view::npos) {
            break;
        }
        pos = sep + 1;
    }
    return out;
}

/// Align raw lowercase input string to target syllables for phonology & cadence
/// attribution. Returns pairs of (rawSyl, spanStart, spanEnd) aligned 1:1 to
/// `targetSyls`, or empty on ambiguous length mismatch.
struct AlignedSyl {
    std::string_view rawSyl;
    size_t start = 0;
    size_t end = 0;
};

std::vector<AlignedSyl> alignRawToTargetSyllables(
    std::string_view rawAlpha, const std::vector<std::string_view> &targetSyls) {
    const size_t S = targetSyls.size();
    const size_t N = rawAlpha.size();
    if (S == 0 || N == 0 || S > 10) {
        return {};
    }
    // Fast path: single syllable
    if (S == 1) {
        if (N >= 1 && N <= 7) {
            return {{rawAlpha, 0, N}};
        }
        return {};
    }
    // Dynamic programming aligning S syllables to substrings of rawAlpha of
    // length [1..6] minimizing edit distance to targetSyls[s].
    auto sylEditDist = [](std::string_view a, std::string_view b) -> int {
        const size_t la = a.size();
        const size_t lb = b.size();
        if (a == b) {
            return 0;
        }
        if (la == 0 || lb == 0 || la > 7 || lb > 7 || la > lb + 2 ||
            lb > la + 2) {
            return 99;
        }
        int dp[8][8];
        for (size_t i = 0; i <= la; ++i) dp[i][0] = static_cast<int>(i);
        for (size_t j = 0; j <= lb; ++j) dp[0][j] = static_cast<int>(j);
        for (size_t i = 1; i <= la; ++i) {
            for (size_t j = 1; j <= lb; ++j) {
                const int sub = (a[i - 1] == b[j - 1]) ? 0 : 1;
                dp[i][j] = std::min(
                    {dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + sub});
            }
        }
        return dp[la][lb];
    };

    constexpr int kInf = 9999;
    std::vector<int> cost((S + 1) * (N + 1), kInf);
    std::vector<int> prevPos((S + 1) * (N + 1), -1);
    cost[0] = 0;
    for (size_t s = 0; s < S; ++s) {
        for (size_t i = 0; i < N; ++i) {
            const int cur = cost[s * (N + 1) + i];
            if (cur >= kInf) {
                continue;
            }
            const size_t maxL = std::min<size_t>(7, N - i);
            for (size_t l = 1; l <= maxL; ++l) {
                const int d = sylEditDist(rawAlpha.substr(i, l), targetSyls[s]);
                if (d > 2) {
                    continue;
                }
                const int nc = cur + d;
                const size_t idx = (s + 1) * (N + 1) + (i + l);
                if (nc < cost[idx]) {
                    cost[idx] = nc;
                    prevPos[idx] = static_cast<int>(i);
                }
            }
        }
    }
    const int best = cost[S * (N + 1) + N];
    if (best >= kInf || best > static_cast<int>(S + 1)) {
        return {};
    }
    std::vector<AlignedSyl> out(S);
    size_t pos = N;
    for (size_t s = S; s-- > 0;) {
        const int p = prevPos[(s + 1) * (N + 1) + pos];
        if (p < 0) {
            return {};
        }
        const size_t st = static_cast<size_t>(p);
        out[s] = {rawAlpha.substr(st, pos - st), st, pos};
        pos = st;
    }
    return out;
}

const char *timeBandLabel(uint8_t band) {
    static constexpr const char *kLabels[8] = {
        "工作日清晨", "工作日上午", "工作日下午", "工作日夜间",
        "周末清晨",   "周末上午",   "周末下午",   "周末夜间",
    };
    return kLabels[band & 7U];
}

const char *gripLabel(MotorGrip g) {
    switch (g) {
    case MotorGrip::TwoThumb:
        return "双手拇指";
    case MotorGrip::RightOneHand:
        return "右手单手";
    case MotorGrip::LeftOneHand:
        return "左手单手";
    case MotorGrip::Landscape:
        return "横屏";
    default:
        return "双手拇指";
    }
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

template <typename V>
using FastStringMap =
    std::unordered_map<std::string, V, TransparentStringHash,
                       TransparentStringEqual>;

std::string normalizeAlphaLowerTwin(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        const char lc = toLowerAscii(c);
        if (isLowerAscii(lc)) {
            out.push_back(lc);
        }
    }
    return out;
}

/// Unified tap aligner covering Shuangpin, Full Pinyin, adjacent Swaps,
/// Jianpin / Mixed-Jianpin, 1-char Insert, and 1-char Omit.
std::vector<PinyinUserTwin::AlignedTap>
buildUnifiedAlignedTaps(std::string_view rawInput,
                        std::string_view targetPinyin,
                        std::span<const PinyinTapHint> tapHints,
                        bool isShuangpin, bool wasCorrection) {
    std::vector<PinyinUserTwin::AlignedTap> out;
    if (rawInput.empty() || tapHints.size() != rawInput.size()) {
        return out;
    }
    std::string rawAlpha;
    std::vector<size_t> rawIdx;
    rawAlpha.reserve(rawInput.size());
    rawIdx.reserve(rawInput.size());
    for (size_t i = 0; i < rawInput.size(); ++i) {
        const char lc = toLowerAscii(rawInput[i]);
        if (isLowerAscii(lc)) {
            rawAlpha.push_back(lc);
            rawIdx.push_back(i);
        }
    }
    if (rawAlpha.empty()) {
        return out;
    }

    auto emitTap = [&](size_t alphaPos, char trueCh, bool isSwap) {
        if (!isLowerAscii(trueCh) || alphaPos >= rawIdx.size()) {
            return;
        }
        const char prevCh = alphaPos > 0 ? rawAlpha[alphaPos - 1] : '\0';
        out.push_back(PinyinUserTwin::AlignedTap{
            trueCh, prevCh, tapHints[rawIdx[alphaPos]], isSwap});
    };

    if (isShuangpin) {
        const float maxDist = wasCorrection ? 0.42F : 0.90F;
        out.reserve(rawAlpha.size());
        for (size_t i = 0; i < rawAlpha.size(); ++i) {
            const auto &h = tapHints[rawIdx[i]];
            if (!h.hasNormPos) {
                continue;
            }
            auto pos = canonicalQwertyPos(rawAlpha[i]);
            if (pos && std::abs(h.normX - pos->x) <= maxDist &&
                std::abs(h.normY - pos->y) <= maxDist) {
                emitTap(i, rawAlpha[i], false);
            }
        }
        return out;
    }

    if (targetPinyin.empty()) {
        return out;
    }
    const std::string targetAlpha = normalizeAlphaLowerTwin(targetPinyin);
    if (targetAlpha.empty()) {
        return out;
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
            return out;
        }
        out.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            if (i + 1 < n && rawAlpha[i] != targetAlpha[i] &&
                rawAlpha[i] == targetAlpha[i + 1] &&
                rawAlpha[i + 1] == targetAlpha[i]) {
                // Adjacent transposition ("shiu" -> "shui"): tap i actually
                // aimed at targetAlpha[i+1] and tap i+1 aimed at targetAlpha[i].
                emitTap(i, targetAlpha[i + 1], true);
                emitTap(i + 1, targetAlpha[i], true);
                ++i;
                continue;
            }
            emitTap(i, targetAlpha[i], false);
        }
        return out;
    }

    if (n < m && n >= 2) {
        const auto syls = splitPinyinSyllables(targetPinyin);
        if (syls.size() == n) {
            size_t diffs = 0;
            for (size_t i = 0; i < n; ++i) {
                if (rawAlpha[i] != toLowerAscii(syls[i][0])) {
                    ++diffs;
                }
            }
            if (diffs <= 1) {
                out.reserve(n);
                for (size_t i = 0; i < n; ++i) {
                    emitTap(i, toLowerAscii(syls[i][0]), false);
                }
                return out;
            }
        } else if (!syls.empty() && syls.size() <= 12 && n >= syls.size()) {
            const size_t S = syls.size();
            std::vector<int8_t> choice((S + 1) * (n + 1), 0);
            choice[0] = 1;
            for (size_t si = 0; si < S; ++si) {
                const auto syl = syls[si];
                const char initCh = toLowerAscii(syl[0]);
                for (size_t ri = 0; ri < n; ++ri) {
                    if (choice[si * (n + 1) + ri] == 0) continue;
                    if (rawAlpha[ri] == initCh) {
                        choice[(si + 1) * (n + 1) + (ri + 1)] = 1;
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
                    } else if (c == 1 && ri >= 1) {
                        ri -= 1;
                        pairs.emplace_back(ri, toLowerAscii(syl[0]));
                    }
                }
                if (ri == 0 && !pairs.empty()) {
                    out.reserve(pairs.size());
                    for (auto it = pairs.rbegin(); it != pairs.rend(); ++it) {
                        emitTap(it->first, it->second, false);
                    }
                    return out;
                }
            }
        }
    }

    if (n == m + 1) {
        size_t pref = 0;
        while (pref < m && rawAlpha[pref] == targetAlpha[pref]) ++pref;
        size_t suf = 0;
        while (suf < (m - pref) &&
               rawAlpha[n - 1 - suf] == targetAlpha[m - 1 - suf])
            ++suf;
        if (pref + suf == m) {
            out.reserve(m);
            for (size_t i = 0; i < pref; ++i) emitTap(i, targetAlpha[i], false);
            for (size_t i = pref; i < m; ++i)
                emitTap(i + 1, targetAlpha[i], false);
            return out;
        }
    } else if (n + 1 == m) {
        size_t pref = 0;
        while (pref < n && rawAlpha[pref] == targetAlpha[pref]) ++pref;
        size_t suf = 0;
        while (suf < (n - pref) &&
               rawAlpha[n - 1 - suf] == targetAlpha[m - 1 - suf])
            ++suf;
        if (pref + suf == n) {
            out.reserve(n);
            for (size_t i = 0; i < pref; ++i) emitTap(i, targetAlpha[i], false);
            for (size_t i = pref; i < n; ++i)
                emitTap(i, targetAlpha[i + 1], false);
            return out;
        }
    }
    return out;
}

} // namespace

// =============================================================================
// PinyinUserTwin::Impl
// =============================================================================
struct PinyinUserTwin::Impl {
    // --- Governance ---
    bool enabled = true;
    struct ChannelState {
        bool enabled = true;
        float trust = 1.0F;
        uint64_t trials = 0;
        uint64_t wins = 0;
        uint64_t hurts = 0;
    };
    // Indices: 0=persona, 1=topic, 2=phonology, 3=kalman, 4=slots
    std::array<ChannelState, 5> channels{};
    uint64_t revision = 1;
    uint64_t motorRevision = 1;
    uint64_t totalTwinCommits = 0;
    uint64_t lastCoocDecayEpochSec = 0;
    uint32_t activeAppHash = 0U;
    bool activeAppIsolated = false;
    float corrRegretEma = 0.0F;

    /// Variance-aware exponential Hedge update bounded to [0.0, 1.35] with
    /// floor recovery so muted channels can cleanly recover when accurate.
    static float applyAdaptiveTrustUpdate(ChannelState &ch,
                                          float signedReward) {
        const float eta = std::clamp(
            0.24F / std::sqrt(4.0F + static_cast<float>(ch.trials)), 0.025F,
            0.12F);
        const float baseTrust = std::max(0.45F, ch.trust);
        const float step = std::clamp(eta * signedReward, -0.40F, 0.35F);
        const float prev = ch.trust;
        float delta = baseTrust * (std::exp(step) - 1.0F);
        if (signedReward <= -2.0F) {
            delta = std::min(delta, -0.11F);
        }
        ch.trust = std::clamp(prev + delta, 0.0F, 1.35F);
        return ch.trust - prev;
    }

    static int channelIndex(std::string_view name) {
        if (name == "persona") return 0;
        if (name == "topic") return 1;
        if (name == "phonology") return 2;
        if (name == "kalman") return 3;
        if (name == "slots") return 4;
        return -1;
    }

    // --- 1) Hierarchical Pitman-Yor (HPYP) Memory ---
    struct HpypEntry {
        float count = 0.0F;
        float tables = 0.0F;
        float burst = 0.0F;
        int distinctDays = 0;
        int lastDay = 0;
        uint64_t lastSec = 0;
        uint8_t timeBandMask = 0;
        std::array<uint8_t, kTimeBandCount> timeBandHits{};
        std::string pinyin;
        bool dismissedProposal = false;
        bool dismissedOpener = false;

        void recordTimeBandHit(uint8_t tb) {
            tb &= 7U;
            timeBandMask |= static_cast<uint8_t>(1U << tb);
            if (timeBandHits[tb] >= 250U) {
                uint8_t rebuiltMask = 0;
                for (size_t i = 0; i < kTimeBandCount; ++i) {
                    timeBandHits[i] = static_cast<uint8_t>(timeBandHits[i] >> 1U);
                    if (timeBandHits[i] > 0U) {
                        rebuiltMask |= static_cast<uint8_t>(1U << i);
                    }
                }
                timeBandMask = rebuiltMask | static_cast<uint8_t>(1U << tb);
            }
            timeBandHits[tb] = static_cast<uint8_t>(timeBandHits[tb] + 1U);
        }

        uint32_t totalTimeBandHits() const {
            uint32_t sum = 0;
            for (uint8_t h : timeBandHits) sum += h;
            return sum;
        }
    };
    struct WordMemory {
        FastStringMap<HpypEntry> words;
        float count = 0, tables = 0;

        void subtract(const HpypEntry &entry) {
            count = std::max(0.f, count - entry.count);
            tables = std::max(0.f, tables - entry.tables);
        }
        void put(const std::string &word, HpypEntry entry) {
            auto &old = words[word];
            subtract(old);
            count += entry.count;
            tables += entry.tables;
            old = std::move(entry);
        }
    };
    // Scope zero is exclusively the shared pool. Keep a single global budget.
    std::unordered_map<uint32_t, WordMemory> memories;
    uint32_t wordScope() const { return activeAppIsolated ? activeAppHash : 0; }
    const WordMemory &memory() const {
        static const WordMemory empty;
        auto it = memories.find(wordScope());
        return it == memories.end() ? empty : it->second;
    }
    size_t wordCount() const {
        size_t n = 0;
        for (const auto &[_, m] : memories) n += m.words.size();
        return n;
    }
    mutable FastStringMap<std::vector<std::string>> jianpinIndex;
    mutable bool jianpinIndexDirty = true;

    static bool isDurableHpyp(const HpypEntry &he) {
        return (he.distinctDays >= 2 && he.count >= 2.0F) || he.count >= 6.0F;
    }

    void ensureJianpinIndex() const {
        if (!jianpinIndexDirty) {
            return;
        }
        jianpinIndexDirty = false;
        jianpinIndex.clear();
        for (const auto &[word, he] : memory().words) {
            if (!isDurableHpyp(he) ||
                he.pinyin.empty() || !containsHan(word)) {
                continue;
            }
            const std::string init = initialsOfPinyin(he.pinyin);
            if (init.size() < 2 || init.size() > 5) {
                continue;
            }
            if (init.size() != utf8Count(word)) {
                continue;
            }
            jianpinIndex[init].push_back(word);
        }
    }

    // --- 2) Sticky Cross-App Latent Personas ---
    struct Persona {
        int id = 0;
        float commits = 0.0F;
        uint64_t lastSec = 0;
        FastStringMap<float> wordMass;
        float totalWordMass = 0.0F;
        FastStringMap<float> appMass;
        float totalAppMass = 0.0F;
        std::array<float, kTimeBandCount> timeMass{};
        std::array<float, 4> roleMass{};
        float avgChars = 2.2F;
        float mixedRate = 0.05F;
        float jianpinRate = 0.12F;
        float cadenceMs = 155.0F;
        float chooseLatencyMs = 450.0F;
        float undoRate = 0.02F;
        std::string customLabel;
        bool pinned = false;
        // unit-norm semantic centroid for zero-shot persona recognition
        std::array<float, kEmbedDim> centroid{};
        alignas(16) Embedding centroidQ{};
        float centroidInvNorm = 0.0F;
        float centroidMass = 0.0F;

        void syncCentroidQ() {
            if (centroidMass <= 0.0F) {
                centroidQ.fill(0);
                centroidInvNorm = 0.0F;
                return;
            }
            packDynamicInt8(centroid, centroidQ, centroidInvNorm);
        }
    };
    std::vector<Persona> personas;
    int nextPersonaId = 1;
    std::array<float, kMaxPersonas> belief{};
    std::string lastApp;
    int lastRole = 0;
    uint64_t lastEventSec = 0;
    uint8_t lastTimeBand = 0;
    int novelStreakInSession = 0;
    int novelPrevDomIdx = -1;
    bool hadSessionBoundaryForNovel = false;
    std::vector<std::string> novelBufferWords;
    std::string lastPulseText;
    std::string lastPulseApp;

    // --- 3) int8 Private Semantic Field + 1-hop SPMI ---
    struct SemanticNode {
        alignas(16) Embedding vec{};
        float invNorm = 1.0F / 120.0F;
        uint32_t updates = 0;
        float unigram = 0.0F;
        uint64_t lastSec = 0;
        bool neighborInit = false;
        std::vector<std::pair<std::string, float>> directCooc;
        ScopeTag scope;
    };
    FastStringMap<SemanticNode> semNodes;
    std::vector<std::string> semVocabOrder;
    struct WindowWord {
        std::string word;
        uint64_t sec = 0;
        float weight = 1.0F;
        uint32_t scopeHash = 0U;
        bool isolated = false;
    };
    std::deque<WindowWord> sessionWindow;
    mutable std::array<float, kEmbedDim> activeCtxVec{};
    alignas(16) mutable Embedding activeCtxVecQ{};
    mutable float activeCtxInvNorm = 0.0F;
    alignas(16) mutable Embedding shortCtxVecQ{};
    mutable float shortCtxInvNorm = 0.0F;
    mutable bool shortCtxValid = false;
    static constexpr size_t kMaxAnchors = 4;
    mutable std::array<const SemanticNode *, kMaxAnchors> topAnchors{};
    mutable std::array<float, kMaxAnchors> topAnchorWeights{};
    mutable size_t topAnchorCount = 0;
    struct OneHopAccum {
        float first = 0.0F;
        float second = 0.0F;
        uint32_t anchorMask = 0U;
    };
    mutable FastStringMap<OneHopAccum> activeOneHop;
    mutable FastStringMap<float> activeTwoHop;
    // Shared by every candidate scored against this deduplicated window.
    mutable std::array<float, kSessionWindowCap> sourceMass{};
    mutable std::array<float, kSessionWindowCap> directWeights{};
    mutable bool activeCtxValid = false;
    mutable bool activeCtxDirty = true;
    bool graphDirtyForReplay = false;
    uint64_t lastReplayEpochSec = 0;
    size_t newCoocSinceReplay = 0;
    mutable uint64_t cachedTbHourBucket = 0;
    mutable uint8_t cachedTbValue = 0;

    uint8_t resolveTimeBandCached(uint64_t epochSec) const {
        const uint64_t eff = epochSec > 0 ? epochSec : nowEpochSec();
        const uint64_t bucket = eff / 900ULL; // 15-min bucket handles half-hour timezones too
        if (bucket != 0 && bucket == cachedTbHourBucket) {
            return cachedTbValue;
        }
        cachedTbValue = PinyinUserTwin::computeTimeBand(eff);
        cachedTbHourBucket = bucket;
        return cachedTbValue;
    }

    // --- 3b) Zero-shot 5-Scene Semantic Prototypes (128d SIMD) ---
    static constexpr size_t kSceneProtoCount = 5;
    alignas(16) mutable std::array<Embedding, kSceneProtoCount> sceneProtos{};
    mutable std::array<float, kSceneProtoCount> sceneProtoInvNorm{};
    mutable std::array<bool, kSceneProtoCount> sceneProtoValid{};
    mutable bool sceneProtosDirty = true;
    mutable uint32_t sceneProtoScopeHash = 0U;
    mutable bool sceneProtoScopeIso = false;

    // --- 3c) Bounded Online Pairwise Rerank Weights (Compose & Predict) ---
    static constexpr size_t kRerankModes =
        static_cast<size_t>(PinyinUserTwin::RerankMode::Count);
    static constexpr size_t kRerankChannels =
        static_cast<size_t>(PinyinUserTwin::RerankChannel::Count);
    std::array<std::array<float, kRerankChannels>, kRerankModes> rerankWeights{};

    static float clampRerankWeight(size_t ch, float v) {
        if (!std::isfinite(v)) return 1.0F;
        // Keep explicit preference ('P'/'R'/'X') and ephemeral copy rescue
        // within a tighter reliable band [0.45, 1.45]; learned priors adapt
        // within [0.25, 1.60].
        if (ch == static_cast<size_t>(PinyinUserTwin::RerankChannel::Pref) ||
            ch == static_cast<size_t>(PinyinUserTwin::RerankChannel::Ephemeral)) {
            return std::clamp(v, 0.45F, 1.45F);
        }
        return std::clamp(v, 0.25F, 1.60F);
    }
    struct CoocPair {
        std::string a;
        std::string b;
        float weight = 1.0F;
        uint32_t scopeHash = 0U;
        bool isolated = false;
    };
    std::deque<CoocPair> pendingCoocPairs;
    uint64_t rngState = 0x517cc1b727220a95ULL;

    // --- 4) 4-Grip + Kalman Session Drift + Co-Articulation + Prosody ---
    struct GripKeyGaussian {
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

        void refresh() {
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
    };
    struct GripSlot {
        std::array<GripKeyGaussian, 26> keys{};
        float alphaX = 0.0F;
        float alphaY = 0.0F;
        float coartSamples = 0.0F;
        bool hasLearned = false;

        void reset() {
            for (auto &k : keys) k = GripKeyGaussian{};
            alphaX = 0.0F;
            alphaY = 0.0F;
            coartSamples = 0.0F;
            hasLearned = false;
        }
    };
    std::array<GripSlot, static_cast<size_t>(MotorGrip::Count)> grips{};
    std::array<float, 3> portraitGripBelief{0.60F, 0.25F, 0.15F};
    bool lastLandscape = false;
    bool hasSeenLandscape = false;
    MotorGrip prevPortraitGrip = MotorGrip::TwoThumb;
    // 2D Kalman Filter for Session Drift
    float driftX = 0.0F;
    float driftY = 0.0F;
    float driftVarX = 0.12F;
    float driftVarY = 0.12F;
    uint64_t lastTapSec = 0;
    // Prosodic intra-syllable cadence
    float intraDtMean = 140.0F;
    float intraDtVar = 2500.0F;
    float dtSamples = 0.0F;

    // --- 5) EM-Attributed Asymmetric Soft Phonology ---
    struct PhonologyStat {
        float errors = 0.0F;
        float opportunities = 0.0F;
        int distinctDays = 0;
        int lastDay = 0;
        std::array<uint32_t, 8> wordHashes{};
        uint8_t distinctWords = 0;
        bool blocked = false;
    };
    std::array<PhonologyStat, kPhonologyCatalog.size()> phonology{};

    // --- 6) Typed-Slot Templates ---
    struct SlotEntry {
        std::string word;
        std::string pinyin;
        int hits = 0;
        int distinctDays = 0;
        int lastDay = 0;
        uint64_t lastSec = 0;
        float strength = 0.0F;
        ScopeTag scope;
    };
    FastStringMap<std::vector<SlotEntry>> slotTable;

    // --- Exact Single-Step Undo Snapshot ---
    struct UndoSnap {
        bool valid = false;
        std::string word;
        std::vector<std::string> extraSegmentWords;
        std::array<float, kMaxPersonas> belief{};
        std::array<float, 3> gripBelief{};
        float driftX = 0.0F;
        float driftY = 0.0F;
        float driftVarX = 0.12F;
        float driftVarY = 0.12F;
        bool hasGripSnap = false;
        size_t gripSnapIdx = 0;
        GripSlot gripSnap{};
        float intraDtMean = 140.0F;
        float intraDtVar = 2500.0F;
        float dtSamples = 0.0F;
        std::vector<std::pair<size_t, PhonologyStat>> prevPhonology;
        float personaBoostOnWord = 0.0F;
        float topicBoostOnWord = 0.0F;
        bool rank0PersonaWin = false;
        bool rank0TopicWin = false;
        float rank0PersonaDelta = 0.0F;
        float rank0TopicDelta = 0.0F;
        float prevCorrRegretEma = 0.0F;
        bool usedActiveSoftPhonology = false;
        bool kalmanHelped = false;
        bool usedSlotWord = false;
        int primaryPersonaIdx = -1;
        struct PersonaDelta {
            size_t idx = 0;
            float commitDelta = 0.0F;
            float wordDelta = 0.0F;
            std::string app;
            uint8_t tb = 0;
            int role = 0;
            bool hasCentroidSnap = false;
            std::array<float, kEmbedDim> prevCentroid{};
            float prevCentroidMass = 0.0F;
        };
        std::vector<PersonaDelta> personaDeltas;
        std::vector<std::string> prevNovelBufferWords;
        int prevNovelStreak = 0;
        int prevNovelPrevDomIdx = -1;
        bool prevHadSessionBoundary = false;
        std::deque<WindowWord> sessionWindow;
        std::vector<std::pair<std::string, std::optional<HpypEntry>>> words;
        struct SemanticChange {
            std::string word;
            ScopeTag scope;
            uint64_t lastSec;
            bool inserted;
        };
        std::vector<SemanticChange> semantic;
        int spawnedPersonaIdx = -1;
        size_t pendingCoocAdded = 0;
        bool hasSlotSnap = false;
        std::string slotSnapPat;
        std::string slotSnapWord;
        bool slotSnapWasNew = false;
        SlotEntry slotSnapPrev{};
        std::array<std::array<float, kRerankChannels>, kRerankModes>
            prevRerankWeights{};
        std::array<float, kRerankChannels> undoneFeatures{};
        bool undoneIsPredict = false;
        std::array<ChannelState, 5> prevChannels{};
        bool hasChannelSnap = false;
    };
    UndoSnap lastUndo;

    Impl() {
        for (auto &c : channels) {
            c = ChannelState{};
        }
        for (auto &row : rerankWeights) {
            row.fill(1.0F);
        }
        resetMotor();
    }

    void resetMotor() {
        for (auto &g : grips) g.reset();
        portraitGripBelief = {0.60F, 0.25F, 0.15F};
        prevPortraitGrip = MotorGrip::TwoThumb;
        hasSeenLandscape = false;
        driftX = 0.0F;
        driftY = 0.0F;
        driftVarX = 0.12F;
        driftVarY = 0.12F;
        lastTapSec = 0;
        intraDtMean = 140.0F;
        intraDtVar = 2500.0F;
        dtSamples = 0.0F;
        ++revision;
        ++motorRevision;
    }

    void resetKalmanDrift(float keepScale = 0.0F) {
        driftX *= keepScale;
        driftY *= keepScale;
        driftVarX = 0.12F;
        driftVarY = 0.12F;
    }

    // -------------------------------------------------------------------------
    // Persona Helpers
    // -------------------------------------------------------------------------
    void normalizeBelief() {
        const size_t k = personas.size();
        if (k == 0) {
            belief.fill(0.0F);
            return;
        }
        float sum = 0.0F;
        for (size_t i = 0; i < k; ++i) {
            belief[i] = std::max(1e-4F, belief[i]);
            sum += belief[i];
        }
        for (size_t i = 0; i < k; ++i) {
            belief[i] /= sum;
        }
        for (size_t i = k; i < kMaxPersonas; ++i) {
            belief[i] = 0.0F;
        }
    }

    std::array<float, kMaxPersonas>
    contextPrior(std::string_view app, uint8_t timeBand, int role) const {
        std::array<float, kMaxPersonas> pi{};
        const size_t k = personas.size();
        if (k == 0) {
            return pi;
        }
        const uint8_t tb = timeBand & 7U;
        const int rl = std::clamp(role, 0, 3);
        float totalCommits = 0.0F;
        for (const auto &p : personas) {
            totalCommits += std::log1p(std::max(0.0F, p.commits)) + 1.0F;
        }

        float sum = 0.0F;
        for (size_t i = 0; i < k; ++i) {
            const auto &p = personas[i];
            float pApp = 0.20F;
            if (!app.empty() && p.totalAppMass > 0.0F) {
                auto it = p.appMass.find(app);
                const float c = (it != p.appMass.end()) ? it->second : 0.0F;
                pApp = (c + 0.35F) / (p.totalAppMass + 0.35F * 4.0F);
            }
            float tSum = 0.0F;
            for (float v : p.timeMass) tSum += v;
            const float pTime = (p.timeMass[tb] + 0.35F) / (tSum + 0.35F * 8.0F);

            float rSum = 0.0F;
            for (float v : p.roleMass) rSum += v;
            const float pRole = (p.roleMass[rl] + 0.35F) / (rSum + 0.35F * 4.0F);

            const float baseMass =
                (std::log1p(std::max(0.0F, p.commits)) + 1.0F) / totalCommits;
            pi[i] = std::max(1e-4F, baseMass * (0.20F + pApp) *
                                        (0.35F + pTime) * (0.40F + pRole));
            sum += pi[i];
        }
        for (size_t i = 0; i < k; ++i) {
            pi[i] /= sum;
        }
        return pi;
    }

    void advanceBelief(const Context &ctx, bool isMessageBoundary) {
        const uint64_t now = ctx.now ? ctx.now : nowEpochSec();
        const uint8_t tb =
            ctx.timeBand < kTimeBandCount ? ctx.timeBand : computeTimeBand(now);
        const bool appChanged = !lastApp.empty() && !ctx.app.empty() &&
                                lastApp != ctx.app;
        const uint64_t dt = lastEventSec > 0 ? ageSec(now, lastEventSec) : 0ULL;
        const bool roleChanged = lastEventSec && lastRole != ctx.role;
        const bool resetWindow = appChanged || roleChanged || dt > 120;

        if (!personas.empty()) {
            float sticky = std::exp(-static_cast<float>(dt) / 180.0F);
            if (appChanged) {
                sticky = 0.12F * std::exp(-static_cast<float>(dt) / 60.0F);
            } else if (isMessageBoundary) {
                sticky *= 0.45F;
            }
            const auto pi = contextPrior(ctx.app, tb, ctx.role);
            for (size_t i = 0; i < personas.size(); ++i) {
                belief[i] = sticky * belief[i] + (1.0F - sticky) * pi[i];
            }
            normalizeBelief();
        }

        if (resetWindow) {
            // Don't form graph edges across roles or stale conversations.
            sessionWindow.clear();
            activeCtxDirty = true;
        } else if (isMessageBoundary) {
            for (auto &ww : sessionWindow) {
                ww.weight *= 0.65F;
            }
            activeCtxDirty = true;
        }
        if (resetWindow || isMessageBoundary) {
            novelStreakInSession = 0;
            novelPrevDomIdx = -1;
            novelBufferWords.clear();
            hadSessionBoundaryForNovel = true;
            lastPulseText.clear();
        }
        if (!ctx.app.empty()) {
            lastApp = ctx.app;
        }
        lastRole = std::clamp(ctx.role, 0, 3);
        lastEventSec = now;
        lastTimeBand = tb;
    }

    int dominantPersonaIndex() const {
        if (personas.empty()) return -1;
        int best = 0;
        for (size_t i = 1; i < personas.size(); ++i) {
            if (belief[i] > belief[static_cast<size_t>(best)]) {
                best = static_cast<int>(i);
            }
        }
        return best;
    }

    float baseWordProb(std::string_view word) const {
        const auto &m = memory();
        auto it = m.words.find(word);
        const float c = (it != m.words.end()) ? it->second.count : 0.0F;
        return (c + 0.35F) / (m.count + 18.0F);
    }

    void pruneStaleImmaturePersonas(uint64_t now) {
        for (size_t i = 0; i < personas.size();) {
            const auto &p = personas[i];
            if (!p.pinned && p.commits < 8.0F && personas.size() > 1 &&
                p.lastSec > 0 && ageSec(now, p.lastSec) > 7ULL * kDaySec) {
                personas.erase(personas.begin() + static_cast<ptrdiff_t>(i));
                for (size_t k = i; k + 1 < kMaxPersonas; ++k) {
                    belief[k] = belief[k + 1];
                }
                belief[kMaxPersonas - 1] = 0.0F;
                normalizeBelief();
            } else {
                ++i;
            }
        }
    }

    int maybeSpawnPersona(const Context &ctx, std::string_view salientWord,
                          bool isMixed, float cadenceMs, float wordChars) {
        const uint64_t now = ctx.now ? ctx.now : nowEpochSec();
        const uint8_t tb =
            ctx.timeBand < kTimeBandCount ? ctx.timeBand : computeTimeBand(now);
        const int rl = std::clamp(ctx.role, 0, 3);

        auto createNew = [&]() -> int {
            Persona p;
            p.id = nextPersonaId++;
            p.lastSec = now;
            p.avgChars = std::clamp(wordChars, 1.0F, 10.0F);
            p.mixedRate = isMixed ? 0.35F : 0.05F;
            if (cadenceMs >= 30.0F && cadenceMs <= 600.0F) {
                p.cadenceMs = cadenceMs;
            }
            p.timeMass[tb] = 1.0F;
            p.roleMass[rl] = 1.0F;
            if (!ctx.app.empty()) {
                p.appMass[ctx.app] = 1.0F;
                p.totalAppMass = 1.0F;
            }
            const int idx = static_cast<int>(personas.size());
            personas.push_back(std::move(p));
            // Give the new persona immediate dominant posterior belief.
            for (size_t i = 0; i < personas.size(); ++i) {
                belief[i] = (static_cast<int>(i) == idx) ? 0.80F : 0.20F /
                                                                        std::max<size_t>(1, personas.size() - 1);
            }
            normalizeBelief();
            novelStreakInSession = 0;
            // Transfer prior buffered trigger words (excluding the current
            // commit's salientWord, which observeCommit adds immediately after)
            // out of previous dominant persona into the new persona.
            auto &np = personas[static_cast<size_t>(idx)];
            for (const auto &bw : novelBufferWords) {
                float moved = 1.0F;
                if (novelPrevDomIdx >= 0 &&
                    static_cast<size_t>(novelPrevDomIdx) < personas.size() &&
                    novelPrevDomIdx != idx) {
                    auto &oldP = personas[static_cast<size_t>(novelPrevDomIdx)];
                    if (auto oit = oldP.wordMass.find(bw);
                        oit != oldP.wordMass.end()) {
                        moved = std::min(oit->second, 1.0F);
                        oit->second -= moved;
                        oldP.totalWordMass =
                            std::max(0.0F, oldP.totalWordMass - moved);
                        if (oit->second < 0.05F) {
                            oldP.wordMass.erase(oit);
                        }
                    }
                }
                np.wordMass[bw] += moved;
                np.totalWordMass += moved;
            }
            novelPrevDomIdx = -1;
            hadSessionBoundaryForNovel = false;
            novelBufferWords.clear();
            ++revision;
            return idx;
        };

        if (personas.empty()) {
            return createNew();
        }
        if (personas.size() >= kMaxPersonas) {
            return -1;
        }
        // Only allow spawning a new persona once active non-pinned personas are
        // mature so normal chatting never fragments all 8 slots, while a pinned
        // immature persona never permanently locks out spawning.
        for (const auto &p : personas) {
            if (!p.pinned && p.commits < 8.0F) {
                return -1;
            }
        }
        if (salientWord.empty()) {
            return -1;
        }
        // Check best existing persona affinity for `salientWord`.
        float bestWordRatio = 0.0F;
        bool knownInAnyPersona = false;
        for (const auto &p : personas) {
            auto it = p.wordMass.find(salientWord);
            if (it != p.wordMass.end() && it->second >= 0.8F) {
                knownInAnyPersona = true;
                const float r =
                    (it->second) / (std::min(p.totalWordMass, 80.0F) + 8.0F);
                bestWordRatio = std::max(bestWordRatio, r);
            }
        }
        if (knownInAnyPersona && bestWordRatio > 0.015F) {
            novelStreakInSession = 0;
            novelBufferWords.clear();
            return -1;
        }
        // Check for genuine regime divergence (new app, unfamiliar time band,
        // strong cadence shift, or stylistic shift) vs ordinary unseen words.
        const int dom = dominantPersonaIndex();
        const auto &dp = personas[static_cast<size_t>(dom)];
        const bool appUnseenInDom =
            !ctx.app.empty() && dp.totalAppMass >= 5.0F &&
            !dp.appMass.contains(ctx.app);
        const bool timeBandShift =
            dp.commits >= 8.0F &&
            (dp.timeMass[tb] / (dp.commits + 1.0F) < 0.12F);
        const bool cadenceShift =
            dp.commits >= 8.0F && cadenceMs >= 30.0F && cadenceMs <= 600.0F &&
            std::abs(dp.cadenceMs - cadenceMs) >= 35.0F;
        const bool styleShift =
            (isMixed && dp.mixedRate < 0.15F) ||
            (!isMixed && dp.mixedRate > 0.65F) ||
            (std::abs(dp.avgChars - wordChars) >= 2.5F && dp.commits >= 8.0F);
        const bool hasRegimeShift =
            appUnseenInDom || timeBandShift || styleShift || cadenceShift;

        if (!hasRegimeShift && !hadSessionBoundaryForNovel) {
            return -1;
        }

        ++novelStreakInSession;
        novelPrevDomIdx = dom;
        const int threshold = hasRegimeShift ? 3 : 6;
        if (novelStreakInSession >= threshold) {
            return createNew();
        }
        if (novelBufferWords.size() < 4) {
            novelBufferWords.emplace_back(salientWord);
        }
        return -1;
    }

    void updatePersonaCentroid(Persona &p, const SemanticNode &nd,
                               float weight) {
        if ((nd.updates < 2 && !nd.neighborInit) || weight < 0.05F ||
            nd.invNorm <= 0.0F) {
            return;
        }
        const float eta = std::clamp(
            weight / (std::min(p.centroidMass, 48.0F) + 3.0F), 0.02F, 0.35F);
        float sq = 0.0F;
        for (size_t k = 0; k < kEmbedDim; ++k) {
            const float vk = static_cast<float>(nd.vec[k]) * nd.invNorm;
            p.centroid[k] = p.centroid[k] * (1.0F - eta) + vk * eta;
            sq += p.centroid[k] * p.centroid[k];
        }
        if (sq > 1e-6F) {
            const float inv = 1.0F / std::sqrt(sq);
            for (float &c : p.centroid) c *= inv;
        }
        p.centroidMass = std::min(500.0F, p.centroidMass + weight);
        p.syncCentroidQ();
    }

    void updateBeliefFromWord(std::string_view salientWord, bool isMixed,
                              bool isJianpin, float wordChars,
                              float cadenceMs, bool lexicalOnly = false,
                              float temper = 1.0F) {
        if (personas.empty()) {
            return;
        }
        const float pBase = baseWordProb(salientWord);
        constexpr float kBeta = 12.0F;

        // Compute average totalWordMass across personas so unseen words do not
        // unfairly favor small/new personas due to smaller denominators.
        float avgWordMass = 0.0F;
        for (const auto &p : personas) {
            avgWordMass += p.totalWordMass;
        }
        avgWordMass /= static_cast<float>(personas.size());

        // Precompute zero-shot semantic alignment between `salientWord`
        // and each Persona's semantic centroid using SIMD int8 dot product.
        std::array<float, kMaxPersonas> centCos{};
        bool hasCentContrast = false;
        float meanCentCos = 0.0F;
        if (!salientWord.empty() && personas.size() >= 2) {
            auto sit = semNodes.find(salientWord);
            if (sit != semNodes.end() &&
                (sit->second.updates >= 2 || sit->second.neighborInit) &&
                sit->second.invNorm > 0.0F &&
                sit->second.scope.visibleIn(activeAppHash, activeAppIsolated)) {
                size_t validCent = 0;
                for (size_t i = 0; i < personas.size(); ++i) {
                    if (personas[i].centroidMass >= 3.0F &&
                        personas[i].centroidInvNorm > 0.0F) {
                        const float dot = dotCosineInt8(
                            sit->second.vec, sit->second.invNorm,
                            personas[i].centroidQ, personas[i].centroidInvNorm);
                        centCos[i] = dot;
                        meanCentCos += dot;
                        ++validCent;
                    }
                }
                if (validCent >= 2) {
                    meanCentCos /= static_cast<float>(validCent);
                    hasCentContrast = true;
                }
            }
        }

        for (size_t i = 0; i < personas.size(); ++i) {
            const auto &p = personas[i];
            float lexLike = 1.0F;
            float wm = 0.0F;
            if (!salientWord.empty()) {
                auto it = p.wordMass.find(salientWord);
                wm = (it != p.wordMass.end()) ? it->second : 0.0F;
                if (wm > 0.0F) {
                    const float pWord =
                        (wm + kBeta * pBase) / (p.totalWordMass + kBeta);
                    lexLike = std::clamp(pWord / std::max(1e-4F, pBase), 0.15F,
                                         12.0F);
                } else {
                    // Unseen word: use shared effective denominator to eliminate
                    // small-persona denominator bias.
                    const float effDenom =
                        std::max(p.totalWordMass, avgWordMass) + kBeta;
                    const float pUnseen = (kBeta * pBase) / effDenom;
                    lexLike = std::clamp(pUnseen / std::max(1e-4F, pBase),
                                         0.25F, 1.0F);
                }
            }
            float semLike = 1.0F;
            if (hasCentContrast && p.centroidMass >= 3.0F) {
                const float diff = centCos[i] - meanCentCos;
                if (std::abs(diff) > kBeliefDiffGate) {
                    // Stronger weight for zero-shot words not in persona's bag
                    const float temp = (wm < 0.8F ? 2.6F : 1.1F) * kBeliefTempScale;
                    semLike = std::clamp(std::exp(temp * diff), 0.40F, 3.20F);
                }
            }
            float like = lexLike * semLike;
            if (!lexicalOnly) {
                // Style likelihood (gentle so lexical signal dominates)
                const float pm = std::clamp(p.mixedRate, 0.03F, 0.97F);
                const float mixLike = isMixed ? (0.5F + pm) : (1.5F - pm);
                const float pj = std::clamp(p.jianpinRate, 0.05F, 0.95F);
                const float jpLike =
                    isJianpin ? (0.6F + 0.8F * pj) : (1.4F - 0.8F * pj);
                const float charDiff = (wordChars - p.avgChars) / 2.6F;
                const float lenLike =
                    std::exp(-0.22F * std::min(9.0F, charDiff * charDiff));
                float cadLike = 1.0F;
                if (cadenceMs >= 30.0F && cadenceMs <= 600.0F) {
                    const float cd =
                        std::log(cadenceMs / std::max(40.0F, p.cadenceMs));
                    cadLike = std::exp(-0.25F * std::min(4.0F, cd * cd));
                }
                like *= mixLike * jpLike * lenLike * cadLike;
            }
            if (temper < 0.99F) {
                like = std::pow(std::max(1e-3F, like), temper);
            }
            belief[i] *= like;
        }
        normalizeBelief();
    }

    // -------------------------------------------------------------------------
    // int8 Micro-Embedding + 1-hop SPMI Semantic Field
    // -------------------------------------------------------------------------
    SemanticNode &getOrCreateSemNode(std::string_view word, uint64_t now,
                                     std::string_view protectedWord = {}) {
        auto it = semNodes.find(word);
        if (it != semNodes.end()) {
            return it->second;
        }
        if (semNodes.size() >= kMaxSemanticVocab) {
            pruneSemanticVocab(now, protectedWord);
        }
        SemanticNode nd;
        nd.lastSec = now;
        // Deterministic reproducible unit-sphere initialization from word hash
        uint64_t seed =
            static_cast<uint64_t>(fnv1a32(word)) * 0x9e3779b97f4a7c15ULL + 17ULL;
        std::array<float, kEmbedDim> tmp{};
        for (size_t k = 0; k < kEmbedDim; ++k) {
            const uint64_t r = splitmix64(seed);
            tmp[k] = (static_cast<float>(r & 0xFFFFU) / 32768.0F) - 1.0F;
        }
        packDynamicInt8(tmp, nd.vec, nd.invNorm);
        std::string key(word);
        semVocabOrder.push_back(key);
        auto [ins, _] = semNodes.emplace(std::move(key), std::move(nd));
        return ins->second;
    }

    void pruneSemanticVocab(uint64_t now, std::string_view protectedWord = {}) {
        if (semNodes.size() < kMaxSemanticVocab) {
            return;
        }
        std::vector<std::pair<std::string, float>> order;
        order.reserve(semNodes.size());
        for (const auto &[w, nd] : semNodes) {
            if (!protectedWord.empty() && w == protectedWord) {
                continue;
            }
            const float ageDays =
                static_cast<float>(ageSec(now, nd.lastSec)) / kDaySec;
            const float u =
                std::log1p(nd.unigram) * std::exp(-ageDays / 45.0F);
            order.emplace_back(w, u);
        }
        const size_t target = kMaxSemanticVocab * 7 / 8;
        const size_t drop = order.size() > target ? (order.size() - target) : 0;
        if (drop == 0) return;
        std::nth_element(
            order.begin(), order.begin() + static_cast<ptrdiff_t>(drop),
            order.end(),
            [](const auto &a, const auto &b) { return a.second < b.second; });
        for (size_t i = 0; i < drop; ++i) {
            semNodes.erase(order[i].first);
        }
        std::erase_if(semVocabOrder, [&](const std::string &w) {
            return !semNodes.contains(w);
        });
        for (auto &[_, nd] : semNodes) {
            std::erase_if(nd.directCooc, [&](const auto &kv) {
                return !semNodes.contains(kv.first);
            });
        }
    }

    void pushSessionWord(std::string_view word, uint64_t now, float weight,
                         uint32_t scopeHash = 0U, bool isolated = false) {
        // Prune expired
        while (!sessionWindow.empty() &&
               ageSec(now, sessionWindow.front().sec) > kSessionWindowTtlSec) {
            sessionWindow.pop_front();
        }
        // Deduplicate & refresh
        for (auto it = sessionWindow.begin(); it != sessionWindow.end(); ++it) {
            if (it->word == word && it->isolated == isolated &&
                (!isolated || it->scopeHash == scopeHash)) {
                it->sec = now;
                it->weight = std::max(it->weight, weight);
                if (!isolated) {
                    it->isolated = false;
                    it->scopeHash = 0U;
                } else if (it->isolated) {
                    it->scopeHash = scopeHash;
                }
                auto moved = std::move(*it);
                sessionWindow.erase(it);
                sessionWindow.push_back(std::move(moved));
                activeCtxDirty = true;
                return;
            }
        }
        if (sessionWindow.size() >= kSessionWindowCap) {
            sessionWindow.pop_front();
        }
        sessionWindow.push_back(
            {std::string(word), now, weight, scopeHash, isolated});
        activeCtxDirty = true;
    }

    void addDirectCooc(SemanticNode &nd, std::string_view other, float weight) {
        for (auto &kv : nd.directCooc) {
            if (kv.first == other) {
                kv.second = std::min(32.0F, kv.second + weight);
                return;
            }
        }
        if (nd.directCooc.size() < kMaxDirectCooc) {
            nd.directCooc.emplace_back(std::string(other), weight);
            return;
        }
        // Gently decay crowded co-occurrence slots so new habits can displace
        // ossified historical pairs without losing high-frequency anchors.
        for (auto &kv : nd.directCooc) {
            kv.second *= 0.95F;
        }
        auto weakest = std::min_element(
            nd.directCooc.begin(), nd.directCooc.end(),
            [](const auto &a, const auto &b) { return a.second < b.second; });
        if (weakest != nd.directCooc.end() && weight >= weakest->second * 0.35F) {
            *weakest = {std::string(other), weight};
        }
    }

    void runSgdStepOnNodes(std::string_view aWord, SemanticNode &na,
                           std::string_view bWord, SemanticNode &nb,
                           float weight, float lrScale, int negTarget,
                           bool allowNeighborInit) {
        // Unpack unit vectors using per-vector dynamic invNorm
        std::array<float, kEmbedDim> va{};
        std::array<float, kEmbedDim> vb{};
        for (size_t k = 0; k < kEmbedDim; ++k) {
            va[k] = static_cast<float>(na.vec[k]) * na.invNorm;
            vb[k] = static_cast<float>(nb.vec[k]) * nb.invNorm;
        }

        // Neighbor-induced initialization: if one endpoint is brand-new
        // (updates == 0) and the other is already established (updates >= 2),
        // seed the new word directly into the anchor's subspace with small
        // orthogonal hash perturbation so 1-shot rare terms activate immediately.
        if (allowNeighborInit) {
            auto seedFromAnchor = [](std::array<float, kEmbedDim> &dst,
                                     const std::array<float, kEmbedDim> &anchor) {
                float sq = 0.0F;
                for (size_t k = 0; k < kEmbedDim; ++k) {
                    dst[k] = 0.85F * anchor[k] + 0.15F * dst[k];
                    sq += dst[k] * dst[k];
                }
                if (sq > 1e-6F) {
                    const float inv = 1.0F / std::sqrt(sq);
                    for (float &x : dst) x *= inv;
                }
            };
            if (na.updates == 0 && nb.updates >= 2) {
                seedFromAnchor(va, vb);
                na.neighborInit = true;
            } else if (nb.updates == 0 && na.updates >= 2) {
                seedFromAnchor(vb, va);
                nb.neighborInit = true;
            }
        }

        auto applyPairStep = [](std::array<float, kEmbedDim> &u,
                                std::array<float, kEmbedDim> &v, float label,
                                float lr) {
            float dot = 0.0F;
            for (size_t k = 0; k < kEmbedDim; ++k) dot += u[k] * v[k];
            const float sig =
                1.0F / (1.0F + std::exp(-std::clamp(dot * kSgdTemp, -6.5F, 6.5F)));
            const float g = (label - sig) * lr;
            for (size_t k = 0; k < kEmbedDim; ++k) {
                const float uk = u[k];
                const float vk = v[k];
                u[k] = uk + g * vk;
                v[k] = vk + g * uk;
            }
        };

        auto renormVec = [](std::array<float, kEmbedDim> &v) {
            float sq = 0.0F;
            for (float x : v) sq += x * x;
            if (sq > 1e-6F) {
                const float inv = 1.0F / std::sqrt(sq);
                for (float &x : v) x *= inv;
            }
        };

        auto renormAndPack = [](const std::array<float, kEmbedDim> &v,
                                Embedding &out, float &outInvNorm) {
            packDynamicInt8(v, out, outInvNorm);
        };

        const float lrPos = std::clamp(0.24F * weight * lrScale, 0.04F, 0.34F);
        applyPairStep(va, vb, 1.0F, lrPos);
        renormVec(va);
        renormVec(vb);

        // Neighbor-aware negative sampling (outside window, 1-hop & 2-hop
        // shared-bridge neighborhoods) prevents collapse while preserving
        // transitive 2-hop / 3-hop clusters.
        const size_t vocabSz = semVocabOrder.size();
        if (vocabSz >= 6) {
            auto isKnownNeighbor = [](const SemanticNode &node,
                                      std::string_view candidate) -> bool {
                for (const auto &kv : node.directCooc) {
                    if (kv.first == candidate) return true;
                }
                return false;
            };
            const float lrNeg = 0.14F * std::min(1.0F, weight) * lrScale;
            int negDone = 0;
            const int maxAttempts = negTarget * 3;
            for (int attempt = 0; attempt < maxAttempts && negDone < negTarget;
                 ++attempt) {
                const size_t rIdx1 =
                    static_cast<size_t>(splitmix64(rngState) % vocabSz);
                const size_t rIdx2 =
                    static_cast<size_t>(splitmix64(rngState) % vocabSz);
                size_t rIdx = rIdx1;
                if (rIdx1 != rIdx2) {
                    auto it1 = semNodes.find(semVocabOrder[rIdx1]);
                    auto it2 = semNodes.find(semVocabOrder[rIdx2]);
                    const float u1 =
                        it1 != semNodes.end() ? it1->second.unigram : 0.0F;
                    const float u2 =
                        it2 != semNodes.end() ? it2->second.unigram : 0.0F;
                    if (u2 > u1) {
                        rIdx = rIdx2;
                    }
                }
                const auto &negWord = semVocabOrder[rIdx];
                if (negWord == aWord || negWord == bWord ||
                    isKnownNeighbor(na, negWord) ||
                    isKnownNeighbor(nb, negWord)) {
                    continue;
                }
                bool inWin = false;
                for (const auto &ww : sessionWindow) {
                    if (ww.word == negWord) {
                        inWin = true;
                        break;
                    }
                }
                if (inWin) {
                    continue;
                }
                auto nit = semNodes.find(negWord);
                if (nit == semNodes.end() ||
                    !nit->second.scope.sharesVisibilityWith(na.scope)) {
                    continue;
                }
                bool sharesBridge = false;
                for (const auto &kv : nit->second.directCooc) {
                    if (isKnownNeighbor(na, kv.first) ||
                        isKnownNeighbor(nb, kv.first)) {
                        sharesBridge = true;
                        break;
                    }
                }
                if (sharesBridge) {
                    continue;
                }
                std::array<float, kEmbedDim> vn{};
                const float nInv = nit->second.invNorm;
                for (size_t k = 0; k < kEmbedDim; ++k) {
                    vn[k] = static_cast<float>(nit->second.vec[k]) * nInv;
                }
                applyPairStep(va, vn, 0.0F, lrNeg);
                applyPairStep(vb, vn, 0.0F, lrNeg * 0.65F);
                renormAndPack(vn, nit->second.vec, nit->second.invNorm);
                ++negDone;
            }
        }

        renormAndPack(va, na.vec, na.invNorm);
        renormAndPack(vb, nb.vec, nb.invNorm);
    }

    void runSgdPair(std::string_view aWord, std::string_view bWord,
                    float weight, uint64_t now, uint32_t scopeHash = 0U,
                    bool isolated = false) {
        if (aWord == bWord || aWord.empty() || bWord.empty()) {
            return;
        }
        // Protect aWord across bWord's insertion/pruning and re-fetch na
        // afterwards so neither reference can ever dangle on rehash or prune.
        (void)getOrCreateSemNode(aWord, now, bWord);
        (void)getOrCreateSemNode(bWord, now, aWord);
        auto ita = semNodes.find(aWord);
        auto itb = semNodes.find(bWord);
        if (ita == semNodes.end() || itb == semNodes.end()) {
            return;
        }
        auto &na = ita->second;
        auto &nb = itb->second;
        na.scope.mark(scopeHash, isolated);
        nb.scope.mark(scopeHash, isolated);
        addDirectCooc(na, bWord, weight);
        addDirectCooc(nb, aWord, weight);

        runSgdStepOnNodes(aWord, na, bWord, nb, weight, 1.0F, kSgdNegSamples,
                          /*allowNeighborInit=*/true);

        na.updates++;
        nb.updates++;
        na.lastSec = now;
        nb.lastSec = now;
        graphDirtyForReplay = true;
        ++newCoocSinceReplay;
        activeCtxDirty = true;
        sceneProtosDirty = true;
    }

    void flushCoocPairs(size_t maxPairs, uint64_t now) {
        size_t done = 0;
        while (!pendingCoocPairs.empty() && done < maxPairs) {
            auto p = std::move(pendingCoocPairs.front());
            pendingCoocPairs.pop_front();
            runSgdPair(p.a, p.b, p.weight, now, p.scopeHash, p.isolated);
            ++done;
        }
    }

    void refreshScenePrototypes() const {
        if (!sceneProtosDirty && sceneProtoScopeHash == activeAppHash &&
            sceneProtoScopeIso == activeAppIsolated) {
            return;
        }
        sceneProtosDirty = false;
        sceneProtoScopeHash = activeAppHash;
        sceneProtoScopeIso = activeAppIsolated;
        sceneProtoValid.fill(false);
        sceneProtoInvNorm.fill(0.0F);
        if (semNodes.empty()) {
            return;
        }
        // Aligned with PinyinHabitMemory 5-scene taxonomy:
        // 0=Work, 1=Tech, 2=Daily, 3=Travel, 4=Study
        static constexpr std::string_view kSceneSeeds[kSceneProtoCount][6] = {
            {"会议", "合同", "需求", "审批", "报销", "同事"},
            {"编译", "部署", "代码", "回滚", "调试", "接口"},
            {"晚饭", "奶茶", "买菜", "外卖", "午饭", "火锅"},
            {"高铁", "机票", "酒店", "登机", "航班", "车站"},
            {"作业", "论文", "复习", "考试", "课本", "公式"},
        };
        for (size_t s = 0; s < kSceneProtoCount; ++s) {
            std::array<float, kEmbedDim> acc{};
            float wSum = 0.0F;
            for (const auto seed : kSceneSeeds[s]) {
                auto it = semNodes.find(seed);
                if (it == semNodes.end() ||
                    (it->second.updates < 2 && !it->second.neighborInit) ||
                    it->second.invNorm <= 0.0F ||
                    !it->second.scope.visibleIn(activeAppHash,
                                                activeAppIsolated)) {
                    continue;
                }
                const float inv = it->second.invNorm;
                for (size_t k = 0; k < kEmbedDim; ++k) {
                    acc[k] += static_cast<float>(it->second.vec[k]) * inv;
                }
                wSum += 1.0F;
            }
            if (wSum >= 1.0F) {
                packDynamicInt8(acc, sceneProtos[s], sceneProtoInvNorm[s]);
                sceneProtoValid[s] = (sceneProtoInvNorm[s] > 0.0F);
            }
        }
    }

    bool windowWordVisible(const WindowWord &ww) const {
        return ww.isolated == activeAppIsolated &&
               (!ww.isolated || (activeAppHash && ww.scopeHash == activeAppHash));
    }

    void refreshActiveContextVector() const {
        if (!activeCtxDirty) {
            return;
        }
        activeCtxDirty = false;
        activeCtxVec.fill(0.0F);
        activeCtxVecQ.fill(0);
        activeCtxInvNorm = 0.0F;
        shortCtxVecQ.fill(0);
        shortCtxInvNorm = 0.0F;
        shortCtxValid = false;
        topAnchorCount = 0;
        activeOneHop.clear();
        activeTwoHop.clear();
        directWeights.fill(0.0F);
        activeCtxValid = false;
        if (sessionWindow.empty() || semNodes.empty()) {
            return;
        }
        std::array<float, kEmbedDim> shortVec{};
        float totalW = 0.0F;
        float shortW = 0.0F;
        const size_t n = sessionWindow.size();
        const size_t shortStart = n > 3 ? (n - 3) : 0;
        // Collect candidate high-IDF anchors so multi-topic windows never
        // suffer mean-vector dilution in 128-dim orthogonal subspaces.
        struct AnchorCand {
            const SemanticNode *node;
            float score;
            float weight;
            float idf;
            float unigram;
        };
        std::array<AnchorCand, kSessionWindowCap> anchorBuf{};
        size_t anchorBufCount = 0;
        float maxWindowIdf = 0.0F;
        float minWindowUnigram = 1e9F;

        for (size_t i = 0; i < n; ++i) {
            const auto &ww = sessionWindow[i];
            if (!windowWordVisible(ww)) {
                continue;
            }
            auto it = semNodes.find(ww.word);
            if (it == semNodes.end() ||
                !it->second.scope.visibleIn(activeAppHash, activeAppIsolated)) {
                continue;
            }
            const float recency =
                std::pow(0.84F, static_cast<float>(n - 1 - i)) * ww.weight;
            const float srcUnigram = std::max(1.0F, it->second.unigram);
            const float idf =
                1.0F / (0.55F + 0.45F * std::log1p(srcUnigram));
            const float degreeDamp =
                it->second.directCooc.size() >= 6
                    ? (1.0F / (1.0F + 0.08F * static_cast<float>(
                                                  it->second.directCooc.size() -
                                                  5)))
                    : 1.0F;
            const float effIdf = idf * degreeDamp;
            maxWindowIdf = std::max(maxWindowIdf, effIdf);
            minWindowUnigram = std::min(minWindowUnigram, srcUnigram);
            sourceMass[i] = srcUnigram;
            directWeights[i] = recency * effIdf * 0.85F;
            const float twoHopScale = std::clamp(effIdf * 1.25F, 0.30F, 1.05F);
            // 1-hop (reverse-eviction safe) & 2-hop symmetric SPMI spreading
            // activation (pre-cached ONCE on context change, O(1) at query!).
            for (const auto &[bridge, w1] : it->second.directCooc) {
                if (w1 < 0.05F) continue;
                auto bit = semNodes.find(bridge);
                if (bit == semNodes.end() ||
                    !bit->second.scope.visibleIn(activeAppHash,
                                                 activeAppIsolated)) {
                    continue;
                }
                const float bridgeUnigram = std::max(1.0F, bit->second.unigram);
                const float pmi1 = std::log1p(
                    w1 / std::sqrt(srcUnigram * bridgeUnigram));
                if (bridge != ww.word) {
                    const float sup1 = pmi1 * directWeights[i];
                    auto &oh = activeOneHop[bridge];
                    if ((oh.anchorMask & (1U << i)) == 0U) {
                        oh.anchorMask |= (1U << i);
                        oh.second = std::max(oh.second, std::min(oh.first, sup1));
                        oh.first = std::max(oh.first, sup1);
                    }
                }
                if (w1 < 0.8F) continue;
                for (const auto &[target, w2] : bit->second.directCooc) {
                    if (target == ww.word || w2 < 0.8F) continue;
                    auto tit = semNodes.find(target);
                    if (tit == semNodes.end() ||
                        !tit->second.scope.visibleIn(activeAppHash,
                                                     activeAppIsolated)) {
                        continue;
                    }
                    const float pmi2 = std::log1p(
                        w2 / std::sqrt(bridgeUnigram *
                                       std::max(1.0F, tit->second.unigram)));
                    const float twoHopVal = std::min(
                        0.65F, pmi1 * pmi2 * recency * twoHopScale * 0.42F);
                    auto &slot = activeTwoHop[target];
                    slot = std::min(0.75F, std::max(slot, twoHopVal));
                }
            }
            if ((it->second.updates < 2 && !it->second.neighborInit) ||
                it->second.invNorm <= 0.0F) {
                continue;
            }
            const float vecWeight = recency * effIdf * effIdf;
            const float invScale = it->second.invNorm;
            for (size_t k = 0; k < kEmbedDim; ++k) {
                const float vk =
                    static_cast<float>(it->second.vec[k]) * invScale;
                activeCtxVec[k] += vecWeight * vk;
                if (i >= shortStart) {
                    shortVec[k] += vecWeight * vk;
                }
            }
            totalW += vecWeight;
            if (i >= shortStart) {
                shortW += vecWeight;
            }
            if (anchorBufCount < kSessionWindowCap) {
                // Differentiate recency & boundary decay among anchors so newer
                // topic cues outrank pre-boundary distractors while keeping
                // coexisting topics active above kTopicCosGate.
                const float anchorDecay =
                    std::pow(0.88F, static_cast<float>(n - 1 - i)) *
                    std::clamp(ww.weight, 0.25F, 1.0F);
                anchorBuf[anchorBufCount++] = {&it->second, vecWeight,
                                               anchorDecay, effIdf, srcUnigram};
            }
        }
        if (totalW <= 1e-4F) {
            return;
        }
        float sq = 0.0F;
        for (float v : activeCtxVec) sq += v * v;
        if (sq <= 1e-6F) {
            return;
        }
        const float inv = 1.0F / std::sqrt(sq);
        for (float &v : activeCtxVec) v *= inv;
        packDynamicInt8(activeCtxVec, activeCtxVecQ, activeCtxInvNorm);
        activeCtxValid = (activeCtxInvNorm > 0.0F);

        if (shortW > 1e-4F) {
            float ssq = 0.0F;
            for (float v : shortVec) ssq += v * v;
            if (ssq > 1e-6F) {
                const float sinv = 1.0F / std::sqrt(ssq);
                for (float &v : shortVec) v *= sinv;
                packDynamicInt8(shortVec, shortCtxVecQ, shortCtxInvNorm);
                shortCtxValid = (shortCtxInvNorm > 0.0F);
            }
        }

        // Select up to kMaxAnchors (4) highest-salience anchors for Max-Sim,
        // applying IDF anti-hub damping so ubiquitous cross-domain hubs cannot
        // override rare specific anchors in the same window.
        if (anchorBufCount > 0) {
            for (size_t a = 0; a < anchorBufCount; ++a) {
                const float idfRatio =
                    maxWindowIdf > 1e-4F
                        ? std::clamp(anchorBuf[a].idf / maxWindowIdf, 0.35F,
                                     1.0F)
                        : 1.0F;
                float hubDamp = 1.0F;
                if (minWindowUnigram < 1e8F &&
                    anchorBuf[a].unigram >= 1.8F * minWindowUnigram) {
                    hubDamp = std::clamp(
                        std::sqrt(minWindowUnigram / anchorBuf[a].unigram),
                        0.30F, 1.0F);
                }
                anchorBuf[a].weight *= idfRatio * hubDamp;
            }
            std::sort(anchorBuf.begin(), anchorBuf.begin() + anchorBufCount,
                      [](const AnchorCand &a, const AnchorCand &b) {
                          return (a.score * a.weight) > (b.score * b.weight);
                      });
            topAnchorCount = std::min(anchorBufCount, kMaxAnchors);
            for (size_t a = 0; a < topAnchorCount; ++a) {
                topAnchors[a] = anchorBuf[a].node;
                topAnchorWeights[a] = anchorBuf[a].weight;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Motor Twin Helpers (4-Grip + Kalman Session Drift + Co-Articulation)
    // -------------------------------------------------------------------------
    MotorGrip currentGrip(bool isLandscape) const {
        if (isLandscape) {
            return MotorGrip::Landscape;
        }
        size_t best = 0;
        for (size_t i = 1; i < 3; ++i) {
            if (portraitGripBelief[i] > portraitGripBelief[best]) {
                best = i;
            }
        }
        return static_cast<MotorGrip>(best);
    }

    void kalmanPredict(uint64_t now) {
        if (lastTapSec == 0 || now <= lastTapSec) {
            lastTapSec = now;
            return;
        }
        const float dtSec =
            static_cast<float>(std::min<uint64_t>(now - lastTapSec, 600ULL));
        const float decay = std::exp(-dtSec / 120.0F);
        driftX *= decay;
        driftY *= decay;
        driftVarX = std::min(0.18F, driftVarX + 0.0030F * dtSec);
        driftVarY = std::min(0.18F, driftVarY + 0.0030F * dtSec);
        lastTapSec = now;
    }

    float gripKeyNll(size_t gripIdx, char ch, char prevCh, float nx,
                     float ny, float dtMs = 0.0F) const {
        auto pos = canonicalQwertyPos(ch);
        if (!pos) {
            return 100.0F;
        }
        const size_t ci = static_cast<size_t>(toLowerAscii(ch) - 'a');
        const auto &slot = grips[gripIdx];
        const auto &g = slot.keys[ci];
        // Shrink low-sample portrait grips smoothly toward TwoThumb base slot
        // (index 0), never shrinking Landscape (index 3) toward Portrait.
        float meanDx = g.meanDx;
        float meanDy = g.meanDy;
        float inv00 = g.inv00;
        float inv01 = g.inv01;
        float inv11 = g.inv11;
        float logDet = g.logDetTerm;
        if (gripIdx != 0 &&
            gripIdx != static_cast<size_t>(MotorGrip::Landscape) &&
            grips[0].hasLearned) {
            const auto &bg = grips[0].keys[ci];
            if (bg.samples > 0.0F) {
                const float w = g.samples / (g.samples + 5.0F);
                meanDx = w * meanDx + (1.0F - w) * bg.meanDx;
                meanDy = w * meanDy + (1.0F - w) * bg.meanDy;
                inv00 = w * inv00 + (1.0F - w) * bg.inv00;
                inv01 = w * inv01 + (1.0F - w) * bg.inv01;
                inv11 = w * inv11 + (1.0F - w) * bg.inv11;
                logDet = w * logDet + (1.0F - w) * bg.logDetTerm;
            }
        }
        // Velocity-Aware Motor Modulation: fast thumb bursts widen variance &
        // amplify co-articulation undershoot; deliberate slow taps tighten
        // precision & damp co-articulation carry-over.
        float precScale = 1.0F;
        float coartScale = 1.0F;
        if (dtSamples >= 10.0F && dtMs >= 25.0F && dtMs <= 800.0F) {
            const float speedRatio =
                std::clamp(dtMs / std::max(60.0F, intraDtMean), 0.35F, 2.20F);
            if (speedRatio < 0.85F) {
                const float fastness = 0.85F - speedRatio;
                precScale = 1.0F / (1.0F + 0.55F * fastness);
                coartScale = 1.0F + 0.70F * fastness;
            } else if (speedRatio > 1.35F) {
                const float slowness = speedRatio - 1.35F;
                precScale = 1.0F / std::max(0.80F, 1.0F - 0.22F * slowness);
                coartScale = std::max(0.30F, 1.0F - 0.80F * slowness);
            }
        }
        float coartX = 0.0F;
        float coartY = 0.0F;
        if (isLowerAscii(prevCh) && slot.coartSamples >= 8.0F) {
            if (auto pp = canonicalQwertyPos(prevCh)) {
                coartX = slot.alphaX * coartScale *
                         std::clamp(pp->x - pos->x, -3.0F, 3.0F);
                coartY = slot.alphaY * coartScale *
                         std::clamp(pp->y - pos->y, -2.0F, 2.0F);
            }
        }
        const bool isLandGrip =
            (gripIdx == static_cast<size_t>(MotorGrip::Landscape));
        const bool applyDrift =
            (!hasSeenLandscape || lastLandscape == isLandGrip);
        const float cx =
            pos->x + meanDx + (applyDrift ? driftX : 0.0F) + coartX;
        const float cy =
            pos->y + meanDy + (applyDrift ? driftY : 0.0F) + coartY;
        const float dx = nx - cx;
        const float dy = ny - cy;
        return (dx * dx * inv00 + 2.0F * dx * dy * inv01 + dy * dy * inv11) *
                   precScale +
               logDet;
    }

    void observeIntraSyllableCadence(
        const std::vector<AlignedSyl> &aligned,
        const std::vector<std::string_view> &targetSyls,
        std::span<const PinyinTapHint> tapHints) {
        for (size_t s = 0; s < aligned.size() && s < targetSyls.size(); ++s) {
            const auto &al = aligned[s];
            const auto tgt = targetSyls[s];
            if (al.rawSyl == tgt && al.end > al.start + 1 &&
                al.end <= tapHints.size()) {
                for (size_t p = al.start + 1; p < al.end; ++p) {
                    const float dt = tapHints[p].dtMs;
                    if (dt >= 25.0F && dt <= 420.0F) {
                        const float eta =
                            1.0F / (std::min(dtSamples, 80.0F) + 10.0F);
                        const float d = dt - intraDtMean;
                        intraDtMean += eta * d;
                        intraDtVar = std::clamp(
                            intraDtVar * (1.0F - eta) + d * d * eta, 225.0F,
                            16000.0F);
                        dtSamples = std::min(200.0F, dtSamples + 1.0F);
                    }
                }
            }
        }
    }

    float motorKeyNllAt(bool isLandscape, char ch, char prevCh, float nx,
                        float ny, float dtMs = 0.0F) const {
        const char lowerPrev = toLowerAscii(prevCh);
        if (isLandscape) {
            return gripKeyNll(static_cast<size_t>(MotorGrip::Landscape), ch,
                              lowerPrev, nx, ny, dtMs);
        }
        // True Bayesian mixture: -log(sum_g b_g * exp(-NLL_g))
        std::array<float, 3> gNlls{};
        float minG = 1e9F;
        for (size_t g = 0; g < 3; ++g) {
            gNlls[g] = gripKeyNll(g, ch, lowerPrev, nx, ny, dtMs);
            if (gNlls[g] < minG) {
                minG = gNlls[g];
            }
        }
        float mixProb = 0.0F;
        for (size_t g = 0; g < 3; ++g) {
            mixProb += portraitGripBelief[g] * std::exp(-(gNlls[g] - minG));
        }
        return minG - std::log(std::max(1e-6F, mixProb));
    }

    float trustBlendedMotorKeyNll(bool isLandscape, char ch, char prevCh,
                                  float nx, float ny,
                                  float dtMs = 0.0F) const {
        const float motorW = std::clamp(channels[3].trust, 0.0F, 1.0F);
        const float mNll = motorKeyNllAt(isLandscape, ch, prevCh, nx, ny, dtMs);
        if (motorW >= 0.999F) {
            return mNll;
        }
        const float pNll = staticPriorKeyNll(ch, nx, ny);
        return motorW * mNll + (1.0F - motorW) * pNll;
    }

    static float staticPriorKeyNll(char ch, float nx, float ny) {
        auto pos = canonicalQwertyPos(ch);
        if (!pos) {
            return 100.0F;
        }
        const float dx = nx - pos->x;
        const float dy = ny - pos->y;
        return 0.5F * (dx * dx / kPriorVarX + dy * dy / kPriorVarY);
    }

    void observeAlignedTapsInternal(std::span<const AlignedTap> taps,
                                    bool isLandscape, uint64_t now,
                                    bool recordUndoSnap,
                                    bool evalCounterfactual) {
        if (taps.empty()) {
            return;
        }
        if (hasSeenLandscape && lastLandscape != isLandscape) {
            resetKalmanDrift(0.0F);
        }
        lastLandscape = isLandscape;
        hasSeenLandscape = true;
        kalmanPredict(now);

        // 0) Counterfactual Kalman/Motor evaluation BEFORE mutating motor state.
        if (evalCounterfactual && channels[3].enabled) {
            const size_t preGripIdx =
                static_cast<size_t>(currentGrip(isLandscape));
            const bool hasLearned =
                std::abs(driftX) >= 0.04F || std::abs(driftY) >= 0.04F ||
                grips[preGripIdx].hasLearned ||
                (!isLandscape && grips[0].hasLearned);
            if (hasLearned) {
                float netGain = 0.0F;
                bool anyEvalTap = false;
                for (const auto &t : taps) {
                    if (t.isSwap || !t.hint.hasNormPos ||
                        !isLowerAscii(t.trueKey)) {
                        continue;
                    }
                    auto cPos = canonicalQwertyPos(t.trueKey);
                    if (!cPos) continue;
                    const float obsDx = t.hint.normX - cPos->x;
                    const float obsDy = t.hint.normY - cPos->y;
                    const char topTyped =
                        t.hint.candidateCount > 0
                            ? toLowerAscii(t.hint.candidates[0].ch)
                            : t.trueKey;
                    const bool informative =
                        (topTyped != t.trueKey) || std::abs(obsDx) > 0.28F ||
                        std::abs(obsDy) > 0.28F;
                    if (!informative || std::abs(obsDx) > 0.98F ||
                        std::abs(obsDy) > 0.90F) {
                        continue;
                    }
                    const float mTrue = motorKeyNllAt(
                        isLandscape, t.trueKey, t.prevKey, t.hint.normX,
                        t.hint.normY, t.hint.dtMs);
                    const float pTrue = staticPriorKeyNll(
                        t.trueKey, t.hint.normX, t.hint.normY);
                    float mBestOther = 1e9F;
                    float pBestOther = 1e9F;
                    for (char c = 'a'; c <= 'z'; ++c) {
                        if (c == t.trueKey) continue;
                        auto op = canonicalQwertyPos(c);
                        if (!op || std::abs(t.hint.normX - op->x) > 1.55F ||
                            std::abs(t.hint.normY - op->y) > 1.35F) {
                            continue;
                        }
                        mBestOther = std::min(
                            mBestOther,
                            motorKeyNllAt(isLandscape, c, t.prevKey,
                                          t.hint.normX, t.hint.normY,
                                          t.hint.dtMs));
                        pBestOther = std::min(
                            pBestOther,
                            staticPriorKeyNll(c, t.hint.normX, t.hint.normY));
                    }
                    if (mBestOther < 1e8F && pBestOther < 1e8F) {
                        // Compare bounded classification probability (and
                        // mean-accuracy) rather than raw precision-inflated NLL
                        // margins so variance shrinkage alone cannot fake wins.
                        const float mMargin = std::clamp(mBestOther - mTrue, -6.0F, 6.0F);
                        const float pMargin = std::clamp(pBestOther - pTrue, -6.0F, 6.0F);
                        const float pMotor = 1.0F / (1.0F + std::exp(-mMargin));
                        const float pPrior = 1.0F / (1.0F + std::exp(-pMargin));
                        netGain += (pMotor - pPrior);
                        anyEvalTap = true;
                    }
                }
                if (anyEvalTap) {
                    if (netGain > 0.045F) {
                        channels[3].trials++;
                        channels[3].wins++;
                        applyAdaptiveTrustUpdate(channels[3], 0.85F);
                        if (recordUndoSnap) {
                            lastUndo.kalmanHelped = true;
                        }
                    } else if (netGain < -0.055F) {
                        channels[3].trials++;
                        channels[3].hurts++;
                        applyAdaptiveTrustUpdate(channels[3], -1.10F);
                    }
                }
            }
        }

        // 1) Update portrait grip belief from cross-hemisphere rollover &
        //    hemisphere-contrasted edge reach (immune to uniform global drift).
        if (!isLandscape) {
            float leftSum = 0.0F, rightSum = 0.0F;
            int leftCnt = 0, rightCnt = 0;
            for (const auto &t : taps) {
                if (t.isSwap || !t.hint.hasNormPos || !isLowerAscii(t.trueKey)) {
                    continue;
                }
                if (auto p = canonicalQwertyPos(t.trueKey)) {
                    const float obsDx = t.hint.normX - p->x;
                    if (std::abs(obsDx) <= 0.98F) {
                        if (p->x < 4.5F) {
                            leftSum += obsDx;
                            ++leftCnt;
                        } else {
                            rightSum += obsDx;
                            ++rightCnt;
                        }
                    }
                }
            }
            const float rightRefDx =
                rightCnt > 0 ? (rightSum / static_cast<float>(rightCnt))
                             : driftX;
            const float leftRefDx =
                leftCnt > 0 ? (leftSum / static_cast<float>(leftCnt)) : driftX;

            float lTwo = 1.0F;
            float lRight = 1.0F;
            float lLeft = 1.0F;
            for (size_t i = 0; i < taps.size(); ++i) {
                const auto &t = taps[i];
                const auto &h = t.hint;
                auto curPos = canonicalQwertyPos(t.trueKey);
                if (!curPos) continue;
                if (i > 0 && isLowerAscii(t.prevKey)) {
                    if (auto prevPos = canonicalQwertyPos(t.prevKey)) {
                        const bool crossHemi =
                            (prevPos->x < 4.5F) != (curPos->x < 4.5F);
                        if (crossHemi) {
                            if (h.overlapWithPrev ||
                                (h.dtMs > 0.0F && h.dtMs < 105.0F)) {
                                lTwo *= 1.55F;
                                lRight *= 0.80F;
                                lLeft *= 0.80F;
                            } else if (!h.overlapWithPrev && h.dtMs > 200.0F &&
                                       h.dtMs < 700.0F) {
                                lTwo *= 0.78F;
                                lRight *= 1.12F;
                                lLeft *= 1.12F;
                            }
                        }
                    }
                }
                if (!t.isSwap && h.hasNormPos) {
                    const float obsDx = h.normX - curPos->x;
                    // Only clean, near-key intentional taps indicate one-handed
                    // reach deficit; large cross-key substitution typos (>0.45)
                    // reflect a single-key slip, not a grip change.
                    const char topPressed =
                        h.candidateCount > 0 ? toLowerAscii(h.candidates[0].ch)
                                             : t.trueKey;
                    const bool isCleanReachTap =
                        (topPressed == t.trueKey) && std::abs(obsDx) <= 0.45F;
                    if (!isCleanReachTap) {
                        continue;
                    }
                    // Far-right keys pulled left relative to left hemisphere -> LeftOneHand
                    if (curPos->x >= 6.5F) {
                        const float diffFromLeft = obsDx - leftRefDx;
                        if (obsDx < -0.10F && diffFromLeft < -0.08F) {
                            lLeft *= 1.38F;
                            lRight *= 0.88F;
                        } else if (obsDx > 0.12F && diffFromLeft > 0.08F) {
                            lLeft *= 0.85F;
                        }
                    }
                    // Far-left keys pulled right relative to right hemisphere -> RightOneHand
                    if (curPos->x <= 2.5F) {
                        const float diffFromRight = obsDx - rightRefDx;
                        if (obsDx > 0.10F && diffFromRight > 0.08F) {
                            lRight *= 1.38F;
                            lLeft *= 0.88F;
                        } else if (obsDx < -0.12F && diffFromRight < -0.08F) {
                            lRight *= 0.85F;
                        }
                    }
                }
            }
            portraitGripBelief[0] =
                std::clamp(portraitGripBelief[0] * lTwo, 0.04F, 10.0F);
            portraitGripBelief[1] =
                std::clamp(portraitGripBelief[1] * lRight, 0.04F, 10.0F);
            portraitGripBelief[2] =
                std::clamp(portraitGripBelief[2] * lLeft, 0.04F, 10.0F);
            const float gsum = portraitGripBelief[0] + portraitGripBelief[1] +
                               portraitGripBelief[2];
            for (float &b : portraitGripBelief) {
                b = std::clamp(b / gsum, 0.04F, 0.92F);
            }
            const float gsum2 = portraitGripBelief[0] + portraitGripBelief[1] +
                                portraitGripBelief[2];
            for (float &b : portraitGripBelief) b /= gsum2;

            const MotorGrip nextGrip = currentGrip(false);
            if (nextGrip != prevPortraitGrip) {
                resetKalmanDrift(0.25F);
                prevPortraitGrip = nextGrip;
            }
        }

        // 2) Update Kalman Session Drift + Co-articulation + Permanent Grip Gaussians
        const size_t gripIdx = static_cast<size_t>(currentGrip(isLandscape));
        auto &slot = grips[gripIdx];
        if (recordUndoSnap && !lastUndo.hasGripSnap) {
            lastUndo.hasGripSnap = true;
            lastUndo.gripSnapIdx = gripIdx;
            lastUndo.gripSnap = slot;
        }
        constexpr float kObsVar = 0.14F;

        for (const auto &t : taps) {
            const char trueCh = toLowerAscii(t.trueKey);
            if (!isLowerAscii(trueCh) || !t.hint.hasNormPos) {
                continue;
            }
            auto cPos = canonicalQwertyPos(trueCh);
            if (!cPos) continue;
            const float rawObsDx = t.hint.normX - cPos->x;
            const float rawObsDy = t.hint.normY - cPos->y;
            const float maxAllowedDx = t.isSwap ? 0.65F : 0.98F;
            const float maxAllowedDy = t.isSwap ? 0.65F : 0.90F;
            if (std::abs(rawObsDx) > maxAllowedDx ||
                std::abs(rawObsDy) > maxAllowedDy) {
                continue;
            }

            const size_t ci = static_cast<size_t>(trueCh - 'a');
            auto &g = slot.keys[ci];

            float vx = 0.0F;
            float vy = 0.0F;
            if (!t.isSwap && isLowerAscii(t.prevKey)) {
                if (auto pp = canonicalQwertyPos(t.prevKey)) {
                    vx = std::clamp(pp->x - cPos->x, -3.0F, 3.0F);
                    vy = std::clamp(pp->y - cPos->y, -2.0F, 2.0F);
                }
            }
            const float coartX =
                (!t.isSwap && slot.coartSamples >= 8.0F) ? slot.alphaX * vx
                                                         : 0.0F;
            const float coartY =
                (!t.isSwap && slot.coartSamples >= 8.0F) ? slot.alphaY * vy
                                                         : 0.0F;

            if (!t.isSwap) {
                // Kalman update on global instantaneous session drift
                const float innovX = (rawObsDx - g.meanDx - coartX) - driftX;
                const float innovY = (rawObsDy - g.meanDy - coartY) - driftY;
                const float kx = driftVarX / (driftVarX + kObsVar);
                const float ky = driftVarY / (driftVarY + kObsVar);
                driftX = std::clamp(driftX + kx * innovX, -kMaxSessionDrift,
                                    kMaxSessionDrift);
                driftY = std::clamp(driftY + ky * innovY, -kMaxSessionDrift,
                                    kMaxSessionDrift);
                driftVarX = std::max(0.008F, (1.0F - kx) * driftVarX);
                driftVarY = std::max(0.008F, (1.0F - ky) * driftVarY);

                // Co-articulation RLS update (only when moving >= 1 key)
                bool updatedCoart = false;
                if (std::abs(vx) >= 1.0F) {
                    const float res =
                        (rawObsDx - g.meanDx - driftX) - slot.alphaX * vx;
                    const float lr =
                        0.065F / (1.0F + 0.012F * slot.coartSamples);
                    slot.alphaX = std::clamp(
                        slot.alphaX + lr * res * vx / (1.0F + vx * vx),
                        -kMaxCoartCoeff, kMaxCoartCoeff);
                    updatedCoart = true;
                }
                if (std::abs(vy) >= 0.8F) {
                    const float res =
                        (rawObsDy - g.meanDy - driftY) - slot.alphaY * vy;
                    const float lr =
                        0.065F / (1.0F + 0.012F * slot.coartSamples);
                    slot.alphaY = std::clamp(
                        slot.alphaY + lr * res * vy / (1.0F + vy * vy),
                        -kMaxCoartCoeff, kMaxCoartCoeff);
                    updatedCoart = true;
                }
                if (updatedCoart) {
                    slot.coartSamples =
                        std::min(400.0F, slot.coartSamples + 1.0F);
                }
            }

            // Permanent Gaussian update: damp heavily when large transient
            // session drift is active or on a swapped pair, while adapting
            // responsively during normal upright typing.
            const float driftMag = std::hypot(driftX, driftY);
            float permScale = driftMag > 0.22F ? 0.20F : 1.00F;
            if (t.isSwap) {
                permScale *= 0.45F;
            }
            const float driftSub = driftMag > 0.22F ? 0.85F : 0.65F;
            const float cleanDx = rawObsDx - driftX * driftSub - coartX;
            const float cleanDy = rawObsDy - driftY * driftSub - coartY;
            const float eta =
                permScale / (std::min(g.samples, 36.0F) + 4.0F);
            const float pDx = g.meanDx;
            const float pDy = g.meanDy;
            g.meanDx = std::clamp(pDx + eta * (cleanDx - pDx),
                                  -kMaxPermMeanShift, kMaxPermMeanShift);
            g.meanDy = std::clamp(pDy + eta * (cleanDy - pDy),
                                  -kMaxPermMeanShift, kMaxPermMeanShift);
            const float ex0 = cleanDx - pDx;
            const float ey0 = cleanDy - pDy;
            const float ex1 = cleanDx - g.meanDx;
            const float ey1 = cleanDy - g.meanDy;
            g.varX = std::clamp(g.varX * (1.0F - eta) + (ex0 * ex1) * eta,
                                kMinVar, kMaxVar);
            g.varY = std::clamp(g.varY * (1.0F - eta) + (ey0 * ey1) * eta,
                                kMinVar, kMaxVar);
            g.covXY = g.covXY * (1.0F - eta) +
                      0.5F * (ex0 * ey1 + ey0 * ex1) * eta;
            g.refresh();
            g.samples = std::min(100.0F, g.samples + permScale);
            slot.hasLearned = true;
        }
        ++revision;
        ++motorRevision;
    }

    // -------------------------------------------------------------------------
    // EM-Attributed Asymmetric Soft Phonology
    // -------------------------------------------------------------------------
    bool isPhonologyRuleActive(size_t ri) const {
        const auto &st = phonology[ri];
        if (st.blocked || st.errors < 2.5F) {
            return false;
        }
        if (st.distinctWords < 2 && st.errors < 4.0F) {
            return false;
        }
        const float opp = std::max(st.opportunities, st.errors);
        const float rate = (st.errors + 0.5F) / (opp + 5.5F);
        return rate >= 0.14F;
    }

    bool hasActiveSoftPhonologyMatch(
        const std::vector<AlignedSyl> &aligned,
        const std::vector<std::string_view> &targetSyls) const {
        for (size_t s = 0; s < aligned.size() && s < targetSyls.size(); ++s) {
            const auto [rInit, rFin] = parseExactSyllable(aligned[s].rawSyl);
            const auto [tInit, tFin] = parseExactSyllable(targetSyls[s]);
            if (rInit == PinyinInitial::Invalid ||
                tInit == PinyinInitial::Invalid) {
                continue;
            }
            if (rInit == tInit && rFin == tFin) {
                continue;
            }
            for (size_t ri = 0; ri < kPhonologyCatalog.size(); ++ri) {
                PinyinInitial candInit = PinyinInitial::Invalid;
                PinyinFinal candFin = PinyinFinal::Invalid;
                if (applyPhonologyRule(kPhonologyCatalog[ri], rInit, rFin,
                                       candInit, candFin) &&
                    candInit == tInit && candFin == tFin &&
                    isPhonologyRuleActive(ri)) {
                    return true;
                }
            }
        }
        return false;
    }

    void snapshotPhonologyForUndo(size_t ri, bool recordUndoSnap) {
        if (!recordUndoSnap) {
            return;
        }
        for (const auto &[savedIdx, _] : lastUndo.prevPhonology) {
            if (savedIdx == ri) {
                return;
            }
        }
        lastUndo.prevPhonology.emplace_back(ri, phonology[ri]);
    }

    static void decayPhonologyIfNewDay(PhonologyStat &st, int day) {
        if (day > 0 && st.lastDay > 0 && day > st.lastDay) {
            const int dDays = std::min(365, day - st.lastDay);
            const float decay = std::exp(-static_cast<float>(dDays) / 180.0F);
            st.errors *= decay;
            st.opportunities *= decay;
        }
    }

    bool observePhonology(std::string_view word,
                          const std::vector<AlignedSyl> &aligned,
                          const std::vector<std::string_view> &targetSyls,
                          std::span<const PinyinTapHint> tapHints, int day,
                          bool recordUndoSnap = false) {
        bool attributedError = false;
        const uint32_t wHash = fnv1a32(word);
        for (size_t s = 0; s < aligned.size() && s < targetSyls.size(); ++s) {
            const auto rawSyl = aligned[s].rawSyl;
            const auto tgtSyl = targetSyls[s];
            const auto [rInit, rFin] = parseExactSyllable(rawSyl);
            const auto [tInit, tFin] = parseExactSyllable(tgtSyl);
            if (rInit == PinyinInitial::Invalid ||
                tInit == PinyinInitial::Invalid) {
                continue;
            }
            if (rInit == tInit && rFin == tFin) {
                // Exact syllable: ONLY count rules whose transformed target
                // syllable is phonologically valid in Mandarin!
                for (size_t ri = 0; ri < kPhonologyCatalog.size(); ++ri) {
                    PinyinInitial candInit = PinyinInitial::Invalid;
                    PinyinFinal candFin = PinyinFinal::Invalid;
                    if (applyPhonologyRule(kPhonologyCatalog[ri], rInit, rFin,
                                           candInit, candFin)) {
                        snapshotPhonologyForUndo(ri, recordUndoSnap);
                        auto &st = phonology[ri];
                        decayPhonologyIfNewDay(st, day);
                        st.opportunities =
                            std::min(5000.0F, st.opportunities + 1.0F);
                        if (day > 0 && st.lastDay < day) {
                            st.lastDay = day;
                        }
                    }
                }
                continue;
            }

            // Syllable mismatch: check single-feature and coupled hu<->f rules.
            for (size_t ri = 0; ri < kPhonologyCatalog.size(); ++ri) {
                PinyinInitial candInit = PinyinInitial::Invalid;
                PinyinFinal candFin = PinyinFinal::Invalid;
                if (!applyPhonologyRule(kPhonologyCatalog[ri], rInit, rFin,
                                        candInit, candFin) ||
                    candInit != tInit || candFin != tFin) {
                    continue;
                }
                // EM Attribution: compare phonology responsibility vs motor slip.
                float rPhon = 0.90F;
                if (tapHints.size() >= aligned[s].end &&
                    aligned[s].end > aligned[s].start) {
                    float maxBorderSlip = 0.0F;
                    float maxGraze = 0.0F;
                    const bool sameLen = (rawSyl.size() == tgtSyl.size());
                    for (size_t p = aligned[s].start; p < aligned[s].end; ++p) {
                        const size_t rel = p - aligned[s].start;
                        // For same-length substitutions, only inspect differing
                        // positions so an off-center vowel does not discount an
                        // initial/final accent error (e.g. n<->l, f<->h).
                        if (sameLen && rel < tgtSyl.size() &&
                            rawSyl[rel] == tgtSyl[rel]) {
                            continue;
                        }
                        const auto &h = tapHints[p];
                        if (h.hasSpatial &&
                            !h.isDeadCenter(rawSyl[rel], 1.10F)) {
                            maxBorderSlip = std::max(maxBorderSlip, 0.70F);
                        }
                        if (h.hasPhysical) {
                            maxGraze = std::max(
                                maxGraze,
                                h.accidentalGrazeScore(rawSyl[rel]));
                        }
                    }
                    // Length-changing phonological pairs (in<->ing, z<->zh, hu<->f)
                    // are rarely mere neighbor-key slips; only damp strongly when
                    // same-length adjacent-key graze clearly explains it.
                    if (sameLen && (maxBorderSlip > 0.5F || maxGraze > 0.55F)) {
                        rPhon = 0.35F;
                    } else if (maxGraze > 0.65F) {
                        rPhon = 0.55F;
                    }
                }
                snapshotPhonologyForUndo(ri, recordUndoSnap);
                auto &st = phonology[ri];
                decayPhonologyIfNewDay(st, day);
                st.errors = std::min(500.0F, st.errors + rPhon);
                st.opportunities =
                    std::min(5000.0F, st.opportunities + 1.0F);
                if (st.lastDay != day) {
                    st.distinctDays = std::min(255, st.distinctDays + 1);
                    st.lastDay = day;
                }
                bool seenWord = false;
                for (uint8_t wi = 0; wi < st.distinctWords; ++wi) {
                    if (st.wordHashes[wi] == wHash) {
                        seenWord = true;
                        break;
                    }
                }
                if (!seenWord && st.distinctWords < st.wordHashes.size()) {
                    st.wordHashes[st.distinctWords++] = wHash;
                }
                attributedError = true;
                ++revision;
                ++motorRevision;
                break;
            }
        }
        return attributedError;
    }

    static void prunePersonaWords(Persona &p, std::string_view keepWord) {
        if (p.wordMass.size() <= kMaxPersonaWords) {
            return;
        }
        // Gently decay historical word mass so LFU slots never ossify.
        float newTotal = 0.0F;
        for (auto it = p.wordMass.begin(); it != p.wordMass.end();) {
            if (it->first != keepWord) {
                it->second *= 0.94F;
            }
            if (it->first != keepWord && it->second < 0.25F) {
                it = p.wordMass.erase(it);
            } else {
                newTotal += it->second;
                ++it;
            }
        }
        p.totalWordMass = newTotal;
        if (p.wordMass.size() > kMaxPersonaWords) {
            auto weak = std::min_element(
                p.wordMass.begin(), p.wordMass.end(),
                [](const auto &a, const auto &b) {
                    return a.second < b.second;
                });
            if (weak != p.wordMass.end() && weak->first != keepWord) {
                p.totalWordMass =
                    std::max(0.0F, p.totalWordMass - weak->second);
                p.wordMass.erase(weak);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Typed-Slot Template Observation
    // -------------------------------------------------------------------------
    static float decayedSlotStrength(const SlotEntry &e, uint64_t now) {
        const float ageDays =
            static_cast<float>(ageSec(now, e.lastSec)) / kDaySec;
        return e.strength * std::exp(-ageDays / 30.0F);
    }

    bool observeSlotTemplate(std::string_view beforeText, std::string_view word,
                             std::string_view pinyin, uint64_t now, int day,
                             uint32_t scopeHash, bool isolated,
                             UndoSnap *undoSnap = nullptr) {
        if (beforeText.empty() || word.empty() || !isSafeToken(word, 10)) {
            return false;
        }
        const std::string pat = normalizeTypedSlotPattern(beforeText);
        if (pat.empty()) {
            return false;
        }
        auto &vec = slotTable[pat];
        for (auto &e : vec) {
            if (e.word == word && e.scope.visibleIn(scopeHash, isolated)) {
                if (undoSnap) {
                    undoSnap->hasSlotSnap = true;
                    undoSnap->slotSnapPat = pat;
                    undoSnap->slotSnapWord = std::string(word);
                    undoSnap->slotSnapWasNew = false;
                    undoSnap->slotSnapPrev = e;
                }
                const float ageDays =
                    static_cast<float>(ageSec(now, e.lastSec)) / kDaySec;
                e.strength = std::min(
                    18.0F, e.strength * std::exp(-ageDays / 30.0F) + 1.0F);
                e.hits = std::min(255, e.hits + 1);
                if (e.lastDay != day) {
                    e.distinctDays = std::min(255, e.distinctDays + 1);
                    e.lastDay = day;
                }
                if (e.pinyin.empty() && !pinyin.empty()) {
                    e.pinyin = std::string(pinyin);
                }
                e.lastSec = now;
                e.scope.mark(scopeHash, isolated);
                return true;
            }
        }
        if (vec.size() >= kMaxSlotPerPattern) {
            auto weak = std::min_element(
                vec.begin(), vec.end(),
                [now](const SlotEntry &a, const SlotEntry &b) {
                    return decayedSlotStrength(a, now) <
                           decayedSlotStrength(b, now);
                });
            vec.erase(weak);
        }
        SlotEntry se;
        se.word = std::string(word);
        se.pinyin = std::string(pinyin);
        se.hits = 1;
        se.distinctDays = 1;
        se.lastDay = day;
        se.lastSec = now;
        se.strength = 1.0F;
        se.scope.mark(scopeHash, isolated);
        vec.push_back(std::move(se));
        if (undoSnap) {
            undoSnap->hasSlotSnap = true;
            undoSnap->slotSnapPat = pat;
            undoSnap->slotSnapWord = std::string(word);
            undoSnap->slotSnapWasNew = true;
        }
        if (slotTable.size() > kMaxSlotPatterns) {
            // Evict weakest pattern using time-decayed strength
            auto victim = slotTable.begin();
            float worst = 1e9F;
            for (auto it = slotTable.begin(); it != slotTable.end(); ++it) {
                float bestS = 0.0F;
                for (const auto &e : it->second) {
                    bestS = std::max(bestS, decayedSlotStrength(e, now));
                }
                if (bestS < worst) {
                    worst = bestS;
                    victim = it;
                }
            }
            if (victim != slotTable.end() && victim->first != pat) {
                slotTable.erase(victim);
            }
        }
        return true;
    }

    // -------------------------------------------------------------------------
    // Shadow Un-gated Scoring (for Counterfactual Evaluation without Deadlock)
    // -------------------------------------------------------------------------
    bool wordVisibleInActiveScope(std::string_view word) const {
        if (memory().words.contains(word)) return true;
        auto it = semNodes.find(word);
        return it != semNodes.end() &&
               it->second.scope.visibleIn(activeAppHash, activeAppIsolated);
    }

    struct TopicParts {
        float graph = 0.0F;
        float embed = 0.0F;
        float combined = 0.0F;
    };

    float scoreNodeEmbedCosine(const SemanticNode &nd) const {
        if (!activeCtxValid || nd.invNorm <= 0.0F) {
            return 0.0F;
        }
        const float cosLong =
            dotCosineInt8(activeCtxVecQ, activeCtxInvNorm, nd.vec, nd.invNorm);
        const float cosShort =
            shortCtxValid ? dotCosineInt8(shortCtxVecQ, shortCtxInvNorm, nd.vec,
                                          nd.invNorm)
                          : 0.0F;
        float bestAnchorCos = 0.0F;
        for (size_t a = 0; a < topAnchorCount; ++a) {
            const SemanticNode *anc = topAnchors[a];
            if (!anc || anc == &nd) continue;
            const float c =
                dotCosineInt8(anc->vec, anc->invNorm, nd.vec, nd.invNorm) *
                topAnchorWeights[a];
            if (c > bestAnchorCos) {
                bestAnchorCos = c;
            }
        }
        return std::max(cosLong,
                        std::max(0.96F * cosShort, 0.92F * bestAnchorCos));
    }

    TopicParts rawScoreTopicBreakdownNode(std::string_view word,
                                          const SemanticNode *ndPtr,
                                          uint64_t refNow = 0) const {
        TopicParts out;
        if (!enabled || !channels[1].enabled || !ndPtr || word.empty() ||
            sessionWindow.empty() || semNodes.empty() ||
            !ndPtr->scope.visibleIn(activeAppHash, activeAppIsolated)) {
            return out;
        }
        const auto &nd = *ndPtr;

        refreshActiveContextVector();
        float directScore = 0.0F, second = 0.0F;
        if (refNow > 0) {
            bool anyLive = false;
            for (const auto &ww : sessionWindow) {
                if (ageSec(refNow, ww.sec) <= kSessionWindowTtlSec) {
                    anyLive = true;
                    break;
                }
            }
            if (!anyLive) {
                return out;
            }
        }
        // Fast O(1) lookup of forward edges from session window (handles
        // asymmetric eviction on hub candidates with zero inner-loop scan).
        uint32_t seenAnchorMask = 0U;
        if (auto ohIt = activeOneHop.find(word); ohIt != activeOneHop.end()) {
            directScore = ohIt->second.first;
            second = ohIt->second.second;
            seenAnchorMask = ohIt->second.anchorMask;
        }
        // Also check nd.directCooc (at most 8 entries) for reverse-only edges
        // when a window hub evicted `word`, skipping anchors already counted.
        const size_t wSz = sessionWindow.size();
        for (const auto &[source, strength] : nd.directCooc) {
            for (size_t i = 0; i < wSz; ++i) {
                if ((seenAnchorMask & (1U << i)) != 0U ||
                    directWeights[i] <= 0.0F || sessionWindow[i].word != source ||
                    source == word) {
                    continue;
                }
                if (refNow > 0 &&
                    ageSec(refNow, sessionWindow[i].sec) > kSessionWindowTtlSec) {
                    continue;
                }
                const float pmi = std::log1p(
                    strength / std::sqrt(std::max(1.0F, nd.unigram) * sourceMass[i]));
                const float support = pmi * directWeights[i];
                seenAnchorMask |= (1U << i);
                second = std::max(second, std::min(directScore, support));
                directScore = std::max(directScore, support);
                break;
            }
        }
        // Only distinct anchors can corroborate a direct edge. The session
        // window deduplicates repeated words on insertion.
        directScore += std::min(0.08F, second * 0.20F);
        float twoHopScore = 0.0F;
        if (auto thIt = activeTwoHop.find(word); thIt != activeTwoHop.end()) {
            twoHopScore = thIt->second;
        }

        float embedScore = 0.0F;
        if (activeCtxValid && nd.invNorm > 0.0F &&
            (nd.updates >= 2 || (nd.updates >= 1 && nd.neighborInit))) {
            const float conf = (nd.updates >= 3)
                                   ? 1.0F
                                   : (nd.updates == 2 ? 0.80F : 0.60F);
            const float effCos = scoreNodeEmbedCosine(nd);
            if (effCos > kTopicCosGate) {
                embedScore = (effCos - kTopicCosGate) * kTopicEmbedGain * conf;
            }
        }

        out.graph = std::max(directScore, twoHopScore);
        out.embed = embedScore;
        out.combined = std::max(out.graph, out.embed) +
                       0.22F * std::min(out.graph, out.embed);
        return out;
    }

    TopicParts rawScoreTopicBreakdown(std::string_view word,
                                      uint64_t refNow = 0) const {
        if (!enabled || !channels[1].enabled || word.empty() ||
            sessionWindow.empty() || semNodes.empty()) {
            return {};
        }
        auto it = semNodes.find(word);
        if (it == semNodes.end()) {
            return {};
        }
        return rawScoreTopicBreakdownNode(word, &it->second, refNow);
    }

    float rawScoreTopicWord(std::string_view word) const {
        return rawScoreTopicBreakdown(word).combined;
    }

    float rawScorePersonaWordNode(std::string_view word,
                                  const HpypEntry *hePtr,
                                  const SemanticNode *semPtr) const {
        if (!enabled || !channels[0].enabled || personas.size() < 2 ||
            word.empty()) {
            return 0.0F;
        }
        const bool semVisible =
            semPtr != nullptr &&
            semPtr->scope.visibleIn(activeAppHash, activeAppIsolated);
        if (hePtr == nullptr && !semVisible) {
            return 0.0F;
        }
        float totalOtherMassAll = 0.0F;
        float totalWordAcrossPersonas = 0.0F;
        std::array<float, kMaxPersonas> wCounts{};
        for (size_t i = 0; i < personas.size(); ++i) {
            totalOtherMassAll += personas[i].totalWordMass;
            auto it = personas[i].wordMass.find(word);
            if (it != personas[i].wordMass.end()) {
                wCounts[i] = it->second;
                totalWordAcrossPersonas += it->second;
            }
        }
        float lexScore = 0.0F;
        if (totalWordAcrossPersonas >= 0.5F) {
            float bmaLift = 0.0F;
            for (size_t i = 0; i < personas.size(); ++i) {
                const float bi = belief[i];
                if (bi < 0.05F || wCounts[i] < 0.5F) {
                    continue;
                }
                const float pz =
                    (wCounts[i] + 0.15F) / (personas[i].totalWordMass + 4.0F);
                const float otherCount =
                    std::max(0.0F, totalWordAcrossPersonas - wCounts[i]);
                const float otherMass = std::max(
                    0.0F, totalOtherMassAll - personas[i].totalWordMass);
                const float pOther = (otherCount + 0.15F) / (otherMass + 4.0F);
                const float logOdds = std::log2(pz / std::max(1e-4F, pOther));
                if (logOdds > 0.25F) {
                    bmaLift += bi * logOdds;
                }
            }
            lexScore = std::clamp(bmaLift * 0.14F, 0.0F, 0.85F);
        }

        // Zero-shot semantic centroid generalization using SIMD int8 dot product.
        float semPersonaScore = 0.0F;
        if (semVisible && (semPtr->updates >= 2 || semPtr->neighborInit) &&
            semPtr->invNorm > 0.0F) {
            float activeCos = 0.0F;
            float activeB = 0.0F;
            float bestOtherCos = -1.0F;
            size_t validCent = 0;
            for (size_t i = 0; i < personas.size(); ++i) {
                if (personas[i].centroidMass < 3.0F ||
                    personas[i].centroidInvNorm <= 0.0F) {
                    continue;
                }
                const float dot = dotCosineInt8(
                    semPtr->vec, semPtr->invNorm, personas[i].centroidQ,
                    personas[i].centroidInvNorm);
                ++validCent;
                activeCos += belief[i] * dot;
                activeB += belief[i];
                if (belief[i] < 0.35F) {
                    bestOtherCos = std::max(bestOtherCos, dot);
                }
            }
            if (validCent >= 2 && activeB > 0.30F) {
                activeCos /= activeB;
                const float margin =
                    bestOtherCos > -0.99F ? (activeCos - bestOtherCos) : 0.0F;
                if (activeCos > kPersonaCentGate &&
                    margin > kPersonaCentMargin) {
                    semPersonaScore = std::clamp(
                        (activeCos - kPersonaCentGate) * 0.45F +
                            (margin - kPersonaCentMargin) * 0.55F,
                        0.0F, 0.45F);
                }
            }
        }
        return std::clamp(std::max(lexScore, semPersonaScore) +
                              0.15F * std::min(lexScore, semPersonaScore),
                          0.0F, 0.85F);
    }

    float rawScorePersonaWord(std::string_view word) const {
        if (!enabled || !channels[0].enabled || personas.size() < 2 ||
            word.empty()) {
            return 0.0F;
        }
        const auto &m = memory().words;
        auto hit = m.find(word);
        auto sit = semNodes.find(word);
        return rawScorePersonaWordNode(
            word, hit != m.end() ? &hit->second : nullptr,
            sit != semNodes.end() ? &sit->second : nullptr);
    }

    // -------------------------------------------------------------------------
    // Counterfactual Meta-Controller Update (Adaptive Exponential Hedge)
    // -------------------------------------------------------------------------
    void updateCounterfactualTrust(std::string_view chosen,
                                   std::string_view skippedTop,
                                   float hesitationResidual,
                                   float chosenPersona, float skippedPersona,
                                   float chosenTopic, float skippedTopic) {
        if (skippedTop.empty() || skippedTop == chosen) {
            return;
        }
        const float hMult =
            1.0F + 0.35F * std::clamp(hesitationResidual, 0.0F, 1.8F);
        auto updateCh = [&](int idx, float sChosen, float sSkipped) {
            auto &ch = channels[static_cast<size_t>(idx)];
            if (sChosen <= 0.02F && sSkipped <= 0.02F) {
                return;
            }
            ch.trials++;
            const float diff = sChosen - sSkipped;
            if (diff > 0.05F) {
                ch.wins++;
                applyAdaptiveTrustUpdate(ch, 1.15F * hMult);
            } else if (diff < -0.05F) {
                ch.hurts++;
                applyAdaptiveTrustUpdate(ch, -1.45F * hMult);
            }
        };
        updateCh(0, chosenPersona, skippedPersona);
        updateCh(1, chosenTopic, skippedTopic);
    }

    // -------------------------------------------------------------------------
    // Bounded Online Pairwise Rerank Weight Learner (Margin-Aware EG + L2)
    // -------------------------------------------------------------------------
    void updatePairwiseRerankWeights(
        bool isPredict, int displayedRank, bool hasCompetitor,
        const std::array<float, kRerankChannels> &chosenFeat,
        const std::array<float, kRerankChannels> &compFeat,
        float hesitationResidual) {
        if (!hasCompetitor) {
            return;
        }
        auto &w = rerankWeights[isPredict ? 1U : 0U];
        std::array<float, kRerankChannels> delta{};
        float weightedMargin = 0.0F;
        bool anySignal = false;
        // Scale features to match actual scoring contributions so unclamped
        // Pref/Sequence cannot saturate sigmoid and starve Twin channels.
        auto compressFeat = [isPredict](size_t k, float v) -> float {
            v = std::max(0.0F, v);
            if (k == static_cast<size_t>(PinyinUserTwin::RerankChannel::Hpyp)) {
                return v * 0.65F;
            }
            if (k == static_cast<size_t>(PinyinUserTwin::RerankChannel::Pref)) {
                return 1.80F * std::tanh(v / 1.80F);
            }
            if (k == static_cast<size_t>(PinyinUserTwin::RerankChannel::Sequence)) {
                return 1.60F * std::tanh(v / 1.60F);
            }
            if (k == static_cast<size_t>(PinyinUserTwin::RerankChannel::Ephemeral)) {
                return std::min(isPredict ? 0.65F : 1.20F, v);
            }
            return std::min(1.0F, v);
        };
        for (size_t k = 0; k < kRerankChannels; ++k) {
            delta[k] =
                compressFeat(k, chosenFeat[k]) - compressFeat(k, compFeat[k]);
            weightedMargin += w[k] * delta[k];
            if (std::abs(delta[k]) > 0.025F) {
                anySignal = true;
            }
        }
        if (!anySignal) {
            return;
        }
        if (displayedRank > 0) {
            // Explicit non-Top-1 pick: push helpful channels up and misleading
            // channels down proportionally to margin loss sigmoid(gamma - m).
            const float grad =
                1.0F /
                (1.0F + std::exp(std::clamp(weightedMargin - 0.35F, -8.0F, 8.0F)));
            const float hMult =
                1.0F + 0.25F * std::clamp(hesitationResidual, 0.0F, 1.5F);
            for (size_t k = 0; k < kRerankChannels; ++k) {
                if (std::abs(delta[k]) > 0.025F) {
                    const float step = std::clamp(
                        0.14F * grad * hMult *
                            std::clamp(delta[k], -1.25F, 1.25F),
                        -0.14F, 0.14F);
                    w[k] = clampRerankWeight(
                        k, w[k] * std::exp(step) + 0.008F * (1.0F - w[k]));
                } else {
                    w[k] = clampRerankWeight(k, w[k] + 0.002F * (1.0F - w[k]));
                }
            }
        } else if (displayedRank == 0) {
            // Two-sided Rank-0 calibration: reward helpful channels on narrow
            // margins, AND gently penalize channels that actively pushed the
            // wrong runner-up when KenLM rescued Top-1.
            const float grad =
                1.0F /
                (1.0F + std::exp(std::clamp(weightedMargin - 0.25F, -8.0F, 8.0F)));
            for (size_t k = 0; k < kRerankChannels; ++k) {
                if (weightedMargin > 0.02F && weightedMargin < 1.20F &&
                    delta[k] > 0.05F) {
                    const float step = std::clamp(
                        0.04F * grad * std::clamp(delta[k], 0.0F, 1.0F),
                        0.0F, 0.04F);
                    w[k] = clampRerankWeight(
                        k, w[k] * std::exp(step) + 0.003F * (1.0F - w[k]));
                } else if (delta[k] < -0.08F) {
                    const float step = std::clamp(
                        0.03F * std::clamp(delta[k], -1.0F, 0.0F), -0.03F,
                        0.0F);
                    w[k] = clampRerankWeight(
                        k, w[k] * std::exp(step) + 0.003F * (1.0F - w[k]));
                }
            }
        }
    }

    static float scoreHpypEntry(const HpypEntry &he, float memCount,
                                float memTables, uint64_t refNow,
                                bool includeBurst = true) {
        const uint64_t gap = ageSec(refNow, he.lastSec);
        const float ageDays = static_cast<float>(gap) / kDaySec;
        const float longDecay = std::exp(-ageDays / 90.0F);
        const float effCount = he.count * longDecay;
        const float effTables = he.tables * longDecay;
        const float effBurst =
            includeBurst
                ? (he.burst * std::exp(-static_cast<float>(gap) / 600.0F))
                : 0.0F;
        // True discounted Pitman-Yor probability vs uniform backoff baseline G0:
        // avoids algebraic cancellation when G0 was proportional to tables/M.
        const float g0 = 1.0F / std::max(64.0F, memTables + 32.0F);
        const float pyNum =
            std::max(0.0F, effCount - kHpypDiscount * effTables) +
            (kHpypAlpha + kHpypDiscount * std::max(1.0F, memTables)) *
                std::max(g0, (effTables + 0.25F) / (memTables + 32.0F));
        const float pyProb = pyNum / (memCount + kHpypAlpha + 16.0F);
        const float logLift =
            std::max(0.0F, std::log10((pyProb + 1e-4F) / (g0 + 1e-4F))) * 0.10F;
        const float durable = he.distinctDays >= 2
                                  ? std::log1p(effTables) * 0.13F
                                  : std::log1p(effTables) * 0.06F;
        const float burstTerm = std::log1p(effBurst) * 0.12F;
        const float raw = std::max(0.0F, durable + burstTerm + logLift);
        return 0.50F * std::tanh(raw / 0.50F);
    }

    static float scoreCircadianEntry(const HpypEntry &he, uint8_t tb) {
        if (he.distinctDays < 2 || he.timeBandMask == 0) {
            return 0.0F;
        }
        tb &= 7U;
        const uint32_t totalHits = he.totalTimeBandHits();
        if (totalHits >= 2U) {
            const float ratio = static_cast<float>(he.timeBandHits[tb]) /
                                static_cast<float>(totalHits);
            if (ratio < 0.34F) {
                return 0.0F;
            }
            // Continuous concentration bonus in [0.08, 0.22] that never permanently
            // dies just because an old habit word was typed once in another band.
            return std::clamp((ratio - 0.25F) * 0.30F, 0.08F, 0.22F);
        }
        if ((he.timeBandMask & static_cast<uint8_t>(1U << tb)) == 0U) {
            return 0.0F;
        }
        int bits = 0;
        for (uint8_t mask = he.timeBandMask; mask; mask &= (mask - 1U)) {
            ++bits;
        }
        if (bits > 3) {
            return 0.0F;
        }
        return bits == 1 ? 0.22F : (bits == 2 ? 0.17F : 0.12F);
    }
};

// =============================================================================
// Public API Implementation
// =============================================================================
PinyinUserTwin::PinyinUserTwin() : d(std::make_unique<Impl>()) {}
PinyinUserTwin::~PinyinUserTwin() = default;

uint8_t PinyinUserTwin::computeTimeBand(uint64_t epochSec) {
    if (epochSec == 0) {
        epochSec = nowEpochSec();
    }
    const std::time_t tt = static_cast<std::time_t>(epochSec);
    std::tm tmBuf{};
#if defined(_WIN32)
    localtime_s(&tmBuf, &tt);
#else
    localtime_r(&tt, &tmBuf);
#endif
    const bool isWeekend = (tmBuf.tm_wday == 0 || tmBuf.tm_wday == 6);
    const int h = tmBuf.tm_hour;
    uint8_t q = 3; // night 19..04
    if (h >= 5 && h < 9) {
        q = 0; // early morning
    } else if (h >= 9 && h < 13) {
        q = 1; // work morning
    } else if (h >= 13 && h < 19) {
        q = 2; // afternoon
    }
    return static_cast<uint8_t>((isWeekend ? 4U : 0U) + q);
}

void PinyinUserTwin::setEnabled(bool enabled) {
    if (d->enabled != enabled) {
        d->enabled = enabled;
        ++d->revision;
        ++d->motorRevision;
    }
}

bool PinyinUserTwin::enabled() const { return d->enabled; }

bool PinyinUserTwin::setChannelEnabled(std::string_view channel, bool enabled) {
    const int idx = Impl::channelIndex(channel);
    if (idx < 0) {
        return false;
    }
    d->channels[static_cast<size_t>(idx)].enabled = enabled;
    ++d->revision;
    if (idx == 2 || idx == 3) {
        ++d->motorRevision;
    }
    return true;
}

bool PinyinUserTwin::channelEnabled(std::string_view channel) const {
    const int idx = Impl::channelIndex(channel);
    if (idx < 0) {
        return false;
    }
    return d->channels[static_cast<size_t>(idx)].enabled;
}

void PinyinUserTwin::resetTopicContext() {
    d->lastUndo.valid = false;
    d->lastPulseText.clear();
    d->sessionWindow.clear();
    d->activeCtxDirty = true;
}

void PinyinUserTwin::setActiveScope(std::string_view app, bool isolated) {
    const uint32_t newHash = fnv1a32NonZero(app);
    if (d->activeAppHash != newHash || d->activeAppIsolated != isolated) {
        resetTopicContext();
        d->jianpinIndexDirty = true;
        d->activeAppHash = newHash;
        d->activeAppIsolated = isolated;
    }
}

void PinyinUserTwin::onContextPulse(
    const Context &ctx, std::string_view contextText, bool isMessageBoundary,
    std::span<const std::string_view> preSegmentedWords) {
    if (!d->enabled) {
        return;
    }
    const uint64_t now = ctx.now ? ctx.now : nowEpochSec();
    Context eff = ctx;
    eff.now = now;
    if (eff.timeBand >= kTimeBandCount) {
        eff.timeBand = computeTimeBand(now);
    }
    const uint32_t appHash = fnv1a32NonZero(eff.app);
    setActiveScope(eff.app, eff.isolated);
    const bool sameAppAsPulse = eff.app == d->lastPulseApp &&
                                eff.role == d->lastRole &&
                                ageSec(now, d->lastEventSec) <= 120;
    if (!isMessageBoundary && sameAppAsPulse && !contextText.empty() &&
        contextText == d->lastPulseText && preSegmentedWords.empty()) {
        // Identical editor snapshot re-pulsed on cursor/debounce tick:
        // do not re-multiply belief with the same words!
        d->lastEventSec = std::max(d->lastEventSec, now);
        return;
    }

    // Detect backspace / non-growing shrinkage edits (e.g. deleting 1 char at
    // tail) so we do NOT re-process the whole 512B snapshot and collapse belief.
    bool isShrinkOnlyEdit = false;
    std::string_view deltaText = contextText;
    auto backOffToWordBoundary = [&](size_t pos) -> size_t {
        // Back off up to 12 bytes to avoid slicing mid-word on incremental typing
        // (e.g. "回" -> "回滚" or "Ku" -> "Kubernetes").
        const size_t floorPos = pos > 12 ? (pos - 12) : 0;
        size_t p = pos;
        while (p > floorPos) {
            size_t prev = p - 1;
            while (prev > 0 &&
                   (static_cast<unsigned char>(contextText[prev]) & 0xC0) == 0x80) {
                --prev;
            }
            uint32_t cp = 0;
            fcitx::utf8::getNextChar(contextText.data() + prev,
                                     contextText.data() + contextText.size(), &cp);
            const bool isWordChar =
                isHanCp(cp) || (cp >= 'a' && cp <= 'z') ||
                (cp >= 'A' && cp <= 'Z') || (cp >= '0' && cp <= '9') ||
                cp == '_';
            if (!isWordChar) {
                break;
            }
            p = prev;
        }
        return p;
    };
    if (!isMessageBoundary && sameAppAsPulse && !d->lastPulseText.empty() &&
        !contextText.empty()) {
        if (contextText.size() > d->lastPulseText.size() &&
            contextText.starts_with(d->lastPulseText)) {
            deltaText = contextText.substr(
                backOffToWordBoundary(d->lastPulseText.size()));
        } else if (d->lastPulseText.starts_with(contextText)) {
            isShrinkOnlyEdit = true;
            deltaText = {};
        } else {
            // Find longest common prefix and only consume genuinely new tail
            size_t lcp = 0;
            const size_t minLen =
                std::min(contextText.size(), d->lastPulseText.size());
            while (lcp < minLen && contextText[lcp] == d->lastPulseText[lcp]) {
                ++lcp;
            }
            // Back off to UTF-8 codepoint boundary
            while (lcp > 0 &&
                   (static_cast<unsigned char>(contextText[lcp]) & 0xC0) == 0x80) {
                --lcp;
            }
            if (lcp >= contextText.size()) {
                isShrinkOnlyEdit = true;
                deltaText = {};
            } else if (lcp > 0) {
                deltaText = contextText.substr(backOffToWordBoundary(lcp));
            } else if (d->lastPulseText.ends_with(contextText)) {
                isShrinkOnlyEdit = true;
                deltaText = {};
            } else {
                // Sliding-window alignment (e.g. takeLast(160) shifted left as
                // user types in a long editor): find longest suffix of
                // lastPulseText matching a prefix of contextText on UTF-8 bounds.
                size_t bestOverlap = 0;
                const size_t maxOv = std::min(d->lastPulseText.size(), contextText.size());
                for (size_t ov = maxOv; ov >= 12; --ov) {
                    const size_t start = d->lastPulseText.size() - ov;
                    if ((static_cast<unsigned char>(d->lastPulseText[start]) & 0xC0) == 0x80) {
                        continue;
                    }
                    if (contextText.compare(0, ov, d->lastPulseText, start, ov) == 0) {
                        bestOverlap = ov;
                        break;
                    }
                }
                if (bestOverlap >= contextText.size()) {
                    isShrinkOnlyEdit = true;
                    deltaText = {};
                } else if (bestOverlap > 0) {
                    deltaText =
                        contextText.substr(backOffToWordBoundary(bestOverlap));
                }
            }
        }
    }

    d->advanceBelief(eff, isMessageBoundary);
    d->lastPulseApp = eff.app;
    d->lastPulseText = isMessageBoundary ? std::string{} : std::string(contextText);

    if (isShrinkOnlyEdit && preSegmentedWords.empty()) {
        return;
    }

    auto processWord = [&](std::string_view w) {
        if (w.empty() || !isSalientWord(w, 0.0F)) {
            return;
        }
        if (auto sit = d->semNodes.find(w);
            sit != d->semNodes.end() &&
            sit->second.scope.visibleIn(appHash, eff.isolated)) {
            d->pushSessionWord(w, now, 0.85F, appHash, eff.isolated);
        }
        if (!d->personas.empty() && d->wordVisibleInActiveScope(w)) {
            // Softly nudge belief using lexical OR semantic centroid
            // likelihood ONLY (avoiding dummy style features from editor text).
            bool hasSig = false;
            for (const auto &p : d->personas) {
                if (p.wordMass.contains(w)) {
                    hasSig = true;
                    break;
                }
            }
            if (!hasSig && d->personas.size() >= 2) {
                if (auto sit = d->semNodes.find(w);
                    sit != d->semNodes.end() &&
                    (sit->second.updates >= 2 || sit->second.neighborInit) &&
                    sit->second.scope.visibleIn(appHash, eff.isolated)) {
                    size_t validCent = 0;
                    for (const auto &p : d->personas) {
                        if (p.centroidMass >= 3.0F) ++validCent;
                    }
                    hasSig = (validCent >= 2);
                }
            }
            if (hasSig) {
                d->updateBeliefFromWord(w, containsAsciiLetter(w), false,
                                        static_cast<float>(utf8Count(w)),
                                        0.0F, /*lexicalOnly=*/true);
            }
        }
    };

    if (!preSegmentedWords.empty()) {
        const size_t start = preSegmentedWords.size() > 12
                                 ? (preSegmentedWords.size() - 12)
                                 : 0;
        for (size_t i = start; i < preSegmentedWords.size(); ++i) {
            processWord(preSegmentedWords[i]);
        }
    } else if (!deltaText.empty()) {
        auto isKnown = [&](std::string_view cand) -> bool {
            return d->wordVisibleInActiveScope(cand);
        };
        const auto words = extractContextWordsWithVocab(deltaText, isKnown, 10);
        for (const auto &w : words) {
            processWord(w);
        }
    }
}

void PinyinUserTwin::reinforceSlotSelection(const Context &ctx,
                                            std::string_view beforeText,
                                            std::string_view word,
                                            std::string_view pinyin,
                                            bool isExplicitSelection) {
    if (!d->enabled || word.empty() || !isSafeToken(word, 10)) {
        return;
    }
    const uint64_t now = ctx.now ? ctx.now : nowEpochSec();
    const int day =
        ctx.day > 0 ? ctx.day : static_cast<int>(now / kDaySec);
    const uint32_t appHash = fnv1a32NonZero(ctx.app);
    setActiveScope(ctx.app, ctx.isolated);
    if (!beforeText.empty()) {
        const bool slotMatched = d->observeSlotTemplate(
            beforeText, word, pinyin, now, day, appHash, ctx.isolated, nullptr);
        if (slotMatched && isExplicitSelection && d->channels[4].enabled) {
            d->channels[4].trials++;
            d->channels[4].wins++;
            Impl::applyAdaptiveTrustUpdate(d->channels[4], 1.10F);
        }
    }
    if (isSalientWord(word, 0.0F)) {
        auto &nd = d->getOrCreateSemNode(word, now);
        nd.scope.mark(appHash, ctx.isolated);
        nd.unigram += 0.5F;
        nd.lastSec = now;
        d->pushSessionWord(word, now, 0.90F, appHash, ctx.isolated);
    }
    ++d->revision;
}

void PinyinUserTwin::observeCommit(const CommitObservation &obs) {
    if (!d->enabled || obs.word.empty() || !isSafeToken(obs.word, 16)) {
        return;
    }
    const uint64_t now = obs.ctx.now ? obs.ctx.now : nowEpochSec();
    const int day = obs.ctx.day > 0 ? obs.ctx.day
                                    : static_cast<int>(now / kDaySec);
    const uint8_t tb = obs.ctx.timeBand < kTimeBandCount
                           ? obs.ctx.timeBand
                           : computeTimeBand(now);
    Context ctx = obs.ctx;
    ctx.now = now;
    ctx.day = day;
    ctx.timeBand = tb;
    const uint32_t appHash = fnv1a32NonZero(ctx.app);
    setActiveScope(ctx.app, ctx.isolated);

    // 0) Advance sticky belief for elapsed time / app change, and prune stale
    //    immature personas BEFORE taking the undo snapshot so indices match.
    d->advanceBelief(ctx, false);
    d->pruneStaleImmaturePersonas(now);

    // Collect constituent lexical units: for multi-word sentences, feed
    // salient constituent words into Persona/Semantic/word-HPYP so real
    // sentence input builds dense word-level associations instead of 1-hit
    // full sentences!
    std::vector<std::string_view> lexicalUnits;
    if (obs.segmentWords.size() >= 2) {
        lexicalUnits.reserve(obs.segmentWords.size());
        for (const auto sw : obs.segmentWords) {
            if (!sw.empty() && sw != obs.word && isSalientWord(sw, 0.0F)) {
                if (std::find(lexicalUnits.begin(), lexicalUnits.end(), sw) ==
                    lexicalUnits.end()) {
                    lexicalUnits.push_back(sw);
                }
            }
        }
    }

    // Compute pre-update shadow (un-gated) scores for counterfactual evaluation
    // symmetrically (unsegmented word vs unsegmented competitor) so multi-word
    // sentences do not fabricate fake wins against unsegmented competitors.
    const float rawChosenPersona = d->rawScorePersonaWord(obs.word);
    const float rawSkippedPersona =
        obs.skippedTopWord.empty() ? 0.0F
                                   : d->rawScorePersonaWord(obs.skippedTopWord);
    const float rawRunnerUpPersona =
        obs.runnerUpWord.empty() ? 0.0F
                                 : d->rawScorePersonaWord(obs.runnerUpWord);
    const auto rawChosenTopicParts = d->rawScoreTopicBreakdown(obs.word, now);
    const auto rawSkippedTopicParts =
        obs.skippedTopWord.empty()
            ? Impl::TopicParts{}
            : d->rawScoreTopicBreakdown(obs.skippedTopWord, now);
    const auto rawRunnerUpTopicParts =
        obs.runnerUpWord.empty()
            ? Impl::TopicParts{}
            : d->rawScoreTopicBreakdown(obs.runnerUpWord, now);
    const float rawChosenTopic = rawChosenTopicParts.combined;
    const float rawSkippedTopic = rawSkippedTopicParts.combined;
    const float rawRunnerUpTopic = rawRunnerUpTopicParts.combined;
    float appliedChosenPersona = scorePersonaWord(obs.word);
    float appliedChosenTopic = scoreTopicWord(obs.word);
    float chosenHpypFeat = scoreHpypPrior(obs.word, now);
    float chosenCircFeat = scoreCircadianAffinity(obs.word, tb);
    for (const auto sw : lexicalUnits) {
        appliedChosenPersona = std::max(appliedChosenPersona, scorePersonaWord(sw));
        appliedChosenTopic = std::max(appliedChosenTopic, scoreTopicWord(sw));
    }
    const std::string_view compWord =
        (obs.displayedRank > 0 && !obs.skippedTopWord.empty() &&
         obs.skippedTopWord != obs.word)
            ? obs.skippedTopWord
            : ((obs.displayedRank == 0 && !obs.runnerUpWord.empty() &&
                obs.runnerUpWord != obs.word)
                   ? obs.runnerUpWord
                   : std::string_view{});
    const std::array<float, Impl::kRerankChannels> chosenFeat{
        rawChosenPersona,
        rawChosenTopicParts.graph,
        rawChosenTopicParts.embed,
        chosenHpypFeat,
        chosenCircFeat,
        std::max(0.0F, obs.chosenPrefScore),
        std::max(0.0F, obs.chosenSeqScore),
        std::max(0.0F, obs.chosenEphScore),
    };
    const std::array<float, Impl::kRerankChannels> compFeat{
        obs.displayedRank > 0 ? rawSkippedPersona : rawRunnerUpPersona,
        obs.displayedRank > 0 ? rawSkippedTopicParts.graph
                              : rawRunnerUpTopicParts.graph,
        obs.displayedRank > 0 ? rawSkippedTopicParts.embed
                              : rawRunnerUpTopicParts.embed,
        compWord.empty() ? 0.0F : scoreHpypPrior(compWord, now),
        compWord.empty() ? 0.0F : scoreCircadianAffinity(compWord, tb),
        std::max(0.0F, obs.competitorPrefScore),
        std::max(0.0F, obs.competitorSeqScore),
        std::max(0.0F, obs.competitorEphScore),
    };

    // Pre-update shadow typed-slot evaluation (channel 4)
    bool matchedSlotChoice = false;
    bool skippedSlotTop = false;
    if (!obs.beforeText.empty() && d->channels[4].enabled) {
        const std::string pat = normalizeTypedSlotPattern(obs.beforeText);
        if (!pat.empty()) {
            if (auto sit = d->slotTable.find(pat); sit != d->slotTable.end()) {
                std::string_view bestSlotWord;
                float bestSlotStrength = -1.0F;
                for (const auto &e : sit->second) {
                    if (e.hits < 2 ||
                        !e.scope.visibleIn(appHash, ctx.isolated)) {
                        continue;
                    }
                    if (!obs.rawInput.empty() &&
                        !spellsPrefixOrFull(obs.rawInput, e.pinyin)) {
                        continue;
                    }
                    if (e.word == obs.word) {
                        matchedSlotChoice = true;
                    }
                    const float effS = Impl::decayedSlotStrength(e, now);
                    if (effS > bestSlotStrength) {
                        bestSlotStrength = effS;
                        bestSlotWord = e.word;
                    }
                }
                if (!matchedSlotChoice && !bestSlotWord.empty() &&
                    bestSlotWord == obs.skippedTopWord) {
                    skippedSlotTop = true;
                }
            }
        }
    }

    // Save exact undo snapshot BEFORE mutating state
    d->lastUndo = Impl::UndoSnap{};
    d->lastUndo.valid = true;
    d->lastUndo.word = std::string(obs.word);
    for (const auto sw : lexicalUnits) {
        d->lastUndo.extraSegmentWords.emplace_back(sw);
    }
    d->lastUndo.belief = d->belief;
    d->lastUndo.gripBelief = d->portraitGripBelief;
    d->lastUndo.driftX = d->driftX;
    d->lastUndo.driftY = d->driftY;
    d->lastUndo.driftVarX = d->driftVarX;
    d->lastUndo.driftVarY = d->driftVarY;
    d->lastUndo.intraDtMean = d->intraDtMean;
    d->lastUndo.intraDtVar = d->intraDtVar;
    d->lastUndo.dtSamples = d->dtSamples;
    d->lastUndo.personaBoostOnWord =
        (d->channels[0].trust > 0.05F) ? rawChosenPersona : 0.0F;
    d->lastUndo.topicBoostOnWord =
        (d->channels[1].trust > 0.05F) ? rawChosenTopic : 0.0F;
    d->lastUndo.usedSlotWord = matchedSlotChoice;
    d->lastUndo.sessionWindow = d->sessionWindow;
    d->lastUndo.prevNovelBufferWords = d->novelBufferWords;
    d->lastUndo.prevNovelStreak = d->novelStreakInSession;
    d->lastUndo.prevNovelPrevDomIdx = d->novelPrevDomIdx;
    d->lastUndo.prevHadSessionBoundary = d->hadSessionBoundaryForNovel;
    d->lastUndo.prevCorrRegretEma = d->corrRegretEma;
    d->lastUndo.prevRerankWeights = d->rerankWeights;
    d->lastUndo.undoneFeatures = chosenFeat;
    d->lastUndo.undoneIsPredict = obs.isPrediction;
    d->lastUndo.prevChannels = d->channels;
    d->lastUndo.hasChannelSnap = true;

    // Never self-reinforce zero-input prediction picks into HPYP counts/burst,
    // Persona wordMass/commits, Semantic unigram/cooc, Typed-Slots, or
    // counterfactual/rerank weights (including non-top-1 extra gain).
    // Only advance the volatile session window for already-known semantic words
    // while preserving the undo snapshot so immediate undo still applies regret.
    if (obs.isPrediction) {
        if (isSalientWord(obs.word, obs.selfInfo) &&
            d->semNodes.contains(obs.word)) {
            d->pushSessionWord(obs.word, now, 0.45F, appHash, ctx.isolated);
        }
        return;
    }

    if (obs.wasCorrection) {
        const float step = obs.displayedRank > 0 ? -0.05F : -0.02F;
        d->corrRegretEma =
            std::clamp(d->corrRegretEma * 0.90F + step, -0.20F, 0.50F);
    } else {
        d->corrRegretEma *= 0.985F;
    }

    const size_t cpLen = utf8Count(obs.word);
    const bool isMixed = containsAsciiLetter(obs.word);
    const bool isJianpin =
        !obs.isShuangpin && !obs.rawInput.empty() && !obs.targetPinyin.empty() &&
        obs.rawInput.size() <= cpLen && cpLen >= 2;
    const bool wholeSalient =
        lexicalUnits.empty() && isSalientWord(obs.word, obs.selfInfo);
    const std::string_view primarySalientWord =
        !lexicalUnits.empty()
            ? lexicalUnits.front()
            : (wholeSalient ? obs.word : std::string_view{});

    // 1) Hesitation residual relative to active persona baseline
    float hesitationResidual = 0.0F;
    const int preDom = d->dominantPersonaIndex();
    if (obs.chooseLatencyMs >= 40.0F && obs.chooseLatencyMs <= 12000.0F) {
        const float baseLat =
            preDom >= 0 ? d->personas[static_cast<size_t>(preDom)].chooseLatencyMs
                        : 450.0F;
        hesitationResidual =
            std::log(obs.chooseLatencyMs / std::max(120.0F, baseLat));
    }

    // 2) Unbiased Counterfactual meta-controller evaluation:
    //    - Rank > 0: compare chosen vs skippedTopWord (wins OR hurts)
    //    - Rank == 0: credit positive Top-1 lift vs runnerUpWord (or strong
    //      applied support) so accurate channels do not drift downward!
    if (obs.displayedRank > 0 && !obs.skippedTopWord.empty()) {
        d->updateCounterfactualTrust(obs.word, obs.skippedTopWord,
                                     hesitationResidual, rawChosenPersona,
                                     rawSkippedPersona, rawChosenTopic,
                                     rawSkippedTopic);
    } else if (obs.displayedRank == 0) {
        const bool personaHelpedTop1 =
            (!obs.runnerUpWord.empty() && obs.runnerUpWord != obs.word)
                ? ((rawChosenPersona - rawRunnerUpPersona) > 0.08F)
                : (appliedChosenPersona >= 0.20F);
        const bool topicHelpedTop1 =
            (!obs.runnerUpWord.empty() && obs.runnerUpWord != obs.word)
                ? ((rawChosenTopic - rawRunnerUpTopic) > 0.08F)
                : (appliedChosenTopic >= 0.20F);
        if (personaHelpedTop1 && d->channels[0].enabled) {
            d->channels[0].trials++;
            d->channels[0].wins++;
            d->lastUndo.rank0PersonaDelta =
                Impl::applyAdaptiveTrustUpdate(d->channels[0], 0.70F);
            d->lastUndo.rank0PersonaWin = true;
        }
        if (topicHelpedTop1 && d->channels[1].enabled) {
            d->channels[1].trials++;
            d->channels[1].wins++;
            d->lastUndo.rank0TopicDelta =
                Impl::applyAdaptiveTrustUpdate(d->channels[1], 0.70F);
            d->lastUndo.rank0TopicWin = true;
        }
    }
    d->updatePairwiseRerankWeights(obs.isPrediction, obs.displayedRank,
                                   !compWord.empty(), chosenFeat, compFeat,
                                   hesitationResidual);
    if (matchedSlotChoice) {
        d->channels[4].trials++;
        d->channels[4].wins++;
        Impl::applyAdaptiveTrustUpdate(d->channels[4], 1.10F);
    } else if (skippedSlotTop) {
        d->channels[4].trials++;
        d->channels[4].hurts++;
        Impl::applyAdaptiveTrustUpdate(d->channels[4], -1.35F);
    }

    // 3) Update HPYP (Hierarchical Pitman-Yor) Word Memory
    auto &memory = d->memories[d->wordScope()];
    auto recordHpypWord = [&](std::string_view w, std::string_view py) {
        auto [it, inserted] = memory.words.try_emplace(std::string(w));
        auto &he = it->second;
        d->lastUndo.words.emplace_back(it->first,
            inserted ? std::nullopt : std::optional(he));
        const bool isNew = inserted;
        const uint64_t gap = isNew ? kDaySec : ageSec(now, he.lastSec);
        if (!isNew) {
            he.burst *= std::exp(-static_cast<float>(gap) / 600.0F);
        }
        const bool wasDurable = Impl::isDurableHpyp(he);
        const bool hadPinyin = !he.pinyin.empty();
        const float gain = obs.displayedRank > 0 ? 1.25F : 1.0F;
        const float oldCount = he.count;
        he.count = std::min(500.0F, he.count + gain);
        he.burst = std::min(8.0F, he.burst + gain);
        const float actualGain = he.count - oldCount;
        memory.count += actualGain;
        if (isNew || he.lastDay != day || gap >= 1800) {
            const float oldTables = he.tables;
            he.tables = std::min(255.0F, he.tables + 1.0F);
            const float tabGain = he.tables - oldTables;
            memory.tables += tabGain;
        }
        if (he.lastDay != day) {
            he.distinctDays = std::min(255, he.distinctDays + 1);
            he.lastDay = day;
        }
        he.lastSec = now;
        he.recordTimeBandHit(tb);
        if (he.pinyin.empty() && !py.empty()) {
            he.pinyin = std::string(py);
        }
        const bool isDurable = Impl::isDurableHpyp(he);
        if (isDurable && (!wasDurable || (!hadPinyin && !he.pinyin.empty()))) {
            d->jianpinIndexDirty = true;
        }
    };
    recordHpypWord(obs.word, obs.targetPinyin);
    for (const auto sw : lexicalUnits) recordHpypWord(sw, {});
    if (d->wordCount() > kMaxHpypWords) {
        struct Victim { uint32_t scope; std::string word; float strength; };
        std::vector<Victim> order;
        order.reserve(d->wordCount());
        for (const auto &[scope, m] : d->memories) {
            for (const auto &[word, v] : m.words) {
                const float ageD = static_cast<float>(ageSec(now, v.lastSec)) / kDaySec;
                const float decayTau = v.distinctDays >= 2 ? 120.0F : 30.0F;
                order.push_back(
                    {scope, word,
                     (static_cast<float>(std::min(v.distinctDays, 30)) * 2.5F +
                      v.tables * 1.5F + std::log1p(v.count)) *
                         std::exp(-ageD / decayTau)});
            }
        }
        const size_t drop = order.size() - (kMaxHpypWords * 7 / 8);
        std::nth_element(
            order.begin(), order.begin() + static_cast<ptrdiff_t>(drop),
            order.end(),
            [](const auto &a, const auto &b) { return a.strength < b.strength; });
        for (size_t i = 0; i < drop; ++i) {
            const auto &[scope, word, strength] = order[i];
            if (scope == d->wordScope() && word == obs.word) continue;
            auto &m = d->memories.at(scope);
            m.subtract(m.words.at(word));
            m.words.erase(word);
        }
        std::erase_if(d->memories, [](const auto &p) { return p.second.words.empty(); });
        d->jianpinIndexDirty = true;
    }

    // 4) Update Sticky Latent Persona Filter + Soft EM Persona Parameters
    const int spawned = d->maybeSpawnPersona(
        ctx, primarySalientWord, isMixed, obs.avgKeyDtMs,
        static_cast<float>(cpLen));
    d->lastUndo.spawnedPersonaIdx = spawned;
    if (spawned < 0) {
        if (!lexicalUnits.empty()) {
            const float temper =
                lexicalUnits.size() > 1
                    ? (1.0F / std::sqrt(static_cast<float>(lexicalUnits.size())))
                    : 1.0F;
            d->updateBeliefFromWord(lexicalUnits.front(), isMixed, isJianpin,
                                    static_cast<float>(cpLen), obs.avgKeyDtMs,
                                    /*lexicalOnly=*/false, temper);
            for (size_t ui = 1; ui < lexicalUnits.size(); ++ui) {
                d->updateBeliefFromWord(lexicalUnits[ui],
                                        containsAsciiLetter(lexicalUnits[ui]),
                                        false,
                                        static_cast<float>(
                                            utf8Count(lexicalUnits[ui])),
                                        0.0F, /*lexicalOnly=*/true, temper);
            }
        } else {
            d->updateBeliefFromWord(wholeSalient ? obs.word : std::string_view{},
                                    isMixed, isJianpin,
                                    static_cast<float>(cpLen), obs.avgKeyDtMs,
                                    /*lexicalOnly=*/false, 1.0F);
        }
    }
    const int domIdx = d->dominantPersonaIndex();
    d->lastUndo.primaryPersonaIdx = domIdx;
    const int clampedRole = std::clamp(ctx.role, 0, 3);
    for (size_t i = 0; i < d->personas.size(); ++i) {
        const float resp = d->belief[i];
        if (resp < 0.05F) {
            continue;
        }
        auto &p = d->personas[i];
        p.commits += resp;
        p.lastSec = now;
        p.timeMass[tb] += resp;
        p.roleMass[static_cast<size_t>(clampedRole)] += resp;
        if (!ctx.app.empty()) {
            p.appMass[ctx.app] += resp;
            p.totalAppMass += resp;
        }
        float recordedWordDelta = 0.0F;
        if (!lexicalUnits.empty()) {
            const float wGain = resp * (obs.displayedRank > 0 ? 1.20F : 0.90F);
            recordedWordDelta = wGain;
            for (const auto sw : lexicalUnits) {
                p.wordMass[std::string(sw)] += wGain;
                p.totalWordMass += wGain;
                Impl::prunePersonaWords(p, sw);
            }
        } else if (wholeSalient) {
            const float wGain = resp * (obs.displayedRank > 0 ? 1.35F : 1.0F);
            recordedWordDelta = wGain;
            p.wordMass[std::string(obs.word)] += wGain;
            p.totalWordMass += wGain;
            Impl::prunePersonaWords(p, obs.word);
        }
        Impl::UndoSnap::PersonaDelta pDelta;
        pDelta.idx = i;
        pDelta.commitDelta = resp;
        pDelta.wordDelta = recordedWordDelta;
        pDelta.app = ctx.app;
        pDelta.tb = tb;
        pDelta.role = clampedRole;
        pDelta.hasCentroidSnap = true;
        pDelta.prevCentroid = p.centroid;
        pDelta.prevCentroidMass = p.centroidMass;
        d->lastUndo.personaDeltas.push_back(std::move(pDelta));
        const float eta = resp / (std::min(p.commits, 50.0F) + 4.0F);
        p.avgChars += eta * (static_cast<float>(cpLen) - p.avgChars);
        p.mixedRate += eta * ((isMixed ? 1.0F : 0.0F) - p.mixedRate);
        p.jianpinRate += eta * ((isJianpin ? 1.0F : 0.0F) - p.jianpinRate);
        if (obs.avgKeyDtMs >= 30.0F && obs.avgKeyDtMs <= 600.0F) {
            p.cadenceMs += eta * (obs.avgKeyDtMs - p.cadenceMs);
        }
        if (obs.chooseLatencyMs >= 40.0F && obs.chooseLatencyMs <= 6000.0F) {
            p.chooseLatencyMs += eta * (obs.chooseLatencyMs - p.chooseLatencyMs);
        }
        p.undoRate *= (1.0F - 0.03F * resp);
    }

    // 5) Update Private Semantic Field + 1-hop SPMI Co-occurrence
    if (!lexicalUnits.empty() || wholeSalient) {
        // Flush previous commit's pending co-occurrence pairs only after the
        // single-step undo window has passed.
        d->flushCoocPairs(12, now);
        auto ingestSemanticUnit = [&](std::string_view unit) {
            const bool inserted = !d->semNodes.contains(unit);
            auto &curNode = d->getOrCreateSemNode(unit, now);
            d->lastUndo.semantic.push_back(
                {std::string(unit), curNode.scope, curNode.lastSec, inserted});
            curNode.unigram = std::min(256.0F, curNode.unigram + 1.0F);
            curNode.lastSec = now;
            curNode.scope.mark(appHash, ctx.isolated);
            const size_t winSz = d->sessionWindow.size();
            const size_t startIdx = winSz > 8 ? (winSz - 8) : 0;
            for (size_t i = startIdx; i < winSz; ++i) {
                const auto &prev = d->sessionWindow[i];
                if (prev.word == unit || !d->windowWordVisible(prev) ||
                    ageSec(now, prev.sec) > kSessionWindowTtlSec) {
                    continue;
                }
                const float w =
                    std::pow(0.82F, static_cast<float>(winSz - 1 - i)) *
                    prev.weight;
                if (d->pendingCoocPairs.size() >= kPendingCoocCap) {
                    d->pendingCoocPairs.pop_front();
                }
                d->pendingCoocPairs.push_back(
                    {std::string(unit), prev.word, w, appHash, ctx.isolated});
                d->lastUndo.pendingCoocAdded++;
            }
            d->pushSessionWord(unit, now, 1.0F, appHash, ctx.isolated);
        };
        if (!lexicalUnits.empty()) {
            for (const auto sw : lexicalUnits) {
                ingestSemanticUnit(sw);
            }
        } else {
            ingestSemanticUnit(obs.word);
        }
        // Update active Personas' semantic centroids using trained vectors
        auto feedCentroids = [&](std::string_view unit) {
            auto sit = d->semNodes.find(unit);
            if (sit == d->semNodes.end() ||
                (sit->second.updates < 2 && !sit->second.neighborInit)) {
                return;
            }
            for (size_t i = 0; i < d->personas.size(); ++i) {
                if (d->belief[i] >= 0.05F) {
                    d->updatePersonaCentroid(d->personas[i], sit->second,
                                             d->belief[i]);
                }
            }
        };
        if (!lexicalUnits.empty()) {
            for (const auto sw : lexicalUnits) {
                feedCentroids(sw);
            }
        } else {
            feedCentroids(obs.word);
        }
    }

    // 6) Unified Motor Twin (Full Pinyin, Shuangpin, Swap, Jianpin, Insert/Omit)
    //    & EM-Attributed Soft Phonology
    if (!obs.rawInput.empty() && (!obs.targetPinyin.empty() || obs.isShuangpin)) {
        const bool hasHints = (obs.tapHints.size() == obs.rawInput.size());
        if (hasHints) {
            const auto unifiedTaps = buildUnifiedAlignedTaps(
                obs.rawInput, obs.targetPinyin, obs.tapHints, obs.isShuangpin,
                obs.wasCorrection);
            if (!unifiedTaps.empty()) {
                d->observeAlignedTapsInternal(unifiedTaps, obs.isLandscape, now,
                                              /*recordUndoSnap=*/true,
                                              /*evalCounterfactual=*/true);
            }
        }
        if (!obs.isShuangpin && !obs.targetPinyin.empty()) {
            std::string rawAlpha;
            rawAlpha.reserve(obs.rawInput.size());
            std::vector<PinyinTapHint> alignedHints;
            if (hasHints) alignedHints.reserve(obs.rawInput.size());
            for (size_t i = 0; i < obs.rawInput.size(); ++i) {
                const char lc = toLowerAscii(obs.rawInput[i]);
                if (isLowerAscii(lc)) {
                    rawAlpha.push_back(lc);
                    if (hasHints) alignedHints.push_back(obs.tapHints[i]);
                }
            }
            const auto targetSyls = splitPinyinSyllables(obs.targetPinyin);
            const auto aligned = alignRawToTargetSyllables(rawAlpha, targetSyls);
            if (!aligned.empty()) {
                if (hasHints) {
                    d->observeIntraSyllableCadence(aligned, targetSyls,
                                                   alignedHints);
                }
                const bool matchedActivePhon =
                    obs.wasCorrection &&
                    d->hasActiveSoftPhonologyMatch(aligned, targetSyls);
                d->lastUndo.usedActiveSoftPhonology = matchedActivePhon;
                if (matchedActivePhon && d->channels[2].enabled) {
                    d->channels[2].trials++;
                    d->channels[2].wins++;
                    Impl::applyAdaptiveTrustUpdate(d->channels[2], 1.05F);
                }
                d->observePhonology(
                    obs.word, aligned, targetSyls,
                    hasHints ? std::span<const PinyinTapHint>(alignedHints)
                             : std::span<const PinyinTapHint>{},
                    day, /*recordUndoSnap=*/true);
            }
        }
    }

    // 7) Typed-Slot Pattern Observation (<NUM>/<ENG>/<TIME>/<DATE>/<MONEY>)
    if (!obs.beforeText.empty()) {
        d->observeSlotTemplate(obs.beforeText, obs.word, obs.targetPinyin, now,
                               day, appHash, ctx.isolated, &d->lastUndo);
    }

    ++d->totalTwinCommits;
    ++d->revision;
}

void PinyinUserTwin::observeTouchOnly(std::string_view rawInput,
                                      std::string_view targetPinyin,
                                      std::span<const PinyinTapHint> tapHints,
                                      bool isLandscape, uint64_t now) {
    if (!d->enabled || rawInput.empty() || targetPinyin.empty() ||
        tapHints.size() != rawInput.size()) {
        return;
    }
    const uint64_t effNow = now ? now : nowEpochSec();
    const auto unifiedTaps = buildUnifiedAlignedTaps(
        rawInput, targetPinyin, tapHints, /*isShuangpin=*/false,
        /*wasCorrection=*/false);
    if (!unifiedTaps.empty()) {
        d->observeAlignedTapsInternal(unifiedTaps, isLandscape, effNow,
                                      /*recordUndoSnap=*/false,
                                      /*evalCounterfactual=*/false);
    }
}

void PinyinUserTwin::observeAlignedTaps(std::span<const AlignedTap> taps,
                                        bool isLandscape, uint64_t now,
                                        bool recordUndoSnap,
                                        bool evalCounterfactual) {
    if (!d->enabled || taps.empty()) {
        return;
    }
    const uint64_t effNow = now ? now : nowEpochSec();
    d->observeAlignedTapsInternal(taps, isLandscape, effNow, recordUndoSnap,
                                  evalCounterfactual);
}

void PinyinUserTwin::resetSessionDrift() {
    d->resetKalmanDrift(0.0F);
    ++d->revision;
    ++d->motorRevision;
}

void PinyinUserTwin::observeBacktrackPhonology(std::string_view failedRaw,
                                               std::string_view targetPinyin,
                                               std::string_view word, int day) {
    if (!d->enabled || failedRaw.empty() || targetPinyin.empty() ||
        word.empty()) {
        return;
    }
    const std::string rawAlpha = normalizeAlphaLowerTwin(failedRaw);
    if (rawAlpha.size() < 2) {
        return;
    }
    const auto targetSyls = splitPinyinSyllables(targetPinyin);
    const auto aligned = alignRawToTargetSyllables(rawAlpha, targetSyls);
    if (aligned.empty()) {
        return;
    }
    const int effDay =
        day > 0 ? day : static_cast<int>(nowEpochSec() / kDaySec);
    // Attach undo snapshot to the active commit undo record if valid so
    // immediate Tap-to-Revert also rolls back backtrack phonology!
    const bool attachUndo = d->lastUndo.valid;
    d->observePhonology(word, aligned, targetSyls, {}, effDay,
                        /*recordUndoSnap=*/attachUndo);
}

void PinyinUserTwin::notifyPostureChanged(bool isLandscape) {
    if (d->hasSeenLandscape && d->lastLandscape != isLandscape) {
        d->resetKalmanDrift(0.0F);
        ++d->revision;
        ++d->motorRevision;
    }
    d->lastLandscape = isLandscape;
    d->hasSeenLandscape = true;
}

bool PinyinUserTwin::observeUndo(std::string_view undoneWord,
                                 bool wasCorrection) {
    if (!d->lastUndo.valid || undoneWord.empty() ||
        d->lastUndo.word != undoneWord) {
        return false;
    }
    const auto snap = std::exchange(d->lastUndo, Impl::UndoSnap{});

    // Restore exact beliefs, Kalman drift, grip Gaussians, prosody, phonology,
    // and session window
    d->belief = snap.belief;
    d->portraitGripBelief = snap.gripBelief;
    d->prevPortraitGrip = d->currentGrip(false);
    d->driftX = snap.driftX;
    d->driftY = snap.driftY;
    d->driftVarX = snap.driftVarX;
    d->driftVarY = snap.driftVarY;
    if (snap.hasGripSnap && snap.gripSnapIdx < d->grips.size()) {
        d->grips[snap.gripSnapIdx] = snap.gripSnap;
    }
    d->intraDtMean = snap.intraDtMean;
    d->intraDtVar = snap.intraDtVar;
    d->dtSamples = snap.dtSamples;
    for (const auto &[ri, prevSt] : snap.prevPhonology) {
        if (ri < d->phonology.size()) {
            d->phonology[ri] = prevSt;
        }
    }
    d->sessionWindow = snap.sessionWindow;
    d->activeCtxDirty = true;
    d->rerankWeights = snap.prevRerankWeights;
    {
        auto &rw = d->rerankWeights[snap.undoneIsPredict ? 1U : 0U];
        for (size_t k = 0; k < Impl::kRerankChannels; ++k) {
            if (snap.undoneFeatures[k] > 0.05F) {
                const float atten =
                    std::exp(-0.10F * std::min(1.2F, snap.undoneFeatures[k]));
                rw[k] = Impl::clampRerankWeight(k, rw[k] * atten);
            }
        }
    }

    // Roll back deferred co-occurrence pairs & unigram for undone commit
    for (size_t i = 0; i < snap.pendingCoocAdded && !d->pendingCoocPairs.empty();
         ++i) {
        d->pendingCoocPairs.pop_back();
    }
    for (const auto &change : snap.semantic) {
        auto it = d->semNodes.find(change.word);
        if (it == d->semNodes.end()) continue;
        auto &node = it->second;
        node.unigram = std::max(0.0F, node.unigram - 1.0F);
        node.scope = change.scope;
        node.lastSec = change.lastSec;
        if (change.inserted && node.unigram < 0.01F && !node.updates) {
            d->semNodes.erase(it);
            std::erase(d->semVocabOrder, change.word);
        }
    }

    // Roll back slot template observation
    if (snap.hasSlotSnap) {
        if (auto slit = d->slotTable.find(snap.slotSnapPat);
            slit != d->slotTable.end()) {
            auto &vec = slit->second;
            if (snap.slotSnapWasNew) {
                std::erase_if(vec, [&](const Impl::SlotEntry &e) {
                    return e.word == snap.slotSnapWord &&
                           e.scope.visibleIn(d->activeAppHash, d->activeAppIsolated);
                });
                if (vec.empty()) {
                    d->slotTable.erase(slit);
                }
            } else {
                for (auto &e : vec) {
                    if (e.word == snap.slotSnapWord &&
                        e.scope.visibleIn(d->activeAppHash, d->activeAppIsolated)) {
                        e = snap.slotSnapPrev;
                        break;
                    }
                }
            }
        }
    }

    // Restore every touched token, including constituent words of a sentence.
    auto &m = d->memories[d->wordScope()];
    for (const auto &[word, old] : snap.words) {
        if (old) {
            m.put(word, *old);
        } else if (auto it = m.words.find(word); it != m.words.end()) {
            m.subtract(it->second);
            m.words.erase(it);
        }
    }
    if (m.words.empty()) d->memories.erase(d->wordScope());
    d->jianpinIndexDirty = true;
    // Roll back newly spawned persona if this commit created it
    if (snap.spawnedPersonaIdx >= 0 &&
        static_cast<size_t>(snap.spawnedPersonaIdx) + 1 ==
            d->personas.size()) {
        d->personas.pop_back();
        // Restore buffered trigger words back to previous dominant persona
        if (snap.prevNovelPrevDomIdx >= 0 &&
            static_cast<size_t>(snap.prevNovelPrevDomIdx) <
                d->personas.size()) {
            auto &oldP =
                d->personas[static_cast<size_t>(snap.prevNovelPrevDomIdx)];
            for (const auto &bw : snap.prevNovelBufferWords) {
                oldP.wordMass[bw] += 1.0F;
                oldP.totalWordMass += 1.0F;
            }
        }
        d->novelBufferWords = snap.prevNovelBufferWords;
        d->novelStreakInSession = snap.prevNovelStreak;
        d->novelPrevDomIdx = snap.prevNovelPrevDomIdx;
        d->hadSessionBoundaryForNovel = snap.prevHadSessionBoundary;
    }
    // Roll back exact per-persona deltas across all participating personas
    for (const auto &pd : snap.personaDeltas) {
        if (pd.idx >= d->personas.size()) {
            continue;
        }
        auto &p = d->personas[pd.idx];
        p.commits = std::max(0.0F, p.commits - pd.commitDelta);
        if (pd.tb < kTimeBandCount) {
            p.timeMass[pd.tb] = std::max(0.0F, p.timeMass[pd.tb] - pd.commitDelta);
        }
        if (pd.role >= 0 && pd.role < 4) {
            p.roleMass[static_cast<size_t>(pd.role)] = std::max(
                0.0F, p.roleMass[static_cast<size_t>(pd.role)] - pd.commitDelta);
        }
        if (!pd.app.empty()) {
            if (auto ait = p.appMass.find(pd.app); ait != p.appMass.end()) {
                const float subA = std::min(ait->second, pd.commitDelta);
                ait->second -= subA;
                p.totalAppMass = std::max(0.0F, p.totalAppMass - subA);
                if (ait->second < 0.05F) p.appMass.erase(ait);
            }
        }
        if (pd.wordDelta > 0.0F) {
            auto rollbackWord = [&](std::string_view w) {
                if (auto wit = p.wordMass.find(w); wit != p.wordMass.end()) {
                    const float sub = std::min(wit->second, pd.wordDelta);
                    wit->second -= sub;
                    p.totalWordMass = std::max(0.0F, p.totalWordMass - sub);
                    if (wit->second < 0.05F) p.wordMass.erase(wit);
                }
            };
            if (!snap.extraSegmentWords.empty()) {
                for (const auto &sw : snap.extraSegmentWords) {
                    rollbackWord(sw);
                }
            } else {
                rollbackWord(snap.word);
            }
        }
        if (pd.hasCentroidSnap) {
            p.centroid = pd.prevCentroid;
            p.centroidMass = pd.prevCentroidMass;
            p.syncCentroidQ();
        }
    }
    if (!snap.undoneIsPredict && d->totalTwinCommits > 0) {
        --d->totalTwinCommits;
    }
    d->corrRegretEma =
        wasCorrection
            ? std::min(0.50F, snap.prevCorrRegretEma * 0.85F + 0.18F)
            : snap.prevCorrRegretEma;
    if (snap.primaryPersonaIdx >= 0 &&
        static_cast<size_t>(snap.primaryPersonaIdx) < d->personas.size()) {
        auto &p = d->personas[static_cast<size_t>(snap.primaryPersonaIdx)];
        p.undoRate = std::min(0.50F, p.undoRate + (wasCorrection ? 0.12F : 0.05F));
    }

    // Restore exact pre-commit channel state (rolling back Rank-0, Rank>0,
    // slot, phonology, and motor trust/counter mutations cleanly).
    if (snap.hasChannelSnap) {
        d->channels = snap.prevChannels;
    } else {
        if (snap.rank0PersonaWin) {
            if (d->channels[0].trials > 0) d->channels[0].trials--;
            if (d->channels[0].wins > 0) d->channels[0].wins--;
            d->channels[0].trust =
                std::clamp(d->channels[0].trust - snap.rank0PersonaDelta, 0.0F, 1.35F);
        }
        if (snap.rank0TopicWin) {
            if (d->channels[1].trials > 0) d->channels[1].trials--;
            if (d->channels[1].wins > 0) d->channels[1].wins--;
            d->channels[1].trust =
                std::clamp(d->channels[1].trust - snap.rank0TopicDelta, 0.0F, 1.35F);
        }
    }

    // Proportional counterfactual regret penalty on channels that boosted the
    // undone word (avoids slamming -0.11 for negligible 0.021 noise).
    if (snap.personaBoostOnWord > 0.02F) {
        const float mag = std::clamp(snap.personaBoostOnWord / 0.25F, 0.35F, 1.0F);
        d->channels[0].trials++;
        d->channels[0].hurts++;
        Impl::applyAdaptiveTrustUpdate(d->channels[0], -2.40F * mag);
    }
    if (snap.topicBoostOnWord > 0.02F) {
        const float mag = std::clamp(snap.topicBoostOnWord / 0.25F, 0.35F, 1.0F);
        d->channels[1].trials++;
        d->channels[1].hurts++;
        Impl::applyAdaptiveTrustUpdate(d->channels[1], -2.40F * mag);
    }
    if (wasCorrection && snap.usedActiveSoftPhonology) {
        d->channels[2].trials++;
        d->channels[2].hurts++;
        Impl::applyAdaptiveTrustUpdate(d->channels[2], -2.80F);
    }
    if (snap.kalmanHelped) {
        d->channels[3].trials++;
        d->channels[3].hurts++;
        Impl::applyAdaptiveTrustUpdate(d->channels[3],
                                       wasCorrection ? -2.20F : -1.20F);
    }
    if (snap.usedSlotWord) {
        d->channels[4].trials++;
        d->channels[4].hurts++;
        Impl::applyAdaptiveTrustUpdate(d->channels[4], -2.60F);
    }

    ++d->revision;
    if (snap.hasGripSnap || !snap.prevPhonology.empty()) {
        ++d->motorRevision;
    }
    return true;
}

void PinyinUserTwin::observeEditorEdit(std::string_view before,
                                       std::string_view after) {
    if (!d->enabled || before.empty()) {
        return;
    }
    const int dom = d->dominantPersonaIndex();
    if (dom >= 0 && static_cast<size_t>(dom) < d->personas.size()) {
        auto &p = d->personas[static_cast<size_t>(dom)];
        // Replacing a word boosts `after` and penalizes `before` in active persona
        if (!after.empty() && before != after && isSafeToken(after, 12)) {
            if (auto it = p.wordMass.find(before); it != p.wordMass.end()) {
                const float sub = std::min(it->second, 0.8F);
                it->second -= sub;
                p.totalWordMass = std::max(0.0F, p.totalWordMass - sub);
                if (it->second < 0.05F) p.wordMass.erase(it);
            }
            if (isSalientWord(after, 0.0F)) {
                p.wordMass[std::string(after)] += 1.2F;
                p.totalWordMass += 1.2F;
                Impl::prunePersonaWords(p, after);
                // Ensure `after` is visible in active scope so Persona scoring
                // and contrastive semantic nudging can take effect immediately.
                const uint64_t now = nowEpochSec();
                auto &mem = d->memories[d->wordScope()];
                if (!mem.words.contains(after) && d->wordCount() < kMaxHpypWords) {
                    Impl::HpypEntry he;
                    he.count = 1.0F;
                    he.tables = 1.0F;
                    he.burst = 1.0F;
                    he.distinctDays = 1;
                    he.lastDay = static_cast<int>(now / kDaySec);
                    he.lastSec = now;
                    he.recordTimeBandHit(d->resolveTimeBandCached(now));
                    mem.put(std::string(after), std::move(he));
                    d->jianpinIndexDirty = true;
                }
                auto &afterNode = d->getOrCreateSemNode(after, now);
                afterNode.scope.mark(d->activeAppHash, d->activeAppIsolated);
                afterNode.unigram = std::min(256.0F, afterNode.unigram + 1.0F);
                afterNode.lastSec = now;
            }
            // Contrastive semantic vector nudge: gently repel the replaced
            // wrong word from the active context vector and pull `after` closer.
            d->refreshActiveContextVector();
            if (d->activeCtxValid && !d->sessionWindow.empty()) {
                const Embedding &ctxQ =
                    d->shortCtxValid ? d->shortCtxVecQ : d->activeCtxVecQ;
                const float ctxInv =
                    d->shortCtxValid ? d->shortCtxInvNorm : d->activeCtxInvNorm;
                auto nudgeNode = [&](std::string_view w, float lr) {
                    auto sit = d->semNodes.find(w);
                    if (sit == d->semNodes.end() || sit->second.invNorm <= 0.0F ||
                        !sit->second.scope.visibleIn(d->activeAppHash,
                                                     d->activeAppIsolated)) {
                        return;
                    }
                    std::array<float, kEmbedDim> v{};
                    for (size_t k = 0; k < kEmbedDim; ++k) {
                        const float vk = static_cast<float>(sit->second.vec[k]) *
                                         sit->second.invNorm;
                        const float ck = static_cast<float>(ctxQ[k]) * ctxInv;
                        v[k] = vk + lr * ck;
                    }
                    packDynamicInt8(v, sit->second.vec, sit->second.invNorm);
                    d->activeCtxDirty = true;
                    d->sceneProtosDirty = true;
                };
                nudgeNode(before, -0.08F);
                if (isSalientWord(after, 0.0F)) {
                    nudgeNode(after, 0.12F);
                }
            }
            ++d->revision;
        }
    }
}

void PinyinUserTwin::consolidateIdle() {
    if (!d->enabled) {
        return;
    }
    const uint64_t now = nowEpochSec();
    // 1) Drain all queued semantic micro-embedding updates
    d->flushCoocPairs(kPendingCoocCap, now);

    // 1a) Zero-latency idle graph replay: propagate 2-hop / 3-hop topology into
    //     the 128-dim hypersphere using persisted directCooc edges (and wake up
    //     zero-extended legacy 24d vectors across all 128 coordinates).
    //     Throttle repeated replays on frequent keyboard hides to prevent
    //     main-thread stalls and repeated Laplacian over-smoothing.
    const bool firstReplay = (d->lastReplayEpochSec == 0);
    const bool enoughNewEdges = d->newCoocSinceReplay >= 16;
    const bool replayCooledDown =
        d->newCoocSinceReplay > 0 && ageSec(now, d->lastReplayEpochSec) >= 300;
    if (d->graphDirtyForReplay && d->semNodes.size() >= 6 &&
        (firstReplay || enoughNewEdges || replayCooledDown)) {
        if constexpr (kEmbedDim > kLegacyDim) {
            for (auto &[w, nd] : d->semNodes) {
                if (nd.directCooc.empty() || nd.invNorm <= 0.0F) continue;
                bool tailAllZero = true;
                for (size_t k = kLegacyDim; k < kEmbedDim; ++k) {
                    if (nd.vec[k] != 0) {
                        tailAllZero = false;
                        break;
                    }
                }
                if (tailAllZero) {
                    // Add tiny deterministic orthogonal seed in dims 24..d-1 so
                    // graph replay can utilize the extra dimensions without
                    // perturbing legacy 24d projections.
                    std::array<float, kEmbedDim> v{};
                    for (size_t k = 0; k < kLegacyDim; ++k) {
                        v[k] = static_cast<float>(nd.vec[k]) * nd.invNorm;
                    }
                    uint64_t seed =
                        static_cast<uint64_t>(fnv1a32(w)) * 0x9e3779b97f4a7c15ULL +
                        131ULL;
                    float tailSq = 0.0F;
                    for (size_t k = kLegacyDim; k < kEmbedDim; ++k) {
                        const float rv =
                            (static_cast<float>(splitmix64(seed) & 0xFFFFU) /
                             32768.0F) -
                            1.0F;
                        v[k] = rv;
                        tailSq += rv * rv;
                    }
                    if (tailSq > 1e-6F) {
                        const float tailScale = 0.16F / std::sqrt(tailSq);
                        for (size_t k = kLegacyDim; k < kEmbedDim; ++k) {
                            v[k] *= tailScale;
                        }
                    }
                    packDynamicInt8(v, nd.vec, nd.invNorm);
                }
            }
        }
        struct ReplayEdge {
            std::string_view a;
            std::string_view b;
            float spmi;
        };
        std::vector<ReplayEdge> edges;
        edges.reserve(std::min<size_t>(d->semNodes.size() * 4, 4096));
        auto hasReverseCooc = [&](const Impl::SemanticNode &other,
                                  std::string_view target) -> bool {
            for (const auto &kv : other.directCooc) {
                if (kv.first == target && kv.second >= 0.8F) return true;
            }
            return false;
        };
        for (const auto &[w, nd] : d->semNodes) {
            const float ua = std::max(1.0F, nd.unigram);
            for (const auto &[nb, wt] : nd.directCooc) {
                if (wt < 0.8F) continue;
                auto nbit = d->semNodes.find(nb);
                if (nbit == d->semNodes.end()) continue;
                // Deduplicate symmetric pairs while preserving surviving
                // asymmetric half-edges after top-8 eviction!
                if (!(w < nb) && hasReverseCooc(nbit->second, w)) continue;
                // Preserve scope isolation: never diffuse across disjoint scopes.
                if (!nd.scope.sharesVisibilityWith(nbit->second.scope)) continue;
                const float ub = std::max(1.0F, nbit->second.unigram);
                const float spmi = std::clamp(
                    std::log1p(wt / std::sqrt(ua * ub)) * 1.15F, 0.30F, 1.35F);
                edges.push_back({w, nbit->first, spmi});
            }
        }
        constexpr size_t kMaxReplayEdges = 2048;
        if (edges.size() > kMaxReplayEdges) {
            std::partial_sort(
                edges.begin(), edges.begin() + kMaxReplayEdges, edges.end(),
                [](const ReplayEdge &x, const ReplayEdge &y) {
                    return x.spmi > y.spmi;
                });
            edges.resize(kMaxReplayEdges);
        }
        if (!edges.empty()) {
            // Phase 1: SPMI-weighted SGD pass. Run full 3-epoch schedule on
            // first/major replay; run lighter 1-epoch incremental pass on
            // routine keyboard hides to avoid over-smoothing and UI stalls.
            const bool fullReplay = firstReplay || d->newCoocSinceReplay >= 48;
            const std::array<float, 3> fullLr = {0.95F, 0.70F, 0.50F};
            const size_t nEpochs = fullReplay ? 3U : 1U;
            constexpr int kReplayNegs = (kEmbedDim == 24) ? 3 : 5;
            for (size_t ep = 0; ep < nEpochs; ++ep) {
                const float lrScale = fullReplay ? fullLr[ep] : 0.45F;
                for (const auto &e : edges) {
                    auto ita = d->semNodes.find(e.a);
                    auto itb = d->semNodes.find(e.b);
                    if (ita == d->semNodes.end() || itb == d->semNodes.end()) {
                        continue;
                    }
                    d->runSgdStepOnNodes(e.a, ita->second, e.b, itb->second,
                                         e.spmi, lrScale, kReplayNegs,
                                         /*allowNeighborInit=*/false);
                }
            }
            // Phase 2: Contrastive Graph Diffusion (Laplacian neighbor
            // smoothing + hinged non-neighbor uniformity) in kEmbedDim space.
            const int diffRounds =
                fullReplay ? ((kEmbedDim == 24) ? 2 : 3) : 1;
            const float diffAlpha =
                fullReplay ? ((kEmbedDim == 24) ? 0.36F : 0.46F) : 0.24F;
            constexpr float kHingeMargin = (kEmbedDim == 24) ? 0.14F : 0.06F;
            const size_t vocabSz = d->semVocabOrder.size();
            std::vector<std::pair<std::string_view, std::array<float, kEmbedDim>>>
                nextVecs;
            nextVecs.reserve(d->semNodes.size());
            for (int round = 0; round < diffRounds; ++round) {
                nextVecs.clear();
                for (const auto &[w, nd] : d->semNodes) {
                    if (nd.directCooc.empty() || nd.invNorm <= 0.0F) continue;
                    std::array<float, kEmbedDim> selfV{};
                    for (size_t k = 0; k < kEmbedDim; ++k) {
                        selfV[k] = static_cast<float>(nd.vec[k]) * nd.invNorm;
                    }
                    std::array<float, kEmbedDim> nbrAcc{};
                    float nbrW = 0.0F;
                    const float ua = std::max(1.0F, nd.unigram);
                    for (const auto &[nb, wt] : nd.directCooc) {
                        if (wt < 0.8F) continue;
                        auto nbit = d->semNodes.find(nb);
                        if (nbit == d->semNodes.end() ||
                            nbit->second.invNorm <= 0.0F ||
                            !nd.scope.sharesVisibilityWith(nbit->second.scope)) {
                            continue;
                        }
                        const float ub = std::max(1.0F, nbit->second.unigram);
                        const float sw =
                            std::log1p(wt / std::sqrt(ua * ub));
                        const float nInv = nbit->second.invNorm;
                        for (size_t k = 0; k < kEmbedDim; ++k) {
                            nbrAcc[k] += sw * (static_cast<float>(
                                                   nbit->second.vec[k]) *
                                               nInv);
                        }
                        nbrW += sw;
                    }
                    if (nbrW <= 1e-4F) continue;
                    const float invNbr = 1.0F / nbrW;
                    std::array<float, kEmbedDim> merged{};
                    for (size_t k = 0; k < kEmbedDim; ++k) {
                        merged[k] = (1.0F - diffAlpha) * selfV[k] +
                                    diffAlpha * (nbrAcc[k] * invNbr);
                    }
                    // Hinged negative uniformity: only repel genuinely
                    // colliding non-neighbor topics so 128d stays well-spread.
                    if (vocabSz >= 8) {
                        for (int ns = 0; ns < 4; ++ns) {
                            const size_t rIdx = static_cast<size_t>(
                                splitmix64(d->rngState) % vocabSz);
                            const auto &negW = d->semVocabOrder[rIdx];
                            if (negW == w) continue;
                            bool isNbr = false;
                            for (const auto &kv : nd.directCooc) {
                                if (kv.first == negW) {
                                    isNbr = true;
                                    break;
                                }
                            }
                            if (isNbr) continue;
                            auto nit = d->semNodes.find(negW);
                            if (nit == d->semNodes.end() ||
                                nit->second.invNorm <= 0.0F) {
                                continue;
                            }
                            // Skip 2-hop cousins
                            bool cousin = false;
                            for (const auto &kv : nit->second.directCooc) {
                                for (const auto &mkv : nd.directCooc) {
                                    if (mkv.first == kv.first) {
                                        cousin = true;
                                        break;
                                    }
                                }
                                if (cousin) break;
                            }
                            if (cousin) continue;
                            const float nInv = nit->second.invNorm;
                            float dot = 0.0F;
                            for (size_t k = 0; k < kEmbedDim; ++k) {
                                dot += merged[k] *
                                       (static_cast<float>(
                                            nit->second.vec[k]) *
                                        nInv);
                            }
                            if (dot > kHingeMargin) {
                                const float repel =
                                    std::min(0.18F, (dot - kHingeMargin) * 0.45F);
                                for (size_t k = 0; k < kEmbedDim; ++k) {
                                    merged[k] -= repel *
                                                 (static_cast<float>(
                                                      nit->second.vec[k]) *
                                                  nInv);
                                }
                            }
                        }
                    }
                    nextVecs.emplace_back(w, merged);
                }
                for (const auto &[w, vec] : nextVecs) {
                    if (auto it = d->semNodes.find(w); it != d->semNodes.end()) {
                        packDynamicInt8(vec, it->second.vec, it->second.invNorm);
                    }
                }
            }
        }
        d->graphDirtyForReplay = false;
        d->lastReplayEpochSec = now;
        d->newCoocSinceReplay = 0;
        d->activeCtxDirty = true;
        d->sceneProtosDirty = true;
    }

    // 1b) Throttle stale directCooc + unigram decay (> 14 days idle) to at most
    //     once per day so old edges decay cleanly and frequent pairs' SPMI
    //     does not asymptotically collapse against uncapped unigram mass.
    if (d->lastCoocDecayEpochSec == 0 ||
        ageSec(now, d->lastCoocDecayEpochSec) >= kDaySec) {
        const float elapsedDays =
            d->lastCoocDecayEpochSec == 0
                ? 1.0F
                : std::clamp(
                      static_cast<float>(ageSec(now, d->lastCoocDecayEpochSec)) /
                          kDaySec,
                      1.0F, 14.0F);
        const float factor = std::pow(0.92F, elapsedDays);
        const float uniFactor = std::pow(0.97F, elapsedDays);
        for (auto &[_, nd] : d->semNodes) {
            if (nd.lastSec > 0 && ageSec(now, nd.lastSec) > 14ULL * kDaySec) {
                nd.unigram = std::max(1.0F, nd.unigram * uniFactor);
                for (auto &kv : nd.directCooc) {
                    kv.second *= factor;
                }
                std::erase_if(nd.directCooc,
                              [](const auto &kv) { return kv.second < 0.05F; });
            }
        }
        d->activeCtxDirty = true;
        d->lastCoocDecayEpochSec = now;
    }

    // 1c) Refresh / backfill semantic centroids for personas from their
    //     trained wordMass embeddings (clearing ghost centroids after forgets).
    for (auto &p : d->personas) {
        std::array<float, kEmbedDim> acc{};
        float mass = 0.0F;
        for (const auto &[w, m] : p.wordMass) {
            if (m < 0.8F) continue;
            auto sit = d->semNodes.find(w);
            if (sit == d->semNodes.end() ||
                (sit->second.updates < 2 && !sit->second.neighborInit) ||
                sit->second.invNorm <= 0.0F) {
                continue;
            }
            const float wt = std::log1p(m);
            const float invScale = sit->second.invNorm;
            for (size_t k = 0; k < kEmbedDim; ++k) {
                acc[k] += wt * (static_cast<float>(sit->second.vec[k]) *
                                invScale);
            }
            mass += wt;
        }
        if (mass >= 1.5F) {
            float sq = 0.0F;
            for (float v : acc) sq += v * v;
            if (sq > 1e-6F) {
                const float inv = 1.0F / std::sqrt(sq);
                for (size_t k = 0; k < kEmbedDim; ++k) {
                    p.centroid[k] = acc[k] * inv;
                }
                p.centroidMass = std::min(500.0F, mass * 2.0F);
                p.syncCentroidQ();
            }
        } else {
            p.centroid.fill(0.0F);
            p.centroidMass = 0.0F;
            p.syncCentroidQ();
        }
    }

    // 2) Merge redundant mature personas (lexical + semantic centroid similarity)
    for (size_t i = 0; i < d->personas.size(); ++i) {
        if (d->personas[i].commits < 12.0F) continue;
        for (size_t j = i + 1; j < d->personas.size();) {
            if (d->personas[j].commits < 12.0F ||
                (d->personas[i].pinned && d->personas[j].pinned)) {
                ++j;
                continue;
            }
            float dot = 0.0F, sqA = 0.0F, sqB = 0.0F;
            for (const auto &[w, v] : d->personas[i].wordMass) {
                sqA += v * v;
                if (auto it = d->personas[j].wordMass.find(w);
                    it != d->personas[j].wordMass.end()) {
                    dot += v * it->second;
                }
            }
            for (const auto &[_, v] : d->personas[j].wordMass) sqB += v * v;
            const float lexCos =
                (sqA > 1e-4F && sqB > 1e-4F) ? (dot / std::sqrt(sqA * sqB)) : 0.0F;
            float sim = lexCos;
            if (d->personas[i].centroidMass >= 4.0F &&
                d->personas[j].centroidMass >= 4.0F) {
                float cDot = 0.0F;
                for (size_t k = 0; k < kEmbedDim; ++k) {
                    cDot += d->personas[i].centroid[k] *
                            d->personas[j].centroid[k];
                }
                sim = 0.72F * lexCos + 0.28F * std::max(0.0F, cDot);
            }
            if (sim > 0.72F) {
                // Merge j into i (blending style EMAs & centroids by weight)
                auto &dst = d->personas[i];
                const auto &src = d->personas[j];
                const float wDst = std::max(1.0F, dst.commits);
                const float wSrc = std::max(1.0F, src.commits);
                const float wSum = wDst + wSrc;
                dst.avgChars =
                    (dst.avgChars * wDst + src.avgChars * wSrc) / wSum;
                dst.mixedRate =
                    (dst.mixedRate * wDst + src.mixedRate * wSrc) / wSum;
                dst.jianpinRate =
                    (dst.jianpinRate * wDst + src.jianpinRate * wSrc) / wSum;
                dst.cadenceMs =
                    (dst.cadenceMs * wDst + src.cadenceMs * wSrc) / wSum;
                dst.chooseLatencyMs =
                    (dst.chooseLatencyMs * wDst + src.chooseLatencyMs * wSrc) /
                    wSum;
                dst.undoRate =
                    (dst.undoRate * wDst + src.undoRate * wSrc) / wSum;
                if (dst.centroidMass + src.centroidMass > 1e-4F) {
                    float cSq = 0.0F;
                    for (size_t k = 0; k < kEmbedDim; ++k) {
                        dst.centroid[k] =
                            dst.centroid[k] * dst.centroidMass +
                            src.centroid[k] * src.centroidMass;
                        cSq += dst.centroid[k] * dst.centroid[k];
                    }
                    if (cSq > 1e-6F) {
                        const float inv = 1.0F / std::sqrt(cSq);
                        for (float &c : dst.centroid) c *= inv;
                    }
                    dst.centroidMass =
                        std::min(500.0F, dst.centroidMass + src.centroidMass);
                    dst.syncCentroidQ();
                }
                dst.lastSec = std::max(dst.lastSec, src.lastSec);
                if (src.pinned && !dst.pinned) {
                    dst.id = src.id;
                    if (!src.customLabel.empty()) {
                        dst.customLabel = src.customLabel;
                    }
                } else if (dst.customLabel.empty() && !src.customLabel.empty()) {
                    dst.customLabel = src.customLabel;
                }
                dst.pinned = dst.pinned || src.pinned;
                dst.commits += src.commits;
                for (const auto &[w, v] : src.wordMass) {
                    dst.wordMass[w] += v;
                    dst.totalWordMass += v;
                }
                Impl::prunePersonaWords(dst, {});
                for (const auto &[a, v] : src.appMass) {
                    dst.appMass[a] += v;
                    dst.totalAppMass += v;
                }
                for (size_t b = 0; b < kTimeBandCount; ++b) {
                    dst.timeMass[b] += src.timeMass[b];
                }
                for (size_t r = 0; r < 4; ++r) {
                    dst.roleMass[r] += src.roleMass[r];
                }
                d->belief[i] += d->belief[j];
                d->personas.erase(d->personas.begin() + static_cast<ptrdiff_t>(j));
                for (size_t k = j; k + 1 < kMaxPersonas; ++k) {
                    d->belief[k] = d->belief[k + 1];
                }
                d->belief[kMaxPersonas - 1] = 0.0F;
                d->normalizeBelief();
                ++d->revision;
            } else {
                ++j;
            }
        }
    }
}

// =============================================================================
// Hot-Path Scoring Queries
// =============================================================================
float PinyinUserTwin::scoreTopicWord(std::string_view word) const {
    if (d->channels[1].trust <= 0.05F) {
        return 0.0F;
    }
    const float raw = d->rawScoreTopicWord(word);
    if (raw <= 0.0F) {
        return 0.0F;
    }
    // Strictly monotonic smooth saturation in (0, 0.85): preserves relative
    // ordering among strong high-dim semantic matches instead of flat-tying at
    // a hard ceiling.
    return 0.85F * std::tanh((raw * d->channels[1].trust) / 0.85F);
}

float PinyinUserTwin::scorePersonaWord(std::string_view word) const {
    if (d->channels[0].trust <= 0.05F) {
        return 0.0F;
    }
    const float raw = d->rawScorePersonaWord(word);
    return raw > 0.0F ? std::clamp(raw * d->channels[0].trust, 0.0F, 0.85F)
                      : 0.0F;
}

float PinyinUserTwin::scoreHpypPrior(std::string_view word,
                                     uint64_t cachedNow) const {
    if (!d->enabled || word.empty()) {
        return 0.0F;
    }
    const auto &m = d->memory();
    auto it = m.words.find(word);
    if (it == m.words.end()) {
        return 0.0F;
    }
    const uint64_t refNow =
        cachedNow > 0
            ? std::max(cachedNow, d->lastEventSec)
            : ((d->lastEventSec > 0 && d->lastEventSec < 1000000000ULL)
                   ? d->lastEventSec
                   : std::max(nowEpochSec(), d->lastEventSec));
    return Impl::scoreHpypEntry(it->second, m.count, m.tables, refNow);
}

PinyinUserTwin::ChannelBreakdown
PinyinUserTwin::scoreCandidateTwin(std::string_view word,
                                   uint64_t cachedNow,
                                   bool isPredict) const {
    if (!d->enabled || word.empty()) {
        return {};
    }
    // Single lookup in HPYP and SemanticNode (2 hash lookups instead of 9+).
    const auto &m = d->memory();
    auto hit = m.words.find(word);
    const Impl::HpypEntry *hePtr =
        (hit != m.words.end()) ? &hit->second : nullptr;
    auto sit = d->semNodes.find(word);
    const Impl::SemanticNode *semPtr =
        (sit != d->semNodes.end()) ? &sit->second : nullptr;
    if (!hePtr && !semPtr) {
        return {};
    }
    const auto &w = d->rerankWeights[isPredict ? 1U : 0U];
    ChannelBreakdown out;
    if (d->channels[0].trust > 0.05F) {
        const float rawP = d->rawScorePersonaWordNode(word, hePtr, semPtr);
        if (rawP > 0.0F) {
            out.persona = std::clamp(
                rawP * d->channels[0].trust *
                    w[static_cast<size_t>(RerankChannel::Persona)],
                0.0F, 0.85F);
        }
    }
    if (d->channels[1].trust > 0.05F && semPtr != nullptr) {
        const auto tp = d->rawScoreTopicBreakdownNode(word, semPtr, cachedNow);
        const float trust = d->channels[1].trust;
        const float gScaled =
            tp.graph * trust * w[static_cast<size_t>(RerankChannel::TopicGraph)];
        const float eScaled =
            tp.embed * trust * w[static_cast<size_t>(RerankChannel::TopicEmbed)];
        const float cScaled =
            std::max(gScaled, eScaled) + 0.22F * std::min(gScaled, eScaled);
        out.topicGraph =
            gScaled > 0.0F ? 0.85F * std::tanh(gScaled / 0.85F) : 0.0F;
        out.topicEmbed =
            eScaled > 0.0F ? 0.85F * std::tanh(eScaled / 0.85F) : 0.0F;
        out.topic =
            cScaled > 0.0F ? 0.85F * std::tanh(cScaled / 0.85F) : 0.0F;
    }
    if (hePtr != nullptr) {
        const uint64_t refNow =
            cachedNow > 0
                ? std::max(cachedNow, d->lastEventSec)
                : ((d->lastEventSec > 0 && d->lastEventSec < 1000000000ULL)
                       ? d->lastEventSec
                       : std::max(nowEpochSec(), d->lastEventSec));
        out.hpyp = std::min(
            0.55F, Impl::scoreHpypEntry(*hePtr, m.count, m.tables, refNow,
                                        /*includeBurst=*/!isPredict) *
                       w[static_cast<size_t>(RerankChannel::Hpyp)]);
        const bool lastTbStale =
            d->lastEventSec == 0 ||
            (cachedNow > 0 && ageSec(cachedNow, d->lastEventSec) >= 600);
        const uint8_t activeTb =
            lastTbStale ? d->resolveTimeBandCached(cachedNow) : d->lastTimeBand;
        out.circadian = std::min(
            0.28F, Impl::scoreCircadianEntry(*hePtr, activeTb) *
                       w[static_cast<size_t>(RerankChannel::Circadian)]);
    }
    const float rawSum =
        out.persona + out.topic + out.hpyp * 0.65F + out.circadian;
    if (rawSum <= 1e-4F) {
        return out;
    }
    // Smooth saturation capped at 1.15 log10 to preserve KenLM & exact protection
    out.total = 1.15F * std::tanh(rawSum / 1.15F);
    return out;
}

float PinyinUserTwin::scoreCandidateTwinFast(std::string_view word,
                                             uint64_t cachedNow,
                                             bool isPredict) const {
    return scoreCandidateTwin(word, cachedNow, isPredict).total;
}

float PinyinUserTwin::rerankWeight(RerankMode mode, RerankChannel ch) const {
    const size_t m = static_cast<size_t>(mode);
    const size_t c = static_cast<size_t>(ch);
    if (!d->enabled || m >= Impl::kRerankModes || c >= Impl::kRerankChannels) {
        return 1.0F;
    }
    return d->rerankWeights[m][c];
}

std::array<float, static_cast<size_t>(PinyinUserTwin::RerankChannel::Count)>
PinyinUserTwin::rerankWeights(RerankMode mode) const {
    const size_t m = static_cast<size_t>(mode);
    if (m >= Impl::kRerankModes) {
        std::array<float, Impl::kRerankChannels> ones{};
        ones.fill(1.0F);
        return ones;
    }
    return d->rerankWeights[m];
}

float PinyinUserTwin::scoreSceneSemantic(uint8_t activeSceneId,
                                         std::string_view word,
                                         bool isPredict) const {
    if (!d->enabled || !d->channels[1].enabled || d->channels[1].trust <= 0.05F ||
        activeSceneId == 0 || activeSceneId > Impl::kSceneProtoCount ||
        word.empty() || d->semNodes.empty()) {
        return 0.0F;
    }
    auto it = d->semNodes.find(word);
    if (it == d->semNodes.end() ||
        (it->second.updates < 2 && !it->second.neighborInit) ||
        it->second.invNorm <= 0.0F ||
        !it->second.scope.visibleIn(d->activeAppHash, d->activeAppIsolated)) {
        return 0.0F;
    }
    d->refreshScenePrototypes();
    const size_t sIdx = static_cast<size_t>(activeSceneId - 1U);
    if (!d->sceneProtoValid[sIdx]) {
        return 0.0F;
    }
    const float cos =
        dotCosineInt8(d->sceneProtos[sIdx], d->sceneProtoInvNorm[sIdx],
                      it->second.vec, it->second.invNorm);
    if (cos <= kTopicCosGate) {
        return 0.0F;
    }
    const float wEmb =
        d->rerankWeights[isPredict ? 1U : 0U]
                        [static_cast<size_t>(RerankChannel::TopicEmbed)];
    const float raw =
        (cos - kTopicCosGate) * 0.45F * d->channels[1].trust * wEmb;
    return std::clamp(raw, 0.0F, 0.22F);
}

bool PinyinUserTwin::hasKnownWordInActiveScope(std::string_view word) const {
    if (!d->enabled || word.empty()) {
        return false;
    }
    const auto &m = d->memory();
    if (auto it = m.words.find(word);
        it != m.words.end() && it->second.count >= 1.0F) {
        return true;
    }
    if (auto sit = d->semNodes.find(word);
        sit != d->semNodes.end() &&
        sit->second.scope.visibleIn(d->activeAppHash, d->activeAppIsolated)) {
        return true;
    }
    return false;
}

std::vector<std::pair<std::string, float>>
PinyinUserTwin::recallSemanticCandidates(std::string_view excludeWord,
                                         size_t maxResults) const {
    std::vector<std::pair<std::string, float>> out;
    if (!d->enabled || !d->channels[1].enabled ||
        d->channels[1].trust <= 0.05F || maxResults == 0 ||
        d->sessionWindow.empty() || d->semNodes.empty()) {
        return out;
    }
    d->refreshActiveContextVector();
    if (!d->activeCtxValid) {
        return out;
    }
    const size_t wSz = d->sessionWindow.size();
    const std::string_view lastW =
        wSz >= 1 ? std::string_view(d->sessionWindow[wSz - 1].word)
                 : std::string_view{};
    const std::string_view prev2W =
        wSz >= 2 ? std::string_view(d->sessionWindow[wSz - 2].word)
                 : std::string_view{};

    out.reserve(std::min<size_t>(maxResults * 4, 32));
    for (const auto &[w, nd] : d->semNodes) {
        if (w == excludeWord || w == lastW || w == prev2W) continue;
        if ((nd.updates < 2 && !nd.neighborInit) || nd.invNorm <= 0.0F) continue;
        if (!nd.scope.visibleIn(d->activeAppHash, d->activeAppIsolated)) continue;
        if (utf8Count(w) < 2) continue;
        const float cos = d->scoreNodeEmbedCosine(nd);
        if (cos >= kRecallCosGate) {
            out.emplace_back(w, cos);
        }
    }
    if (out.size() > maxResults) {
        std::partial_sort(
            out.begin(), out.begin() + maxResults, out.end(),
            [](const auto &a, const auto &b) {
                return a.second != b.second ? a.second > b.second
                                            : a.first < b.first;
            });
        out.resize(maxResults);
    } else {
        std::sort(out.begin(), out.end(), [](const auto &a, const auto &b) {
            return a.second != b.second ? a.second > b.second
                                        : a.first < b.first;
        });
    }
    return out;
}

float PinyinUserTwin::scoreOpenerTimeBand(std::string_view word,
                                          uint8_t timeBand) const {
    if (!d->enabled || word.empty()) {
        return 0.0F;
    }
    const uint8_t tb = timeBand & 7U;
    float bonus = 0.0F;
    const auto &words = d->memory().words;
    if (auto it = words.find(word); it != words.end()) {
        const auto &he = it->second;
        const uint32_t totalHits = he.totalTimeBandHits();
        if (totalHits >= 2U) {
            const float ratio =
                static_cast<float>(he.timeBandHits[tb]) /
                static_cast<float>(totalHits);
            if (he.timeBandHits[tb] > 0U) {
                bonus += 0.35F * std::min(1.0F, ratio * 2.2F);
                if (ratio >= 0.45F) {
                    bonus += 0.30F;
                }
            }
        } else if ((he.timeBandMask & static_cast<uint8_t>(1U << tb)) != 0) {
            bonus += 0.40F;
            int bits = 0;
            uint8_t m = he.timeBandMask;
            while (m != 0) {
                bits += (m & 1U);
                m >>= 1U;
            }
            if (bits <= 3) {
                bonus += 0.25F;
            }
        }
    }
    bonus += scorePersonaWord(word) * 0.45F;
    return std::min(0.85F, bonus);
}

float PinyinUserTwin::scoreCircadianAffinity(std::string_view word,
                                             uint8_t timeBand) const {
    if (!d->enabled || word.empty()) {
        return 0.0F;
    }
    const auto &m = d->memory();
    auto it = m.words.find(word);
    if (it == m.words.end()) {
        return 0.0F;
    }
    const uint64_t now = nowEpochSec();
    const bool stale =
        d->lastEventSec == 0 || ageSec(now, d->lastEventSec) >= 600;
    const uint8_t tb =
        timeBand < kTimeBandCount
            ? timeBand
            : (stale ? d->resolveTimeBandCached(now) : d->lastTimeBand);
    return Impl::scoreCircadianEntry(it->second, tb);
}

float PinyinUserTwin::activePersonaMixedRate() const {
    if (!d->enabled || d->personas.empty()) {
        return -1.0F;
    }
    float weighted = 0.0F;
    float weightSum = 0.0F;
    for (size_t i = 0; i < d->personas.size(); ++i) {
        if (d->personas[i].commits < 5.0F || d->belief[i] < 0.05F) {
            continue;
        }
        weighted += d->belief[i] * d->personas[i].mixedRate;
        weightSum += d->belief[i];
    }
    if (weightSum < 0.25F) {
        return -1.0F;
    }
    return std::clamp(weighted / weightSum, 0.0F, 1.0F);
}

float PinyinUserTwin::exactProtectMarginDelta() const {
    if (!d->enabled) {
        return 0.0F;
    }
    float delta = d->corrRegretEma * 0.55F;
    for (size_t i = 0; i < d->personas.size(); ++i) {
        const auto &p = d->personas[i];
        if (p.commits < 4.0F) continue;
        // High undoRate or English/code mixed style -> MORE exact protection (+).
        // Fast casual low-undo chat -> slightly bolder correction (-).
        float pDelta = 0.0F;
        if (p.undoRate > 0.08F) {
            pDelta += std::min(0.28F, (p.undoRate - 0.08F) * 1.4F);
        } else if (p.undoRate < 0.03F && p.cadenceMs < 135.0F) {
            pDelta -= 0.14F;
        }
        if (p.mixedRate > 0.30F) {
            pDelta += 0.12F;
        }
        delta += d->belief[i] * pDelta;
    }
    // Input-role calibration: SearchQuery demands stricter exact spelling
    // preservation; ShortMessage tolerates slightly smoother typo rescue.
    if (d->lastEventSec > 0) {
        if (d->lastRole == 1) {
            delta += 0.10F;
        } else if (d->lastRole == 2) {
            delta -= 0.05F;
        } else if (d->lastRole == 3) {
            delta += 0.04F;
        }
    }
    return std::clamp(delta, -0.25F, 0.35F);
}

std::vector<PinyinUserTwin::SoftPhonologyArc>
PinyinUserTwin::softPhonologyTransitions(PinyinInitial typedInit,
                                         PinyinFinal typedFinal) const {
    std::vector<SoftPhonologyArc> out;
    if (!d->enabled || !d->channels[2].enabled || d->channels[2].trust <= 0.10F ||
        typedInit == PinyinInitial::Invalid ||
        typedFinal == PinyinFinal::Invalid) {
        return out;
    }
    const float trustScale =
        std::clamp(1.22F - 0.25F * d->channels[2].trust, 0.78F, 1.35F);
    for (size_t ri = 0; ri < kPhonologyCatalog.size(); ++ri) {
        const auto &st = d->phonology[ri];
        if (st.blocked || st.errors < 2.5F) {
            continue;
        }
        if (st.distinctWords < 2 && st.errors < 4.0F) {
            continue;
        }
        PinyinInitial candInit = typedInit;
        PinyinFinal candFin = typedFinal;
        if (!applyPhonologyRule(kPhonologyCatalog[ri], typedInit, typedFinal,
                                candInit, candFin)) {
            continue;
        }
        const float opp = std::max(st.opportunities, st.errors);
        const float rate = (st.errors + 0.5F) / (opp + 5.5F);
        if (rate < 0.14F) {
            continue;
        }
        const float baseCost =
            std::clamp(0.85F * std::log10(rate) - 0.08F, -1.55F, -0.26F);
        const float finalCost =
            std::clamp(baseCost * trustScale, -1.65F, -0.24F);
        out.push_back(SoftPhonologyArc{candInit, candFin, finalCost,
                                       kPhonologyCatalog[ri].id});
    }
    return out;
}

float PinyinUserTwin::prosodicBoundaryBonus(float dtMs) const {
    if (!d->enabled || !d->channels[3].enabled || d->channels[3].trust <= 0.05F ||
        d->dtSamples < 12.0F || dtMs < 165.0F || dtMs > 1800.0F) {
        return 0.0F;
    }
    const float sd = std::max(25.0F, std::sqrt(d->intraDtVar));
    const float z = (dtMs - d->intraDtMean) / sd;
    if (z <= 1.5F) {
        return 0.0F;
    }
    const float trustScale = std::clamp(d->channels[3].trust, 0.0F, 1.25F);
    return std::clamp((z - 1.5F) * 0.095F * trustScale, 0.0F, 0.34F);
}

bool PinyinUserTwin::personalizedSpatialDeltas(
    const PinyinTapHint &hint, char prevCh, bool isLandscape,
    std::array<float, 26> &outDeltas) const {
    if (!d->enabled || !d->channels[3].enabled || d->channels[3].trust <= 0.05F ||
        !hint.hasNormPos) {
        return false;
    }
    const bool driftMatchesPosture =
        (!d->hasSeenLandscape || d->lastLandscape == isLandscape);
    const bool hasDrift =
        driftMatchesPosture &&
        (std::abs(d->driftX) >= 0.04F || std::abs(d->driftY) >= 0.04F);
    const size_t activeGripIdx = static_cast<size_t>(d->currentGrip(isLandscape));
    const bool hasAnyLearned =
        hasDrift || d->grips[activeGripIdx].hasLearned ||
        (!isLandscape && d->grips[0].hasLearned);
    if (!hasAnyLearned) {
        return false;
    }

    std::array<float, 26> rawNll{};
    std::array<bool, 26> inWin{};
    float minNll = 1e9F;
    bool any = false;
    const char lowerPrev = toLowerAscii(prevCh);

    for (size_t ci = 0; ci < 26; ++ci) {
        const char c = static_cast<char>('a' + ci);
        auto p = canonicalQwertyPos(c);
        if (!p || std::abs(hint.normX - p->x) > 1.85F ||
            std::abs(hint.normY - p->y) > 1.55F) {
            continue;
        }
        const float nll = d->trustBlendedMotorKeyNll(
            isLandscape, c, lowerPrev, hint.normX, hint.normY, hint.dtMs);
        rawNll[ci] = nll;
        inWin[ci] = true;
        any = true;
        if (nll < minNll) {
            minNll = nll;
        }
    }
    if (!any) {
        return false;
    }
    for (size_t ci = 0; ci < 26; ++ci) {
        if (inWin[ci]) {
            outDeltas[ci] = std::clamp(rawNll[ci] - minNll, 0.0F, 10.0F);
        }
    }
    return true;
}

std::optional<float> PinyinUserTwin::personalizedSpatialDelta(
    const PinyinTapHint &hint, char targetCh, bool isLandscape,
    char prevCh) const {
    const char lower = toLowerAscii(targetCh);
    if (!isLowerAscii(lower) || !hint.hasNormPos) {
        return std::nullopt;
    }
    std::array<float, 26> deltas{};
    deltas.fill(10.0F);
    if (!personalizedSpatialDeltas(hint, prevCh, isLandscape, deltas)) {
        return std::nullopt;
    }
    return deltas[static_cast<size_t>(lower - 'a')];
}

uint8_t PinyinUserTwin::personalizedTopKeys(
    const PinyinTapHint &hint, bool isLandscape,
    std::array<PinyinTapCandidate, PinyinTapHint::MaxCandidates> &out,
    char prevCh) const {
    if (!d->enabled || !d->channels[3].enabled || d->channels[3].trust <= 0.05F ||
        !hint.hasNormPos || !hasLearnedMotorModel(isLandscape)) {
        return 0;
    }
    std::array<std::pair<char, float>, 26> scored{};
    size_t nScored = 0;
    float minNll = 1e9F;
    for (char c = 'a'; c <= 'z'; ++c) {
        auto p = canonicalQwertyPos(c);
        if (!p || std::abs(hint.normX - p->x) > 1.85F ||
            std::abs(hint.normY - p->y) > 1.55F) {
            continue;
        }
        const float nll = d->trustBlendedMotorKeyNll(
            isLandscape, c, prevCh, hint.normX, hint.normY, hint.dtMs);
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
        scored.begin(), scored.begin() + static_cast<ptrdiff_t>(k),
        scored.begin() + static_cast<ptrdiff_t>(nScored),
        [](const auto &a, const auto &b) { return a.second < b.second; });
    for (size_t i = 0; i < k; ++i) {
        out[i] = PinyinTapCandidate{
            scored[i].first,
            std::clamp(scored[i].second - minNll, 0.0F, 10.0F)};
    }
    return static_cast<uint8_t>(k);
}

bool PinyinUserTwin::hasLearnedMotorModel(bool isLandscape) const {
    if (!d->enabled || !d->channels[3].enabled || d->channels[3].trust <= 0.05F) {
        return false;
    }
    const bool driftMatchesPosture =
        (!d->hasSeenLandscape || d->lastLandscape == isLandscape);
    const bool hasDrift =
        driftMatchesPosture &&
        (std::abs(d->driftX) >= 0.04F || std::abs(d->driftY) >= 0.04F);
    const size_t activeGripIdx = static_cast<size_t>(d->currentGrip(isLandscape));
    return hasDrift || d->grips[activeGripIdx].hasLearned ||
           (!isLandscape && d->grips[0].hasLearned);
}

size_t PinyinUserTwin::learnedMotorKeyCount(bool isLandscape) const {
    if (!d->enabled || !d->channels[3].enabled) {
        return 0;
    }
    const size_t activeGripIdx = static_cast<size_t>(d->currentGrip(isLandscape));
    size_t count = 0;
    for (size_t ci = 0; ci < 26; ++ci) {
        if (d->grips[activeGripIdx].keys[ci].samples > 0.0F ||
            (!isLandscape && d->grips[0].keys[ci].samples > 0.0F)) {
            ++count;
        }
    }
    return count;
}

PinyinUserTwin::MotorKeySnapshot
PinyinUserTwin::motorKeySnapshot(char c, bool isLandscape) const {
    MotorKeySnapshot out;
    const char lc = toLowerAscii(c);
    if (!isLowerAscii(lc)) {
        return out;
    }
    const size_t ci = static_cast<size_t>(lc - 'a');
    const size_t gripIdx = static_cast<size_t>(d->currentGrip(isLandscape));
    const auto &g = d->grips[gripIdx].keys[ci];
    out.meanDx = g.meanDx;
    out.meanDy = g.meanDy;
    out.varX = g.varX;
    out.varY = g.varY;
    out.covXY = g.covXY;
    out.samples = g.samples;
    if (!isLandscape && gripIdx != 0 && d->grips[0].hasLearned) {
        const auto &bg = d->grips[0].keys[ci];
        if (bg.samples > 0.0F) {
            const float w = g.samples / (g.samples + 5.0F);
            out.meanDx = w * out.meanDx + (1.0F - w) * bg.meanDx;
            out.meanDy = w * out.meanDy + (1.0F - w) * bg.meanDy;
            out.varX = w * out.varX + (1.0F - w) * bg.varX;
            out.varY = w * out.varY + (1.0F - w) * bg.varY;
            out.covXY = w * out.covXY + (1.0F - w) * bg.covXY;
            out.samples = std::max(out.samples, bg.samples);
        }
    }
    return out;
}

std::pair<float, float>
PinyinUserTwin::motorKeyGaussianMean(char c, bool isLandscape) const {
    const auto s = motorKeySnapshot(c, isLandscape);
    return {s.meanDx, s.meanDy};
}

std::tuple<float, float, float>
PinyinUserTwin::motorKeyGaussianCov(char c, bool isLandscape) const {
    const auto s = motorKeySnapshot(c, isLandscape);
    return {s.varX, s.varY, s.covXY};
}

std::vector<PinyinUserTwin::SlotSuggestion>
PinyinUserTwin::matchSlotTemplates(std::string_view beforeText,
                                   std::string_view rawInput,
                                   size_t maxResults) const {
    std::vector<SlotSuggestion> out;
    if (!d->enabled || !d->channels[4].enabled || d->channels[4].trust <= 0.10F ||
        beforeText.empty() || maxResults == 0) {
        return out;
    }
    const std::string pat = normalizeTypedSlotPattern(beforeText);
    if (pat.empty()) {
        return out;
    }
    auto it = d->slotTable.find(pat);
    if (it == d->slotTable.end()) {
        return out;
    }
    const uint64_t now = std::max(nowEpochSec(), d->lastEventSec);
    for (const auto &e : it->second) {
        if (e.hits < 2 ||
            !e.scope.visibleIn(d->activeAppHash, d->activeAppIsolated)) {
            continue;
        }
        if (!rawInput.empty() && !spellsPrefixOrFull(rawInput, e.pinyin)) {
            continue;
        }
        const float ageDays =
            static_cast<float>(ageSec(now, e.lastSec)) / kDaySec;
        const float sc =
            std::log1p(e.strength * std::exp(-ageDays / 30.0F)) *
            (e.distinctDays >= 2 ? 1.20F : 0.85F) * d->channels[4].trust;
        if (sc >= 0.25F) {
            out.push_back(SlotSuggestion{e.word, e.pinyin, pat, sc, e.hits});
        }
    }
    std::sort(out.begin(), out.end(), [](const auto &a, const auto &b) {
        return a.score != b.score ? a.score > b.score : a.word < b.word;
    });
    if (out.size() > maxResults) {
        out.resize(maxResults);
    }
    return out;
}

std::vector<PinyinUserTwin::PhraseProposal>
PinyinUserTwin::phraseProposals(size_t maxResults) const {
    std::vector<PhraseProposal> out;
    if (!d->enabled || maxResults == 0) {
        return out;
    }
    for (const auto &[word, he] : d->memory().words) {
        if (he.dismissedProposal || he.distinctDays < 2 || he.tables < 3.0F ||
            he.count < 3.0F) {
            continue;
        }
        const size_t cp = utf8Count(word);
        if (cp < 3 || cp > 14 || !containsHan(word)) {
            continue;
        }
        out.push_back(PhraseProposal{word, he.pinyin,
                                     static_cast<int>(std::lround(he.count)),
                                     he.distinctDays, he.timeBandMask});
    }
    std::sort(out.begin(), out.end(), [](const auto &a, const auto &b) {
        if (a.distinctDays != b.distinctDays) {
            return a.distinctDays > b.distinctDays;
        }
        return a.hits > b.hits;
    });
    if (out.size() > maxResults) {
        out.resize(maxResults);
    }
    return out;
}

void PinyinUserTwin::dismissPhraseProposal(std::string_view text) {
    auto m = d->memories.find(d->wordScope());
    if (m == d->memories.end()) return;
    auto &words = m->second.words;
    if (auto it = words.find(text); it != words.end()) {
        it->second.dismissedProposal = true;
    }
}

std::vector<PinyinUserTwin::JianpinSuggestion>
PinyinUserTwin::proactiveJianpinMatches(std::string_view rawInput,
                                        size_t maxResults) const {
    std::vector<JianpinSuggestion> out;
    if (!d->enabled || maxResults == 0 || rawInput.size() < 2 ||
        rawInput.size() > 5 || d->memory().words.empty()) {
        return out;
    }
    for (char c : rawInput) {
        if (!isLowerAscii(c)) {
            return out;
        }
    }
    d->ensureJianpinIndex();
    auto idxIt = d->jianpinIndex.find(rawInput);
    if (idxIt == d->jianpinIndex.end() || idxIt->second.empty()) {
        return out;
    }
    const uint64_t refNow = std::max(nowEpochSec(), d->lastEventSec);
    for (const auto &word : idxIt->second) {
        auto hit = d->memory().words.find(word);
        if (hit == d->memory().words.end()) {
            continue;
        }
        const auto &he = hit->second;
        if (!Impl::isDurableHpyp(he) || he.pinyin.empty()) {
            continue;
        }
        const float ageDays =
            static_cast<float>(ageSec(refNow, he.lastSec)) / kDaySec;
        const float recencyDecay = std::exp(-ageDays / 90.0F);
        const float twinBonus = scoreCandidateTwinFast(word, refNow);
        const float sc =
            (std::log1p(he.count) * 0.65F +
             static_cast<float>(std::min(he.distinctDays, 10)) * 0.42F) *
                recencyDecay +
            twinBonus * 0.90F;
        if (sc >= 0.70F) {
            out.push_back(JianpinSuggestion{
                word, he.pinyin, sc, static_cast<int>(std::lround(he.count)),
                he.distinctDays});
        }
    }
    std::sort(out.begin(), out.end(), [](const auto &a, const auto &b) {
        return a.score != b.score ? a.score > b.score : a.word < b.word;
    });
    if (out.size() > maxResults) {
        out.resize(maxResults);
    }
    return out;
}

std::vector<std::string>
PinyinUserTwin::durableOpenerCandidates(uint8_t timeBand,
                                        size_t maxResults) const {
    std::vector<std::string> out;
    if (!d->enabled || maxResults == 0 || d->memory().words.empty()) {
        return out;
    }
    const uint8_t tb = timeBand & 7U;
    const uint64_t refNow = std::max(nowEpochSec(), d->lastEventSec);
    std::vector<std::pair<std::string, float>> scored;
    for (const auto &[w, he] : d->memory().words) {
        const bool durable =
            (he.count >= 3.0F && he.distinctDays >= 2) || he.count >= 6.0F;
        if (!durable || he.dismissedOpener || !containsHan(w) ||
            isCommonStopword(w)) {
            continue;
        }
        const size_t cp = utf8Count(w);
        if (cp < 2 || cp > 8) {
            continue;
        }
        const float ageDays =
            static_cast<float>(ageSec(refNow, he.lastSec)) / kDaySec;
        const float timeAff = scoreOpenerTimeBand(w, tb);
        const float topicAff = scoreTopicWord(w);
        const float sc = (timeAff * 1.15F + topicAff * 0.55F +
                          std::log1p(he.count) * 0.18F) *
                         std::exp(-ageDays / 60.0F);
        if (sc >= 0.45F) {
            scored.emplace_back(w, sc);
        }
    }
    std::sort(scored.begin(), scored.end(), [](const auto &a, const auto &b) {
        return a.second != b.second ? a.second > b.second : a.first < b.first;
    });
    const size_t take = std::min(maxResults, scored.size());
    out.reserve(take);
    for (size_t i = 0; i < take; ++i) {
        out.push_back(std::move(scored[i].first));
    }
    return out;
}

bool PinyinUserTwin::dismissOpener(std::string_view word) {
    if (word.empty()) {
        return false;
    }
    auto it = d->memories.find(d->wordScope());
    if (it == d->memories.end()) {
        return false;
    }
    if (auto wit = it->second.words.find(word); wit != it->second.words.end()) {
        wit->second.dismissedOpener = true;
        ++d->revision;
        return true;
    }
    return false;
}

// =============================================================================
// Introspection
// =============================================================================
int PinyinUserTwin::activePersonaId() const {
    const int idx = d->dominantPersonaIndex();
    return idx >= 0 ? d->personas[static_cast<size_t>(idx)].id : 0;
}

float PinyinUserTwin::activePersonaBelief() const {
    const int idx = d->dominantPersonaIndex();
    return idx >= 0 ? d->belief[static_cast<size_t>(idx)] : 0.0F;
}

size_t PinyinUserTwin::personaCount() const { return d->personas.size(); }

size_t PinyinUserTwin::embeddingDimension() { return kEmbedDim; }
size_t PinyinUserTwin::semanticVocabSize() const { return d->semNodes.size(); }

size_t PinyinUserTwin::activePhonologyRuleCount() const {
    size_t c = 0;
    for (size_t i = 0; i < kPhonologyCatalog.size(); ++i) {
        const auto &st = d->phonology[i];
        if (!st.blocked && st.errors >= 2.5F &&
            (st.distinctWords >= 2 || st.errors >= 4.0F)) {
            const float opp = std::max(st.opportunities, st.errors);
            if ((st.errors + 0.5F) / (opp + 5.5F) >= 0.14F) {
                ++c;
            }
        }
    }
    return c;
}

size_t PinyinUserTwin::slotTemplateCount() const {
    size_t c = 0;
    for (const auto &[_, vec] : d->slotTable) {
        for (const auto &e : vec) {
            if (e.hits >= 2) ++c;
        }
    }
    return c;
}

MotorGrip PinyinUserTwin::inferredGrip() const {
    return d->currentGrip(d->lastLandscape);
}

float PinyinUserTwin::gripConfidence() const {
    if (d->lastLandscape) {
        return 1.0F;
    }
    return std::max({d->portraitGripBelief[0], d->portraitGripBelief[1],
                     d->portraitGripBelief[2]});
}

std::pair<float, float> PinyinUserTwin::sessionDrift() const {
    return {d->driftX, d->driftY};
}

std::pair<float, float> PinyinUserTwin::coarticulationCoeff() const {
    const auto &slot =
        d->grips[static_cast<size_t>(d->currentGrip(d->lastLandscape))];
    return {slot.alphaX, slot.alphaY};
}

float PinyinUserTwin::channelTrust(std::string_view channel) const {
    const int idx = Impl::channelIndex(channel);
    if (idx < 0) return 1.0F;
    return d->channels[static_cast<size_t>(idx)].trust;
}

uint64_t PinyinUserTwin::revision() const { return d->revision; }

uint64_t PinyinUserTwin::motorRevision() const { return d->motorRevision; }

// =============================================================================
// Surgical Unlearning & Cleanup
// =============================================================================
void PinyinUserTwin::forgetWord(std::string_view word) {
    if (word.empty()) return;
    const std::string key(word);
    for (auto &[_, m] : d->memories) {
        if (auto it = m.words.find(key); it != m.words.end()) {
            m.subtract(it->second);
            m.words.erase(it);
            d->jianpinIndexDirty = true;
        }
    }
    std::erase_if(d->memories, [](const auto &p) { return p.second.words.empty(); });
    for (auto &p : d->personas) {
        if (auto it = p.wordMass.find(key); it != p.wordMass.end()) {
            p.totalWordMass = std::max(0.0F, p.totalWordMass - it->second);
            p.wordMass.erase(it);
        }
    }
    d->semNodes.erase(key);
    std::erase(d->semVocabOrder, key);
    for (auto &[_, nd] : d->semNodes) {
        std::erase_if(nd.directCooc,
                      [&](const auto &kv) { return kv.first == word; });
    }
    std::erase_if(d->sessionWindow,
                  [&](const auto &ww) { return ww.word == word; });
    std::erase_if(d->pendingCoocPairs,
                  [&](const auto &cp) { return cp.a == word || cp.b == word; });
    std::erase(d->novelBufferWords, key);
    if (!d->lastPulseText.empty() &&
        d->lastPulseText.find(word) != std::string::npos) {
        d->lastPulseText.clear();
    }
    for (auto it = d->slotTable.begin(); it != d->slotTable.end();) {
        // Also purge patterns whose Han anchor contains the forgotten word.
        if (it->first.find(word) != std::string::npos) {
            it = d->slotTable.erase(it);
            continue;
        }
        std::erase_if(it->second,
                      [&](const auto &se) { return se.word == word; });
        if (it->second.empty()) {
            it = d->slotTable.erase(it);
        } else {
            ++it;
        }
    }
    d->activeCtxDirty = true;
    d->sceneProtosDirty = true;
    d->lastUndo.valid = false;
    ++d->revision;
}

bool PinyinUserTwin::forgetPersona(int personaId) {
    for (size_t i = 0; i < d->personas.size(); ++i) {
        if (d->personas[i].id == personaId) {
            d->personas.erase(d->personas.begin() + static_cast<ptrdiff_t>(i));
            for (size_t k = i; k + 1 < kMaxPersonas; ++k) {
                d->belief[k] = d->belief[k + 1];
            }
            d->belief[kMaxPersonas - 1] = 0.0F;
            d->normalizeBelief();
            d->lastUndo.valid = false;
            ++d->revision;
            return true;
        }
    }
    return false;
}

bool PinyinUserTwin::renamePersona(int personaId, std::string_view label) {
    std::string clean;
    clean.reserve(std::min<size_t>(label.size(), 48));
    if (fcitx::utf8::validate(label)) {
        size_t pos = 0;
        while (pos < label.size()) {
            uint32_t cp = 0;
            const char *next = fcitx::utf8::getNextChar(
                label.data() + pos, label.data() + label.size(), &cp);
            const size_t len = static_cast<size_t>(next - (label.data() + pos));
            if (len == 0) break;
            if (cp >= 0x20 && cp != 0x7F && cp != '\t' && cp != '\r' &&
                cp != '\n') {
                if (clean.size() + len > 48) break;
                clean.append(label.data() + pos, len);
            }
            pos += len;
        }
    }
    for (auto &p : d->personas) {
        if (p.id == personaId) {
            p.customLabel = std::move(clean);
            ++d->revision;
            return true;
        }
    }
    return false;
}

bool PinyinUserTwin::pinPersona(int personaId, bool pinned) {
    for (auto &p : d->personas) {
        if (p.id == personaId) {
            p.pinned = pinned;
            ++d->revision;
            return true;
        }
    }
    return false;
}

bool PinyinUserTwin::forgetPhonologyRule(uint16_t ruleId) {
    for (size_t i = 0; i < kPhonologyCatalog.size(); ++i) {
        if (kPhonologyCatalog[i].id == ruleId) {
            d->phonology[i] = Impl::PhonologyStat{};
            d->phonology[i].blocked = true;
            ++d->revision;
            ++d->motorRevision;
            return true;
        }
    }
    return false;
}

bool PinyinUserTwin::unblockPhonologyRule(uint16_t ruleId) {
    for (size_t i = 0; i < kPhonologyCatalog.size(); ++i) {
        if (kPhonologyCatalog[i].id == ruleId) {
            if (!d->phonology[i].blocked) {
                return false;
            }
            d->phonology[i].blocked = false;
            ++d->revision;
            ++d->motorRevision;
            return true;
        }
    }
    return false;
}

void PinyinUserTwin::resetMotorTwin() { d->resetMotor(); }

void PinyinUserTwin::clearApp(std::string_view app) {
    if (app.empty()) return;
    const std::string key(app);
    const uint32_t appHash = fnv1a32NonZero(app);
    for (auto &p : d->personas) {
        if (auto it = p.appMass.find(key); it != p.appMass.end()) {
            p.totalAppMass = std::max(0.0F, p.totalAppMass - it->second);
            p.appMass.erase(it);
        }
    }
    // Purge all words exclusively learned inside this isolated app!
    std::unordered_set<std::string> purgedWords;
    if (auto removed = d->memories.extract(appHash); !removed.empty()) {
        for (const auto &[word, _] : removed.mapped().words)
            purgedWords.insert(word);
        d->jianpinIndexDirty = true;
    }
    for (auto it = d->semNodes.begin(); it != d->semNodes.end();) {
        if (it->second.scope.removeOwner(appHash)) {
            purgedWords.insert(it->first);
            it = d->semNodes.erase(it);
        } else {
            ++it;
        }
    }
    // Keep graph and persona data still owned by another scope.
    std::erase_if(purgedWords, [&](const std::string &word) {
        if (d->semNodes.contains(word)) return true;
        return std::ranges::any_of(d->memories, [&](const auto &p) {
            return p.second.words.contains(word);
        });
    });
    if (!purgedWords.empty()) {
        std::erase_if(d->semVocabOrder, [&](const std::string &w) {
            return purgedWords.contains(w);
        });
        for (auto &[_, nd] : d->semNodes) {
            std::erase_if(nd.directCooc, [&](const auto &kv) {
                return purgedWords.contains(kv.first);
            });
        }
        for (auto &p : d->personas) {
            for (const auto &w : purgedWords) {
                if (auto wit = p.wordMass.find(w); wit != p.wordMass.end()) {
                    p.totalWordMass =
                        std::max(0.0F, p.totalWordMass - wit->second);
                    p.wordMass.erase(wit);
                }
            }
        }
    }
    std::erase_if(d->sessionWindow, [&](const Impl::WindowWord &ww) {
        return (ww.isolated && ww.scopeHash == appHash) ||
               purgedWords.contains(ww.word);
    });
    std::erase_if(d->pendingCoocPairs, [&](const Impl::CoocPair &cp) {
        return (cp.isolated && cp.scopeHash == appHash) ||
               purgedWords.contains(cp.a) || purgedWords.contains(cp.b);
    });
    for (auto it = d->slotTable.begin(); it != d->slotTable.end();) {
        std::erase_if(it->second, [&](Impl::SlotEntry &se) {
            return se.scope.removeOwner(appHash);
        });
        if (it->second.empty()) {
            it = d->slotTable.erase(it);
        } else {
            ++it;
        }
    }
    if (d->lastPulseApp == app) {
        d->lastPulseApp.clear();
        d->lastPulseText.clear();
    }
    if (d->lastApp == app) {
        d->lastApp.clear();
    }
    if (!purgedWords.empty()) {
        std::erase_if(d->novelBufferWords,
                      [&](const std::string &w) { return purgedWords.contains(w); });
    }
    d->activeCtxDirty = true;
    d->sceneProtosDirty = true;
    d->lastUndo.valid = false;
    ++d->revision;
}

void PinyinUserTwin::mergeApp(std::string_view from, std::string_view to,
                              bool targetIsolated) {
    if (from.empty() || to.empty() || from == to) return;
    const std::string fk(from);
    const std::string tk(to);
    const uint32_t fromHash = fnv1a32NonZero(from);
    const uint32_t toHash = fnv1a32NonZero(to);
    for (auto &p : d->personas) {
        if (auto it = p.appMass.find(fk); it != p.appMass.end()) {
            const float mass = it->second;
            p.appMass.erase(it);
            p.appMass[tk] += mass;
        }
    }
    if (auto src = d->memories.extract(fromHash); !src.empty()) {
        auto &dest = d->memories[targetIsolated ? toHash : 0];
        for (auto &[word, he] : src.mapped().words) {
            if (auto it = dest.words.find(word); it != dest.words.end()) {
                const auto &old = it->second;
                he.count = std::min(500.f, old.count + he.count);
                he.tables = std::min(255.f, old.tables + he.tables);
                he.timeBandMask |= old.timeBandMask;
                for (size_t bi = 0; bi < kTimeBandCount; ++bi) {
                    const int sumH = static_cast<int>(he.timeBandHits[bi]) +
                                     static_cast<int>(old.timeBandHits[bi]);
                    he.timeBandHits[bi] =
                        static_cast<uint8_t>(std::min(255, sumH));
                }
                he.distinctDays = std::max(he.distinctDays, old.distinctDays);
                he.dismissedProposal |= old.dismissedProposal;
                he.dismissedOpener |= old.dismissedOpener;
                if (he.pinyin.empty()) he.pinyin = old.pinyin;
                if (he.lastSec < old.lastSec) {
                    he.lastSec = old.lastSec;
                    he.lastDay = old.lastDay;
                    he.burst = old.burst;
                }
            }
            dest.put(word, std::move(he));
        }
        d->jianpinIndexDirty = true;
    }
    d->lastUndo.valid = false;
    std::erase_if(d->pendingCoocPairs, [&](const auto &p) {
        return p.isolated && p.scopeHash == fromHash;
    });
    std::erase_if(d->sessionWindow, [&](const auto &w) {
        return w.isolated && w.scopeHash == fromHash;
    });
    for (auto &[_, nd] : d->semNodes) {
        nd.scope.replaceOwner(fromHash, toHash, targetIsolated);
    }
    for (auto &[_, vec] : d->slotTable) {
        for (auto &se : vec) {
            se.scope.replaceOwner(fromHash, toHash, targetIsolated);
        }
    }
    d->activeCtxDirty = true;
    d->sceneProtosDirty = true;
    ++d->revision;
}

void PinyinUserTwin::clear() {
    auto fresh = std::make_unique<Impl>();
    fresh->enabled = d->enabled;
    for (size_t i = 0; i < d->channels.size(); ++i) {
        fresh->channels[i].enabled = d->channels[i].enabled;
    }
    fresh->revision = d->revision + 1;
    fresh->motorRevision = d->motorRevision + 1;
    fresh->activeAppHash = d->activeAppHash;
    fresh->activeAppIsolated = d->activeAppIsolated;
    d = std::move(fresh);
}

// =============================================================================
// Persistence ("TW\t..." tagged lines inside LIBIME_PERSONAL_V8)
// =============================================================================
void PinyinUserTwin::save(std::ostream &out) const {
    out << "TW\topts " << (d->enabled ? 1 : 0) << ' ' << d->totalTwinCommits
        << ' ' << d->nextPersonaId << ' ' << d->intraDtMean << ' '
        << d->intraDtVar << ' ' << d->dtSamples;
    for (const auto &c : d->channels) {
        out << ' ' << (c.enabled ? 1 : 0) << ' ' << c.trust << ' ' << c.trials
            << ' ' << c.wins << ' ' << c.hurts;
    }
    out << ' ' << d->lastCoocDecayEpochSec << ' ' << d->corrRegretEma << '\n';

    // Save learned online pairwise rerank weights (only when non-default)
    for (size_t m = 0; m < Impl::kRerankModes; ++m) {
        bool nonDefault = false;
        for (size_t c = 0; c < Impl::kRerankChannels; ++c) {
            if (std::abs(d->rerankWeights[m][c] - 1.0F) > 1e-3F) {
                nonDefault = true;
                break;
            }
        }
        if (!nonDefault) continue;
        out << "TW\trw " << m;
        for (size_t c = 0; c < Impl::kRerankChannels; ++c) {
            out << ' ' << d->rerankWeights[m][c];
        }
        out << '\n';
    }

    // Save HPYP durable entries (tables >= 2 or count >= 2 or dismissed)
    for (const auto &[owner, m] : d->memories) {
        ScopeTag scope;
        scope.mark(owner, owner != 0);
        for (const auto &[w, he] : m.words) {
            if (he.count < 2.0F && !he.dismissedProposal && !he.dismissedOpener) {
                continue;
            }
            const int dismFlags = (he.dismissedProposal ? 1 : 0) |
                                  (he.dismissedOpener ? 2 : 0);
            out << "TW\thpyp " << std::quoted(w) << ' ' << std::quoted(he.pinyin)
                << ' ' << he.count << ' ' << he.tables << ' ' << he.distinctDays
                << ' ' << he.lastDay << ' ' << he.lastSec << ' '
                << static_cast<unsigned int>(he.timeBandMask) << ' '
                << dismFlags << ' ' << scope.serialize();
            if (he.totalTimeBandHits() > 0U) {
                out << " tb=";
                for (size_t bi = 0; bi < kTimeBandCount; ++bi) {
                    if (bi > 0) out << ',';
                    out << static_cast<unsigned int>(he.timeBandHits[bi]);
                }
            }
            out << '\n';
        }
    }

    // Save Latent Personas (write 0.50F placeholder in retired puncDropRate slot
    // for wire-format compatibility with existing V8 profiles).
    for (const auto &p : d->personas) {
        if (p.commits < 2.0F && !p.pinned) continue;
        out << "TW\tpersona " << p.id << ' ' << p.commits << ' ' << p.lastSec
            << ' ' << p.avgChars << ' ' << p.mixedRate << ' ' << p.jianpinRate
            << ' ' << 0.50F << ' ' << p.cadenceMs << ' '
            << p.chooseLatencyMs << ' ' << p.undoRate;
        for (float t : p.timeMass) out << ' ' << t;
        for (float r : p.roleMass) out << ' ' << r;
        out << ' ' << (p.pinned ? 1 : 0) << ' ' << std::quoted(p.customLabel)
            << '\n';
        for (const auto &[app, m] : p.appMass) {
            if (m >= 0.5F) {
                out << "TW\tpapp " << p.id << ' ' << std::quoted(app) << ' ' << m
                    << '\n';
            }
        }
        // Top 96 words per persona
        std::vector<std::pair<std::string_view, float>> topW;
        topW.reserve(p.wordMass.size());
        for (const auto &[w, m] : p.wordMass) {
            if (m >= 0.8F) topW.emplace_back(w, m);
        }
        if (topW.size() > 96) {
            std::partial_sort(topW.begin(), topW.begin() + 96, topW.end(),
                              [](const auto &a, const auto &b) {
                                  return a.second > b.second;
                              });
            topW.resize(96);
        }
        for (const auto &[w, m] : topW) {
            out << "TW\tpword " << p.id << ' ' << std::quoted(w) << ' ' << m
                << '\n';
        }
        if (p.centroidMass >= 1.0F) {
            out << "TW\tpcent " << p.id << ' ' << p.centroidMass;
            Embedding packed;
            float dummyInv = 0.0F;
            packDynamicInt8(p.centroid, packed, dummyInv);
            writeEmbedding(out, packed);
            out << '\n';
        }
    }

    // Save int8 Private Semantic Nodes in two passes:
    // Pass 1: all `sem` nodes so Pass 2 `cooc` edges always resolve both endpoints!
    for (const auto &[w, nd] : d->semNodes) {
        if (nd.updates < 2) continue;
        out << "TW\tsem " << std::quoted(w) << ' ' << nd.updates << ' '
            << nd.unigram << ' ' << nd.lastSec;
        writeEmbedding(out, nd.vec, nd.scope.serialize());
        out << '\n';
    }
    // Pass 2: all `cooc` edges between saved semantic nodes (preserving
    // surviving asymmetric half-edges after top-8 eviction without duplicating
    // symmetric edges).
    for (const auto &[w, nd] : d->semNodes) {
        if (nd.updates < 2) continue;
        for (const auto &[nb, wt] : nd.directCooc) {
            if (wt < 1.2F) continue;
            auto nbit = d->semNodes.find(nb);
            if (nbit == d->semNodes.end() || nbit->second.updates < 2) {
                continue;
            }
            if (!(w < nb)) {
                bool hasRev = false;
                for (const auto &rkv : nbit->second.directCooc) {
                    if (rkv.first == w && rkv.second >= 1.2F) {
                        hasRev = true;
                        break;
                    }
                }
                if (hasRev) continue;
            }
            out << "TW\tcooc " << std::quoted(w) << ' ' << std::quoted(nb) << ' '
                << wt << '\n';
        }
    }

    // Save 4-Grip Gaussians + Co-articulation
    for (size_t g = 0; g < d->grips.size(); ++g) {
        const auto &slot = d->grips[g];
        if (!slot.hasLearned) continue;
        out << "TW\tgcoart " << g << ' ' << slot.alphaX << ' ' << slot.alphaY
            << ' ' << slot.coartSamples << '\n';
        for (size_t k = 0; k < 26; ++k) {
            const auto &kg = slot.keys[k];
            if (kg.samples > 0.0F) {
                out << "TW\tgkey " << g << ' ' << static_cast<char>('a' + k)
                    << ' ' << kg.meanDx << ' ' << kg.meanDy << ' ' << kg.varX
                    << ' ' << kg.varY << ' ' << kg.covXY << ' ' << kg.samples
                    << '\n';
            }
        }
    }

    // Save EM Soft Phonology Stats (including distinct wordHashes so reload
    // cannot double-count the same word toward distinctWords).
    for (size_t ri = 0; ri < kPhonologyCatalog.size(); ++ri) {
        const auto &st = d->phonology[ri];
        if (st.errors < 0.5F && !st.blocked) continue;
        const uint8_t dw =
            static_cast<uint8_t>(std::min<size_t>(st.distinctWords, st.wordHashes.size()));
        out << "TW\tphon " << kPhonologyCatalog[ri].id << ' ' << st.errors
            << ' ' << st.opportunities << ' ' << st.distinctDays << ' '
            << st.lastDay << ' ' << static_cast<int>(dw) << ' '
            << (st.blocked ? 1 : 0);
        for (uint8_t wi = 0; wi < dw; ++wi) {
            out << ' ' << st.wordHashes[wi];
        }
        out << '\n';
    }

    // Save Typed-Slot Templates
    for (const auto &[pat, vec] : d->slotTable) {
        for (const auto &e : vec) {
            if (e.hits < 2) continue;
            out << "TW\tslot " << std::quoted(pat) << ' ' << std::quoted(e.word)
                << ' ' << std::quoted(e.pinyin) << ' ' << e.hits << ' '
                << e.distinctDays << ' ' << e.lastDay << ' ' << e.lastSec << ' '
                << e.strength << ' ' << e.scope.serialize() << '\n';
        }
    }
}

void PinyinUserTwin::loadRecord(std::istream &in) {
    std::string kind;
    if (!(in >> kind)) {
        return;
    }
    if (kind == "opts") {
        int en = 1;
        if (in >> en >> d->totalTwinCommits >> d->nextPersonaId >>
            d->intraDtMean >> d->intraDtVar >> d->dtSamples) {
            d->enabled = (en != 0);
            if (!std::isfinite(d->intraDtMean)) d->intraDtMean = 140.0F;
            if (!std::isfinite(d->intraDtVar)) d->intraDtVar = 2500.0F;
            if (!std::isfinite(d->dtSamples)) d->dtSamples = 0.0F;
            d->intraDtMean = std::clamp(d->intraDtMean, 30.0F, 600.0F);
            d->intraDtVar = std::clamp(d->intraDtVar, 225.0F, 16000.0F);
            d->dtSamples = std::clamp(d->dtSamples, 0.0F, 200.0F);
            for (auto &c : d->channels) {
                int ce = 1;
                if (in >> ce >> c.trust >> c.trials >> c.wins >> c.hurts) {
                    c.enabled = (ce != 0);
                    c.trust = std::isfinite(c.trust)
                                  ? std::clamp(c.trust, 0.0F, 1.35F)
                                  : 1.0F;
                }
            }
            uint64_t decayTs = 0;
            if (in >> decayTs) {
                d->lastCoocDecayEpochSec = decayTs;
                float regret = 0.0F;
                if (in >> regret && std::isfinite(regret)) {
                    d->corrRegretEma = std::clamp(regret, -0.20F, 0.50F);
                }
            }
            ++d->motorRevision;
        }
    } else if (kind == "hpyp") {
        std::string w, py;
        Impl::HpypEntry he;
        unsigned int mask = 0;
        int dism = 0;
        if (in >> std::quoted(w) >> std::quoted(py) >> he.count >> he.tables >>
            he.distinctDays >> he.lastDay >> he.lastSec >> mask >> dism) {
            std::string scopeStr;
            ScopeTag scope;
            if (in >> scopeStr) scope = ScopeTag::deserialize(scopeStr);
            else scope.shared = true;
            std::string extraTok;
            if (in >> extraTok && extraTok.starts_with("tb=")) {
                std::string_view sv(extraTok.data() + 3, extraTok.size() - 3);
                size_t bi = 0;
                while (!sv.empty() && bi < kTimeBandCount) {
                    const size_t comma = sv.find(',');
                    const auto part = sv.substr(0, comma);
                    unsigned int v = 0;
                    for (char ch : part) {
                        if (ch >= '0' && ch <= '9') {
                            v = std::min(255U, v * 10U + static_cast<unsigned int>(ch - '0'));
                        }
                    }
                    he.timeBandHits[bi++] = static_cast<uint8_t>(v);
                    if (comma == std::string_view::npos) break;
                    sv.remove_prefix(comma + 1);
                }
            }
            if (isSafeToken(w, 16) && std::isfinite(he.count) &&
                std::isfinite(he.tables) && he.count >= 0.0F &&
                he.tables >= 0.0F && d->wordCount() < kMaxHpypWords) {
                he.count = std::clamp(he.count, 0.0F, 500.0F);
                he.tables = std::clamp(he.tables, 0.0F, 255.0F);
                he.distinctDays = std::clamp(he.distinctDays, 0, 255);
                he.pinyin = std::move(py);
                he.timeBandMask = static_cast<uint8_t>(mask & 0xFFU);
                he.dismissedProposal = ((dism & 1) != 0);
                he.dismissedOpener = ((dism & 2) != 0);
                // Legacy S entries belong only to the shared pool. Never
                // infer additional owners from a shared record.
                if (scope.shared) d->memories[0].put(w, he);
                for (auto owner : scope.isolatedOwners) {
                    if (d->wordCount() >= kMaxHpypWords) break;
                    d->memories[owner].put(w, he);
                }
                d->jianpinIndexDirty = true;
            }
        }
    } else if (kind == "persona") {
        if (d->personas.size() >= kMaxPersonas) return;
        Impl::Persona p;
        float ignoredPuncDrop = 0.50F;
        if (in >> p.id >> p.commits >> p.lastSec >> p.avgChars >> p.mixedRate >>
            p.jianpinRate >> ignoredPuncDrop >> p.cadenceMs >>
            p.chooseLatencyMs >> p.undoRate) {
            for (float &t : p.timeMass) {
                if (!(in >> t) || !std::isfinite(t) || t < 0.0F) t = 0.0F;
            }
            for (float &r : p.roleMass) {
                if (!(in >> r) || !std::isfinite(r) || r < 0.0F) r = 0.0F;
            }
            int pinFlag = 0;
            std::string customLbl;
            if (in >> pinFlag) {
                p.pinned = (pinFlag != 0);
                if (in >> std::quoted(customLbl)) {
                    p.customLabel = std::move(customLbl);
                }
            }
            if (p.id > 0 && std::isfinite(p.commits) && p.commits > 0.0F) {
                p.avgChars = std::isfinite(p.avgChars)
                                 ? std::clamp(p.avgChars, 1.0F, 12.0F)
                                 : 2.2F;
                p.mixedRate = std::isfinite(p.mixedRate)
                                  ? std::clamp(p.mixedRate, 0.0F, 1.0F)
                                  : 0.05F;
                p.jianpinRate = std::isfinite(p.jianpinRate)
                                    ? std::clamp(p.jianpinRate, 0.0F, 1.0F)
                                    : 0.12F;
                p.cadenceMs = std::isfinite(p.cadenceMs)
                                  ? std::clamp(p.cadenceMs, 30.0F, 600.0F)
                                  : 155.0F;
                p.chooseLatencyMs =
                    std::isfinite(p.chooseLatencyMs)
                        ? std::clamp(p.chooseLatencyMs, 40.0F, 6000.0F)
                        : 450.0F;
                p.undoRate = std::isfinite(p.undoRate)
                                 ? std::clamp(p.undoRate, 0.0F, 0.50F)
                                 : 0.02F;
                d->nextPersonaId = std::max(d->nextPersonaId, p.id + 1);
                auto dup = std::find_if(
                    d->personas.begin(), d->personas.end(),
                    [&](const Impl::Persona &ex) { return ex.id == p.id; });
                if (dup != d->personas.end()) {
                    *dup = std::move(p);
                } else {
                    d->personas.push_back(std::move(p));
                }
                for (size_t i = 0; i < d->personas.size(); ++i) {
                    d->belief[i] = 1.0F / static_cast<float>(d->personas.size());
                }
            }
        }
    } else if (kind == "papp") {
        int pid = 0;
        std::string app;
        float m = 0.0F;
        if (in >> pid >> std::quoted(app) >> m && std::isfinite(m) && m > 0.0F) {
            for (auto &p : d->personas) {
                if (p.id == pid) {
                    if (auto old = p.appMass.find(app); old != p.appMass.end()) {
                        p.totalAppMass =
                            std::max(0.0F, p.totalAppMass - old->second);
                    }
                    p.appMass[std::move(app)] = m;
                    p.totalAppMass += m;
                    break;
                }
            }
        }
    } else if (kind == "pword") {
        int pid = 0;
        std::string w;
        float m = 0.0F;
        if (in >> pid >> std::quoted(w) >> m && std::isfinite(m) && m > 0.0F &&
            isSafeToken(w, 16)) {
            for (auto &p : d->personas) {
                if (p.id == pid &&
                    (p.wordMass.size() < kMaxPersonaWords ||
                     p.wordMass.contains(w))) {
                    if (auto old = p.wordMass.find(w); old != p.wordMass.end()) {
                        p.totalWordMass =
                            std::max(0.0F, p.totalWordMass - old->second);
                    }
                    p.wordMass[std::move(w)] = m;
                    p.totalWordMass += m;
                    break;
                }
            }
        }
    } else if (kind == "pcent") {
        int pid = 0;
        float mass = 0.0F;
        if (in >> pid >> mass && std::isfinite(mass) && mass > 0.0F) {
            std::array<float, kEmbedDim> vec{};
            Embedding packed;
            if (!readEmbedding(in, packed)) return;
            float sq = 0.0F;
            for (size_t k = 0; k < kEmbedDim; ++k) {
                vec[k] = static_cast<float>(packed[k]) / 120.0F;
                sq += vec[k] * vec[k];
            }
            if (sq > 1e-6F) {
                const float inv = 1.0F / std::sqrt(sq);
                for (float &v : vec) v *= inv;
                for (auto &p : d->personas) {
                    if (p.id == pid) {
                        p.centroid = vec;
                        p.centroidMass = std::clamp(mass, 0.0F, 500.0F);
                        p.syncCentroidQ();
                        break;
                    }
                }
            }
        }
    } else if (kind == "sem") {
        std::string w;
        Impl::SemanticNode nd;
        if (in >> std::quoted(w) >> nd.updates >> nd.unigram >> nd.lastSec) {
            bool ok = isSafeToken(w, 12) && std::isfinite(nd.unigram) &&
                      nd.unigram >= 0.0F &&
                      (d->semNodes.size() < kMaxSemanticVocab ||
                       d->semNodes.contains(w));
            std::string scopeStr;
            if (ok && readEmbedding(in, nd.vec, &scopeStr)) {
                nd.invNorm = computeInvNorm(nd.vec);
                nd.scope = ScopeTag::deserialize(scopeStr);
                d->activeCtxDirty = true;
                d->sceneProtosDirty = true;
                if (!d->semNodes.contains(w)) {
                    d->semVocabOrder.push_back(w);
                }
                d->semNodes[std::move(w)] = std::move(nd);
            }
        }
    } else if (kind == "cooc") {
        std::string a, b;
        float wt = 0.0F;
        if (in >> std::quoted(a) >> std::quoted(b) >> wt &&
            std::isfinite(wt) && wt > 0.0F) {
            wt = std::min(32.0F, wt);
            auto ita = d->semNodes.find(a);
            auto itb = d->semNodes.find(b);
            if (ita != d->semNodes.end() && itb != d->semNodes.end()) {
                d->addDirectCooc(ita->second, b, wt);
                d->addDirectCooc(itb->second, a, wt);
                d->graphDirtyForReplay = true;
            }
        }
    } else if (kind == "gcoart") {
        size_t g = 0;
        float ax = 0.0F, ay = 0.0F, cs = 0.0F;
        if (in >> g >> ax >> ay >> cs && g < d->grips.size() &&
            std::isfinite(ax) && std::isfinite(ay) && std::isfinite(cs)) {
            d->grips[g].alphaX = std::clamp(ax, -kMaxCoartCoeff, kMaxCoartCoeff);
            d->grips[g].alphaY = std::clamp(ay, -kMaxCoartCoeff, kMaxCoartCoeff);
            d->grips[g].coartSamples = std::clamp(cs, 0.0F, 400.0F);
            d->grips[g].hasLearned = true;
            ++d->motorRevision;
        }
    } else if (kind == "gkey") {
        size_t g = 0;
        char ch = 0;
        Impl::GripKeyGaussian kg;
        if (in >> g >> ch >> kg.meanDx >> kg.meanDy >> kg.varX >> kg.varY >>
            kg.covXY >> kg.samples &&
            g < d->grips.size() && isLowerAscii(ch) &&
            std::isfinite(kg.meanDx) && std::isfinite(kg.meanDy) &&
            std::isfinite(kg.varX) && std::isfinite(kg.varY) &&
            std::isfinite(kg.covXY) && std::isfinite(kg.samples) &&
            kg.samples > 0.0F) {
            kg.meanDx = std::clamp(kg.meanDx, -kMaxPermMeanShift, kMaxPermMeanShift);
            kg.meanDy = std::clamp(kg.meanDy, -kMaxPermMeanShift, kMaxPermMeanShift);
            kg.samples = std::clamp(kg.samples, 0.0F, 100.0F);
            kg.refresh();
            d->grips[g].keys[static_cast<size_t>(ch - 'a')] = kg;
            d->grips[g].hasLearned = true;
            ++d->motorRevision;
        }
    } else if (kind == "phon") {
        uint16_t rid = 0;
        Impl::PhonologyStat st;
        int dw = 0, blk = 0;
        if (in >> rid >> st.errors >> st.opportunities >> st.distinctDays >>
            st.lastDay >> dw >> blk &&
            std::isfinite(st.errors) && std::isfinite(st.opportunities) &&
            st.errors >= 0.0F && st.opportunities >= 0.0F) {
            st.errors = std::min(500.0F, st.errors);
            st.opportunities = std::min(5000.0F, st.opportunities);
            for (size_t i = 0; i < kPhonologyCatalog.size(); ++i) {
                if (kPhonologyCatalog[i].id == rid) {
                    st.distinctWords = static_cast<uint8_t>(std::clamp(dw, 0, 8));
                    st.blocked = (blk != 0);
                    uint8_t loadedHashes = 0;
                    uint32_t h = 0;
                    while (loadedHashes < st.distinctWords && (in >> h)) {
                        st.wordHashes[loadedHashes++] = h;
                    }
                    d->phonology[i] = st;
                    ++d->motorRevision;
                    break;
                }
            }
        }
    } else if (kind == "slot") {
        std::string pat, w, py;
        Impl::SlotEntry se;
        if (in >> std::quoted(pat) >> std::quoted(w) >> std::quoted(py) >>
            se.hits >> se.distinctDays >> se.lastDay >> se.lastSec >>
            se.strength &&
            !pat.empty() && pat.size() <= 64 && isSafeToken(w, 10) &&
            std::isfinite(se.strength) && se.strength >= 0.0F &&
            (d->slotTable.size() < kMaxSlotPatterns ||
             d->slotTable.contains(pat))) {
            std::string scopeStr;
            if (in >> scopeStr) {
                se.scope = ScopeTag::deserialize(scopeStr);
            } else {
                se.scope.shared = true;
            }
            se.hits = std::clamp(se.hits, 1, 255);
            se.distinctDays = std::clamp(se.distinctDays, 1, 255);
            se.word = std::move(w);
            se.pinyin = std::move(py);
            se.strength = std::min(18.0F, se.strength);
            auto &vec = d->slotTable[std::move(pat)];
            const std::string targetScopeSer = se.scope.serialize();
            auto existing = std::find_if(
                vec.begin(), vec.end(), [&](const Impl::SlotEntry &e) {
                    return e.word == se.word &&
                           e.scope.serialize() == targetScopeSer;
                });
            if (existing != vec.end()) {
                *existing = std::move(se);
            } else if (vec.size() < kMaxSlotPerPattern) {
                vec.push_back(std::move(se));
            }
        }
    } else if (kind == "rw") {
        size_t m = 0;
        if (in >> m && m < Impl::kRerankModes) {
            for (size_t c = 0; c < Impl::kRerankChannels; ++c) {
                float v = 1.0F;
                if (in >> v) {
                    d->rerankWeights[m][c] = Impl::clampRerankWeight(c, v);
                }
            }
        }
    }
    ++d->revision;
}

// =============================================================================
// Explainable Dashboard JSON Export
// =============================================================================
void PinyinUserTwin::writeDashboard(std::ostream &out, const Context &) const {
    const auto b = [](bool v) { return v ? "true" : "false"; };
    const auto safeF = [](float v) { return std::isfinite(v) ? v : 0.0F; };
    out << "{\"enabled\":" << b(d->enabled)
        << ",\"totalCommits\":" << d->totalTwinCommits
        << ",\"activePersonaId\":" << activePersonaId()
        << ",\"activePersonaBelief\":" << safeF(activePersonaBelief())
        << ",\"semanticVocab\":" << d->semNodes.size()
        << ",\"semanticDim\":" << kEmbedDim
        << ",\"slotTemplates\":" << slotTemplateCount()
        << ",\"exactProtectDelta\":" << safeF(exactProtectMarginDelta())
        << ",\"inferredGrip\":" << static_cast<int>(inferredGrip())
        << ",\"inferredGripLabel\":\"" << gripLabel(inferredGrip()) << "\""
        << ",\"gripConfidence\":" << safeF(gripConfidence())
        << ",\"sessionDriftX\":" << safeF(d->driftX)
        << ",\"sessionDriftY\":" << safeF(d->driftY)
        << ",\"coartX\":" << safeF(coarticulationCoeff().first)
        << ",\"coartY\":" << safeF(coarticulationCoeff().second)
        << ",\"intraDtMean\":" << safeF(d->intraDtMean);

    // Channel trust & counterfactual stats
    static constexpr const char *kChNames[5] = {
        "persona", "topic", "phonology", "kalman", "slots"};
    out << ",\"channels\":[";
    for (size_t i = 0; i < 5; ++i) {
        if (i > 0) out << ',';
        const auto &c = d->channels[i];
        out << "{\"name\":\"" << kChNames[i] << "\",\"enabled\":" << b(c.enabled)
            << ",\"trust\":" << c.trust << ",\"trials\":" << c.trials
            << ",\"wins\":" << c.wins << ",\"hurts\":" << c.hurts << "}";
    }
    out << "]";

    // Online pairwise rerank channel weights (compose & predict)
    out << ",\"rerankWeights\":{\"compose\":[";
    for (size_t c = 0; c < Impl::kRerankChannels; ++c) {
        if (c > 0) out << ',';
        out << d->rerankWeights[0][c];
    }
    out << "],\"predict\":[";
    for (size_t c = 0; c < Impl::kRerankChannels; ++c) {
        if (c > 0) out << ',';
        out << d->rerankWeights[1][c];
    }
    out << "]}";

    // Discovered Latent Personas
    out << ",\"personas\":[";
    for (size_t i = 0; i < d->personas.size(); ++i) {
        if (i > 0) out << ',';
        const auto &p = d->personas[i];
        // Peak time band
        uint8_t peakTb = 0;
        float peakTm = -1.0F;
        for (uint8_t tb = 0; tb < kTimeBandCount; ++tb) {
            if (p.timeMass[tb] > peakTm) {
                peakTm = p.timeMass[tb];
                peakTb = tb;
            }
        }
        // Style tag
        const char *styleTag = "日常交流";
        if (p.mixedRate >= 0.28F) {
            styleTag = "技术混排";
        } else if (p.avgChars >= 3.4F) {
            styleTag = "严谨长句";
        } else if (p.jianpinRate >= 0.35F) {
            styleTag = "简拼高频";
        } else if (p.cadenceMs < 130.0F && p.avgChars < 2.3F) {
            styleTag = "快节奏短聊";
        }

        // Top 5 signature words by log-lift (filtered to active scope when isolated)
        std::vector<std::pair<std::string_view, float>> sigWords;
        sigWords.reserve(p.wordMass.size());
        for (const auto &[w, m] : p.wordMass) {
            if (m < 0.8F) continue;
            if (d->activeAppIsolated && !d->wordVisibleInActiveScope(w)) continue;
            const float pz = (m + 0.35F) / (p.totalWordMass + 16.0F);
            const float lift =
                std::log2(pz / std::max(1e-4F, d->baseWordProb(w))) *
                std::log1p(m);
            sigWords.emplace_back(w, lift);
        }
        std::sort(sigWords.begin(), sigWords.end(),
                  [](const auto &a, const auto &b) { return a.second > b.second; });
        if (sigWords.size() > 5) sigWords.resize(5);

        // Top 3 apps
        std::vector<std::pair<std::string_view, float>> topApps;
        for (const auto &[a, m] : p.appMass) topApps.emplace_back(a, m);
        std::sort(topApps.begin(), topApps.end(),
                  [](const auto &a, const auto &b) { return a.second > b.second; });
        if (topApps.size() > 3) topApps.resize(3);

        out << "{\"id\":" << p.id << ",\"belief\":" << d->belief[i]
            << ",\"commits\":" << static_cast<int>(std::lround(p.commits))
            << ",\"style\":\"" << styleTag << "\""
            << ",\"customLabel\":\"" << escapeJson(p.customLabel) << "\""
            << ",\"pinned\":" << b(p.pinned)
            << ",\"peakTimeBand\":\"" << timeBandLabel(peakTb) << "\""
            << ",\"avgChars\":" << p.avgChars << ",\"mixedRate\":" << p.mixedRate
            << ",\"cadenceMs\":" << p.cadenceMs << ",\"topWords\":[";
        for (size_t k = 0; k < sigWords.size(); ++k) {
            if (k > 0) out << ',';
            out << '"' << escapeJson(sigWords[k].first) << '"';
        }
        out << "],\"topApps\":[";
        for (size_t k = 0; k < topApps.size(); ++k) {
            if (k > 0) out << ',';
            out << '"' << escapeJson(topApps[k].first) << '"';
        }
        out << "]}";
    }
    out << "]";

    // Discovered Soft Phonology Rules (including blocked rules so Dashboard
    // allows users to un-block them)
    out << ",\"phonologyRules\":[";
    bool firstP = true;
    for (size_t i = 0; i < kPhonologyCatalog.size(); ++i) {
        const auto &st = d->phonology[i];
        if (!st.blocked && st.errors < 1.5F) continue;
        const float opp = std::max(st.opportunities, st.errors);
        const float rate = (st.errors + 0.5F) / (opp + 5.5F);
        const bool active =
            !st.blocked && st.errors >= 2.5F &&
            (st.distinctWords >= 2 || st.errors >= 4.0F) && rate >= 0.14F;
        if (!st.blocked && !active && st.errors < 2.0F) continue;
        if (!firstP) out << ',';
        firstP = false;
        out << "{\"id\":" << kPhonologyCatalog[i].id << ",\"label\":\""
            << kPhonologyCatalog[i].label << "\",\"errors\":" << st.errors
            << ",\"opportunities\":" << opp << ",\"rate\":" << rate
            << ",\"distinctWords\":" << static_cast<int>(st.distinctWords)
            << ",\"active\":" << b(active)
            << ",\"blocked\":" << b(st.blocked) << "}";
    }
    out << "]";

    // Active Semantic Field (top 6 words aligned with current session window)
    out << ",\"activeTopics\":[";
    d->refreshActiveContextVector();
    if (d->activeCtxValid && !d->sessionWindow.empty()) {
        std::vector<std::pair<std::string_view, float>> topics;
        for (const auto &[w, nd] : d->semNodes) {
            if ((nd.updates < 2 && !nd.neighborInit) ||
                !nd.scope.visibleIn(d->activeAppHash, d->activeAppIsolated)) {
                continue;
            }
            bool inWin = false;
            for (const auto &ww : d->sessionWindow) {
                if (ww.word == w) {
                    inWin = true;
                    break;
                }
            }
            if (inWin) continue;
            const float sc = scoreTopicWord(w);
            if (sc >= 0.12F) {
                topics.emplace_back(w, sc);
            }
        }
        std::sort(topics.begin(), topics.end(),
                  [](const auto &a, const auto &b) { return a.second > b.second; });
        if (topics.size() > 6) topics.resize(6);
        for (size_t i = 0; i < topics.size(); ++i) {
            if (i > 0) out << ',';
            out << "{\"word\":\"" << escapeJson(topics[i].first)
                << "\",\"score\":" << topics[i].second << "}";
        }
    }
    out << "]";

    // Proposed Common Phrases
    const auto proposals = phraseProposals(6);
    out << ",\"phraseProposals\":[";
    for (size_t i = 0; i < proposals.size(); ++i) {
        if (i > 0) out << ',';
        out << "{\"text\":\"" << escapeJson(proposals[i].text)
            << "\",\"pinyin\":\"" << escapeJson(proposals[i].pinyin)
            << "\",\"hits\":" << proposals[i].hits
            << ",\"distinctDays\":" << proposals[i].distinctDays
            << ",\"timeBandMask\":"
            << static_cast<unsigned int>(proposals[i].timeBandMask) << "}";
    }
    out << "]}";
}

} // namespace libime
