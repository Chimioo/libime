// SPDX-License-Identifier: LGPL-2.1-or-later
#include "pinyinliving.h"
#include "libime/core/predictionfilter_p.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

namespace libime {
namespace {

constexpr int32_t kModelMagic = 0x4D494F32; // "MIO2"
constexpr int32_t kModelMagicV3 = 0x4D494F33; // "MIO3"
constexpr uint32_t kUserMagic = 0x4D4C5632; // "MLV2"
constexpr uint32_t kUserVersionV1 = 1;
constexpr uint32_t kUserVersion = 6;
constexpr int kMaxSeqLen = 48;
constexpr int kShortlistSize = 4096;
constexpr int kRank = 16;
constexpr int kL2Cap = 2048;
constexpr size_t kMaxScopes = 16;
constexpr uint64_t kSequenceTimeoutSec = 45;
constexpr uint64_t kTopicWindowClauses = 12;
constexpr uint64_t kTopicLifetimeSec = 120;
constexpr size_t kTopicMaxMentions = 96;
constexpr size_t kMaxL1Contexts = 4096;
constexpr size_t kMaxL1Followers = 16;
constexpr size_t kMaxL1WordClauses = 16384;
constexpr size_t kMaxL1PhrasePinyin = 4096;
constexpr size_t kMaxL3aBUser = 4096;
constexpr size_t kMaxL3aWordStats = 8192;
constexpr size_t kMaxBlockedWords = 4096;

// v2 dev-calibrated parameters (verified on held-out test & cold-start curve)
constexpr float kWarmupTokens = 2000.0F;
constexpr float kMaxDeltaRatio = 0.55F;
constexpr float kMaxL3LogitOffset = 1.25F;
constexpr float kL3Lr = 0.004F;
constexpr float kL3StepReg = 0.99992F;
constexpr float kL3HalfLifeDays = 45.0F;
constexpr float kL3MultiDayHalfLifeDays = 120.0F;
constexpr float kL2MergeCosine = 0.80F;
constexpr float kL2SurpriseThresh = 0.35F;
constexpr float kL2SimFloorZero = 0.56F;
constexpr float kL2SimMidZero = 0.72F;
constexpr float kL2MaxLamZero = 0.12F;
constexpr float kL2SimFloorPy = 0.42F;
constexpr float kL2SimMidPy = 0.58F;
constexpr float kL2MaxLamPy = 0.35F;
constexpr float kRepeatFloorSingle = 0.22F;
constexpr float kRepeatFloorMulti = 0.28F;
constexpr std::array<float, 3> kL1Alphas = {18.0F, 8.1F, 4.5F};
constexpr std::array<float, 3> kL1Betas = {2.5F, 1.8F, 1.2F};
constexpr std::array<int, 3> kL1MinHits = {2, 2, 1};

struct TransparentStrHash {
    using is_transparent = void;
    size_t operator()(std::string_view sv) const noexcept {
        return std::hash<std::string_view>{}(sv);
    }
    size_t operator()(const std::string &s) const noexcept {
        return std::hash<std::string_view>{}(s);
    }
};

struct TransparentStrEq {
    using is_transparent = void;
    bool operator()(std::string_view a, std::string_view b) const noexcept {
        return a == b;
    }
};

inline int32_t dotI8(const int8_t *a, const int8_t *b, int n) {
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    int i = 0;
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc = vdupq_n_s32(0);
    for (; i + 16 <= n; i += 16) {
        acc = vdotq_s32(acc, vld1q_s8(a + i), vld1q_s8(b + i));
    }
    int32_t sum = vaddvq_s32(acc);
#else
    int32x4_t acc = vdupq_n_s32(0);
    for (; i + 16 <= n; i += 16) {
        const int8x16_t va = vld1q_s8(a + i);
        const int8x16_t vb = vld1q_s8(b + i);
        const int16x8_t lo = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
        const int16x8_t hi = vmull_s8(vget_high_s8(va), vget_high_s8(vb));
        acc = vpadalq_s16(acc, lo);
        acc = vpadalq_s16(acc, hi);
    }
    int32_t sum = vgetq_lane_s32(acc, 0) + vgetq_lane_s32(acc, 1) +
                  vgetq_lane_s32(acc, 2) + vgetq_lane_s32(acc, 3);
#endif
    for (; i < n; ++i) {
        sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    return sum;
#else
    int32_t sum = 0;
    for (int i = 0; i < n; ++i) {
        sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    return sum;
#endif
}

struct QMat {
    int rows = 0;
    int cols = 0;
    std::vector<int8_t> q;
    std::vector<float> s;

    bool read(std::istream &in, int r, int c) {
        if (r <= 0 || c <= 0 || r > 65536 || c > 4096) {
            return false;
        }
        rows = r;
        cols = c;
        q.resize(static_cast<size_t>(r) * c);
        s.resize(static_cast<size_t>(r));
        if (!in.read(reinterpret_cast<char *>(q.data()),
                     static_cast<std::streamsize>(q.size()))) {
            return false;
        }
        if (!in.read(reinterpret_cast<char *>(s.data()),
                     static_cast<std::streamsize>(s.size() * sizeof(float)))) {
            return false;
        }
        return true;
    }

    inline float dotRowI8(int rowIdx, const int8_t *xq, float xScale) const {
        const int8_t *row = q.data() + static_cast<size_t>(rowIdx) * cols;
        return static_cast<float>(dotI8(row, xq, cols)) * (s[rowIdx] * xScale);
    }

    inline void matvecI8(const int8_t *xq, float xScale, float *y) const {
        for (int i = 0; i < rows; ++i) {
            y[i] = dotRowI8(i, xq, xScale);
        }
    }

    inline void rowDequant(int rowIdx, float *out) const {
        const int8_t *row = q.data() + static_cast<size_t>(rowIdx) * cols;
        const float sc = s[rowIdx];
        for (int j = 0; j < cols; ++j) {
            out[j] = static_cast<float>(row[j]) * sc;
        }
    }
};

inline float quantizeVec(const float *x, int n, int8_t *xq) {
    float maxAbs = 1e-8F;
    for (int i = 0; i < n; ++i) {
        const float a = std::fabs(x[i]);
        if (a > maxAbs) {
            maxAbs = a;
        }
    }
    const float sc = maxAbs / 127.0F;
    const float inv = 127.0F / maxAbs;
    for (int i = 0; i < n; ++i) {
        const int v = static_cast<int>(std::lrintf(x[i] * inv));
        xq[i] = static_cast<int8_t>(std::clamp(v, -127, 127));
    }
    return sc;
}

inline void rmsnorm(const float *x, const float *w, int n, float *y) {
    float ss = 0.0F;
    for (int i = 0; i < n; ++i) {
        ss += x[i] * x[i];
    }
    const float inv = 1.0F / std::sqrt(ss / static_cast<float>(n) + 1e-6F);
    for (int i = 0; i < n; ++i) {
        y[i] = x[i] * inv * w[i];
    }
}

inline void applyRopeOne(float *v, const float *c, const float *s,
                         int headDim) {
    const int half = headDim / 2;
    for (int i = 0; i < half; ++i) {
        const float x1 = v[2 * i];
        const float x2 = v[2 * i + 1];
        v[2 * i] = x1 * c[i] - x2 * s[i];
        v[2 * i + 1] = x1 * s[i] + x2 * c[i];
    }
}

size_t utf8CharCount(std::string_view s) {
    size_t n = 0;
    for (unsigned char c : s) {
        if ((c & 0xC0U) != 0x80U) {
            ++n;
        }
    }
    return n;
}

std::string stripPinyin(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    for (char c : raw) {
        if (c >= 'a' && c <= 'z') {
            out.push_back(c);
        } else if (c >= 'A' && c <= 'Z') {
            out.push_back(static_cast<char>(c - 'A' + 'a'));
        }
    }
    return out;
}

std::string extractPinyinInitials(std::string_view formattedPy) {
    std::string out;
    bool atStart = true;
    for (char c : formattedPy) {
        if (c == '\'' || c == ' ' || c == '\t') {
            atStart = true;
            continue;
        }
        char lc = '\0';
        if (c >= 'a' && c <= 'z') {
            lc = c;
        } else if (c >= 'A' && c <= 'Z') {
            lc = static_cast<char>(c - 'A' + 'a');
        }
        if (lc != '\0') {
            if (atStart) {
                out.push_back(lc);
                atStart = false;
            }
        } else {
            atStart = true;
        }
    }
    return out;
}

bool isLowerAsciiLetters(std::string_view s) {
    if (s.empty()) {
        return false;
    }
    for (char c : s) {
        if (c < 'a' || c > 'z') {
            return false;
        }
    }
    return true;
}

size_t utf8CharStep(const char *p, size_t rem) {
    if (rem == 0) {
        return 0;
    }
    const auto b0 = static_cast<unsigned char>(p[0]);
    if ((b0 & 0x80U) == 0) {
        return 1;
    }
    if ((b0 & 0xE0U) == 0xC0U && rem >= 2) {
        return 2;
    }
    if ((b0 & 0xF0U) == 0xE0U && rem >= 3) {
        return 3;
    }
    if ((b0 & 0xF8U) == 0xF0U && rem >= 4) {
        return 4;
    }
    return 1;
}

// Recognize full CJK Unified Ideographs (Ext-A, Main + Unicode updates,
// Compatibility Ideographs, and 4-byte Ext-B..F).
bool isHanAt(const char *p, size_t rem, size_t &stepOut) {
    stepOut = utf8CharStep(p, rem);
    if (stepOut == 3) {
        const auto b0 = static_cast<unsigned char>(p[0]);
        const auto b1 = static_cast<unsigned char>(p[1]);
        const auto b2 = static_cast<unsigned char>(p[2]);
        if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U) {
            return false;
        }
        const int cp =
            ((b0 & 0x0FU) << 12) | ((b1 & 0x3FU) << 6) | (b2 & 0x3FU);
        return (cp >= 0x3400 && cp <= 0x4DBF) ||
               (cp >= 0x4E00 && cp <= 0x9FFF) ||
               (cp >= 0xF900 && cp <= 0xFAFF);
    }
    if (stepOut == 4) {
        const auto b0 = static_cast<unsigned char>(p[0]);
        const auto b1 = static_cast<unsigned char>(p[1]);
        const auto b2 = static_cast<unsigned char>(p[2]);
        const auto b3 = static_cast<unsigned char>(p[3]);
        if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U ||
            (b3 & 0xC0U) != 0x80U) {
            return false;
        }
        const int cp = ((b0 & 0x07U) << 18) | ((b1 & 0x3FU) << 12) |
                       ((b2 & 0x3FU) << 6) | (b3 & 0x3FU);
        return (cp >= 0x20000 && cp <= 0x2EE5F);
    }
    return false;
}

bool isAllHan(std::string_view s) {
    if (s.empty()) {
        return false;
    }
    for (size_t i = 0; i < s.size();) {
        size_t step = 0;
        if (!isHanAt(s.data() + i, s.size() - i, step) || step == 0) {
            return false;
        }
        i += step;
    }
    return true;
}

bool isAsciiWordChar(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '+' ||
           c == '#' || c == '.';
}

struct ModelFingerprint {
    int32_t V = 0;
    int32_t C = 0;
    int32_t dEmb = 0;
    int32_t dModel = 0;
    uint64_t vocabHash = 0;

    bool valid() const { return V > 0 && dEmb > 0 && dModel > 0; }
    bool operator==(const ModelFingerprint &o) const {
        return V == o.V && C == o.C && dEmb == o.dEmb && dModel == o.dModel &&
               vocabHash == o.vocabHash;
    }
    bool operator!=(const ModelFingerprint &o) const { return !(*this == o); }
};

inline void fnvMixByte(uint64_t &h, uint8_t b) {
    h ^= static_cast<uint64_t>(b);
    h *= 1099511628211ULL;
}

inline void fnvMixStr(uint64_t &h, std::string_view sv) {
    for (unsigned char c : sv) {
        fnvMixByte(h, c);
    }
    fnvMixByte(h, 0xFFU);
}

struct Block {
    std::vector<float> norm1;
    std::vector<float> norm2;
    QMat wqkv;
    QMat wo;
    QMat wgate;
    QMat wup;
    QMat wdown;
};

struct ModelData {
    int V = 0;
    int C = 0;
    int dEmb = 0;
    int dModel = 0;
    int nLayers = 0;
    int nHeads = 0;
    int ffn = 0;
    int headDim = 0;
    int unkId = 0;
    ModelFingerprint fp;

    std::unordered_map<std::string, uint16_t, TransparentStrHash,
                       TransparentStrEq>
        charToId;
    std::vector<std::string> words;
    std::vector<std::string> pinyins;
    std::vector<uint8_t> wordCharLens;
    std::vector<uint8_t> strippedPyLens;
    std::vector<std::string> wordInitials;
    std::unordered_map<std::string, int, TransparentStrHash, TransparentStrEq>
        wordToId;
    std::unordered_map<std::string, std::vector<int>, TransparentStrHash,
                       TransparentStrEq>
        prefixIndex;
    std::unordered_map<std::string, std::vector<int>, TransparentStrHash,
                       TransparentStrEq>
        jianpinIndex;
    std::unordered_map<std::string, std::vector<int>, TransparentStrHash,
                       TransparentStrEq> exactInitials;

    QMat effEmb;
    QMat charEmb;
    QMat projIn;
    QMat projOut;
    QMat projSem;
    bool hasSemHead = false;
    std::vector<Block> blocks;
    std::vector<float> normF;
    std::vector<float> outBias;
    std::vector<float> semBias;
    std::vector<float> ropeCos;
    std::vector<float> ropeSin;

    bool loadFromFile(const std::string &path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            return false;
        }
        int32_t hdr[9]{};
        if (!f.read(reinterpret_cast<char *>(hdr), sizeof(hdr)) ||
            (hdr[0] != kModelMagic && hdr[0] != kModelMagicV3)) {
            return false;
        }
        hasSemHead = (hdr[0] == kModelMagicV3);
        V = hdr[1];
        C = hdr[2];
        dEmb = hdr[3];
        dModel = hdr[4];
        nLayers = hdr[5];
        nHeads = hdr[6];
        ffn = hdr[7];
        const int nCharEntries = hdr[8];
        if (V < 4 || V > 65535 || C < 4 || C > 16384 || dEmb <= 0 ||
            dEmb > 512 || dModel <= 0 || dModel > 1024 || nLayers <= 0 ||
            nLayers > 12 || nHeads <= 0 || (dModel % nHeads) != 0 ||
            ffn <= 0 || nCharEntries < 0 || nCharEntries > C) {
            return false;
        }
        headDim = dModel / nHeads;
        unkId = V - 1;

        charToId.reserve(static_cast<size_t>(nCharEntries) * 2);
        for (int i = 0; i < nCharEntries; ++i) {
            uint8_t len = 0;
            uint16_t cid = 0;
            if (!f.read(reinterpret_cast<char *>(&len), 1)) {
                return false;
            }
            std::string ch(len, '\0');
            if (len > 0 && !f.read(ch.data(), len)) {
                return false;
            }
            if (!f.read(reinterpret_cast<char *>(&cid), 2)) {
                return false;
            }
            charToId.emplace(std::move(ch), cid);
        }

        words.resize(static_cast<size_t>(V));
        pinyins.resize(static_cast<size_t>(V));
        wordCharLens.resize(static_cast<size_t>(V), 0);
        strippedPyLens.resize(static_cast<size_t>(V), 0);
        wordInitials.resize(static_cast<size_t>(V));
        wordToId.reserve(static_cast<size_t>(V) * 2);
        uint64_t vh = 14695981039346656037ULL;
        for (int i = 0; i < V; ++i) {
            uint8_t wlen = 0;
            uint8_t plen = 0;
            if (!f.read(reinterpret_cast<char *>(&wlen), 1)) {
                return false;
            }
            words[i].resize(wlen);
            if (wlen > 0 && !f.read(words[i].data(), wlen)) {
                return false;
            }
            if (!f.read(reinterpret_cast<char *>(&plen), 1)) {
                return false;
            }
            pinyins[i].resize(plen);
            if (plen > 0 && !f.read(pinyins[i].data(), plen)) {
                return false;
            }
            if (i < 32 || i + 32 >= V || (i & 15) == 0) {
                fnvMixStr(vh, words[i]);
            }
            wordCharLens[i] = static_cast<uint8_t>(
                std::min<size_t>(255, utf8CharCount(words[i])));
            if (i > 0 && i < unkId && !words[i].empty()) {
                wordToId.emplace(words[i], i);
                const std::string stripped = stripPinyin(pinyins[i]);
                strippedPyLens[i] =
                    static_cast<uint8_t>(std::min<size_t>(255, stripped.size()));
                const size_t maxK = std::min<size_t>(3, stripped.size());
                for (size_t k = 1; k <= maxK; ++k) {
                    prefixIndex[stripped.substr(0, k)].push_back(i);
                }
                std::string inits = extractPinyinInitials(pinyins[i]);
                if (inits.size() >= 2) {
                    const size_t maxJ = std::min<size_t>(3, inits.size());
                    for (size_t k = 2; k <= maxJ; ++k) {
                        const std::string jp = inits.substr(0, k);
                        if (!stripped.starts_with(jp)) {
                            jianpinIndex[jp].push_back(i);
                        }
                    }
                }
                if (inits.size() >= 2 && inits.size() <= 5 &&
                    wordCharLens[i] == inits.size() && isAllHan(words[i])) {
                    exactInitials[inits].push_back(i);
                }
                wordInitials[i] = std::move(inits);
            }
        }
        fp = ModelFingerprint{V, C, dEmb, dModel, vh};

        auto readVec = [&](std::vector<float> &v, int n) -> bool {
            v.resize(static_cast<size_t>(n));
            return static_cast<bool>(f.read(
                reinterpret_cast<char *>(v.data()),
                static_cast<std::streamsize>(static_cast<size_t>(n) *
                                             sizeof(float))));
        };

        if (!effEmb.read(f, V, dEmb) || !charEmb.read(f, C, dEmb) ||
            !projIn.read(f, dModel, dEmb)) {
            return false;
        }
        blocks.resize(static_cast<size_t>(nLayers));
        for (int i = 0; i < nLayers; ++i) {
            auto &b = blocks[i];
            if (!readVec(b.norm1, dModel) || !b.wqkv.read(f, 3 * dModel, dModel) ||
                !b.wo.read(f, dModel, dModel) || !readVec(b.norm2, dModel) ||
                !b.wgate.read(f, ffn, dModel) || !b.wup.read(f, ffn, dModel) ||
                !b.wdown.read(f, dModel, ffn)) {
                return false;
            }
        }
        if (!readVec(normF, dModel) || !projOut.read(f, dEmb, dModel) ||
            !readVec(outBias, V)) {
            return false;
        }
        if (hasSemHead) {
            if (!projSem.read(f, dEmb, dModel) || !readVec(semBias, V)) {
                return false;
            }
        }

        const int half = headDim / 2;
        ropeCos.resize(static_cast<size_t>(kMaxSeqLen) * half);
        ropeSin.resize(static_cast<size_t>(kMaxSeqLen) * half);
        for (int pos = 0; pos < kMaxSeqLen; ++pos) {
            for (int i = 0; i < half; ++i) {
                const float freq =
                    1.0F / std::pow(1000.0F, static_cast<float>(2 * i) /
                                                 static_cast<float>(headDim));
                const float ang = static_cast<float>(pos) * freq;
                ropeCos[static_cast<size_t>(pos) * half + i] = std::cos(ang);
                ropeSin[static_cast<size_t>(pos) * half + i] = std::sin(ang);
            }
        }
        return true;
    }

    int lookupWord(std::string_view w) const {
        auto it = wordToId.find(w);
        return it == wordToId.end() ? unkId : it->second;
    }

    void encodeWordEmbedding(std::string_view word, int wid, float *out,
                             float *tmpBuf) const {
        if (wid > 0 && wid < unkId) {
            effEmb.rowDequant(wid, out);
            return;
        }
        // Compositional character embedding fallback for OOV words!
        std::fill(out, out + dEmb, 0.0F);
        int countChars = 0;
        for (size_t i = 0; i < word.size();) {
            const size_t step = utf8CharStep(word.data() + i, word.size() - i);
            if (step == 0 || i + step > word.size()) {
                break;
            }
            auto it = charToId.find(word.substr(i, step));
            const int cid = (it == charToId.end())
                                ? (C - 1)
                                : static_cast<int>(it->second);
            charEmb.rowDequant(cid, tmpBuf);
            for (int j = 0; j < dEmb; ++j) {
                out[j] += tmpBuf[j];
            }
            ++countChars;
            i += step;
        }
        if (countChars > 0) {
            const float inv = 1.0F / std::sqrt(static_cast<float>(countChars));
            for (int j = 0; j < dEmb; ++j) {
                out[j] *= inv;
            }
        } else {
            effEmb.rowDequant(unkId, out);
        }
    }

    void segmentHanRun(std::string_view run,
                       std::vector<std::string> &out) const {
        if (run.empty()) {
            return;
        }
        if (lookupWord(run) != unkId || utf8CharCount(run) <= 4) {
            out.emplace_back(run);
            return;
        }
        // Collect exact UTF-8 char byte boundaries so 3-byte AND 4-byte CJK
        // chars are both sliced cleanly without misalignment.
        std::vector<size_t> offsets;
        offsets.reserve(run.size() / 3 + 2);
        for (size_t i = 0; i < run.size();) {
            offsets.push_back(i);
            const size_t step = utf8CharStep(run.data() + i, run.size() - i);
            i += std::max<size_t>(1, step);
        }
        offsets.push_back(run.size());
        const size_t nChars = offsets.size() - 1;
        size_t ci = 0;
        std::string pendingOov;
        while (ci < nChars) {
            size_t bestChars = 0;
            const size_t maxC = std::min<size_t>(6, nChars - ci);
            for (size_t lenC = maxC; lenC >= 1; --lenC) {
                if (lenC == 1 && !pendingOov.empty()) {
                    continue;
                }
                const std::string_view sub =
                    run.substr(offsets[ci], offsets[ci + lenC] - offsets[ci]);
                if (lookupWord(sub) != unkId) {
                    bestChars = lenC;
                    break;
                }
            }
            if (bestChars > 0) {
                if (!pendingOov.empty()) {
                    out.push_back(std::move(pendingOov));
                    pendingOov.clear();
                }
                out.emplace_back(run.substr(
                    offsets[ci], offsets[ci + bestChars] - offsets[ci]));
                ci += bestChars;
            } else {
                pendingOov.append(run.data() + offsets[ci],
                                  offsets[ci + 1] - offsets[ci]);
                ++ci;
            }
        }
        if (!pendingOov.empty()) {
            out.push_back(std::move(pendingOov));
        }
    }

    // Segment a committed string into vocab words while preserving short OOV
    // slang/names (<= 4 Han chars) and splitting mixed Han+ASCII runs cleanly
    // (e.g. "用Python写脚本" -> ["用", "Python", "写", "脚本"]).
    std::vector<std::string> segmentForLiving(std::string_view text) const {
        std::vector<std::string> out;
        if (text.empty()) {
            return out;
        }
        if (lookupWord(text) != unkId) {
            out.emplace_back(text);
            return out;
        }
        if (isAllHan(text)) {
            segmentHanRun(text, out);
            return out;
        }
        // Check if text mixes Han and non-Han runs (e.g. "用Python写脚本")
        bool hasHan = false;
        bool hasNonHan = false;
        for (size_t i = 0; i < text.size();) {
            size_t step = 0;
            if (isHanAt(text.data() + i, text.size() - i, step)) {
                hasHan = true;
            } else {
                hasNonHan = true;
            }
            i += std::max<size_t>(1, step);
        }
        if (!hasHan || !hasNonHan) {
            out.emplace_back(text);
            return out;
        }
        size_t pos = 0;
        while (pos < text.size()) {
            size_t step = 0;
            if (isHanAt(text.data() + pos, text.size() - pos, step)) {
                const size_t start = pos;
                while (pos < text.size()) {
                    size_t st = 0;
                    if (!isHanAt(text.data() + pos, text.size() - pos, st)) {
                        break;
                    }
                    pos += std::max<size_t>(1, st);
                }
                segmentHanRun(text.substr(start, pos - start), out);
            } else if (isAsciiWordChar(text[pos])) {
                const size_t start = pos;
                while (pos < text.size() && isAsciiWordChar(text[pos])) {
                    ++pos;
                }
                out.emplace_back(text.substr(start, pos - start));
            } else {
                pos += std::max<size_t>(1, step);
            }
        }
        if (out.empty()) {
            out.emplace_back(text);
        }
        return out;
    }
};

struct StepScratch {
    std::vector<float> emb;
    std::vector<float> charTmp;
    std::vector<float> x;
    std::vector<float> tmp;
    std::vector<float> qkv;
    std::vector<float> att;
    std::vector<float> gate;
    std::vector<float> up;
    std::vector<int8_t> xq;
    std::vector<float> qAdapt;
    std::vector<int8_t> qq;
    std::vector<float> flatProbs;
    std::vector<uint8_t> seen;
    std::vector<int> pool;
    std::vector<float> logits;

    void ensure(const ModelData &m) {
        if (static_cast<int>(emb.size()) != m.dEmb) {
            emb.resize(static_cast<size_t>(m.dEmb));
            charTmp.resize(static_cast<size_t>(m.dEmb));
            qAdapt.resize(static_cast<size_t>(m.dEmb));
            qq.resize(static_cast<size_t>(m.dEmb));
        }
        if (static_cast<int>(x.size()) != m.dModel) {
            x.resize(static_cast<size_t>(m.dModel));
            tmp.resize(static_cast<size_t>(m.dModel));
            qkv.resize(static_cast<size_t>(3 * m.dModel));
            att.resize(static_cast<size_t>(m.dModel));
        }
        if (static_cast<int>(gate.size()) != m.ffn) {
            gate.resize(static_cast<size_t>(m.ffn));
            up.resize(static_cast<size_t>(m.ffn));
        }
        const size_t maxDim =
            static_cast<size_t>(std::max({m.dEmb, m.dModel, m.ffn}));
        if (xq.size() < maxDim) {
            xq.resize(maxDim);
        }
        if (static_cast<int>(flatProbs.size()) != m.V) {
            flatProbs.assign(static_cast<size_t>(m.V), 0.0F);
            seen.assign(static_cast<size_t>(m.V), 0);
        }
    }
};

struct KVCache {
    int len = 0;
    std::vector<std::string> words;
    std::vector<float> kBuf;
    std::vector<float> vBuf;
    std::vector<float> lastH;
    std::vector<float> lastQ;
    std::vector<float> lastQSem;

    void init(const ModelData &m) {
        kBuf.assign(static_cast<size_t>(m.nLayers) * kMaxSeqLen * m.dModel, 0.0F);
        vBuf.assign(static_cast<size_t>(m.nLayers) * kMaxSeqLen * m.dModel, 0.0F);
        lastH.assign(static_cast<size_t>(m.dModel), 0.0F);
        lastQ.assign(static_cast<size_t>(m.dEmb), 0.0F);
        lastQSem.assign(static_cast<size_t>(m.dEmb), 0.0F);
        words.clear();
        len = 0;
    }

    void reset() {
        words.clear();
        len = 0;
    }
};

void runStep(const ModelData &m, KVCache &kv, StepScratch &scBuf,
             std::string_view word) {
    if (kv.len >= kMaxSeqLen) {
        // Keep the latest half of context when clause exceeds 48 tokens
        std::vector<std::string> tail(kv.words.begin() + kMaxSeqLen / 2,
                                      kv.words.end());
        kv.reset();
        for (const auto &w : tail) {
            runStep(m, kv, scBuf, w);
        }
    }
    scBuf.ensure(m);
    const int pos = kv.len;
    const int wid = m.lookupWord(word);

    auto &emb = scBuf.emb;
    auto &x = scBuf.x;
    auto &tmp = scBuf.tmp;
    auto &qkv = scBuf.qkv;
    auto &att = scBuf.att;
    auto &gate = scBuf.gate;
    auto &up = scBuf.up;
    auto &xq = scBuf.xq;
    std::array<float, kMaxSeqLen> scores{};

    m.encodeWordEmbedding(word, wid, emb.data(), scBuf.charTmp.data());
    float sc = quantizeVec(emb.data(), m.dEmb, xq.data());
    m.projIn.matvecI8(xq.data(), sc, x.data());

    const int half = m.headDim / 2;
    const float *rc = m.ropeCos.data() + static_cast<size_t>(pos) * half;
    const float *rs = m.ropeSin.data() + static_cast<size_t>(pos) * half;
    const float invSqrtD = 1.0F / std::sqrt(static_cast<float>(m.headDim));

    for (int li = 0; li < m.nLayers; ++li) {
        const auto &b = m.blocks[li];
        rmsnorm(x.data(), b.norm1.data(), m.dModel, tmp.data());
        sc = quantizeVec(tmp.data(), m.dModel, xq.data());
        b.wqkv.matvecI8(xq.data(), sc, qkv.data());

        float *q = qkv.data();
        float *k = qkv.data() + m.dModel;
        float *v = qkv.data() + 2 * m.dModel;
        for (int h = 0; h < m.nHeads; ++h) {
            applyRopeOne(q + h * m.headDim, rc, rs, m.headDim);
            applyRopeOne(k + h * m.headDim, rc, rs, m.headDim);
        }

        const size_t layerOff =
            static_cast<size_t>(li) * kMaxSeqLen * m.dModel;
        float *kDst = kv.kBuf.data() + layerOff + static_cast<size_t>(pos) * m.dModel;
        float *vDst = kv.vBuf.data() + layerOff + static_cast<size_t>(pos) * m.dModel;
        std::copy(k, k + m.dModel, kDst);
        std::copy(v, v + m.dModel, vDst);

        const int T = pos + 1;
        std::fill(att.begin(), att.end(), 0.0F);
        for (int h = 0; h < m.nHeads; ++h) {
            const float *qh = q + h * m.headDim;
            float peak = -1e30F;
            for (int t = 0; t < T; ++t) {
                const float *kh = kv.kBuf.data() + layerOff +
                                  static_cast<size_t>(t) * m.dModel +
                                  h * m.headDim;
                float dot = 0.0F;
                for (int j = 0; j < m.headDim; ++j) {
                    dot += qh[j] * kh[j];
                }
                scores[t] = dot * invSqrtD;
                if (scores[t] > peak) {
                    peak = scores[t];
                }
            }
            float sum = 0.0F;
            for (int t = 0; t < T; ++t) {
                scores[t] = std::exp(scores[t] - peak);
                sum += scores[t];
            }
            const float invS = 1.0F / sum;
            float *ah = att.data() + h * m.headDim;
            for (int t = 0; t < T; ++t) {
                const float w = scores[t] * invS;
                const float *vh = kv.vBuf.data() + layerOff +
                                  static_cast<size_t>(t) * m.dModel +
                                  h * m.headDim;
                for (int j = 0; j < m.headDim; ++j) {
                    ah[j] += w * vh[j];
                }
            }
        }

        sc = quantizeVec(att.data(), m.dModel, xq.data());
        b.wo.matvecI8(xq.data(), sc, tmp.data());
        for (int i = 0; i < m.dModel; ++i) {
            x[i] += tmp[i];
        }

        rmsnorm(x.data(), b.norm2.data(), m.dModel, tmp.data());
        sc = quantizeVec(tmp.data(), m.dModel, xq.data());
        b.wgate.matvecI8(xq.data(), sc, gate.data());
        b.wup.matvecI8(xq.data(), sc, up.data());
        for (int i = 0; i < m.ffn; ++i) {
            const float g = gate[i];
            gate[i] = (g / (1.0F + std::exp(-g))) * up[i];
        }
        sc = quantizeVec(gate.data(), m.ffn, xq.data());
        b.wdown.matvecI8(xq.data(), sc, tmp.data());
        for (int i = 0; i < m.dModel; ++i) {
            x[i] += tmp[i];
        }
    }

    kv.words.emplace_back(word);
    kv.len = pos + 1;
    rmsnorm(x.data(), m.normF.data(), m.dModel, kv.lastH.data());
    sc = quantizeVec(kv.lastH.data(), m.dModel, xq.data());
    m.projOut.matvecI8(xq.data(), sc, kv.lastQ.data());
    if (m.hasSemHead) {
        m.projSem.matvecI8(xq.data(), sc, kv.lastQSem.data());
    }
}

void syncKVCache(const ModelData &m, KVCache &kv, StepScratch &scBuf,
                 const std::vector<std::string> &targetWords) {
    // Find longest common prefix between kv.words and targetWords
    size_t common = 0;
    const size_t maxCommon = std::min(kv.words.size(), targetWords.size());
    while (common < maxCommon && kv.words[common] == targetWords[common]) {
        ++common;
    }
    if (common == kv.words.size() && common == targetWords.size()) {
        return; // Exact hit — ZERO Transformer work!
    }
    if (common == kv.words.size() && common < targetWords.size()) {
        // Pure incremental extension — only run the newly committed words!
        for (size_t i = common; i < targetWords.size(); ++i) {
            runStep(m, kv, scBuf, targetWords[i]);
        }
        return;
    }
    // Otherwise reset and replay cleanly (typically <= 8 words, < 0.4 ms)
    kv.reset();
    const size_t start = targetWords.size() > 24 ? targetWords.size() - 24 : 0;
    for (size_t i = start; i < targetWords.size(); ++i) {
        runStep(m, kv, scBuf, targetWords[i]);
    }
}

// =========================================================================
// Per-Scope Living User State: L1 + L2 + L3a
// =========================================================================
struct L1Bucket {
    int total = 0;
    std::unordered_map<std::string, int> counts;
    std::unordered_map<std::string, uint8_t> ignored;
};

struct L1State {
    std::array<std::unordered_map<std::string, L1Bucket>, 3> orders;
    std::unordered_map<std::string, int, TransparentStrHash, TransparentStrEq>
        wordClauses;
    std::unordered_map<std::string, std::string, TransparentStrHash,
                       TransparentStrEq>
        phrasePinyin;

    struct UndoItem {
        int64_t commitId = 0;
        std::vector<std::tuple<int, std::string, std::string>> transitions;
        std::vector<std::string> words;
        // (word, hadPrev, prevPinyin) for exact phrasePinyin rollback
        std::vector<std::tuple<std::string, bool, std::string>> pyEdits;
    };
    std::vector<UndoItem> undoLog;

    static std::string joinKey(std::span<const std::string> ws, size_t start,
                               size_t len) {
        std::string k;
        for (size_t i = 0; i < len; ++i) {
            if (i > 0) {
                k.push_back('\x1f');
            }
            k += ws[start + i];
        }
        return k;
    }

    static bool keyContainsExactToken(std::string_view key,
                                      std::string_view word) {
        size_t pos = 0;
        while (pos <= key.size()) {
            const size_t sep = key.find('\x1f', pos);
            const std::string_view tok =
                (sep == std::string_view::npos) ? key.substr(pos)
                                                : key.substr(pos, sep - pos);
            if (tok == word) {
                return true;
            }
            if (sep == std::string_view::npos) {
                break;
            }
            pos = sep + 1;
        }
        return false;
    }

    static void halveBucket(L1Bucket &b) {
        int newTotal = 0;
        for (auto it = b.counts.begin(); it != b.counts.end();) {
            it->second >>= 1;
            if (it->second <= 0) {
                it = b.counts.erase(it);
            } else {
                newTotal += it->second;
                ++it;
            }
        }
        b.total = newTotal;
    }

    void evictWeakestContext(std::unordered_map<std::string, L1Bucket> &map) {
        if (map.size() < kMaxL1Contexts) {
            return;
        }
        auto victim = map.end();
        int minTotal = std::numeric_limits<int>::max();
        for (auto it = map.begin(); it != map.end(); ++it) {
            if (it->second.total < minTotal) {
                minTotal = it->second.total;
                victim = it;
                if (minTotal <= 1) {
                    break;
                }
            }
        }
        if (victim != map.end()) {
            map.erase(victim);
        }
    }

    void enforceWordClauseCap() {
        if (wordClauses.size() <= kMaxL1WordClauses) {
            return;
        }
        for (auto it = wordClauses.begin();
             it != wordClauses.end() &&
             wordClauses.size() > kMaxL1WordClauses * 7 / 8;) {
            if (it->second <= 1) {
                it = wordClauses.erase(it);
            } else {
                ++it;
            }
        }
        if (wordClauses.size() > kMaxL1WordClauses) {
            for (auto it = wordClauses.begin(); it != wordClauses.end();) {
                it->second >>= 1;
                if (it->second <= 0) {
                    it = wordClauses.erase(it);
                } else {
                    ++it;
                }
            }
        }
    }

    void enforcePhrasePinyinCap(UndoItem *undo = nullptr) {
        if (phrasePinyin.size() < kMaxL1PhrasePinyin) {
            return;
        }
        auto victim = phrasePinyin.end();
        int minHits = std::numeric_limits<int>::max();
        for (auto it = phrasePinyin.begin(); it != phrasePinyin.end(); ++it) {
            auto wit = wordClauses.find(it->first);
            const int h = (wit == wordClauses.end()) ? 0 : wit->second;
            if (h < minHits) {
                minHits = h;
                victim = it;
                if (minHits <= 1) {
                    break;
                }
            }
        }
        if (victim != phrasePinyin.end()) {
            if (undo) undo->pyEdits.emplace_back(victim->first, true, victim->second);
            phrasePinyin.erase(victim);
        }
    }

    void observeTransition(std::span<const std::string> history,
                           const std::string &nextWord,
                           const std::string &nextPy, bool isOov,
                           UndoItem &undo) {
        // Store phrasePinyin ONLY for OOV phrases (in-vocab words already have
        // static pinyins in ModelData), keeping the OOV cache lean & unpolluted.
        if (isOov && !nextPy.empty()) {
            auto pit = phrasePinyin.find(nextWord);
            if (pit != phrasePinyin.end()) {
                if (pit->second != nextPy) {
                    undo.pyEdits.emplace_back(nextWord, true, pit->second);
                    pit->second = nextPy;
                }
            } else {
                enforcePhrasePinyinCap(&undo);
                undo.pyEdits.emplace_back(nextWord, false, std::string{});
                phrasePinyin[nextWord] = nextPy;
            }
        }
        wordClauses[nextWord]++;
        enforceWordClauseCap();
        undo.words.push_back(nextWord);
        const size_t n = history.size();
        const bool fnTail =
            n > 0 &&
            prediction_filter::isHighEntropyFunctionWord(history.back());
        for (int ord = 1; ord <= 3; ++ord) {
            if (n < static_cast<size_t>(ord)) {
                break;
            }
            // High-entropy function words ("的/了/在/是"...) must not pollute
            // order-1 buckets; keep order-2/3 anchors (e.g. "朋友 的 -> 生日").
            if (ord == 1 && fnTail) {
                continue;
            }
            std::string key = joinKey(history, n - static_cast<size_t>(ord),
                                      static_cast<size_t>(ord));
            auto &map = orders[ord - 1];
            if (map.size() >= kMaxL1Contexts && !map.contains(key)) {
                evictWeakestContext(map);
            }
            auto &b = map[key];
            if (b.total >= 256) {
                halveBucket(b);
            }
            if (b.counts.size() >= kMaxL1Followers &&
                !b.counts.contains(nextWord)) {
                // Evict weakest follower instead of permanently freezing!
                auto weak = b.counts.end();
                int minC = std::numeric_limits<int>::max();
                for (auto cit = b.counts.begin(); cit != b.counts.end();
                     ++cit) {
                    if (cit->second < minC) {
                        minC = cit->second;
                        weak = cit;
                    }
                }
                if (weak != b.counts.end()) {
                    if (minC > 2) {
                        halveBucket(b);
                    } else {
                        b.total = std::max(0, b.total - weak->second);
                        b.counts.erase(weak);
                    }
                }
            }
            if (b.counts.size() < kMaxL1Followers ||
                b.counts.contains(nextWord)) {
                b.counts[nextWord]++;
                b.ignored.erase(nextWord);
                b.total++;
                undo.transitions.emplace_back(ord - 1, std::move(key), nextWord);
            }
        }
    }

    void pushUndo(UndoItem &&item) {
        undoLog.push_back(std::move(item));
        if (undoLog.size() > 8) {
            undoLog.erase(undoLog.begin());
        }
    }

    bool undoLast(int64_t expectedCommitId = 0) {
        if (undoLog.empty()) {
            return false;
        }
        if (expectedCommitId != 0 &&
            undoLog.back().commitId != expectedCommitId) {
            return false;
        }
        auto item = std::move(undoLog.back());
        undoLog.pop_back();
        for (const auto &[oi, key, nxt] : item.transitions) {
            auto it = orders[oi].find(key);
            if (it == orders[oi].end()) {
                continue;
            }
            auto cit = it->second.counts.find(nxt);
            if (cit != it->second.counts.end()) {
                if (--cit->second <= 0) {
                    it->second.counts.erase(cit);
                }
                it->second.total = std::max(0, it->second.total - 1);
                if (it->second.total == 0) {
                    orders[oi].erase(it);
                }
            }
        }
        for (const auto &w : item.words) {
            auto wit = wordClauses.find(w);
            if (wit != wordClauses.end() && --wit->second <= 0) {
                wordClauses.erase(wit);
            }
        }
        for (auto it = item.pyEdits.rbegin(); it != item.pyEdits.rend(); ++it) {
            const auto &[w, hadPrev, prevPy] = *it;
            if (hadPrev) {
                phrasePinyin[w] = prevPy;
            } else {
                phrasePinyin.erase(w);
            }
        }
        return true;
    }

    void forget(std::string_view word) {
        std::string w(word);
        wordClauses.erase(w);
        phrasePinyin.erase(w);
        for (int oi = 0; oi < 3; ++oi) {
            for (auto it = orders[oi].begin(); it != orders[oi].end();) {
                if (keyContainsExactToken(it->first, word)) {
                    it = orders[oi].erase(it);
                    continue;
                }
                auto cit = it->second.counts.find(w);
                it->second.ignored.erase(w);
                if (cit != it->second.counts.end()) {
                    it->second.total =
                        std::max(0, it->second.total - cit->second);
                    it->second.counts.erase(cit);
                    if (it->second.total == 0) {
                        it = orders[oi].erase(it);
                        continue;
                    }
                }
                ++it;
            }
        }
    }

    size_t approxBytes() const {
        size_t b = 0;
        for (int oi = 0; oi < 3; ++oi) {
            b += orders[oi].size() * 96;
        }
        return b + wordClauses.size() * 48 + phrasePinyin.size() * 64;
    }
};

struct L2State {
    int dim = 128;
    int size = 0;
    int ptr = 0;
    int step = 0;
    std::vector<int8_t> keys; // [kL2Cap * dim]
    std::vector<int32_t> targetId;
    std::vector<uint8_t> active;
    std::vector<int64_t> commitId;
    std::vector<int32_t> ts;
    std::vector<uint16_t> hits;
    std::vector<uint16_t> distinctDays;
    std::vector<int32_t> lastDay;
    std::vector<std::string> text;
    std::vector<std::string> pinyin;
    std::vector<std::string> initials;
    std::unordered_map<std::string, int, TransparentStrHash, TransparentStrEq>
        phraseCounts;

    struct UndoSlot {
        int64_t commitId = 0;
        int slot = -1;
        int prevSize = 0;
        uint8_t prevActive = 0;
        int32_t prevTargetId = -1;
        int64_t prevCommitId = -1;
        int32_t prevTs = 0;
        uint16_t prevHits = 0;
        uint16_t prevDistinctDays = 0;
        int32_t prevLastDay = 0;
        std::string prevText;
        std::string prevPinyin;
        std::string prevInitials;
        std::vector<int8_t> prevKey;
    };
    std::deque<UndoSlot> undoLog;

    void init(int d) {
        dim = d;
        size = ptr = step = 0;
        keys.assign(static_cast<size_t>(kL2Cap) * dim, 0);
        targetId.assign(kL2Cap, -1);
        active.assign(kL2Cap, 0);
        commitId.assign(kL2Cap, -1);
        ts.assign(kL2Cap, 0);
        hits.assign(kL2Cap, 0);
        distinctDays.assign(kL2Cap, 0);
        lastDay.assign(kL2Cap, 0);
        text.assign(kL2Cap, {});
        pinyin.assign(kL2Cap, {});
        initials.assign(kL2Cap, {});
        phraseCounts.clear();
        undoLog.clear();
    }

    void adjustPhraseCount(const std::string &w, int delta) {
        if (w.empty() || delta == 0) {
            return;
        }
        auto it = phraseCounts.find(w);
        if (it == phraseCounts.end()) {
            if (delta > 0) {
                phraseCounts[w] = delta;
            }
            return;
        }
        it->second += delta;
        if (it->second <= 0) {
            phraseCounts.erase(it);
        }
    }

    void recordSlotUndo(int64_t cid, int idx) {
        if (cid <= 0 || idx < 0 || idx >= kL2Cap) {
            return;
        }
        UndoSlot u;
        u.commitId = cid;
        u.slot = idx;
        u.prevSize = size;
        u.prevActive = active[idx];
        u.prevTargetId = targetId[idx];
        u.prevCommitId = commitId[idx];
        u.prevTs = ts[idx];
        u.prevHits = hits[idx];
        u.prevDistinctDays = distinctDays[idx];
        u.prevLastDay = lastDay[idx];
        u.prevText = text[idx];
        u.prevPinyin = pinyin[idx];
        u.prevInitials = initials[idx];
        u.prevKey.assign(keys.begin() + static_cast<size_t>(idx) * dim,
                         keys.begin() + static_cast<size_t>(idx + 1) * dim);
        undoLog.push_back(std::move(u));
        while (undoLog.size() > 32) {
            undoLog.pop_front();
        }
    }

    int chooseSlot(int32_t curDay) {
        if (size < kL2Cap) {
            const int idx = size++;
            ptr = size % kL2Cap;
            return idx;
        }
        for (int i = 0; i < kL2Cap; ++i) {
            if (!active[i]) {
                return i;
            }
        }
        // Utility-tiered eviction replacing pure FIFO: strongly protect
        // multi-day & repeatedly merged episodes against single-day bursts.
        int victim = 0;
        float worstUtil = 1e30F;
        for (int i = 0; i < kL2Cap; ++i) {
            const float dayAge =
                (curDay > 0 && lastDay[i] > 0 && curDay >= lastDay[i])
                    ? static_cast<float>(curDay - lastDay[i])
                    : static_cast<float>(std::max(0, step - ts[i])) / 250.0F;
            const float h = static_cast<float>(std::max<uint16_t>(1U, hits[i]));
            const float dd = static_cast<float>(
                std::min<uint16_t>(30U, std::max<uint16_t>(1U, distinctDays[i])));
            const float util = std::log1p(h) + 1.5F * dd - dayAge / 30.0F;
            if (util < worstUtil ||
                (util == worstUtil && ts[i] < ts[victim])) {
                worstUtil = util;
                victim = i;
            }
        }
        ptr = (victim + 1) % kL2Cap;
        return victim;
    }

    void insertQuantized(const int8_t *qq, const std::string &txt, int tid,
                         int64_t cid, const std::string &py,
                         const std::string &inits, uint16_t addHits,
                         uint16_t addDays, int32_t curDay, bool recordUndo) {
        ++step;
        if (txt.empty()) {
            return;
        }
        const bool isOov = (tid <= 0);
        constexpr float kScale = 1.0F / (127.0F * 127.0F);
        // 1) In-place similarity merge with existing same-word episode (>= 0.80)
        int bestIdx = -1;
        float bestSim = kL2MergeCosine;
        for (int i = 0; i < size; ++i) {
            if (!active[i] || text[i] != txt) {
                continue;
            }
            const int8_t *row = keys.data() + static_cast<size_t>(i) * dim;
            const float sim = static_cast<float>(dotI8(row, qq, dim)) * kScale;
            if (sim >= bestSim) {
                bestSim = sim;
                bestIdx = i;
            }
        }
        if (bestIdx >= 0) {
            if (recordUndo) {
                recordSlotUndo(cid, bestIdx);
            }
            int8_t *dst = keys.data() + static_cast<size_t>(bestIdx) * dim;
            float norm2 = 1e-8F;
            std::vector<float> blended(static_cast<size_t>(dim));
            for (int j = 0; j < dim; ++j) {
                blended[j] = 0.80F * static_cast<float>(dst[j]) +
                             0.20F * static_cast<float>(qq[j]);
                norm2 += blended[j] * blended[j];
            }
            const float inv = 127.0F / std::sqrt(norm2);
            for (int j = 0; j < dim; ++j) {
                dst[j] = static_cast<int8_t>(std::clamp(
                    static_cast<int>(std::lrintf(blended[j] * inv)), -127, 127));
            }
            const uint16_t oldHits = hits[bestIdx];
            hits[bestIdx] = static_cast<uint16_t>(std::min<uint32_t>(
                65535U, static_cast<uint32_t>(oldHits) + addHits));
            adjustPhraseCount(txt, static_cast<int>(hits[bestIdx] - oldHits));
            if (curDay > 0 && lastDay[bestIdx] != curDay) {
                distinctDays[bestIdx] = static_cast<uint16_t>(std::min<uint32_t>(
                    255U, static_cast<uint32_t>(distinctDays[bestIdx]) +
                              std::max<uint16_t>(1U, addDays)));
                lastDay[bestIdx] = curDay;
            } else if (addDays > distinctDays[bestIdx]) {
                distinctDays[bestIdx] = addDays;
            }
            ts[bestIdx] = step;
            commitId[bestIdx] = cid;
            if (pinyin[bestIdx].empty() && !py.empty()) {
                pinyin[bestIdx] = py;
            }
            if (initials[bestIdx].empty() && !inits.empty()) {
                initials[bestIdx] = inits;
            }
            return;
        }

        // 2) Allocate free slot or evict lowest-utility victim
        const int idx = chooseSlot(curDay);
        if (recordUndo) {
            recordSlotUndo(cid, idx);
        }
        if (active[idx] && !text[idx].empty()) {
            adjustPhraseCount(text[idx],
                              -static_cast<int>(std::max<uint16_t>(1U, hits[idx])));
        }
        std::copy_n(qq, dim, keys.data() + static_cast<size_t>(idx) * dim);
        targetId[idx] = isOov ? -1 : tid;
        active[idx] = 1;
        commitId[idx] = cid;
        ts[idx] = step;
        hits[idx] = std::max<uint16_t>(1U, addHits);
        distinctDays[idx] = std::max<uint16_t>(1U, addDays);
        lastDay[idx] = curDay;
        text[idx] = txt;
        pinyin[idx] = py;
        initials[idx] = inits;
        adjustPhraseCount(txt, static_cast<int>(hits[idx]));
    }

    void observe(const float *q, const std::string &txt, int tid, float baseP,
                 int64_t cid, const std::string &py,
                 const std::string &inits = {}, uint64_t now = 0) {
        if (txt.empty()) {
            return;
        }
        const bool isOov = (tid <= 0);
        if (!isOov && baseP >= kL2SurpriseThresh) {
            ++step;
            return;
        }
        float norm2 = 1e-8F;
        for (int i = 0; i < dim; ++i) {
            norm2 += q[i] * q[i];
        }
        const float inv = 127.0F / std::sqrt(norm2);
        std::vector<int8_t> qq(static_cast<size_t>(dim));
        for (int i = 0; i < dim; ++i) {
            qq[i] = static_cast<int8_t>(
                std::clamp(static_cast<int>(std::lrintf(q[i] * inv)), -127, 127));
        }
        const int32_t curDay =
            now > 0 ? static_cast<int32_t>(now / 86400ULL) : 0;
        insertQuantized(qq.data(), txt, tid, cid, py, inits, 1, 1, curDay, true);
    }

    void undoCommit(int64_t cid) {
        bool restoredFromLog = false;
        while (!undoLog.empty() && undoLog.back().commitId == cid) {
            auto u = std::move(undoLog.back());
            undoLog.pop_back();
            restoredFromLog = true;
            const int i = u.slot;
            if (i < 0 || i >= kL2Cap) {
                continue;
            }
            if (active[i] && !text[i].empty()) {
                adjustPhraseCount(text[i],
                                  -static_cast<int>(std::max<uint16_t>(1U, hits[i])));
            }
            active[i] = u.prevActive;
            targetId[i] = u.prevTargetId;
            commitId[i] = u.prevCommitId;
            ts[i] = u.prevTs;
            hits[i] = u.prevHits;
            distinctDays[i] = u.prevDistinctDays;
            lastDay[i] = u.prevLastDay;
            text[i] = std::move(u.prevText);
            pinyin[i] = std::move(u.prevPinyin);
            initials[i] = std::move(u.prevInitials);
            if (static_cast<int>(u.prevKey.size()) == dim) {
                std::copy_n(u.prevKey.data(), dim,
                            keys.data() + static_cast<size_t>(i) * dim);
            }
            if (active[i] && !text[i].empty()) {
                adjustPhraseCount(text[i],
                                  static_cast<int>(std::max<uint16_t>(1U, hits[i])));
            }
            size = std::min(size, u.prevSize);
        }
        if (restoredFromLog) {
            return;
        }
        for (int i = 0; i < size; ++i) {
            if (active[i] && commitId[i] == cid) {
                adjustPhraseCount(text[i],
                                  -static_cast<int>(std::max<uint16_t>(1U, hits[i])));
                active[i] = 0;
                hits[i] = 0;
                distinctDays[i] = 0;
                lastDay[i] = 0;
                text[i].clear();
                pinyin[i].clear();
                initials[i].clear();
            }
        }
    }

    void forget(std::string_view w) {
        phraseCounts.erase(std::string(w));
        undoLog.clear();
        for (int i = 0; i < size; ++i) {
            if (active[i] && text[i] == w) {
                active[i] = 0;
                hits[i] = 0;
                distinctDays[i] = 0;
                lastDay[i] = 0;
                text[i].clear();
                pinyin[i].clear();
                initials[i].clear();
            }
        }
    }

    // Returns (inVocabDist {wid -> prob}, oovDist {text -> prob}, gateLambda)
    float query(
        const float *q, std::string_view pyPrefix, float simFloor,
        float simMid, float maxLam,
        const std::unordered_set<std::string, TransparentStrHash,
                                 TransparentStrEq> &blocked,
        std::unordered_map<int, float> &outVocab,
        std::unordered_map<std::string, float> &outOov) const {
        if (size == 0 || (pyPrefix.empty() && size < 2)) {
            return 0.0F;
        }
        std::vector<int8_t> qq(static_cast<size_t>(dim));
        float norm2 = 1e-8F;
        for (int i = 0; i < dim; ++i) {
            norm2 += q[i] * q[i];
        }
        const float inv = 127.0F / std::sqrt(norm2);
        for (int i = 0; i < dim; ++i) {
            qq[i] = static_cast<int8_t>(
                std::clamp(static_cast<int>(std::lrintf(q[i] * inv)), -127, 127));
        }
        constexpr float kScale = 1.0F / (127.0F * 127.0F);
        std::vector<std::pair<float, int>> hits;
        hits.reserve(32);
        const bool allowJianpin = pyPrefix.size() >= 2;
        for (int i = 0; i < size; ++i) {
            if (!active[i] || text[i].empty() || blocked.contains(text[i])) {
                continue;
            }
            if (!pyPrefix.empty()) {
                const bool matchFull = pinyin[i].starts_with(pyPrefix);
                const bool matchJp =
                    allowJianpin && !initials[i].empty() &&
                    initials[i].starts_with(pyPrefix);
                if (!matchFull && !matchJp) {
                    continue;
                }
            }
            if (pyPrefix.empty() && targetId[i] < 0) {
                auto it = phraseCounts.find(text[i]);
                if (it == phraseCounts.end() || it->second < 2) {
                    continue;
                }
            }
            const int8_t *row = keys.data() + static_cast<size_t>(i) * dim;
            const float sim =
                static_cast<float>(dotI8(row, qq.data(), dim)) * kScale;
            if (sim >= simFloor) {
                hits.emplace_back(sim, i);
            }
        }
        if (hits.empty()) {
            return 0.0F;
        }
        constexpr size_t kTopK = 24;
        if (hits.size() > kTopK) {
            std::partial_sort(hits.begin(), hits.begin() + kTopK, hits.end(),
                              [](const auto &a, const auto &b) {
                                  return a.first > b.first;
                              });
            hits.resize(kTopK);
        } else {
            std::sort(hits.begin(), hits.end(),
                      [](const auto &a, const auto &b) {
                          return a.first > b.first;
                      });
        }
        const float maxSim = hits.front().first;
        float peak = -1e30F;
        std::vector<float> weights(hits.size());
        for (size_t i = 0; i < hits.size(); ++i) {
            const int slot = hits[i].second;
            const float age =
                static_cast<float>(std::max(0, step - ts[slot]));
            const float durabilityBonus = std::min(
                1.5F,
                0.25F * std::log1p(static_cast<float>(
                            std::max<int>(0, static_cast<int>(this->hits[slot]) - 1))));
            weights[i] = hits[i].first * 14.0F + durabilityBonus - age / 20000.0F;
            if (weights[i] > peak) {
                peak = weights[i];
            }
        }
        float sum = 0.0F;
        for (float &w : weights) {
            w = std::exp(w - peak);
            sum += w;
        }
        const float invS = 1.0F / sum;
        for (size_t i = 0; i < hits.size(); ++i) {
            const int slot = hits[i].second;
            const float p = weights[i] * invS;
            if (targetId[slot] > 0) {
                outVocab[targetId[slot]] += p;
            } else {
                outOov[text[slot]] += p;
            }
        }
        // Explicit typed pinyin prefix is independent user intent; no episode-count
        // warmup needed (even a brand-new user can recall a newly learned project
        // name immediately on key 1). Zero-key still warms up gently unless OOV
        // already reached >=2 confirmations.
        const float warmup = (!pyPrefix.empty() || !outOov.empty())
                                 ? 1.0F
                                 : std::min(1.0F, static_cast<float>(size) / 64.0F);
        return warmup * maxLam /
               (1.0F + std::exp(-12.0F * (maxSim - simMid)));
    }

    size_t activeCount() const {
        size_t n = 0;
        for (int i = 0; i < size; ++i) {
            n += active[i];
        }
        return n;
    }

    size_t approxBytes() const {
        return keys.size() + static_cast<size_t>(size) * 40;
    }
};

struct L3aState {
    struct WordStability {
        uint16_t distinctDays = 1;
        int32_t lastDay = 0;
    };

    int dModel = 192;
    int dEmb = 128;
    int seenTokens = 0;
    int updates = 0;
    uint64_t lastDecaySec = 0;
    std::vector<float> A; // [kRank * dModel]
    std::vector<float> B; // [dEmb * kRank]
    std::vector<float> dU; // [dEmb]
    std::unordered_map<int, float> bUser;
    std::unordered_map<int, int> wordHits;
    std::unordered_map<int, WordStability> wordDays;

    struct Snapshot {
        bool valid = false;
        int64_t commitId = 0;
        int seenTokens = 0;
        int prevUpdates = 0;
        uint64_t prevLastDecaySec = 0;
        std::vector<float> A, B, dU;
        // (wid, hadBias, prevBias, prevHits, hadDays, prevDays)
        std::vector<std::tuple<int, bool, float, int, bool, WordStability>>
            touchedWords;
    };
    static constexpr size_t kMaxUndoDepth = 4;
    std::deque<Snapshot> undoLog;

    void beginCommitSnapshot(int64_t cid) {
        Snapshot snap;
        snap.valid = true;
        snap.commitId = cid;
        snap.seenTokens = seenTokens;
        snap.prevUpdates = updates;
        snap.prevLastDecaySec = lastDecaySec;
        snap.A = A;
        snap.B = B;
        snap.dU = dU;
        undoLog.push_back(std::move(snap));
        while (undoLog.size() > kMaxUndoDepth) {
            undoLog.pop_front();
        }
    }

    void recordTouchedWordForUndo(int wid) {
        if (undoLog.empty() || !undoLog.back().valid || wid < 0) {
            return;
        }
        auto &snap = undoLog.back();
        for (const auto &t : snap.touchedWords) {
            if (std::get<0>(t) == wid) {
                return;
            }
        }
        auto bit = bUser.find(wid);
        auto hit = wordHits.find(wid);
        auto dit = wordDays.find(wid);
        snap.touchedWords.emplace_back(
            wid, bit != bUser.end(),
            bit != bUser.end() ? bit->second : 0.0F,
            hit != wordHits.end() ? hit->second : 0,
            dit != wordDays.end(),
            dit != wordDays.end() ? dit->second : WordStability{0, 0});
    }

    uint16_t distinctDaysOf(int wid) const {
        auto it = wordDays.find(wid);
        return it != wordDays.end() ? it->second.distinctDays : 1U;
    }

    void enforceWordStatsCap() {
        auto pruneMap = [&](auto &map) {
            if (map.size() <= kMaxL3aWordStats) {
                return;
            }
            const size_t target = kMaxL3aWordStats * 7 / 8;
            struct Victim {
                int wid;
                float score;
            };
            std::vector<Victim> victims;
            victims.reserve(map.size());
            for (const auto &[wid, _] : map) {
                if (bUser.contains(wid)) {
                    continue;
                }
                auto hitIt = wordHits.find(wid);
                const float h =
                    hitIt != wordHits.end() ? static_cast<float>(hitIt->second) : 0.0F;
                const float dd = static_cast<float>(distinctDaysOf(wid));
                victims.push_back({wid, dd * 4.0F + std::log1p(std::max(0.0F, h))});
            }
            if (victims.empty() || map.size() <= target) {
                return;
            }
            const size_t drop = std::min(victims.size(), map.size() - target);
            std::nth_element(victims.begin(),
                             victims.begin() + static_cast<ptrdiff_t>(drop),
                             victims.end(),
                             [](const Victim &a, const Victim &b) {
                                 return a.score < b.score;
                             });
            for (size_t i = 0; i < drop; ++i) {
                map.erase(victims[i].wid);
            }
        };
        pruneMap(wordHits);
        pruneMap(wordDays);
    }

    void evictWeakestBUser() {
        if (bUser.size() < kMaxL3aBUser) {
            return;
        }
        auto victim = bUser.end();
        float minScore = 1e30F;
        for (auto it = bUser.begin(); it != bUser.end(); ++it) {
            const float prot = (distinctDaysOf(it->first) >= 2U) ? 3.0F : 1.0F;
            const float sc = std::fabs(it->second) * prot;
            if (sc < minScore) {
                minScore = sc;
                victim = it;
            }
        }
        if (victim != bUser.end()) {
            recordTouchedWordForUndo(victim->first);
            bUser.erase(victim);
        }
    }

    void init(int dm, int de) {
        dModel = dm;
        dEmb = de;
        seenTokens = 0;
        updates = 0;
        lastDecaySec = 0;
        A.resize(static_cast<size_t>(kRank) * dm);
        B.assign(static_cast<size_t>(de) * kRank, 0.0F);
        dU.assign(static_cast<size_t>(de), 0.0F);
        bUser.clear();
        wordHits.clear();
        wordDays.clear();
        undoLog.clear();
        const float scale = 1.0F / std::sqrt(static_cast<float>(dm));
        uint32_t st = 374U;
        for (float &v : A) {
            st = st * 1664525U + 1013904223U;
            v = ((static_cast<float>(st >> 8) / static_cast<float>(1U << 24)) *
                     2.0F -
                 1.0F) *
                scale;
        }
    }

    inline float warmupGain() const {
        return static_cast<float>(seenTokens) /
               (static_cast<float>(seenTokens) + kWarmupTokens);
    }

    void adaptQuery(const float *h, const float *qBase, float *qOut) const {
        const float gain = warmupGain();
        if (gain < 1e-4F) {
            std::copy(qBase, qBase + dEmb, qOut);
            return;
        }
        std::array<float, kRank> mid{};
        for (int r = 0; r < kRank; ++r) {
            float acc = 0.0F;
            const float *ar = A.data() + static_cast<size_t>(r) * dModel;
            for (int j = 0; j < dModel; ++j) {
                acc += ar[j] * h[j];
            }
            mid[r] = acc;
        }
        float qn2 = 1e-8F;
        float dn2 = 1e-12F;
        std::vector<float> dq(static_cast<size_t>(dEmb));
        for (int i = 0; i < dEmb; ++i) {
            float acc = dU[i];
            const float *bi = B.data() + static_cast<size_t>(i) * kRank;
            for (int r = 0; r < kRank; ++r) {
                acc += bi[r] * mid[r];
            }
            dq[i] = acc * gain;
            qn2 += qBase[i] * qBase[i];
            dn2 += dq[i] * dq[i];
        }
        const float clampSc =
            std::min(1.0F, (kMaxDeltaRatio * std::sqrt(qn2)) / std::sqrt(dn2));
        for (int i = 0; i < dEmb; ++i) {
            qOut[i] = qBase[i] + dq[i] * clampSc;
        }
    }

    inline float wordBias(int wid) const {
        auto it = bUser.find(wid);
        if (it == bUser.end()) {
            return 0.0F;
        }
        float b = it->second;
        if (b > 0.0F) {
            auto hitIt = wordHits.find(wid);
            const float c =
                (hitIt == wordHits.end()) ? 0.0F : static_cast<float>(hitIt->second);
            b *= c / (c + 2.0F);
        }
        b *= warmupGain();
        if (wid == 0) {
            b = std::clamp(b, -0.8F, 0.8F);
        }
        return b;
    }

    // Closed-form online CE gradient step using Top-64 + target softmax expectation!
    // Uses wall-clock 45-day half-life decay + ultra-gentle step regularization +
    // multi-day stability damping to prevent catastrophic forgetting during topic bursts.
    void onlineStep(const ModelData &m, const float *h, const float *qBase,
                    int targetId, uint64_t now = 0) {
        if (targetId < 0 || targetId >= m.unkId) {
            return;
        }
        recordTouchedWordForUndo(targetId);

        if (now > 0) {
            if (lastDecaySec == 0) {
                lastDecaySec = now;
            } else if (now > lastDecaySec && now - lastDecaySec >= 3600ULL) {
                const float elapsedDays =
                    static_cast<float>(now - lastDecaySec) / 86400.0F;
                const float timeFactor =
                    std::exp2(-elapsedDays / kL3HalfLifeDays);
                const float multiDayFactor =
                    std::exp2(-elapsedDays / kL3MultiDayHalfLifeDays);
                const float aTimeFactor =
                    1.0F - (1.0F - timeFactor) * warmupGain();
                for (float &v : A) v *= aTimeFactor;
                for (float &v : B) v *= timeFactor;
                for (float &v : dU) v *= timeFactor;
                for (auto &[wid, val] : bUser) {
                    recordTouchedWordForUndo(wid);
                    val *= (distinctDaysOf(wid) >= 2U) ? multiDayFactor
                                                       : timeFactor;
                }
                lastDecaySec = now;
            }
        }

        ++seenTokens;
        ++updates;
        wordHits[targetId]++;
        if (now > 0) {
            const int32_t curDay = static_cast<int32_t>(now / 86400ULL);
            auto dit = wordDays.find(targetId);
            if (dit == wordDays.end()) {
                wordDays[targetId] = WordStability{1U, curDay};
            } else if (dit->second.lastDay != curDay) {
                dit->second.distinctDays = static_cast<uint16_t>(
                    std::min<uint32_t>(255U, dit->second.distinctDays + 1U));
                dit->second.lastDay = curDay;
            }
        }
        if (wordHits.size() > kMaxL3aWordStats ||
            wordDays.size() > kMaxL3aWordStats) {
            enforceWordStatsCap();
        }

        std::vector<float> qAdapt(static_cast<size_t>(dEmb));
        adaptQuery(h, qBase, qAdapt.data());

        // Fast Top-64 + target expectation over Top-1024 frequent words (~0.04 ms!)
        std::vector<int8_t> qq(static_cast<size_t>(dEmb));
        const float qSc = quantizeVec(qAdapt.data(), dEmb, qq.data());
        const int scanN = std::min(1024, m.unkId);
        std::vector<std::pair<float, int>> top;
        top.reserve(static_cast<size_t>(scanN) + 1);
        bool hasTarget = false;
        for (int i = 0; i < scanN; ++i) {
            const float z =
                m.effEmb.dotRowI8(i, qq.data(), qSc) + m.outBias[i] + wordBias(i);
            top.emplace_back(z, i);
            if (i == targetId) {
                hasTarget = true;
            }
        }
        if (!hasTarget) {
            const float z = m.effEmb.dotRowI8(targetId, qq.data(), qSc) +
                            m.outBias[targetId] + wordBias(targetId);
            top.emplace_back(z, targetId);
        }
        constexpr size_t kExpK = 64;
        if (top.size() > kExpK) {
            std::partial_sort(top.begin(), top.begin() + kExpK, top.end(),
                              [](const auto &a, const auto &b) {
                                  return a.first > b.first;
                              });
            // Keep target inside the top-k expectation set
            bool targetInTop = false;
            for (size_t i = 0; i < kExpK; ++i) {
                if (top[i].second == targetId) {
                    targetInTop = true;
                    break;
                }
            }
            if (!targetInTop) {
                const float z = m.effEmb.dotRowI8(targetId, qq.data(), qSc) +
                                m.outBias[targetId] + wordBias(targetId);
                top[kExpK - 1] = {z, targetId};
            }
            top.resize(kExpK);
        }
        float peak = -1e30F;
        for (const auto &[z, _] : top) {
            peak = std::max(peak, z);
        }
        float sum = 0.0F;
        for (auto &[z, _] : top) {
            z = std::exp(z - peak);
            sum += z;
        }
        const float invS = 1.0F / sum;
        std::vector<float> expEmb(static_cast<size_t>(dEmb), 0.0F);
        std::vector<float> rowBuf(static_cast<size_t>(dEmb));
        float pTarget = 0.0F;
        for (const auto &[wRaw, wid] : top) {
            const float p = wRaw * invS;
            if (wid == targetId) {
                pTarget = p;
            }
            m.effEmb.rowDequant(wid, rowBuf.data());
            for (int j = 0; j < dEmb; ++j) {
                expEmb[j] += p * rowBuf[j];
            }
        }
        m.effEmb.rowDequant(targetId, rowBuf.data());

        const float wg = warmupGain();
        const float lr =
            kL3Lr * (0.25F + 0.75F * std::min(1.0F, static_cast<float>(seenTokens) /
                                                        kWarmupTokens));
        std::vector<float> gq(static_cast<size_t>(dEmb));
        float gNorm2 = 0.0F;
        for (int j = 0; j < dEmb; ++j) {
            gq[j] = expEmb[j] - rowBuf[j];
            gNorm2 += gq[j] * gq[j];
        }
        const float clip = (gNorm2 > 1.0F) ? (1.0F / std::sqrt(gNorm2)) : 1.0F;
        for (float &v : gq) {
            v *= lr * clip;
        }

        std::array<float, kRank> mid{};
        for (int r = 0; r < kRank; ++r) {
            float acc = 0.0F;
            const float *ar = A.data() + static_cast<size_t>(r) * dModel;
            for (int j = 0; j < dModel; ++j) {
                acc += ar[j] * h[j];
            }
            mid[r] = acc;
        }
        std::array<float, kRank> gMid{};
        for (int r = 0; r < kRank; ++r) {
            float g = 0.0F;
            for (int i = 0; i < dEmb; ++i) {
                float &bRef = B[static_cast<size_t>(i) * kRank + r];
                g += bRef * gq[i];
                bRef = bRef * kL3StepReg - gq[i] * mid[r];
            }
            gMid[r] = g;
        }
        // Scale A's weight decay by warmupGain so random projection A does NOT
        // collapse toward zero during the 2000-token cold-start warmup while B~0!
        const float aDecay = 1.0F - (1.0F - kL3StepReg) * wg;
        for (int r = 0; r < kRank; ++r) {
            float *ar = A.data() + static_cast<size_t>(r) * dModel;
            for (int j = 0; j < dModel; ++j) {
                ar[j] = ar[j] * aDecay - gMid[r] * h[j];
            }
        }
        for (int i = 0; i < dEmb; ++i) {
            dU[i] = dU[i] * kL3StepReg - gq[i];
        }

        // Update sparse personal word bias (bounded, evicts weakest at 4,096)
        if (bUser.size() >= kMaxL3aBUser && !bUser.contains(targetId)) {
            evictWeakestBUser();
        }
        {
            float &bt = bUser[targetId];
            bt = std::clamp(bt * kL3StepReg + lr * 1.5F * (1.0F - pTarget),
                            -2.5F, 2.5F);
        }
        for (const auto &[wRaw, wid] : top) {
            if (wid == targetId) {
                continue;
            }
            auto it = bUser.find(wid);
            if (it != bUser.end()) {
                recordTouchedWordForUndo(wid);
                const float damp = (distinctDaysOf(wid) >= 2U) ? 0.35F : 1.0F;
                const float stepReg = 1.0F - (1.0F - kL3StepReg) * damp;
                it->second = std::clamp(
                    it->second * stepReg - lr * 1.2F * damp * (wRaw * invS),
                    -2.5F, 2.5F);
            }
        }
    }

    bool undoLast(int64_t expectedCommitId = 0) {
        if (undoLog.empty() || !undoLog.back().valid) {
            return false;
        }
        if (expectedCommitId != 0 &&
            undoLog.back().commitId != expectedCommitId) {
            return false;
        }
        auto snap = std::move(undoLog.back());
        undoLog.pop_back();
        seenTokens = snap.seenTokens;
        updates = snap.prevUpdates;
        lastDecaySec = snap.prevLastDecaySec;
        A = std::move(snap.A);
        B = std::move(snap.B);
        dU = std::move(snap.dU);
        for (const auto &[wid, hadBias, prevBias, prevHits, hadDays, prevDays] :
             snap.touchedWords) {
            if (prevHits == 0) {
                wordHits.erase(wid);
            } else {
                wordHits[wid] = prevHits;
            }
            if (!hadBias) {
                bUser.erase(wid);
            } else {
                bUser[wid] = prevBias;
            }
            if (!hadDays) {
                wordDays.erase(wid);
            } else {
                wordDays[wid] = prevDays;
            }
        }
        return true;
    }

    void forgetWordId(int wid) {
        bUser.erase(wid);
        wordHits.erase(wid);
        wordDays.erase(wid);
    }

    size_t approxBytes() const {
        return (A.size() + B.size() + dU.size()) * sizeof(float) +
               bUser.size() * 24 + wordHits.size() * 16 + wordDays.size() * 16;
    }
};

// Word IDs only. Separate sentence openers from in-clause habits. The model
// fingerprint invalidates these aggregates on a vocabulary change.
struct ExpressionStyle {
    static constexpr int maxWords = 4096;
    static constexpr size_t maxEdits = 64;
    struct Counts {
        int start = 0;
        int inside = 0;
        int total() const { return start + inside; }
    };
    struct Edit {
        int from, to, votes;
    };
    std::unordered_map<int, Counts> counts;
    std::vector<Edit> edits;
    int observations = 0;

    // One transaction per manual commit, including an editor notification
    // which can arrive after the commit. No undo state is serialized.
    std::vector<std::pair<int, Counts>> undo;
    std::vector<Edit> oldEdits;
    int oldTotal = 0;
    int manualId = 0;
    bool edited = false;

    void begin(int id = 0) {
        undo.clear();
        oldEdits.clear();
        oldTotal = observations;
        manualId = id;
        edited = false;
    }

    void decay(bool recordUndo) {
        observations = 0;
        for (auto &[id, c] : counts) {
            if (recordUndo) undo.emplace_back(id, c);
            c.start /= 2;
            c.inside /= 2;
            observations += c.total();
        }
        std::erase_if(counts, [](const auto &p) { return !p.second.total(); });
    }

    void add(int id, Counts delta) {
        if (observations >= maxWords) decay(true);
        auto &c = counts[id];
        undo.emplace_back(id, c);
        c.start += delta.start;
        c.inside += delta.inside;
        observations += delta.total();
    }

    void rollback() {
        for (auto i = undo.rbegin(); i != undo.rend(); ++i) {
            if (i->second.total()) counts[i->first] = i->second;
            else counts.erase(i->first);
        }
        observations = oldTotal;
        if (edited) edits.swap(oldEdits);
        begin();
    }

    // Shrink toward the vocabulary's frequency rank. A single occurrence
    // belongs to short-term topic memory, never to style.
    float lift(int id, bool opener) const {
        const auto it = counts.find(id);
        if (it == counts.end() || it->second.total() < 2) return 0;
        const auto &c = it->second;
        const float n = opener ? c.start + 0.25F * c.inside
                               : c.inside + 0.25F * c.start;
        const float expected = observations / (8.0F * (id + 5.0F));
        return std::clamp(std::log((1.5F + n) / (1.5F + expected)), 0.0F, 1.5F);
    }

    void vote(int from, int to, int n) {
        for (auto it = edits.begin(); it != edits.end(); ++it) {
            if (it->from == from && it->to == to) {
                it->votes = std::min(8, it->votes + n);
                return;
            }
            if (it->from == to && it->to == from) {
                if (it->votes == n) edits.erase(it);
                else if (it->votes > n) it->votes -= n;
                else *it = {from, to, n - it->votes};
                return;
            }
        }
        if (edits.size() == maxEdits) {
            edits.erase(std::min_element(edits.begin(), edits.end(),
                [](const auto &a, const auto &b) { return a.votes < b.votes; }));
        }
        edits.push_back({from, to, n});
    }

    void merge(const ExpressionStyle &src) {
        // Age both profiles equally when their combined evidence exceeds
        // the budget. Replaying counts by hash iteration order would bias it.
        for (const auto &[id, c] : src.counts) {
            auto &dst = counts[id];
            dst.start += c.start;
            dst.inside += c.inside;
        }
        observations += src.observations;
        if (observations > maxWords) decay(false);
        for (const auto &e : src.edits) vote(e.from, e.to, e.votes);
        begin();
    }

    void forget(int id) {
        begin();
        if (auto it = counts.find(id); it != counts.end()) {
            observations -= it->second.total();
            counts.erase(it);
        }
        std::erase_if(edits, [id](const Edit &e) { return e.from == id || e.to == id; });
    }

    void adapt(const ModelData &m, std::vector<PinyinLivingModel::Prediction> &ranked,
               bool zeroKey) const {
        for (auto &p : ranked) {
            float gain = lift(m.lookupWord(p.word), false);
            if (gain > 0) {
                p.prob = std::min(1.0F, p.prob * std::exp(0.22F * gain));
                p.isPersonal = true;
            }
        }
        // Only suggest an alternative when its source is already likely.
        // Never overwrite text, cascade edits, or bypass a typed spelling.
        if (!zeroKey || edits.empty() || ranked.empty()) return;
        const auto best = std::max_element(ranked.begin(), ranked.end(),
            [](const auto &a, const auto &b) { return a.prob < b.prob; });
        const int source = m.lookupWord(best->word);
        int target = 0, votes = 1;
        for (const auto &e : edits) {
            if (e.from == source && e.votes > votes) {
                target = e.to;
                votes = e.votes;
            }
        }
        if (!target || target >= m.unkId) return;
        auto alt = std::find_if(ranked.begin(), ranked.end(),
            [&](const auto &p) { return p.word == m.words[target]; });
        const float score = std::min(1.0F, best->prob * 1.05F);
        best->prob *= 0.85F;
        if (alt != ranked.end()) {
            alt->prob = score;
            alt->isPersonal = true;
        } else {
            ranked.push_back({m.words[target], m.pinyins[target], score, true, false});
        }
    }
};

// Bounded word/pronunciation index. Only repeated manual commits graduate
// to disk. Both indexes keep word keys, never iterators invalidated by undo.
struct PersonalLexicon {
    static constexpr size_t limit = 1536;
    struct Entry {
        std::string word, py;
        int hits = 0;
        std::array<int8_t, 256> protoQ{};
        uint16_t protoHits = 0;
    };
    std::unordered_map<std::string, Entry> words;
    using Index = std::unordered_multimap<std::string, std::string,
                                          TransparentStrHash, TransparentStrEq>;
    Index initials, full;
    std::vector<Entry> undo;

    static bool valid(std::string_view w, std::string_view py) {
        if (w.size() < 6 || w.size() > 24 || !isAllHan(w) ||
            py.empty() || py.size() > 42 || py.front() == '\'' || py.back() == '\'') return false;
        size_t n = 1, len = 0;
        for (char c : py) {
            if (c == '\'') {
                if (!len) return false;
                ++n;
                len = 0;
            } else if (c < 'a' || c > 'z' || ++len > 6) return false;
        }
        return n >= 2 && n <= 6 && n == utf8CharCount(w);
    }
    void remove(const Entry &entry) {
        auto drop = [&](Index &index, const std::string &code) {
            auto [i, end] = index.equal_range(code);
            for (; i != end; ++i) {
                if (i->second == entry.word) {
                    index.erase(i);
                    break;
                }
            }
        };
        drop(initials, extractPinyinInitials(entry.py));
        drop(full, stripPinyin(entry.py));
        words.erase(entry.word);
    }
    void put(const Entry &e) {
        words.emplace(e.word, e);
        initials.emplace(extractPinyinInitials(e.py), e.word);
        full.emplace(stripPinyin(e.py), e.word);
    }
    void learn(const std::string &w, const std::string &py, int n = 1) {
        if (!valid(w, py)) return;
        if (auto it = words.find(w); it != words.end()) {
            // Never assign evidence from a different reading to this one.
            if (it->second.py != py) return;
            undo.push_back(it->second);
            it->second.hits = std::min(64, it->second.hits + n);
            return;
        }
        if (words.size() == limit) {
            auto victim = words.begin();
            for (auto i = words.begin(); i != words.end(); ++i) {
                if (i->second.hits < victim->second.hits) victim = i;
                if (victim->second.hits == 1) break;
            }
            undo.push_back(victim->second);
            remove(undo.back());
        }
        undo.push_back({w, py, 0});
        put({w, py, n});
    }
    void observeSlot(const std::string &w, const float *q, int dim) {
        if (!q || dim <= 0 || dim > 256) return;
        auto it = words.find(w);
        if (it == words.end()) return;
        float n2 = 1e-8F;
        for (int i = 0; i < dim; ++i) n2 += q[i] * q[i];
        const float inv = 1.0F / std::sqrt(n2);
        auto &e = it->second;
        if (e.protoHits == 0) {
            for (int i = 0; i < dim; ++i)
                e.protoQ[i] = static_cast<int8_t>(std::clamp<int>(std::lrintf(q[i] * inv * 127.0F), -127, 127));
            e.protoHits = 1;
            return;
        }
        float merged[256];
        float mn2 = 1e-8F;
        for (int i = 0; i < dim; ++i) {
            merged[i] = 0.75F * (static_cast<float>(e.protoQ[i]) / 127.0F) + 0.25F * (q[i] * inv);
            mn2 += merged[i] * merged[i];
        }
        const float minv = 127.0F / std::sqrt(mn2);
        for (int i = 0; i < dim; ++i)
            e.protoQ[i] = static_cast<int8_t>(std::clamp<int>(std::lrintf(merged[i] * minv), -127, 127));
        if (e.protoHits < 65535) ++e.protoHits;
    }
    float slotSimilarity(const std::string &w, const float *q, int dim, uint16_t *outHits = nullptr) const {
        if (outHits) *outHits = 0;
        if (!q || dim <= 0 || dim > 256) return 0.0F;
        auto it = words.find(w);
        if (it == words.end() || it->second.protoHits < 2) return 0.0F;
        if (outHits) *outHits = it->second.protoHits;
        float n2 = 1e-8F;
        for (int i = 0; i < dim; ++i) n2 += q[i] * q[i];
        const float inv = 127.0F / std::sqrt(n2);
        int8_t qq[256];
        for (int i = 0; i < dim; ++i)
            qq[i] = static_cast<int8_t>(std::clamp<int>(std::lrintf(q[i] * inv), -127, 127));
        return static_cast<float>(dotI8(it->second.protoQ.data(), qq, dim)) / (127.0F * 127.0F);
    }
    void rollback() {
        for (auto i = undo.rbegin(); i != undo.rend(); ++i) {
            if (auto it = words.find(i->word); it != words.end()) remove(it->second);
            if (i->hits) put(*i);
        }
        undo.clear();
    }
    void forget(std::string_view word) {
        undo.clear();
        for (auto i = words.begin(); i != words.end();) {
            const auto &e = (i++)->second;
            if (e.word.find(word) != std::string::npos) remove(e);
        }
    }
    std::vector<PinyinLivingModel::Prediction> lookup(std::string_view raw, bool spelled) const {
        const auto &index = spelled ? full : initials;
        auto [i, end] = index.equal_range(raw);
        std::vector<PinyinLivingModel::Prediction> result;
        for (; i != end; ++i) {
            const auto &e = words.at(i->second);
            if (e.hits < 2) continue;
            const float strength = std::min(0.36F, 0.06F * std::sqrt(static_cast<float>(e.hits)));
            result.push_back({e.word, e.py, strength, true, false});
        }
        std::sort(result.begin(), result.end(), [](const auto &a, const auto &b) {
            return a.prob == b.prob ? a.word < b.word : a.prob > b.prob;
        });
        if (result.size() > 4) result.resize(4);
        return result;
    }
};

// A repeated action can have different objects depending on an earlier
// cue. Match the last token exactly and allow the intervening words to vary.
struct IntentMemory {
    static constexpr size_t maxKeys = 1024, maxExamples = 24;
    struct Example {
        std::array<int, 4> cues{};
        int target = 0;
    };
    using Bucket = std::vector<Example>;
    std::unordered_map<int, Bucket> byLast;
    std::vector<std::pair<int, Bucket>> undo;

    static Example context(const ModelData &m, std::span<const std::string> tokens) {
        Example ex;
        for (size_t i = 0; i < ex.cues.size() && i + 2 <= tokens.size(); ++i) {
            int id = m.lookupWord(tokens[tokens.size() - 2 - i]);
            if (id > 0 && id < m.unkId) ex.cues[i] = id;
        }
        return ex;
    }
    void append(int last, Example ex) {
        if (!byLast.contains(last) && byLast.size() >= maxKeys) {
            auto victim = byLast.begin();
            for (auto i = byLast.begin(); i != byLast.end(); ++i) {
                if (i->second.size() < victim->second.size()) victim = i;
                if (victim->second.size() == 1) break;
            }
            undo.emplace_back(victim->first, std::move(victim->second));
            byLast.erase(victim);
        }
        auto &b = byLast[last];
        undo.emplace_back(last, b);
        if (b.size() == maxExamples) b.erase(b.begin());
        b.push_back(ex);
    }
    void learn(const ModelData &m, std::span<const std::string> tokens, int target) {
        if (tokens.size() < 2 || target <= 0 || target >= m.unkId) return;
        int last = m.lookupWord(tokens.back());
        if (last <= 0 || last >= m.unkId) return;
        auto ex = context(m, tokens);
        ex.target = target;
        append(last, ex);
    }
    void rollback() {
        for (auto i = undo.rbegin(); i != undo.rend(); ++i) {
            if (i->second.empty()) byLast.erase(i->first);
            else byLast[i->first] = std::move(i->second);
        }
        undo.clear();
    }
    void forget(int id) {
        undo.clear();
        byLast.erase(id);
        for (auto &[_, b] : byLast) {
            std::erase_if(b, [id](const Example &ex) {
                return id == ex.target || std::ranges::find(ex.cues, id) != ex.cues.end();
            });
        }
        std::erase_if(byLast, [](const auto &p) { return p.second.empty(); });
    }
    // Return only a repeated, unambiguous continuation of this cue + action.
    std::pair<int, float> predict(const ModelData &m, std::span<const std::string> tokens) const {
        if (tokens.size() < 2) return {};
        auto it = byLast.find(m.lookupWord(tokens.back()));
        if (it == byLast.end()) return {};
        const auto query = context(m, tokens);
        int bestId = 0;
        float confidence = 0;
        for (int cue : query.cues) {
            if (!cue) continue;
            int total = 0;
            std::unordered_map<int, int> votes;
            for (const auto &ex : it->second) {
                if (std::ranges::find(ex.cues, cue) == ex.cues.end()) continue;
                ++votes[ex.target];
                ++total;
            }
            for (const auto &[id, n] : votes) {
                if (n < 2 || n * 2 <= total) continue;
                const float score = static_cast<float>(n) / (total + 2);
                if (score > confidence) {
                    confidence = score;
                    bestId = id;
                }
            }
        }
        return {bestId, confidence};
    }
};

// Bounded associative cache of manually confirmed multi-word continuations.
// Store model IDs only. The hash selects a bucket, never determines equality.
struct Continuations {
    static constexpr size_t width = 8, slots = 512, capacity = 24;
    struct Path {
        int anchor = 0, previous = 0;
        std::array<int, width> tail{};
        uint8_t size = 0, hits = 1, ends = 0;
        int64_t last = 0; // volatile sequence ID, not a timestamp
    };
    static size_t index(int anchor, int previous) {
        return (static_cast<size_t>(previous) * 131 + anchor) % slots;
    }
    using Bucket = std::vector<Path>;
    std::unordered_map<size_t, Bucket> buckets, undo;

    void add(Path p, bool merging = false) {
        const size_t slot = index(p.anchor, p.previous);
        auto &b = buckets[slot];
        if (!merging) undo.try_emplace(slot, b);
        for (auto &old : b) {
            if (old.anchor != p.anchor || old.previous != p.previous || old.tail != p.tail) continue;
            if (merging || old.last != p.last) {
                old.hits = std::min(255, old.hits + p.hits);
                old.ends = std::min(255, old.ends + p.ends);
                old.last = p.last;
            }
            return;
        }
        if (b.size() == capacity) {
            auto weakest = std::min_element(b.begin(), b.end(), [](const Path &a, const Path &b) {
                return a.hits < b.hits;
            });
            if (weakest->hits > p.hits) return;
            b.erase(weakest);
        }
        b.push_back(p);
    }

    void observe(std::span<const int> ids, int64_t sequence, bool terminal = false) {
        for (size_t n = 2; n <= width && n < ids.size(); ++n) {
            const size_t i = ids.size() - n - 1;
            Path p;
            p.anchor = ids[i];
            p.previous = i ? ids[i - 1] : 0;
            p.size = n;
            p.last = sequence;
            std::copy_n(ids.begin() + i + 1, n, p.tail.begin());
            if (!terminal) {
                add(p);
                continue;
            }
            const size_t slot = index(p.anchor, p.previous);
            if (auto it = buckets.find(slot); it != buckets.end()) {
                for (auto &old : it->second) {
                    if (old.anchor == p.anchor && old.previous == p.previous && old.tail == p.tail &&
                        old.last == sequence && old.ends < old.hits) {
                        undo.try_emplace(slot, it->second);
                        ++old.ends;
                    }
                }
            }
        }
    }

    void rollback() {
        for (auto &[slot, b] : undo) {
            if (b.empty()) buckets.erase(slot);
            else buckets[slot] = std::move(b);
        }
        undo.clear();
    }

    std::string predict(const ModelData &m, std::span<const int> ids,
                        const L1State &l1, std::span<const std::string> prior) const {
        if (ids.empty()) return {};
        const int prev = ids.size() > 1 ? ids[ids.size() - 2] : 0;
        auto it = buckets.find(index(ids.back(), prev));
        if (it == buckets.end()) return {};
        const size_t n = prev ? 2 : 1;
        if (prior.size() < n) return {};
        const auto &order = l1.orders[n - 1];
        const auto followers = order.find(L1State::joinKey(prior, prior.size() - n, n));
        if (followers == order.end()) return {};
        float best = 0;
        std::string result;
        for (const auto &p : it->second) {
            if (p.anchor != ids.back() || p.hits < 2) continue;
            // Suppress generic prefixes with many competing continuations.
            if (p.previous != prev || p.hits * 5 < followers->second.total) continue;
            std::string text;
            for (size_t j = 0; j < p.size; ++j) text += m.words[p.tail[j]];
            if (!isAllHan(text) || utf8CharCount(text) > 16) continue;
            const float score = std::log1p(static_cast<float>(p.hits)) + 0.22F * p.size +
                                0.8F * p.ends / p.hits;
            if (score > best || (score == best && text < result)) {
                best = score;
                result = std::move(text);
            }
        }
        return result;
    }

    void forget(const ModelData &m, std::string_view word) {
        undo.clear();
        for (auto &[_, b] : buckets) {
            std::erase_if(b, [&](const Path &p) {
                std::string text = p.previous > 0 ? m.words[p.previous] : "";
                text += m.words[p.anchor];
                for (size_t j = 0; j < p.size; ++j) text += m.words[p.tail[j]];
                return text.find(word) != std::string::npos;
            });
        }
    }
};

// Bounded directed associative graph of personal cross-clause content-word
// jumps (A -> B, A != B). Pure int32 IDs (~24 KB/scope), < 10 us lookup.
struct AssocGraph {
    static constexpr size_t maxKeys = 512, maxEdges = 6;
    struct Edge {
        int dst = 0;
        uint16_t hits = 1;
        uint64_t lastClause = 0;
    };
    using Bucket = std::vector<Edge>;
    std::unordered_map<int, Bucket> edges, undo;

    void observe(int src, int dst, uint64_t curClause, bool merging = false) {
        if (src <= 64 || dst <= 64 || src == dst) return;
        if (!edges.contains(src) && edges.size() >= maxKeys) {
            auto victim = edges.begin();
            uint32_t minSum = 0xFFFFFFFFu;
            for (auto i = edges.begin(); i != edges.end(); ++i) {
                uint32_t s = 0;
                for (const auto &e : i->second) s += e.hits;
                if (s < minSum) {
                    minSum = s;
                    victim = i;
                    if (minSum <= 1) break;
                }
            }
            if (!merging) undo.try_emplace(victim->first, victim->second);
            edges.erase(victim);
        }
        auto &b = edges[src];
        if (!merging) undo.try_emplace(src, b);
        for (auto &e : b) {
            if (e.dst != dst) continue;
            if (merging || e.lastClause != curClause) {
                if (e.hits < 255) ++e.hits;
                e.lastClause = curClause;
            }
            return;
        }
        if (b.size() >= maxEdges) {
            auto weak = std::min_element(b.begin(), b.end(),
                [](const Edge &a, const Edge &b) { return a.hits < b.hits; });
            if (weak->hits > 1) return;
            b.erase(weak);
        }
        b.push_back({dst, 1, curClause});
    }

    void rollback() {
        for (auto &[k, b] : undo) {
            if (b.empty()) edges.erase(k);
            else edges[k] = std::move(b);
        }
        undo.clear();
    }

    void forget(int id) {
        undo.clear();
        edges.erase(id);
        for (auto &[_, b] : edges) {
            std::erase_if(b, [id](const Edge &e) { return e.dst == id; });
        }
        std::erase_if(edges, [](const auto &p) { return p.second.empty(); });
    }

    void merge(const AssocGraph &src) {
        for (const auto &[k, b] : src.edges) {
            for (const auto &e : b) {
                for (uint16_t n = 0; n < e.hits; ++n) observe(k, e.dst, 0, true);
            }
        }
        undo.clear();
    }
};

struct ExposurePenalty {
    struct Entry {
        uint16_t ignoredCount = 0;
        uint64_t lastSec = 0;
    };
    static constexpr size_t kMaxEntries = 512;
    std::unordered_map<std::string, Entry, TransparentStrHash, TransparentStrEq>
        entries;

    void recordIgnored(std::string_view word, uint64_t now, bool isTop1) {
        if (word.empty()) {
            return;
        }
        auto it = entries.find(word);
        if (it == entries.end()) {
            if (entries.size() >= kMaxEntries) {
                auto oldest = entries.begin();
                for (auto cur = entries.begin(); cur != entries.end(); ++cur) {
                    if (cur->second.lastSec < oldest->second.lastSec) {
                        oldest = cur;
                    }
                }
                entries.erase(oldest);
            }
            entries.emplace(
                std::string(word),
                Entry{static_cast<uint16_t>(isTop1 ? 2U : 1U), now});
            return;
        }
        if (now > it->second.lastSec) {
            const float halfLives =
                static_cast<float>(now - it->second.lastSec) / (12.0F * 3600.0F);
            if (halfLives >= 0.5F) {
                it->second.ignoredCount = static_cast<uint16_t>(
                    static_cast<float>(it->second.ignoredCount) *
                    std::exp2(-halfLives));
            }
        }
        it->second.ignoredCount = static_cast<uint16_t>(std::min<uint32_t>(
            32U, static_cast<uint32_t>(it->second.ignoredCount) +
                     (isTop1 ? 2U : 1U)));
        it->second.lastSec = now;
    }

    void clearWord(std::string_view word) {
        auto it = entries.find(word);
        if (it != entries.end()) {
            entries.erase(it);
        }
    }

    float logitPenalty(std::string_view word, uint64_t now) const {
        auto it = entries.find(word);
        if (it == entries.end() || it->second.ignoredCount < 3U) {
            return 0.0F;
        }
        float eff = static_cast<float>(it->second.ignoredCount);
        if (now > it->second.lastSec) {
            const float halfLives =
                static_cast<float>(now - it->second.lastSec) / (12.0F * 3600.0F);
            eff *= std::exp2(-halfLives);
        }
        if (eff < 2.5F) {
            return 0.0F;
        }
        return -std::min(1.20F, (eff - 2.0F) * 0.25F);
    }
};

struct ScopeState {
    Continuations tails;
    AssocGraph assoc;
    PersonalLexicon lexicon;
    IntentMemory intent;
    ExpressionStyle style;
    ExposurePenalty exposurePenalty;
    uint64_t lastTouch = 0;
    int64_t auxUndoCommitId = 0;
    L1State l1;
    L2State l2;
    L3aState l3a;
};

struct ScopeKey {
    std::string app;
    int role = 0;
    int peer = 0;
    bool operator==(const ScopeKey &o) const {
        return role == o.role && peer == o.peer && app == o.app;
    }
};

struct ScopeKeyHash {
    size_t operator()(const ScopeKey &k) const {
        return std::hash<std::string>{}(k.app) ^ (static_cast<size_t>(k.peer) << 8) ^
               (static_cast<size_t>(k.role) * 2654435761ULL);
    }
};

template <class T>
bool writePod(std::ostream &out, const T &v) {
    return static_cast<bool>(
        out.write(reinterpret_cast<const char *>(&v), sizeof(T)));
}

template <class T>
bool readPod(std::istream &in, T &v) {
    return static_cast<bool>(
        in.read(reinterpret_cast<char *>(&v), sizeof(T)));
}

bool writeStr(std::ostream &out, const std::string &s) {
    const uint16_t n = static_cast<uint16_t>(std::min<size_t>(s.size(), 65535));
    return writePod(out, n) &&
           (n == 0 || static_cast<bool>(out.write(s.data(), n)));
}

bool readStr(std::istream &in, std::string &s) {
    uint16_t n = 0;
    if (!readPod(in, n)) {
        return false;
    }
    s.resize(n);
    return n == 0 || static_cast<bool>(in.read(s.data(), n));
}

} // namespace

struct PinyinLivingModel::Impl {
    std::mutex loadMu;
    std::thread loaderThread;
    std::atomic<bool> loading{false};
    std::atomic<bool> ready{false};
    std::shared_ptr<const ModelData> model;

    mutable KVCache kv;
    mutable StepScratch scratch;
    mutable bool kvInited = false;
    mutable ScopeKey lastScope{};
    mutable uint64_t lastEventSec = 0;

    // One active editor only. No persistence, shared fallback or generated picks.
    struct Mention {
        std::string word, spelling, formatted;
        int64_t commit;
        uint64_t clause, time;
    };
    std::deque<Mention> mentions;
    uint64_t clause = 0;
    std::vector<std::string> committed;
    std::vector<int> manual;
    int64_t manualSequence = 0;
    bool agrees(std::span<const std::string> words) const {
        return !words.empty() && words.size() >= manual.size() &&
               words.size() <= committed.size() &&
               std::equal(words.begin(), words.end(), committed.end() - words.size());
    }
    bool sameSession(const ScopeKey &key, uint64_t now) const {
        return key == lastScope && now >= lastEventSec &&
               now - lastEventSec <= kSequenceTimeoutSec;
    }

    // Volatile cross-clause recent content window (in-memory only, < 1 KB).
    // Never persisted; cleared on endSession() or scope/timeout boundary.
    std::deque<std::string> recentContent;
    std::deque<int> recentIds;

    void clearTopic() {
        recentContent.clear();
        recentIds.clear();
    }

    void observeRecentContent(const ModelData &m, int wid, const std::string &w) {
        if (utf8CharCount(w) < 2 || !isAllHan(w)) return;
        if (recentContent.size() >= 12) recentContent.pop_front();
        recentContent.push_back(w);
        if (wid > 64 && wid < m.unkId) {
            if (recentIds.empty() || recentIds.back() != wid) {
                if (recentIds.size() >= 4) recentIds.pop_front();
                recentIds.push_back(wid);
            }
        }
    }

    static constexpr size_t kMaxCommitUndoDepth = 4;
    int64_t nextCommitId = 1;
    std::deque<std::pair<ScopeKey, int64_t>> commitUndoStack;
    int64_t lastCommitId() const {
        return commitUndoStack.empty() ? 0 : commitUndoStack.back().second;
    }
    mutable ModelFingerprint loadedFp{};
    mutable bool reconciledWithModel = false;
    std::unordered_set<std::string, TransparentStrHash, TransparentStrEq>
        blockedWords;
    std::deque<std::string> blockedWordsOrder;
    mutable std::unordered_map<ScopeKey, ScopeState, ScopeKeyHash> scopes;

    void addBlockedWord(std::string_view word) {
        if (word.empty() || blockedWords.contains(word)) {
            return;
        }
        while (blockedWords.size() >= kMaxBlockedWords &&
               !blockedWordsOrder.empty()) {
            blockedWords.erase(blockedWordsOrder.front());
            blockedWordsOrder.pop_front();
        }
        std::string copy(word);
        blockedWords.insert(copy);
        blockedWordsOrder.push_back(std::move(copy));
    }

    static void evictWeakestScope(
        std::unordered_map<ScopeKey, ScopeState, ScopeKeyHash> &scopeMap) {
        auto victim = scopeMap.end();
        double worstScore = std::numeric_limits<double>::max();
        for (auto sit = scopeMap.begin(); sit != scopeMap.end(); ++sit) {
            if (sit->first.app == "*") {
                continue;
            }
            const double activity =
                static_cast<double>(sit->second.l3a.seenTokens) +
                static_cast<double>(sit->second.l2.activeCount()) * 4.0;
            const double score =
                static_cast<double>(sit->second.lastTouch) +
                std::log1p(activity) * 86400.0;
            if (score < worstScore) {
                worstScore = score;
                victim = sit;
            }
        }
        if (victim != scopeMap.end()) {
            scopeMap.erase(victim);
        }
    }

    ~Impl() {
        if (loaderThread.joinable()) {
            loaderThread.join();
        }
    }

    void reconcileWithModel(const ModelData &m) const {
        if (reconciledWithModel) {
            return;
        }
        reconciledWithModel = true;
        const bool fpMismatch = loadedFp.valid() && (loadedFp != m.fp);
        for (auto &[_, st] : scopes) {
            const bool dimMismatch =
                (st.l2.dim != m.dEmb) || (st.l3a.dModel != m.dModel) ||
                (st.l3a.dEmb != m.dEmb);
            if (fpMismatch || dimMismatch) {
                // Model asset upgraded or changed vocab: preserve text-keyed L1
                // and safely re-initialize vector spaces to prevent OOB access.
                st.l2.init(m.dEmb);
                st.l3a.init(m.dModel, m.dEmb);
                st.style = {};
                st.intent = {};
                st.tails = {};
            } else {
                // Reconstruct any missing L2 initials (e.g. migrated from v1)
                if (st.l2.initials.size() != st.l2.text.size()) {
                    st.l2.initials.resize(st.l2.text.size());
                }
                for (int i = 0; i < st.l2.size; ++i) {
                    if (!st.l2.active[i] || !st.l2.initials[i].empty()) {
                        continue;
                    }
                    const int tid = st.l2.targetId[i];
                    if (tid > 0 && tid < m.unkId) {
                        st.l2.initials[i] = m.wordInitials[tid];
                    } else if (auto pit = st.l1.phrasePinyin.find(st.l2.text[i]);
                               pit != st.l1.phrasePinyin.end()) {
                        st.l2.initials[i] = extractPinyinInitials(pit->second);
                    }
                }
                // Apply any blockedWords recorded before async model load finished
                for (const auto &bw : blockedWords) {
                    st.tails.forget(m, bw);
                    const int wid = m.lookupWord(bw);
                    if (wid > 0 && wid < m.unkId) {
                        st.l3a.forgetWordId(wid);
                        st.style.forget(wid);
                        st.intent.forget(wid);
                    }
                }
            }
        }
        loadedFp = m.fp;
    }

    std::shared_ptr<const ModelData> getModel() const {
        if (!ready.load(std::memory_order_acquire)) {
            return nullptr;
        }
        if (model) {
            reconcileWithModel(*model);
        }
        return model;
    }

    void ensureKV(const ModelData &m) const {
        if (!kvInited) {
            kv.init(m);
            kvInited = true;
        }
        scratch.ensure(m);
    }

    static ScopeKey normalizeScope(const Context &ctx) {
        return {ctx.app.empty() ? "*" : ctx.app, ctx.role, ctx.peer};
    }

    ScopeState &getOrCreateScope(const ModelData &m, const ScopeKey &key,
                                 uint64_t now) {
        auto it = scopes.find(key);
        if (it != scopes.end()) {
            it->second.lastTouch = now;
            return it->second;
        }
        if (scopes.size() >= kMaxScopes) {
            evictWeakestScope(scopes);
        }
        auto &st = scopes[key];
        st.lastTouch = now;
        st.l2.init(m.dEmb);
        st.l3a.init(m.dModel, m.dEmb);
        return st;
    }

    const ScopeState *findScope(const ScopeKey &key) const {
        auto it = scopes.find(key);
        return it == scopes.end() ? nullptr : &it->second;
    }

    // Only vocabulary IDs already common to multiple conversations may
    // contribute a weak prior. Never pool names, spellings, edits or context.
    float styleLift(const ScopeKey &key, const ScopeState *local, int id, bool opener) const {
        const float base = local ? local->style.lift(id, opener) : 0;
        if (!key.peer || id <= 0 || id >= kShortlistSize || base >= 1.15F) return base;
        int sources = 0, hits = 0, localHits = 0;
        for (const auto &[k, state] : scopes) {
            if (!k.peer || k.app != key.app || k.role != key.role) continue;
            const auto it = state.style.counts.find(id);
            if (it == state.style.counts.end()) continue;
            ++sources;
            hits += it->second.total();
            if (k.peer == key.peer) localHits = it->second.total();
        }
        if (sources < 2) return base;
        const float cap = sources >= 3 ? 1.15F : 1.0F;
        const float prior = std::min(cap, 0.43F * std::log1p(static_cast<float>(hits)));
        if (localHits >= 4 && base > 0.0F) {
            const float samples = local ? static_cast<float>(local->style.observations) : 0.0F;
            const float decay = 1.0F / (1.0F + samples / 1500.0F);
            return base + decay * std::max(0.0F, prior - base);
        }
        return std::max(base, prior);
    }

    // Read-only shared "*" L3a fallback for cold isolated scopes (never leaks
    // isolated data back into "*").
    const ScopeState *findSharedL3aFallback(const ScopeKey &key) const {
        if (key.app == "*" || key.peer) {
            return nullptr;
        }
        if (const auto *s = findScope({"*", key.role})) {
            if (s->l3a.seenTokens > 0) {
                return s;
            }
        }
        if (key.role != 0) {
            if (const auto *s = findScope({"*", 0})) {
                if (s->l3a.seenTokens > 0) {
                    return s;
                }
            }
        }
        return nullptr;
    }

    void adaptQueryWithFallback(const ModelData &m, const ScopeKey &scopeKey,
                                const ScopeState *st, const float *h,
                                const float *qBase, float *qOut,
                                const ScopeState *&outSharedFb,
                                float &outFbWeight) const {
        outSharedFb = nullptr;
        outFbWeight = 0.0F;
        if (st) {
            st->l3a.adaptQuery(h, qBase, qOut);
        } else {
            std::copy(qBase, qBase + m.dEmb, qOut);
        }
        const float localGain = st ? st->l3a.warmupGain() : 0.0F;
        if (localGain < 0.85F) {
            if (scopeKey.peer != 0) {
                int sources = 0;
                std::vector<float> avgDelta(static_cast<size_t>(m.dEmb), 0.0F);
                std::vector<float> qPeer(static_cast<size_t>(m.dEmb));
                for (const auto &[k, peerSt] : scopes) {
                    if (!k.peer || k.peer == scopeKey.peer || k.app != scopeKey.app ||
                        k.role != scopeKey.role || peerSt.l3a.seenTokens <= 0) continue;
                    if (peerSt.l3a.warmupGain() <= 0.05F) continue;
                    peerSt.l3a.adaptQuery(h, qBase, qPeer.data());
                    for (int i = 0; i < m.dEmb; ++i) avgDelta[i] += qPeer[i] - qBase[i];
                    ++sources;
                }
                if (sources >= 2) {
                    const float fbW = (1.0F - localGain) * 0.20F / static_cast<float>(sources);
                    for (int i = 0; i < m.dEmb; ++i) qOut[i] += fbW * avgDelta[i];
                }
            } else if (const auto *fb = findSharedL3aFallback(scopeKey)) {
                const float fbW = (1.0F - localGain) * 0.65F;
                if (fbW > 0.05F && fb->l3a.warmupGain() > 0.05F) {
                    std::vector<float> qShared(static_cast<size_t>(m.dEmb));
                    fb->l3a.adaptQuery(h, qBase, qShared.data());
                    for (int i = 0; i < m.dEmb; ++i) {
                        qOut[i] += fbW * (qShared[i] - qBase[i]);
                    }
                    outSharedFb = fb;
                    outFbWeight = fbW;
                }
            }
        }
        // Re-clamp combined query delta (local L3a + peer/shared fallback)
        // relative to frozen L0 qBase so fallback never exceeds kMaxDeltaRatio.
        float qn2 = 1e-8F;
        float dn2 = 0.0F;
        for (int i = 0; i < m.dEmb; ++i) {
            const float d = qOut[i] - qBase[i];
            qn2 += qBase[i] * qBase[i];
            dn2 += d * d;
        }
        const float maxD2 = kMaxDeltaRatio * kMaxDeltaRatio * qn2;
        if (dn2 > maxD2 && dn2 > 1e-12F) {
            const float sc = std::sqrt(maxD2 / dn2);
            for (int i = 0; i < m.dEmb; ++i) {
                qOut[i] = qBase[i] + (qOut[i] - qBase[i]) * sc;
            }
        }
    }

    std::vector<std::string> composeTokens(
        const ModelData &m, const Context &ctx,
        std::span<const std::string> sentenceWords, size_t committedCount) const {
        std::vector<std::string> tokens;
        // Only restore the longer typed clause for a verified KenLM suffix.
        if (committedCount && committedCount <= sentenceWords.size() &&
            committed.size() > committedCount && sameSession(normalizeScope(ctx), ctx.now) &&
            std::equal(sentenceWords.begin(), sentenceWords.begin() + committedCount,
                       committed.end() - committedCount)) {
            tokens = committed;
            sentenceWords = sentenceWords.subspan(committedCount);
        }
        for (const auto &word : sentenceWords) {
            for (auto &seg : m.segmentForLiving(word)) {
                tokens.push_back(std::move(seg));
            }
        }
        return tokens;
    }

    uint64_t observeSegmentsInternal(
        const Context &ctx, std::span<const std::string> priorWords,
        std::span<const std::pair<std::string, std::string>> segsWithPy,
        bool isPredictionPick) {
        auto m = getModel();
        if (!m || ctx.role == 1 || segsWithPy.empty()) {
            return 0;
        }
        const auto scopeKey = normalizeScope(ctx);
        ensureKV(*m);

        // Reset sequence on app/role change or long pause (> 45s)
        if (!sameSession(scopeKey, ctx.now)) {
            kv.reset();
            clearTopic();
            mentions.clear();
            committed.clear();
        }
        if (priorWords.empty() || clause == 0) {
            ++clause;
        }
        while (!mentions.empty() &&
               (clause - mentions.front().clause > kTopicWindowClauses ||
                ctx.now - mentions.front().time > kTopicLifetimeSec)) {
            mentions.pop_front();
        }
        lastScope = scopeKey;
        lastEventSec = ctx.now;

        // Build prior context token sequence
        std::vector<std::string> contextTokens;
        if (priorWords.empty()) {
            kv.reset();
        } else {
            contextTokens.reserve(priorWords.size() + 4);
            for (const auto &pw : priorWords) {
                auto segs = m->segmentForLiving(pw);
                for (auto &s : segs) {
                    contextTokens.push_back(std::move(s));
                }
            }
            syncKVCache(*m, kv, scratch, contextTokens);
        }

        auto &st = getOrCreateScope(*m, scopeKey, ctx.now);
        const int64_t cid = nextCommitId++;
        commitUndoStack.emplace_back(scopeKey, cid);
        while (commitUndoStack.size() > kMaxCommitUndoDepth) {
            commitUndoStack.pop_front();
        }
        st.auxUndoCommitId = cid;
        st.lexicon.undo.clear();
        st.intent.undo.clear();
        st.tails.undo.clear();
        st.assoc.undo.clear();
        if (isPredictionPick || !agrees(contextTokens)) manual.clear();
        std::unordered_set<std::string> entered;
        st.style.begin(!isPredictionPick && segsWithPy.size() == 1
                           ? m->lookupWord(segsWithPy.front().first) : 0);
        L1State::UndoItem l1Undo;
        l1Undo.commitId = cid;

        if (!isPredictionPick) {
            st.l3a.beginCommitSnapshot(cid);
        }

        for (size_t si = 0; si < segsWithPy.size(); ++si) {
            const auto &w = segsWithPy[si].first;
            if (w.empty()) {
                continue;
            }
            if (blockedWords.contains(w)) {
                manual.clear();
                runStep(*m, kv, scratch, w);
                continue;
            }
            st.exposurePenalty.clearWord(w);
            const int wid = m->lookupWord(w);
            const bool isInVocab = (wid > 0 && wid < m->unkId);
            std::string segPy = segsWithPy[si].second;
            if (segPy.empty() && isInVocab) {
                segPy = m->pinyins[wid];
            }
            const std::string segStripPy = stripPinyin(segPy);
            const std::string segInits =
                isInVocab ? m->wordInitials[wid] : extractPinyinInitials(segPy);

            if (!isPredictionPick && isInVocab && isAllHan(w)) {
                if (manual.empty()) manualSequence = cid;
                manual.push_back(wid);
                if (manual.size() > Continuations::width + 2) manual.erase(manual.begin());
                st.tails.observe(manual, manualSequence);
            } else {
                manual.clear();
            }
            if (!isPredictionPick && isInVocab) st.intent.learn(*m, kv.words, wid);
            if (!isPredictionPick && isInVocab && wid > 64 && utf8CharCount(w) >= 2 && isAllHan(w)) {
                for (size_t ri = recentIds.size() > 3 ? recentIds.size() - 3 : 0;
                     ri < recentIds.size(); ++ri) {
                    st.assoc.observe(recentIds[ri], wid, clause);
                }
            }
            observeRecentContent(*m, isInVocab ? wid : -1, w);
            if (!isPredictionPick && w.size() <= 32 && isAllHan(w) &&
                utf8CharCount(w) >= 2 && !segStripPy.empty() && segStripPy.size() <= 48) {
                if (isInVocab) {
                    st.style.add(wid, kv.words.empty() ? ExpressionStyle::Counts{1, 0}
                                                      : ExpressionStyle::Counts{0, 1});
                }
                if (entered.insert(w).second) {
                    st.lexicon.learn(w, segPy);
                    if (!kv.words.empty()) {
                        st.lexicon.observeSlot(w, kv.lastQ.data(), m->dEmb);
                    }
                }
                if (mentions.size() >= kTopicMaxMentions) {
                    mentions.pop_front();
                }
                mentions.push_back({w, segStripPy, segPy, cid, clause, ctx.now});
            }

            // Learn transition FROM current context -> w (only if >= 1 prior word).
            // Never self-feed zero-input prediction picks into L1/L2/L3a!
            if (!isPredictionPick && !kv.words.empty()) {
                float p0 = 0.0F;
                if (isInVocab) {
                    const float qSc =
                        quantizeVec(kv.lastQ.data(), m->dEmb, scratch.qq.data());
                    const float zT =
                        m->effEmb.dotRowI8(wid, scratch.qq.data(), qSc) +
                        m->outBias[wid];
                    float peak = zT;
                    std::array<float, 128> zTop{};
                    for (int i = 0; i < 128; ++i) {
                        zTop[i] =
                            m->effEmb.dotRowI8(i, scratch.qq.data(), qSc) +
                            m->outBias[i];
                        if (zTop[i] > peak) {
                            peak = zTop[i];
                        }
                    }
                    float denom = (wid >= 128) ? std::exp(zT - peak) : 0.0F;
                    for (float z : zTop) {
                        denom += std::exp(z - peak);
                    }
                    p0 = std::exp(zT - peak) / std::max(denom, 1e-6F);
                }

                st.l1.observeTransition(kv.words, w, segPy, !isInVocab, l1Undo);
                const bool fnCtxTail =
                    prediction_filter::isHighEntropyFunctionWord(kv.words.back());
                if (!fnCtxTail || kv.words.size() >= 3) {
                    st.l2.observe(kv.lastQ.data(), w, isInVocab ? wid : -1, p0,
                                  cid, segStripPy, segInits, ctx.now);
                }
                if (isInVocab) {
                    st.l3a.onlineStep(*m, kv.lastH.data(), kv.lastQ.data(),
                                      wid, ctx.now);
                }
            }
            // Advance KV-Cache with the committed token!
            runStep(*m, kv, scratch, w);
        }
        // A name selected one syllable at a time is still one manual commit.
        if (!isPredictionPick && segsWithPy.size() >= 2 && segsWithPy.size() <= 6) {
            std::string phrase, spelling;
            for (const auto &[part, py] : segsWithPy) {
                if (py.empty() || blockedWords.contains(part)) {
                    phrase.clear();
                    break;
                }
                phrase += part;
                if (!spelling.empty()) spelling.push_back(39);
                spelling += py;
            }
            if (!phrase.empty() && !blockedWords.contains(phrase)) st.lexicon.learn(phrase, spelling);
        }
        committed = kv.words;
        st.l1.pushUndo(std::move(l1Undo));
        return static_cast<uint64_t>(cid);
    }
};

PinyinLivingModel::PinyinLivingModel() : d_(std::make_unique<Impl>()) {}
PinyinLivingModel::~PinyinLivingModel() = default;

void PinyinLivingModel::loadModelAsync(const std::string &path) {
    if (path.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock(d_->loadMu);
    if (d_->ready.load(std::memory_order_acquire) ||
        d_->loading.load(std::memory_order_acquire)) {
        return;
    }
    if (d_->loaderThread.joinable()) {
        d_->loaderThread.join();
    }
    d_->reconciledWithModel = false;
    d_->loading.store(true, std::memory_order_release);
    d_->loaderThread = std::thread([this, path]() {
        auto data = std::make_shared<ModelData>();
        if (data->loadFromFile(path)) {
            d_->model = std::move(data);
            d_->ready.store(true, std::memory_order_release);
        }
        d_->loading.store(false, std::memory_order_release);
    });
}

bool PinyinLivingModel::loadModelSync(const std::string &path) {
    std::lock_guard<std::mutex> lock(d_->loadMu);
    if (d_->loaderThread.joinable()) {
        d_->loaderThread.join();
    }
    auto data = std::make_shared<ModelData>();
    if (!data->loadFromFile(path)) {
        return false;
    }
    d_->model = std::move(data);
    d_->reconciledWithModel = false;
    d_->reconcileWithModel(*d_->model);
    d_->ready.store(true, std::memory_order_release);
    d_->loading.store(false, std::memory_order_release);
    return true;
}

bool PinyinLivingModel::isReady() const {
    return d_->ready.load(std::memory_order_acquire);
}

std::string PinyinLivingModel::predictContinuation(
    const Context &ctx, std::span<const std::string> prior) const {
    auto m = d_->getModel();
    const auto key = Impl::normalizeScope(ctx);
    if (!m || ctx.role == 1 || !d_->sameSession(key, ctx.now) ||
        d_->manual.empty() || !d_->agrees(prior)) return {};
    const auto *st = d_->findScope(key);
    if (!st) return {};
    auto text = st->tails.predict(*m, d_->manual, st->l1, prior);
    if (!text.empty()) {
        if (prediction_filter::isInvalidPredictionTarget(text) ||
            prediction_filter::isImmediateEchoForSentence(prior, text)) {
            return {};
        }
        for (const auto &word : d_->blockedWords)
            if (text.find(word) != std::string::npos) return {};
    }
    return text;
}

void PinyinLivingModel::finishClause(const Context &ctx) {
    const auto key = Impl::normalizeScope(ctx);
    if (ctx.role != 1 && !d_->manual.empty() && d_->sameSession(key, ctx.now)) {
        if (auto it = d_->scopes.find(key); it != d_->scopes.end())
            it->second.tails.observe(d_->manual, d_->manualSequence, true);
    }
    breakSequence();
}

void PinyinLivingModel::breakSequence() {
    d_->manual.clear();
    d_->kv.reset();
    d_->committed.clear();
}

void PinyinLivingModel::endSession() {
    breakSequence();
    d_->clearTopic();
    d_->mentions.clear();
    d_->clause = 0;
    d_->commitUndoStack.clear();
}

bool PinyinLivingModel::observeRewrite(const Context &ctx, uint64_t commitId,
                                       std::string_view before, std::string_view after) {
    if (!commitId || ctx.role == 1 || commitId != static_cast<uint64_t>(d_->lastCommitId()) ||
        !d_->sameSession(Impl::normalizeScope(ctx), ctx.now) ||
        before == after || before.size() > 24 || after.size() > 24 ||
        !isAllHan(before) || !isAllHan(after) || utf8CharCount(before) < 2 ||
        utf8CharCount(after) < 2 || d_->blockedWords.contains(before) ||
        d_->blockedWords.contains(after)) return false;
    auto m = d_->getModel();
    auto it = d_->scopes.find(d_->lastScope);
    if (!m || it == d_->scopes.end()) return false;
    auto &style = it->second.style;
    const int from = m->lookupWord(before), to = m->lookupWord(after);
    if (from <= 0 || from >= m->unkId || to <= 0 || to >= m->unkId ||
        style.manualId != to || style.edited) return false;
    style.oldEdits = style.edits;
    style.edited = true;
    style.vote(from, to, 1);
    return true;
}

void PinyinLivingModel::scoreStyleBatch(const Context &ctx, bool opener,
                                         std::span<const std::string_view> words,
                                         std::span<float> lifts) const {
    std::fill(lifts.begin(), lifts.end(), 0.0F);
    if (ctx.role == 1) return;
    auto m = d_->getModel();
    const auto key = Impl::normalizeScope(ctx);
    const auto *st = d_->findScope(key);
    if (!m || (!st && !key.peer)) return;
    for (size_t i = 0; i < std::min(words.size(), lifts.size()); ++i) {
        lifts[i] = d_->styleLift(key, st, m->lookupWord(words[i]), opener);
    }
}

void PinyinLivingModel::scoreTopicsBatch(
    const Context &ctx, std::span<const std::string_view> candidates,
    std::span<const std::string_view> pinyins, std::span<float> out) const {
    std::fill(out.begin(), out.end(), 0.0F);
    if (ctx.role == 1 || d_->mentions.empty() ||
        !d_->sameSession(Impl::normalizeScope(ctx), ctx.now)) return;
    const size_t n = std::min({candidates.size(), pinyins.size(), out.size()});
    for (size_t i = 0; i < n; ++i) {
        if (candidates[i].size() < 6 || pinyins[i].empty()) continue;
        uint64_t last = 0;
        for (auto it = d_->mentions.rbegin(); it != d_->mentions.rend(); ++it) {
            if (ctx.now - it->time > kTopicLifetimeSec) {
                break;
            }
            if (it->word != candidates[i] || it->clause == last ||
                it->spelling != stripPinyin(pinyins[i])) {
                continue;
            }
            // One vote per clause. A second independent mention is stronger.
            out[i] += 1.0F / (1.0F + 0.14F * (d_->clause - it->clause));
            last = it->clause;
            if (out[i] >= 1.5F) {
                out[i] = 1.5F;
                break;
            }
        }
    }
}

uint64_t PinyinLivingModel::observeCommit(
    const Context &ctx, std::span<const std::string> priorWords,
    std::string_view committedText, std::string_view targetPinyin,
    bool isPredictionPick) {
    auto m = d_->getModel();
    if (!m || ctx.role == 1 || committedText.empty()) {
        return 0;
    }
    auto committedSegs = m->segmentForLiving(committedText);
    if (committedSegs.size() > 1 && PersonalLexicon::valid(committedText, targetPinyin)) {
        committedSegs = {std::string(committedText)};
    }
    if (committedSegs.empty()) {
        return 0;
    }
    std::vector<std::pair<std::string, std::string>> pairs;
    pairs.reserve(committedSegs.size());
    for (size_t i = 0; i < committedSegs.size(); ++i) {
        pairs.emplace_back(std::move(committedSegs[i]),
                           committedSegs.size() == 1
                               ? std::string(targetPinyin)
                               : std::string{});
    }
    return d_->observeSegmentsInternal(ctx, priorWords, pairs,
                                       isPredictionPick);
}

uint64_t PinyinLivingModel::observeCommitSegments(
    const Context &ctx, std::span<const std::string> priorWords,
    std::span<const std::pair<std::string, std::string>>
        committedWordsWithPinyin,
    bool isPredictionPick) {
    auto m = d_->getModel();
    if (!m || ctx.role == 1 || committedWordsWithPinyin.empty()) {
        return 0;
    }
    // Keep pre-segmented lattice words intact unless a single segment is a long
    // unsegmented OOV string (> 4 Han chars or mixed script).
    std::vector<std::pair<std::string, std::string>> pairs;
    pairs.reserve(committedWordsWithPinyin.size() + 2);
    for (const auto &[w, py] : committedWordsWithPinyin) {
        if (w.empty()) {
            continue;
        }
        if (m->lookupWord(w) != m->unkId ||
            PersonalLexicon::valid(w, py) || (isAllHan(w) && utf8CharCount(w) <= 4)) {
            pairs.emplace_back(w, py);
        } else {
            auto sub = m->segmentForLiving(w);
            for (size_t i = 0; i < sub.size(); ++i) {
                pairs.emplace_back(std::move(sub[i]),
                                   sub.size() == 1 ? py : std::string{});
            }
        }
    }
    return d_->observeSegmentsInternal(ctx, priorWords, pairs,
                                       isPredictionPick);
}

void PinyinLivingModel::observePredictionIgnored(
    const Context &ctx, std::span<const std::string> priorWords,
    std::span<const std::string> displayedTop,
    std::string_view actualCommitted) {
    auto m = d_->getModel();
    if (!m || ctx.role == 1 || displayedTop.empty() ||
        actualCommitted.empty()) {
        return;
    }
    const size_t limit = std::min<size_t>(3, displayedTop.size());
    for (size_t i = 0; i < limit; ++i) {
        if (displayedTop[i] == actualCommitted) {
            return;
        }
    }
    const auto scopeKey = Impl::normalizeScope(ctx);
    auto &st = d_->getOrCreateScope(*m, scopeKey, ctx.now);
    std::vector<std::string> tokens;
    if (!priorWords.empty()) {
        tokens.reserve(priorWords.size() + 4);
        for (const auto &pw : priorWords) {
            auto segs = m->segmentForLiving(pw);
            for (auto &s : segs) {
                tokens.push_back(std::move(s));
            }
        }
    }
    const size_t nTok = tokens.size();
    for (size_t rank = 0; rank < limit; ++rank) {
        const auto &w = displayedTop[rank];
        if (w.empty() || w == actualCommitted || d_->blockedWords.contains(w)) {
            continue;
        }
        const bool isTop1 = (rank == 0);
        // 1) Dampen L1 transition if this displayed word came from current context
        for (int ord = 1; ord <= 3; ++ord) {
            if (nTok < static_cast<size_t>(ord)) {
                break;
            }
            const auto key = L1State::joinKey(
                tokens, nTok - static_cast<size_t>(ord),
                static_cast<size_t>(ord));
            auto it = st.l1.orders[ord - 1].find(key);
            if (it != st.l1.orders[ord - 1].end() &&
                it->second.counts.contains(w)) {
                auto &ig = it->second.ignored[w];
                ig = static_cast<uint8_t>(
                    std::min<int>(16, static_cast<int>(ig) + (isTop1 ? 2 : 1)));
            }
        }
        // 2) Gently pull positive L3a bUser back toward 0
        const int wid = m->lookupWord(w);
        if (wid > 0 && wid < m->unkId) {
            if (auto bit = st.l3a.bUser.find(wid);
                bit != st.l3a.bUser.end() && bit->second > 0.0F) {
                const float pull = isTop1 ? 0.08F : 0.04F;
                bit->second = std::max(0.0F, bit->second - pull);
            }
        }
        // 3) Track bounded short-term exposure penalty (kicks in after >=3 ignores)
        st.exposurePenalty.recordIgnored(w, ctx.now, isTop1);
    }
}

std::vector<PinyinLivingModel::Prediction> PinyinLivingModel::predictNext(
    const Context &ctx, std::span<const std::string> sentenceWords,
    std::span<const std::string_view> nativeCandidates, size_t maxResults,
    bool *outEndLikely) const {
    std::vector<Prediction> out;
    auto m = d_->getModel();
    if (!m || ctx.role == 1 || sentenceWords.empty() || maxResults == 0) {
        return out;
    }
    d_->ensureKV(*m);
    const auto scopeKey = Impl::normalizeScope(ctx);
    // The IME may only pass the KenLM history plus the latest selection.
    // Restore longer intent cues only when the committed suffix still agrees.
    auto tokens = d_->composeTokens(*m, ctx, sentenceWords, sentenceWords.size());
    if (tokens.empty()) {
        return out;
    }
    syncKVCache(*m, d_->kv, d_->scratch, tokens);

    const ScopeState *st = d_->findScope(scopeKey);
    const ScopeState *sharedFb = nullptr;
    float fbWeight = 0.0F;
    auto &sc = d_->scratch;
    d_->adaptQueryWithFallback(*m, scopeKey, st, d_->kv.lastH.data(),
                               d_->kv.lastQ.data(), sc.qAdapt.data(), sharedFb,
                               fbWeight);

    auto effWordBias = [&](int id) -> float {
        float b = st ? st->l3a.wordBias(id) : 0.0F;
        if (sharedFb) {
            b += fbWeight * sharedFb->l3a.wordBias(id);
        }
        return b;
    };

    // Build candidate pool using flat reusable seen/pool vectors (zero alloc!)
    sc.pool.clear();
    sc.pool.reserve(kShortlistSize + 192);
    auto addId = [&](int id) {
        if (id >= 0 && id < m->unkId && !sc.seen[id]) {
            sc.seen[id] = 1;
            sc.pool.push_back(id);
        }
    };
    const int shortN = std::min(kShortlistSize, m->unkId);
    for (int i = 0; i < shortN; ++i) {
        addId(i);
    }
    for (auto nw : nativeCandidates) {
        addId(m->lookupWord(nw));
    }
    std::unordered_map<int, float> l2Vocab;
    std::unordered_map<std::string, float> l2Oov;
    // Reuse the same suffix lookups for recall and probability smoothing.
    std::array<const L1Bucket *, kL1MinHits.size()> suffixes{};
    float l2Gate = 0.0F;
    if (st) {
        for (const auto &[wid, _] : st->l3a.bUser) {
            addId(wid);
        }
        const bool fnCtxTail =
            prediction_filter::isHighEntropyFunctionWord(tokens.back());
        const float l2SimFloor = fnCtxTail ? 0.72F : kL2SimFloorZero;
        const float l2SimMid = fnCtxTail ? 0.82F : kL2SimMidZero;
        const float l2MaxLam = fnCtxTail ? 0.06F : kL2MaxLamZero;
        l2Gate = st->l2.query(d_->kv.lastQ.data(), {}, l2SimFloor,
                              l2SimMid, l2MaxLam, d_->blockedWords,
                              l2Vocab, l2Oov);
        for (const auto &[wid, _] : l2Vocab) {
            addId(wid);
        }
        const size_t nTok = tokens.size();
        for (int ord = 1; ord <= 3; ++ord) {
            if (nTok < static_cast<size_t>(ord)) {
                break;
            }
            if (ord == 1 && fnCtxTail) {
                continue;
            }
            const auto key = L1State::joinKey(
                tokens, nTok - static_cast<size_t>(ord),
                static_cast<size_t>(ord));
            auto it = st->l1.orders[ord - 1].find(key);
            if (it != st->l1.orders[ord - 1].end()) {
                suffixes[ord - 1] = &it->second;
                for (const auto &[w, _] : it->second.counts) {
                    addId(m->lookupWord(w));
                }
            }
        }
    }

    // INT8 dot product over pool -> flatProbs (zero 4096-node unordered_map!)
    const bool hasSession = d_->sameSession(scopeKey, ctx.now) && d_->recentContent.size() >= 2;
    std::unordered_set<std::string_view> recentContentSet;
    auto matchesRecentContent = [&](std::string_view w) -> bool {
        if (recentContentSet.contains(w)) {
            return true;
        }
        // Only check suffix-overlap against session content words for multi-char
        // content words (never dampen 1-char function words like "是" after "但是"
        // or "么" after "什么").
        if (utf8CharCount(w) < 2 ||
            prediction_filter::isCommonClauseRecurrentMulti(w)) {
            return false;
        }
        for (const auto &rw : d_->recentContent) {
            if (prediction_filter::isSuffixOverlapEcho(rw, w)) {
                return true;
            }
        }
        return false;
    };
    std::unordered_map<int, float> assocBoost;
    if (hasSession) {
        recentContentSet.reserve(d_->recentContent.size() * 2);
        for (const auto &rw : d_->recentContent) recentContentSet.insert(rw);
        if (st && !d_->recentIds.empty() && !st->assoc.edges.empty()) {
            const size_t start = d_->recentIds.size() > 3 ? d_->recentIds.size() - 3 : 0;
            for (size_t ri = start; ri < d_->recentIds.size(); ++ri) {
                auto it = st->assoc.edges.find(d_->recentIds[ri]);
                if (it == st->assoc.edges.end()) continue;
                for (const auto &e : it->second) {
                    if (e.hits < 2 || e.dst <= 64 || e.dst >= m->unkId) continue;
                    const auto &dw = m->words[e.dst];
                    if (matchesRecentContent(dw) ||
                        prediction_filter::isImmediateEchoForSentence(tokens, dw) ||
                        d_->blockedWords.contains(dw)) continue;
                    const float gain = std::min(0.70F, 0.30F * std::log1p(static_cast<float>(e.hits - 1)));
                    auto &slot = assocBoost[e.dst];
                    slot = std::max(slot, gain);
                    addId(e.dst);
                }
            }
        }
    }
    const float qBaseSc =
        quantizeVec(d_->kv.lastQ.data(), m->dEmb, sc.qq.data());
    std::vector<float> qDeltaBuf(static_cast<size_t>(m->dEmb), 0.0F);
    float maxAbsDelta = 0.0F;
    for (int i = 0; i < m->dEmb; ++i) {
        const float dv = sc.qAdapt[i] - d_->kv.lastQ[i];
        qDeltaBuf[i] = dv;
        maxAbsDelta = std::max(maxAbsDelta, std::fabs(dv));
    }
    const bool hasQueryDelta = (maxAbsDelta > 1e-5F);
    std::vector<int8_t> qqDelta;
    float qDeltaSc = 0.0F;
    if (hasQueryDelta) {
        qqDelta.resize(static_cast<size_t>(m->dEmb));
        qDeltaSc = quantizeVec(qDeltaBuf.data(), m->dEmb, qqDelta.data());
    }
    const bool hasExpPen = (st && !st->exposurePenalty.entries.empty());
    sc.logits.resize(sc.pool.size());
    float peak = -1e30F;
    for (size_t i = 0; i < sc.pool.size(); ++i) {
        const int id = sc.pool[i];
        const float zBase =
            m->effEmb.dotRowI8(id, sc.qq.data(), qBaseSc) + m->outBias[id];
        // wordBias already applies warmup and confirmation shrinkage.
        // Clamp combined L3a (query adaptation + wordBias) offset relative to
        // frozen L0 within [-kMaxL3LogitOffset, +kMaxL3LogitOffset] nat!
        const float bias = std::clamp(4.0F * effWordBias(id), -1.0F, 1.0F);
        const float zQueryDelta =
            hasQueryDelta ? m->effEmb.dotRowI8(id, qqDelta.data(), qDeltaSc)
                          : 0.0F;
        const float l3Delta = std::clamp(zQueryDelta + bias, -kMaxL3LogitOffset,
                                         kMaxL3LogitOffset);
        float z = zBase + l3Delta;
        if (!assocBoost.empty()) {
            if (auto it = assocBoost.find(id); it != assocBoost.end()) z += it->second;
        }
        if (hasExpPen && id > 0 && id < m->unkId) {
            z += st->exposurePenalty.logitPenalty(m->words[id], ctx.now);
        }
        sc.logits[i] = z;
        if (z > peak) {
            peak = z;
        }
    }
    float sum = 0.0F;
    for (float &v : sc.logits) {
        v = std::exp(v - peak);
        sum += v;
    }
    const float invS = 1.0F / sum;
    for (size_t i = 0; i < sc.pool.size(); ++i) {
        sc.flatProbs[sc.pool[i]] = sc.logits[i] * invS;
    }
    float probScale = 1.0F;

    if (outEndLikely) {
        *outEndLikely = (sc.seen[0] && sc.flatProbs[0] >= 0.55F);
    }

    // Head B (MIO3): Non-echoing lookahead semantic association mixture.
    // Only boosts novel multi-char content words not in recentContentSet.
    if (m->hasSemHead && d_->kv.len > 0) {
        static const float kSemBlend = []() {
            if (const char *env = std::getenv("MIO_SEM_BLEND")) {
                return std::clamp(std::strtof(env, nullptr), 0.0F, 0.35F);
            }
            return 0.03F;
        }();
        if (kSemBlend > 0.0F) {
            std::vector<int8_t> semQ(static_cast<size_t>(m->dEmb));
            const float semSc =
                quantizeVec(d_->kv.lastQSem.data(), m->dEmb, semQ.data());
            std::vector<std::pair<float, int>> semScores;
            semScores.reserve(sc.pool.size());
            float semPeak = -1e30F;
            for (int id : sc.pool) {
                if (id <= 64 || id >= m->unkId || m->wordCharLens[id] < 2) continue;
                const auto &w = m->words[id];
                if (matchesRecentContent(w) ||
                    prediction_filter::isImmediateEchoForSentence(tokens, w) ||
                    d_->blockedWords.contains(w)) continue;
                const float zs =
                    m->effEmb.dotRowI8(id, semQ.data(), semSc) + m->semBias[id];
                semScores.emplace_back(zs, id);
                if (zs > semPeak) semPeak = zs;
            }
            if (!semScores.empty()) {
                float semSum = 0.0F;
                for (auto &[zs, _] : semScores) {
                    zs = std::exp(zs - semPeak);
                    semSum += zs;
                }
                const float invSem = 1.0F / std::max(semSum, 1e-6F);
                const size_t topM = std::min<size_t>(24, semScores.size());
                std::partial_sort(
                    semScores.begin(), semScores.begin() + topM, semScores.end(),
                    [](const auto &a, const auto &b) { return a.first > b.first; });
                probScale *= (1.0F - kSemBlend);
                const float invProbScale = 1.0F / std::max(probScale, 1e-6F);
                for (size_t k = 0; k < topM; ++k) {
                    const float sp = semScores[k].first * invSem;
                    sc.flatProbs[semScores[k].second] +=
                        (kSemBlend * sp) * invProbScale;
                }
            }
        }
    }

    // Fuse L1 hierarchical Dirichlet smoothing + L2 Surprise Vector Cache in O(1)
    // scaling via `probScale` instead of rescaling 4096 map entries per layer!
    std::unordered_map<std::string, float> oovProbs;
    std::unordered_set<std::string> personalTag;
    if (st) {
        for (size_t i = 0; i < suffixes.size(); ++i) {
            if (!suffixes[i] || !suffixes[i]->total) continue;
            const auto &b = *suffixes[i];
            const int mh = kL1MinHits[i];
            // Sum ONLY eligible followers so filtered-out 1-hit entries never
            // silently leak probability mass! Apply L1 exposure-ignore damping.
            auto effectiveCount = [&](const std::string &w, int cnt) -> float {
                auto igIt = b.ignored.find(w);
                if (igIt == b.ignored.end() || igIt->second == 0) {
                    return static_cast<float>(cnt);
                }
                return static_cast<float>(cnt) /
                       (1.0F + 0.35F * static_cast<float>(igIt->second));
            };
            float eligibleTotal = 0.0F;
            int eligibleDistinct = 0;
            for (const auto &[w, cnt] : b.counts) {
                if (cnt < mh || d_->blockedWords.contains(w)) {
                    continue;
                }
                const float effCnt = effectiveCount(w, cnt);
                if (effCnt < 0.75F) {
                    continue;
                }
                const int wid = m->lookupWord(w);
                if (wid > 0 && wid < m->unkId) {
                    eligibleTotal += effCnt;
                    ++eligibleDistinct;
                } else {
                    auto wit = st->l1.wordClauses.find(w);
                    if (wit != st->l1.wordClauses.end() && wit->second >= 2) {
                        eligibleTotal += effCnt;
                        ++eligibleDistinct;
                    }
                }
            }
            if (eligibleTotal <= 0.0F) {
                continue;
            }
            // A typed transition can be present at all three suffix orders
            // and in L2. Discount correlated counts for zero-key only.
            const float alpha = 3.0F * (kL1Alphas[i] +
                kL1Betas[i] * static_cast<float>(eligibleDistinct));
            const float denom = eligibleTotal + alpha;
            const float scale = alpha / denom;
            probScale *= scale;
            for (auto &[_, pr] : oovProbs) {
                pr *= scale;
            }
            const float invD = 1.0F / denom;
            const float invProbScale = 1.0F / std::max(probScale, 1e-6F);
            for (const auto &[w, cnt] : b.counts) {
                if (cnt < mh || d_->blockedWords.contains(w)) {
                    continue;
                }
                const float effCnt = effectiveCount(w, cnt);
                if (effCnt < 0.75F) {
                    continue;
                }
                const int wid = m->lookupWord(w);
                if (wid > 0 && wid < m->unkId) {
                    addId(wid);
                    sc.flatProbs[wid] += (effCnt * invD) * invProbScale;
                    personalTag.insert(w);
                } else {
                    auto wit = st->l1.wordClauses.find(w);
                    if (wit != st->l1.wordClauses.end() && wit->second >= 2) {
                        oovProbs[w] += effCnt * invD;
                        personalTag.insert(w);
                    }
                }
            }
        }
        if (l2Gate > 0.0F) {
            const float keep = 1.0F - l2Gate;
            probScale *= keep;
            for (auto &[_, pr] : oovProbs) {
                pr *= keep;
            }
            const float invProbScale = 1.0F / std::max(probScale, 1e-6F);
            for (const auto &[wid, pr] : l2Vocab) {
                if (wid > 0 && wid < m->unkId) {
                    addId(wid);
                    sc.flatProbs[wid] += (l2Gate * pr) * invProbScale;
                    personalTag.insert(m->words[wid]);
                }
            }
            for (const auto &[txt, pr] : l2Oov) {
                oovProbs[txt] += l2Gate * pr;
                personalTag.insert(txt);
            }
        }
    }

    // Collect top candidates with strict anti-echo repeat gating (last 5 tokens)
    std::unordered_set<std::string_view> recent5;
    const size_t rStart = tokens.size() > 5 ? tokens.size() - 5 : 0;
    for (size_t i = rStart; i < tokens.size(); ++i) {
        recent5.insert(tokens[i]);
    }

    std::vector<Prediction> ranked;
    ranked.reserve(64);
    std::vector<std::pair<float, int>> topVocab;
    topVocab.reserve(sc.pool.size());
    const float minScaled = 1e-4F / std::max(probScale, 1e-6F);
    for (int wid : sc.pool) {
        const float rawPr = sc.flatProbs[wid];
        // Clean reusable scratch slots immediately in the same pass!
        sc.flatProbs[wid] = 0.0F;
        sc.seen[wid] = 0;
        if (wid <= 0 || wid >= m->unkId || rawPr < minScaled) {
            continue;
        }
        topVocab.emplace_back(rawPr * probScale, wid);
    }
    const size_t takeV = std::min<size_t>(32, topVocab.size());
    if (takeV > 0) {
        std::partial_sort(topVocab.begin(), topVocab.begin() + takeV,
                          topVocab.end(), [](const auto &a, const auto &b) {
                              return a.first > b.first;
                          });
        for (size_t i = 0; i < takeV; ++i) {
            const int wid = topVocab[i].second;
            const auto &w = m->words[wid];
            if (d_->blockedWords.contains(w)) {
                continue;
            }
            // Tighten isPersonal: avoid tagging top-128 generic stopwords solely
            // from mild L3a wordBias; require explicit L1/L2 match or wid > 128.
            const bool isPers =
                personalTag.contains(w) ||
                (st && wid > 128 && st->l3a.wordBias(wid) > 0.15F);
            ranked.push_back(
                {w, m->pinyins[wid], topVocab[i].first, isPers, false});
        }
    }
    for (const auto &[txt, prRaw] : oovProbs) {
        float pr = prRaw;
        if (hasExpPen) {
            const float pen = st->exposurePenalty.logitPenalty(txt, ctx.now);
            if (pen < 0.0F) {
                pr *= std::exp(pen);
            }
        }
        if (pr >= 0.015F && !d_->blockedWords.contains(txt)) {
            std::string py;
            if (st) {
                auto pit = st->l1.phrasePinyin.find(txt);
                if (pit != st->l1.phrasePinyin.end()) {
                    py = pit->second;
                }
            }
            ranked.push_back({txt, std::move(py), pr, true, true});
        }
    }

    if (hasSession) {
        for (auto &cand : ranked) {
            if (matchesRecentContent(cand.word) && cand.prob < 0.28F) {
                cand.prob *= 0.55F;
            }
        }
    }
    if (st) {
        const auto [id, confidence] = st->intent.predict(*m, tokens);
        if (id > 0 && id < m->unkId && !d_->blockedWords.contains(m->words[id])) {
            auto it = std::find_if(ranked.begin(), ranked.end(),
                [&](const auto &p) { return p.word == m->words[id]; });
            const float floor = 0.16F * confidence;
            if (it == ranked.end()) {
                ranked.push_back({m->words[id], m->pinyins[id], floor, true, false});
            } else {
                it->prob = std::min(1.0F, std::max(floor, it->prob * (1 + confidence)));
                it->isPersonal = true;
            }
        }
        st->style.adapt(*m, ranked, true);
    }
    std::sort(ranked.begin(), ranked.end(),
              [](const Prediction &a, const Prediction &b) {
                  return a.prob > b.prob;
              });

    const std::string_view lastTok = tokens.back();
    out.reserve(maxResults);
    for (auto &cand : ranked) {
        if (prediction_filter::isInvalidPredictionTarget(cand.word) ||
            prediction_filter::isImmediateEchoForSentence(tokens, cand.word)) {
            continue;
        }
        if (cand.word == lastTok) {
            // Reached here only when isLegalChineseReduplication returned true:
            // still require reasonable contextual support so reduplications
            // surface naturally without over-firing.
            const float redupFloor =
                utf8CharCount(cand.word) >= 2 ? 0.16F : 0.14F;
            if (cand.prob < redupFloor) {
                continue;
            }
        } else if (prediction_filter::isShortWindowContentEcho(tokens, cand.word)) {
            if (cand.prob < kRepeatFloorMulti) {
                continue;
            }
        } else if (recent5.contains(cand.word)) {
            const float thr = utf8CharCount(cand.word) >= 2 ? kRepeatFloorMulti
                                                            : kRepeatFloorSingle;
            if (cand.prob < thr) {
                continue;
            }
        }
        out.push_back(std::move(cand));
        if (out.size() == maxResults) {
            break;
        }
    }
    return out;
}

std::vector<PinyinLivingModel::Prediction> PinyinLivingModel::completePrefix(
    const Context &ctx, std::span<const std::string> sentenceWords,
    std::string_view rawPinyin, size_t maxResults) const {
    std::vector<Prediction> out;
    auto m = d_->getModel();
    if (!m || ctx.role == 1 || sentenceWords.empty() || maxResults == 0 ||
        rawPinyin.empty() || rawPinyin.size() > 3 ||
        !isLowerAsciiLetters(rawPinyin)) {
        return out;
    }
    d_->ensureKV(*m);
    const auto scopeKey = Impl::normalizeScope(ctx);
    std::vector<std::string> tokens;
    tokens.reserve(sentenceWords.size() + 4);
    for (const auto &sw : sentenceWords) {
        auto segs = m->segmentForLiving(sw);
        for (auto &s : segs) {
            tokens.push_back(std::move(s));
        }
    }
    if (tokens.empty()) {
        return out;
    }
    // Reuses cached KV-Cache when sentenceWords unchanged (zero Transformer cost!)
    syncKVCache(*m, d_->kv, d_->scratch, tokens);

    const ScopeState *st = d_->findScope(scopeKey);
    const ScopeState *sharedFb = nullptr;
    float fbWeight = 0.0F;
    auto &sc = d_->scratch;
    d_->adaptQueryWithFallback(*m, scopeKey, st, d_->kv.lastH.data(),
                               d_->kv.lastQ.data(), sc.qAdapt.data(), sharedFb,
                               fbWeight);

    auto effWordBias = [&](int id) -> float {
        float b = st ? st->l3a.wordBias(id) : 0.0F;
        if (sharedFb) {
            b += fbWeight * sharedFb->l3a.wordBias(id);
        }
        return b;
    };

    // Gather both prefix-matched AND (for 2..3 keys) Jianpin-matched candidates!
    sc.pool.clear();
    if (auto prefIt = m->prefixIndex.find(rawPinyin);
        prefIt != m->prefixIndex.end()) {
        for (int id : prefIt->second) {
            if (id > 0 && id < m->unkId && !sc.seen[id]) {
                sc.seen[id] = 1;
                sc.pool.push_back(id);
            }
        }
    }
    if (rawPinyin.size() >= 2) {
        if (auto jpIt = m->jianpinIndex.find(rawPinyin);
            jpIt != m->jianpinIndex.end()) {
            for (int id : jpIt->second) {
                if (id > 0 && id < m->unkId && !sc.seen[id]) {
                    sc.seen[id] = 1;
                    sc.pool.push_back(id);
                }
            }
        }
    }

    float probScale = 1.0F;
    if (!sc.pool.empty()) {
        const float qBaseSc =
            quantizeVec(d_->kv.lastQ.data(), m->dEmb, sc.qq.data());
        std::vector<float> qDeltaBuf(static_cast<size_t>(m->dEmb), 0.0F);
        float maxAbsDelta = 0.0F;
        for (int i = 0; i < m->dEmb; ++i) {
            const float dv = sc.qAdapt[i] - d_->kv.lastQ[i];
            qDeltaBuf[i] = dv;
            maxAbsDelta = std::max(maxAbsDelta, std::fabs(dv));
        }
        const bool hasQueryDelta = (maxAbsDelta > 1e-5F);
        std::vector<int8_t> qqDelta;
        float qDeltaSc = 0.0F;
        if (hasQueryDelta) {
            qqDelta.resize(static_cast<size_t>(m->dEmb));
            qDeltaSc = quantizeVec(qDeltaBuf.data(), m->dEmb, qqDelta.data());
        }
        sc.logits.resize(sc.pool.size());
        float peak = -1e30F;
        for (size_t i = 0; i < sc.pool.size(); ++i) {
            const int id = sc.pool[i];
            const float zBase = m->effEmb.dotRowI8(id, sc.qq.data(), qBaseSc) +
                                m->outBias[id];
            const float bias = std::clamp(effWordBias(id), -1.0F, 1.0F);
            const float zDelta =
                hasQueryDelta ? m->effEmb.dotRowI8(id, qqDelta.data(), qDeltaSc)
                              : 0.0F;
            const float z = zBase + std::clamp(zDelta + bias,
                                               -kMaxL3LogitOffset,
                                               kMaxL3LogitOffset);
            sc.logits[i] = z;
            if (z > peak) {
                peak = z;
            }
        }
        float sum = 0.0F;
        for (float &v : sc.logits) {
            v = std::exp(v - peak);
            sum += v;
        }
        const float invS = 1.0F / sum;
        for (size_t i = 0; i < sc.pool.size(); ++i) {
            sc.flatProbs[sc.pool[i]] = sc.logits[i] * invS;
        }
    }

    std::unordered_map<std::string, float> oovProbs;
    std::unordered_set<std::string> personalTag;
    const bool allowJp = (rawPinyin.size() >= 2);
    if (st) {
        const size_t nTok = tokens.size();
        const bool fnCtxTail =
            prediction_filter::isHighEntropyFunctionWord(tokens.back());
        for (int ord = 1; ord <= 3; ++ord) {
            if (nTok < static_cast<size_t>(ord)) {
                break;
            }
            if (ord == 1 && fnCtxTail) {
                continue;
            }
            const auto key = L1State::joinKey(
                tokens, nTok - static_cast<size_t>(ord),
                static_cast<size_t>(ord));
            auto it = st->l1.orders[ord - 1].find(key);
            if (it == st->l1.orders[ord - 1].end() || it->second.total == 0) {
                continue;
            }
            std::vector<std::tuple<std::string, int, int>> matching;
            int subTotal = 0;
            for (const auto &[w, cnt] : it->second.counts) {
                if (d_->blockedWords.contains(w)) {
                    continue;
                }
                const int wid = m->lookupWord(w);
                if (wid > 0 && wid < m->unkId) {
                    if (sc.seen[wid]) {
                        matching.emplace_back(w, wid, cnt);
                        subTotal += cnt;
                    }
                } else {
                    auto pit = st->l1.phrasePinyin.find(w);
                    if (pit != st->l1.phrasePinyin.end()) {
                        const bool fullHit =
                            stripPinyin(pit->second).starts_with(rawPinyin);
                        const bool jpHit =
                            !fullHit && allowJp &&
                            extractPinyinInitials(pit->second)
                                .starts_with(rawPinyin);
                        if (fullHit || jpHit) {
                            matching.emplace_back(w, -1, cnt);
                            subTotal += cnt;
                        }
                    }
                }
            }
            if (matching.empty()) {
                continue;
            }
            const float alpha =
                kL1Alphas[ord - 1] * 0.5F +
                kL1Betas[ord - 1] * static_cast<float>(matching.size());
            const float denom = static_cast<float>(subTotal) + alpha;
            const float scale = alpha / denom;
            probScale *= scale;
            for (auto &[_, pr] : oovProbs) {
                pr *= scale;
            }
            const float invD = 1.0F / denom;
            const float invProbScale = 1.0F / std::max(probScale, 1e-6F);
            for (const auto &[w, wid, cnt] : matching) {
                if (wid > 0) {
                    sc.flatProbs[wid] +=
                        (static_cast<float>(cnt) * invD) * invProbScale;
                } else {
                    oovProbs[w] += static_cast<float>(cnt) * invD;
                }
                personalTag.insert(w);
            }
        }
        std::unordered_map<int, float> l2V;
        std::unordered_map<std::string, float> l2O;
        const float l2Gate = st->l2.query(
            d_->kv.lastQ.data(), rawPinyin, kL2SimFloorPy, kL2SimMidPy,
            kL2MaxLamPy, d_->blockedWords, l2V, l2O);
        if (l2Gate > 0.0F) {
            const float keep = 1.0F - l2Gate;
            probScale *= keep;
            for (auto &[_, pr] : oovProbs) {
                pr *= keep;
            }
            const float invProbScale = 1.0F / std::max(probScale, 1e-6F);
            for (const auto &[wid, pr] : l2V) {
                if (wid > 0 && wid < m->unkId && sc.seen[wid]) {
                    sc.flatProbs[wid] += (l2Gate * pr) * invProbScale;
                    personalTag.insert(m->words[wid]);
                }
            }
            for (const auto &[txt, pr] : l2O) {
                oovProbs[txt] += l2Gate * pr;
                personalTag.insert(txt);
            }
        }
    }

    auto suppressPrefixEcho = [&](std::string_view w, float pr) -> bool {
        if (prediction_filter::isInvalidPredictionTarget(w)) {
            return true;
        }
        if (prediction_filter::isImmediateEchoForSentence(tokens, w)) {
            // Suppress immediate echoes & suffix-overlap echoes on 1-key prefix
            // unconditionally, and require strong intent on 2..3-key prefixes.
            return rawPinyin.size() == 1 || pr < 0.55F;
        }
        return false;
    };
    std::vector<Prediction> ranked;
    for (int wid : sc.pool) {
        const float pr = sc.flatProbs[wid] * probScale;
        sc.flatProbs[wid] = 0.0F;
        sc.seen[wid] = 0;
        // Only surface multi-character completions that actually save keystrokes!
        if (pr < 0.14F || m->wordCharLens[wid] < 2 ||
            m->strippedPyLens[wid] <= rawPinyin.size() + 1) {
            continue;
        }
        const auto &w = m->words[wid];
        if (d_->blockedWords.contains(w) || suppressPrefixEcho(w, pr)) {
            continue;
        }
        const bool isPers =
            personalTag.contains(w) ||
            (st && wid > 128 && st->l3a.wordBias(wid) > 0.15F);
        ranked.push_back({w, m->pinyins[wid], pr, isPers, false});
    }
    for (const auto &[txt, pr] : oovProbs) {
        if (pr < 0.05F || d_->blockedWords.contains(txt) ||
            suppressPrefixEcho(txt, pr)) {
            continue;
        }
        std::string py;
        if (st) {
            auto pit = st->l1.phrasePinyin.find(txt);
            if (pit != st->l1.phrasePinyin.end()) {
                py = pit->second;
            }
        }
        ranked.push_back({txt, std::move(py), pr, true, true});
    }
    if (st) st->style.adapt(*m, ranked, false);
    std::sort(ranked.begin(), ranked.end(),
              [](const Prediction &a, const Prediction &b) {
                  return a.prob > b.prob;
              });
    if (ranked.size() > maxResults) {
        ranked.resize(maxResults);
    }
    return ranked;
}

std::vector<PinyinLivingModel::Prediction> PinyinLivingModel::recallInitials(
    const Context &ctx, std::span<const std::string> prior,
    std::string_view raw) const {
    auto m = d_->getModel();
    if (!m || ctx.role == 1 || raw.size() < 2 || raw.size() > 6 ||
        !isLowerAsciiLetters(raw)) return {};
    const auto key = Impl::normalizeScope(ctx);
    const auto *st = d_->findScope(key);
    auto tokens = d_->composeTokens(*m, ctx, prior, prior.size());
    auto &sc = d_->scratch;
    float scale = 0;
    if (!tokens.empty()) {
        d_->ensureKV(*m);
        syncKVCache(*m, d_->kv, sc, tokens);
        const ScopeState *fallback = nullptr;
        float weight = 0;
        d_->adaptQueryWithFallback(*m, key, st, d_->kv.lastH.data(),
                                   d_->kv.lastQ.data(), sc.qAdapt.data(),
                                   fallback, weight);
        scale = quantizeVec(sc.qAdapt.data(), m->dEmb, sc.qq.data());
    }

    const auto intent = st ? st->intent.predict(*m, tokens) : std::pair<int, float>{};
    // Score only complete initials, never prefix completions or a fuzzy match.
    std::vector<std::pair<float, int>> scores;
    if (auto it = m->exactInitials.find(raw); it != m->exactInitials.end()) {
        scores.reserve(it->second.size());
        for (int id : it->second) {
            const auto &word = m->words[id];
            if (d_->blockedWords.contains(word)) continue;
            float z = tokens.empty() ? -std::log1p(static_cast<float>(id))
                                     : m->effEmb.dotRowI8(id, sc.qq.data(), scale) +
                                           m->outBias[id];
            if (st) z += std::clamp(st->l3a.wordBias(id), -1.0F, 1.0F);
            if (st || key.peer) z += d_->styleLift(key, st, id, tokens.empty());
            if (id == intent.first) z += 2.0F * intent.second;
            scores.emplace_back(z, id);
        }
    }
    std::vector<Prediction> out;
    if (!scores.empty()) {
        const size_t n = std::min<size_t>(8, scores.size());
        std::partial_sort(scores.begin(), scores.begin() + n, scores.end(),
                          std::greater<>());
        float sum = 0;
        for (const auto &[z, id] : scores) sum += std::exp(z - scores.front().first);
        for (size_t k = 0; k < n; ++k) {
            const auto [z, id] = scores[k];
            out.push_back({m->words[id], m->pinyins[id],
                           std::exp(z - scores.front().first) / sum, false, false});
        }
    }
    if (st) {
        auto personal = st->lexicon.lookup(raw, false);
        const auto *followers = [&]() -> const L1Bucket * {
            if (tokens.empty()) return nullptr;
            auto found = st->l1.orders[0].find(tokens.back());
            return found == st->l1.orders[0].end() ? nullptr : &found->second;
        }();
        const float third = out.size() >= 3 ? out[2].prob : 0;
        // A single manual use may support a *native* hypothesis without
        // admitting one-off spellings into the persistent personal lexicon.
        if (raw.size() == 2 && !tokens.empty() && third < 0.065F) {
            for (auto &candidate : out) {
                const auto it = st->lexicon.words.find(candidate.word);
                if (it != st->lexicon.words.end() && it->second.hits == 1 &&
                    candidate.prob >= 0.01F) {
                    candidate.prob = std::max(candidate.prob, 0.08F);
                }
            }
        }
        for (auto &p : personal) {
            auto existing = std::find_if(out.begin(), out.end(),
                [&](const auto &v) { return v.word == p.word; });
            const int id = m->lookupWord(p.word);
            p.isOov = id == m->unkId;
            const float neuralProb = existing != out.end() ? existing->prob : 0.0F;
            // A frequency floor is weak evidence on a crowded two-key code.
            // Keep the underlying contextual probability intact. Ease off
            // when a personal word lacks bigram and neural support while
            // multiple contextual alternatives compete; reinforce when
            // context is uncertain or this continuation was learned.
            if (raw.size() == 2 && !tokens.empty() && third > 0) {
                int matches = 0;
                if (followers) {
                    const auto it = followers->counts.find(p.word);
                    if (it != followers->counts.end()) matches = it->second;
                }
                uint16_t slotHits = 0;
                const float slotSim = st->lexicon.slotSimilarity(
                    p.word, d_->kv.lastQ.data(), m->dEmb, &slotHits);
                float trust = (matches >= 2 || id == intent.first) ? 1.0F
                            : matches == 1 ? 0.80F : 0.0F;
                if (slotHits >= 2 && slotSim >= 0.48F) {
                    trust = std::max(trust, std::min(0.75F, 0.90F * (slotSim - 0.35F)));
                }
                if (trust > 0.0F || third < 0.055F) {
                    p.prob = std::max(p.prob, std::min(0.30F, p.prob * (1.55F + 0.55F * trust)));
                } else if (third >= 0.065F && neuralProb < 0.03F && personal.size() > 1) {
                    const float competition = std::min(1.0F, 0.25F * static_cast<float>(personal.size()));
                    const float context = std::min(1.0F, third * 10.0F);
                    const float slotPenalty = (slotHits >= 2 && slotSim < 0.10F) ? 0.15F : 0.0F;
                    p.prob *= std::max(0.25F, 1.0F - (0.55F * context * competition + slotPenalty));
                }
            }
            if (existing == out.end()) {
                // Longer personal initials are selective. An unknown name
                // otherwise loses every tie against a KenLM dictionary word.
                if (p.isOov && raw.size() >= 3) p.prob = 0.70F;
                out.push_back(std::move(p));
            } else {
                existing->prob = std::max(existing->prob, p.prob);
                existing->isPersonal = true;
            }
        }
    }
    // Also admit recently typed OOV names with a known syllable sequence.
    if (d_->sameSession(key, ctx.now)) {
        for (auto it = d_->mentions.rbegin(); it != d_->mentions.rend() && out.size() < 10; ++it) {
            if (ctx.now - it->time > kTopicLifetimeSec) break;
            if (extractPinyinInitials(it->formatted) == raw &&
                std::none_of(out.begin(), out.end(), [&](const auto &p) {
                    return p.word == it->word;
                })) {
                out.push_back({it->word, it->formatted, 0.025F, true, true});
            }
        }
    }
    return out;
}

std::vector<PinyinLivingModel::Prediction> PinyinLivingModel::recallSpelling(
    const Context &ctx, std::string_view raw) const {
    if (ctx.role == 1 || raw.size() < 2 || raw.size() > 36 || !isLowerAsciiLetters(raw)) return {};
    const auto *st = d_->findScope(Impl::normalizeScope(ctx));
    if (!st) return {};
    return st->lexicon.lookup(raw, true);
}

void PinyinLivingModel::scoreCandidatesBatch(
    const Context &ctx, std::span<const std::string> sentenceWords,
    std::span<const std::string_view> candidates,
    std::span<float> outLogLifts, size_t committedCount) const {
    const size_t n = std::min(candidates.size(), outLogLifts.size());
    if (n == 0 || ctx.role == 1 || sentenceWords.empty()) {
        return;
    }
    auto m = d_->getModel();
    if (!m) {
        return;
    }
    d_->ensureKV(*m);
    const auto scopeKey = Impl::normalizeScope(ctx);
    auto tokens = d_->composeTokens(*m, ctx, sentenceWords, committedCount);
    if (tokens.empty()) return;
    // Reuses cached KV-Cache when sentenceWords unchanged (zero Transformer work!)
    syncKVCache(*m, d_->kv, d_->scratch, tokens);

    const ScopeState *st = d_->findScope(scopeKey);
    const ScopeState *sharedFb = nullptr;
    float fbWeight = 0.0F;
    auto &sc = d_->scratch;
    d_->adaptQueryWithFallback(*m, scopeKey, st, d_->kv.lastH.data(),
                               d_->kv.lastQ.data(), sc.qAdapt.data(), sharedFb,
                               fbWeight);
    const float qSc = quantizeVec(sc.qAdapt.data(), m->dEmb, sc.qq.data());

    std::vector<float> zVals(n, -1e30F);
    std::vector<float> validZs;
    validZs.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const auto w = candidates[i];
        if (w.empty() || d_->blockedWords.contains(w)) {
            continue;
        }
        const int wid = m->lookupWord(w);
        if (wid > 0 && wid < m->unkId) {
            float z = m->effEmb.dotRowI8(wid, sc.qq.data(), qSc) +
                      m->outBias[wid];
            float b = 0.0F;
            if (st) {
                b += st->l3a.wordBias(wid);
            }
            if (sharedFb) {
                b += fbWeight * sharedFb->l3a.wordBias(wid);
            }
            z += std::clamp(b, -1.0F, 1.0F);
            zVals[i] = z;
            validZs.push_back(z);
        }
    }

    // Calibrated neural homophone lift: compute relative log-odds advantage
    // over the top competing candidates' baseline so context-consistent
    // homophones (e.g. "作业还没 -> 写") win cleanly without inflating noise.
    if (validZs.size() >= 2) {
        const size_t baseK = std::min<size_t>(validZs.size(), 8);
        std::partial_sort(validZs.begin(), validZs.begin() + baseK,
                          validZs.end(), std::greater<float>());
        float sumBase = 0.0F;
        for (size_t k = 0; k < baseK; ++k) {
            sumBase += validZs[k];
        }
        const float meanBase = sumBase / static_cast<float>(baseK);
        // Convert to log10 decoder units. Scale and cap chosen on home dev
        // with the longer clause available (full spelling and initials).
        constexpr float kNatToLog10 = 0.4342945F;
        for (size_t i = 0; i < n; ++i) {
            if (zVals[i] > meanBase + 0.35F) {
                const float lift = std::clamp(
                    (zVals[i] - meanBase - 0.35F) * kNatToLog10 * 0.80F, 0.0F,
                    1.25F);
                outLogLifts[i] = std::max(outLogLifts[i], lift);
            }
        }
    }

    // Add L1 exact 1..3-gram personal continuation bonus for composing candidates
    if (st) {
        const size_t nTok = tokens.size();
        const bool fnCtxTail =
            prediction_filter::isHighEntropyFunctionWord(tokens.back());
        for (int ord = 1; ord <= 3; ++ord) {
            if (nTok < static_cast<size_t>(ord)) {
                break;
            }
            if (ord == 1 && fnCtxTail) {
                continue;
            }
            const auto key = L1State::joinKey(
                tokens, nTok - static_cast<size_t>(ord),
                static_cast<size_t>(ord));
            auto it = st->l1.orders[ord - 1].find(key);
            if (it == st->l1.orders[ord - 1].end() || it->second.total == 0) {
                continue;
            }
            const int mh = kL1MinHits[ord - 1];
            const float denom =
                static_cast<float>(it->second.total) + kL1Alphas[ord - 1];
            for (size_t i = 0; i < n; ++i) {
                if (candidates[i].empty() ||
                    d_->blockedWords.contains(candidates[i])) {
                    continue;
                }
                auto cit = it->second.counts.find(std::string(candidates[i]));
                if (cit != it->second.counts.end() && cit->second >= mh) {
                    const float p = static_cast<float>(cit->second) / denom;
                    const float l1Lift = std::clamp(
                        (0.28F + 0.14F * static_cast<float>(ord - 1)) *
                            std::log1p(p * 12.0F),
                        0.0F, 0.75F);
                    outLogLifts[i] =
                        std::min(1.30F, outLogLifts[i] + l1Lift);
                }
            }
        }
    }
}

bool PinyinLivingModel::undoLastCommit(const Context &ctx) {
    return undoCommit(ctx, 0);
}

bool PinyinLivingModel::undoCommit(const Context &ctx,
                                   uint64_t expectedCommitId) {
    const auto scopeKey = Impl::normalizeScope(ctx);
    if (d_->commitUndoStack.empty() ||
        d_->commitUndoStack.back().first != scopeKey) {
        return false;
    }
    const int64_t targetCid = d_->commitUndoStack.back().second;
    if (expectedCommitId != 0 &&
        expectedCommitId != static_cast<uint64_t>(targetCid)) {
        return false;
    }
    auto it = d_->scopes.find(scopeKey);
    if (it == d_->scopes.end()) {
        return false;
    }
    if (!it->second.l1.undoLast(targetCid)) return false;
    if (it->second.auxUndoCommitId == targetCid) {
        it->second.lexicon.rollback();
        it->second.intent.rollback();
        it->second.tails.rollback();
        it->second.assoc.rollback();
        it->second.style.rollback();
        it->second.auxUndoCommitId = 0;
    }
    it->second.l2.undoCommit(targetCid);
    it->second.l3a.undoLast(targetCid);
    std::erase_if(d_->mentions, [targetCid](const auto &m) { return m.commit == targetCid; });
    d_->commitUndoStack.pop_back();
    breakSequence();
    return true;
}

void PinyinLivingModel::forgetWord(std::string_view word) {
    if (word.empty()) {
        return;
    }
    // Old undo snapshots must never reintroduce a forgotten spelling/bias.
    d_->commitUndoStack.clear();
    breakSequence();
    std::erase_if(d_->mentions, [word](const auto &m) { return m.word == word; });
    d_->addBlockedWord(word);
    int wid = -1;
    if (auto m = d_->getModel()) {
        const int id = m->lookupWord(word);
        if (id > 0 && id < m->unkId) {
            wid = id;
        }
    }
    for (auto &[_, st] : d_->scopes) {
        if (auto m = d_->getModel()) {
            st.tails.forget(*m, word);
            const int wid = m->lookupWord(word);
            if (wid > 0 && wid < m->unkId) st.assoc.forget(wid);
        }
        st.lexicon.forget(word);
        st.exposurePenalty.clearWord(word);
        st.l1.forget(word);
        st.l2.forget(word);
        if (wid > 0) {
            st.l3a.forgetWordId(wid);
            st.style.forget(wid);
            st.intent.forget(wid);
        }
    }
}

void PinyinLivingModel::clearPeer(std::string_view app, int peer) {
    if (peer < 1 || peer > 6) return;
    std::erase_if(d_->scopes, [&](const auto &p) {
        return p.first.app == app && p.first.peer == peer;
    });
    if (d_->lastScope.app == app && d_->lastScope.peer == peer) endSession();
}

void PinyinLivingModel::clearApp(std::string_view app) {
    std::erase_if(d_->scopes,
                  [&](const auto &kv) { return kv.first.app == app; });
    if (d_->lastScope.app == app) endSession();
}

void PinyinLivingModel::mergeApp(std::string_view fromApp,
                                 std::string_view toApp) {
    if (fromApp.empty() || toApp.empty() || fromApp == toApp) {
        return;
    }
    endSession();
    std::vector<ScopeKey> keysToMove;
    for (const auto &[k, _] : d_->scopes) {
        if (k.app == fromApp && !k.peer) {
            keysToMove.push_back(k);
        }
    }
    for (const auto &srcKey : keysToMove) {
        const ScopeKey dstKey{std::string(toApp), srcKey.role};
        if (!d_->scopes.contains(dstKey)) {
            d_->scopes[dstKey] = std::move(d_->scopes[srcKey]);
        } else {
            auto &src = d_->scopes[srcKey];
            auto &dst = d_->scopes[dstKey];
            dst.lastTouch = std::max(dst.lastTouch, src.lastTouch);
            dst.style.merge(src.style);
            for (const auto &[w, e] : src.lexicon.words) dst.lexicon.learn(w, e.py, e.hits);
            dst.lexicon.undo.clear();
            for (const auto &[id, bucket] : src.intent.byLast) {
                for (const auto &ex : bucket) dst.intent.append(id, ex);
            }
            dst.intent.undo.clear();
            for (const auto &[_, bucket] : src.tails.buckets) {
                for (const auto &p : bucket) dst.tails.add(p, true);
            }
            dst.tails.undo.clear();
            dst.assoc.merge(src.assoc);
            // 1) Merge L1 (with cap enforcement)
            for (int oi = 0; oi < 3; ++oi) {
                for (const auto &[ctxStr, bucket] : src.l1.orders[oi]) {
                    auto &map = dst.l1.orders[oi];
                    if (map.size() >= kMaxL1Contexts && !map.contains(ctxStr)) {
                        dst.l1.evictWeakestContext(map);
                    }
                    auto &db = map[ctxStr];
                    for (const auto &[w, cnt] : bucket.counts) {
                        if (db.counts.size() >= kMaxL1Followers &&
                            !db.counts.contains(w)) {
                            continue;
                        }
                        db.counts[w] += cnt;
                        db.total += cnt;
                    }
                    if (db.total >= 256) {
                        L1State::halveBucket(db);
                    }
                }
            }
            for (const auto &[w, c] : src.l1.wordClauses) {
                dst.l1.wordClauses[w] += c;
            }
            dst.l1.enforceWordClauseCap();
            for (const auto &[w, py] : src.l1.phrasePinyin) {
                if (!dst.l1.phrasePinyin.contains(w)) {
                    dst.l1.enforcePhrasePinyinCap();
                    dst.l1.phrasePinyin[w] = py;
                }
            }
            // 2) Merge L2 active episodes via similarity-merge & utility eviction
            if (src.l2.dim == dst.l2.dim && src.l2.size > 0) {
                const int startIdx =
                    (src.l2.size == kL2Cap) ? src.l2.ptr : 0;
                for (int k = 0; k < src.l2.size; ++k) {
                    const int i = (startIdx + k) % src.l2.size;
                    if (!src.l2.active[i] || src.l2.text[i].empty()) {
                        continue;
                    }
                    const std::string initStr =
                        (i < static_cast<int>(src.l2.initials.size()))
                            ? src.l2.initials[i]
                            : std::string{};
                    dst.l2.insertQuantized(
                        src.l2.keys.data() + static_cast<size_t>(i) * src.l2.dim,
                        src.l2.text[i], src.l2.targetId[i], -1,
                        src.l2.pinyin[i], initStr,
                        std::max<uint16_t>(1U, src.l2.hits[i]),
                        std::max<uint16_t>(1U, src.l2.distinctDays[i]),
                        src.l2.lastDay[i], false);
                }
            }
            // 3) Merge L3a weights (token-weighted blend) if dims match
            if (src.l3a.dModel == dst.l3a.dModel &&
                src.l3a.dEmb == dst.l3a.dEmb && src.l3a.seenTokens > 0) {
                const int totalTok = dst.l3a.seenTokens + src.l3a.seenTokens;
                const float wSrc = static_cast<float>(src.l3a.seenTokens) /
                                   static_cast<float>(std::max(1, totalTok));
                const float wDst = 1.0F - wSrc;
                for (size_t i = 0; i < dst.l3a.A.size(); ++i) {
                    dst.l3a.A[i] = dst.l3a.A[i] * wDst + src.l3a.A[i] * wSrc;
                }
                for (size_t i = 0; i < dst.l3a.B.size(); ++i) {
                    dst.l3a.B[i] = dst.l3a.B[i] * wDst + src.l3a.B[i] * wSrc;
                }
                for (size_t i = 0; i < dst.l3a.dU.size(); ++i) {
                    dst.l3a.dU[i] = dst.l3a.dU[i] * wDst + src.l3a.dU[i] * wSrc;
                }
                dst.l3a.seenTokens = totalTok;
                dst.l3a.updates += src.l3a.updates;
                dst.l3a.lastDecaySec =
                    std::max(dst.l3a.lastDecaySec, src.l3a.lastDecaySec);
                for (const auto &[wid, val] : src.l3a.bUser) {
                    if (dst.l3a.bUser.size() >= kMaxL3aBUser &&
                        !dst.l3a.bUser.contains(wid)) {
                        dst.l3a.evictWeakestBUser();
                    }
                    dst.l3a.bUser[wid] =
                        std::clamp(dst.l3a.bUser[wid] + val, -2.5F, 2.5F);
                }
                for (const auto &[wid, cnt] : src.l3a.wordHits) {
                    dst.l3a.wordHits[wid] += cnt;
                }
                for (const auto &[wid, ws] : src.l3a.wordDays) {
                    auto &dw = dst.l3a.wordDays[wid];
                    dw.distinctDays = static_cast<uint16_t>(std::min<uint32_t>(
                        255U, std::max<uint32_t>(dw.distinctDays,
                                                 ws.distinctDays)));
                    dw.lastDay = std::max(dw.lastDay, ws.lastDay);
                }
                dst.l3a.enforceWordStatsCap();
                dst.l3a.undoLog.clear();
            }
        }
        d_->scopes.erase(srcKey);
    }
    d_->kv.reset();
}

void PinyinLivingModel::clearUserState() {
    d_->scopes.clear();
    d_->blockedWords.clear();
    d_->blockedWordsOrder.clear();
    endSession();
}

bool PinyinLivingModel::saveUserState(std::ostream &out) const {
    if (!writePod(out, kUserMagic) || !writePod(out, kUserVersion)) {
        return false;
    }
    ModelFingerprint fp = d_->loadedFp;
    if (auto m = d_->getModel()) {
        fp = m->fp;
    }
    if (!writePod(out, fp.V) || !writePod(out, fp.C) ||
        !writePod(out, fp.dEmb) || !writePod(out, fp.dModel) ||
        !writePod(out, fp.vocabHash)) {
        return false;
    }
    const uint32_t nBlocked = static_cast<uint32_t>(d_->blockedWordsOrder.size());
    if (!writePod(out, nBlocked)) {
        return false;
    }
    for (const auto &w : d_->blockedWordsOrder) {
        if (!writeStr(out, w)) {
            return false;
        }
    }
    const uint32_t nScopes = static_cast<uint32_t>(d_->scopes.size());
    if (!writePod(out, nScopes)) {
        return false;
    }
    for (const auto &[key, st] : d_->scopes) {
        if (!writeStr(out, key.app) || !writePod(out, key.role) ||
            !writePod(out, st.lastTouch)) {
            return false;
        }
        // L1: save entries meeting each order's minimum hit threshold
        // (order-1/2 >= 2, order-3 >= 1 so trigrams survive persistence!).
        for (int oi = 0; oi < 3; ++oi) {
            const int minSave = kL1MinHits[oi];
            std::vector<
                std::pair<std::string, std::vector<std::pair<std::string, int>>>>
                rows;
            for (const auto &[ctxStr, b] : st.l1.orders[oi]) {
                std::vector<std::pair<std::string, int>> items;
                for (const auto &[w, c] : b.counts) {
                    if (c >= minSave) {
                        items.emplace_back(w, c);
                    }
                }
                if (!items.empty()) {
                    rows.emplace_back(ctxStr, std::move(items));
                }
            }
            const uint32_t nr = static_cast<uint32_t>(rows.size());
            if (!writePod(out, nr)) {
                return false;
            }
            for (const auto &[ctxStr, items] : rows) {
                const uint16_t ni = static_cast<uint16_t>(items.size());
                if (!writeStr(out, ctxStr) || !writePod(out, ni)) {
                    return false;
                }
                for (const auto &[w, c] : items) {
                    if (!writeStr(out, w) || !writePod(out, c)) {
                        return false;
                    }
                }
            }
        }
        const uint32_t nWc = static_cast<uint32_t>(st.l1.wordClauses.size());
        if (!writePod(out, nWc)) {
            return false;
        }
        for (const auto &[w, c] : st.l1.wordClauses) {
            if (!writeStr(out, w) || !writePod(out, c)) {
                return false;
            }
        }
        const uint32_t nPy = static_cast<uint32_t>(st.l1.phrasePinyin.size());
        if (!writePod(out, nPy)) {
            return false;
        }
        for (const auto &[w, py] : st.l1.phrasePinyin) {
            if (!writeStr(out, w) || !writeStr(out, py)) {
                return false;
            }
        }

        // L2: save active episodic INT8 entries in chronological order
        // (oldest -> newest) so the ring buffer evicts oldest first after load!
        const uint32_t nActive = static_cast<uint32_t>(st.l2.activeCount());
        if (!writePod(out, st.l2.dim) || !writePod(out, st.l2.step) ||
            !writePod(out, nActive)) {
            return false;
        }
        const int startIdx = (st.l2.size == kL2Cap) ? st.l2.ptr : 0;
        for (int k = 0; k < st.l2.size; ++k) {
            const int i = (startIdx + k) % st.l2.size;
            if (!st.l2.active[i]) {
                continue;
            }
            const int8_t *row =
                st.l2.keys.data() + static_cast<size_t>(i) * st.l2.dim;
            const std::string emptyInit;
            const std::string &initStr =
                (i < static_cast<int>(st.l2.initials.size()))
                    ? st.l2.initials[i]
                    : emptyInit;
            if (!out.write(reinterpret_cast<const char *>(row), st.l2.dim) ||
                !writePod(out, st.l2.targetId[i]) ||
                !writePod(out, st.l2.ts[i]) || !writeStr(out, st.l2.text[i]) ||
                !writeStr(out, st.l2.pinyin[i]) || !writeStr(out, initStr)) {
                return false;
            }
        }

        // L3a: save seenTokens, updates, dense A/B/dU, sparse bUser & wordHits
        if (!writePod(out, st.l3a.dModel) || !writePod(out, st.l3a.dEmb) ||
            !writePod(out, st.l3a.seenTokens) || !writePod(out, st.l3a.updates)) {
            return false;
        }
        if (!out.write(reinterpret_cast<const char *>(st.l3a.A.data()),
                       static_cast<std::streamsize>(st.l3a.A.size() *
                                                    sizeof(float))) ||
            !out.write(reinterpret_cast<const char *>(st.l3a.B.data()),
                       static_cast<std::streamsize>(st.l3a.B.size() *
                                                    sizeof(float))) ||
            !out.write(reinterpret_cast<const char *>(st.l3a.dU.data()),
                       static_cast<std::streamsize>(st.l3a.dU.size() *
                                                    sizeof(float)))) {
            return false;
        }
        const uint32_t nB = static_cast<uint32_t>(st.l3a.bUser.size());
        if (!writePod(out, nB)) {
            return false;
        }
        for (const auto &[wid, val] : st.l3a.bUser) {
            if (!writePod(out, wid) || !writePod(out, val)) {
                return false;
            }
        }
        const uint32_t nH = static_cast<uint32_t>(st.l3a.wordHits.size());
        if (!writePod(out, nH)) {
            return false;
        }
        for (const auto &[wid, cnt] : st.l3a.wordHits) {
            if (!writePod(out, wid) || !writePod(out, cnt)) {
                return false;
            }
        }
        const uint32_t words = static_cast<uint32_t>(st.style.counts.size());
        if (!writePod(out, words)) return false;
        for (const auto &[id, c] : st.style.counts) {
            if (!writePod(out, id) || !writePod(out, c.start) ||
                !writePod(out, c.inside)) return false;
        }
        const uint32_t edits = static_cast<uint32_t>(st.style.edits.size());
        if (!writePod(out, edits)) return false;
        for (const auto &e : st.style.edits) {
            if (!writePod(out, e.from) || !writePod(out, e.to) ||
                !writePod(out, e.votes)) return false;
        }
        if (!writePod(out, key.peer)) return false;
        uint32_t saved = 0;
        for (const auto &[w, e] : st.lexicon.words) saved += e.hits >= 2;
        if (!writePod(out, saved)) return false;
        for (const auto &[w, e] : st.lexicon.words) {
            if (e.hits >= 2 && (!writeStr(out, w) || !writeStr(out, e.py) ||
                                !writePod(out, e.hits))) return false;
        }
        const uint32_t keys = static_cast<uint32_t>(st.intent.byLast.size());
        if (!writePod(out, keys)) return false;
        for (const auto &[id, examples] : st.intent.byLast) {
            const uint32_t size = static_cast<uint32_t>(examples.size());
            if (!writePod(out, id) || !writePod(out, size)) return false;
            for (const auto &ex : examples) {
                if (!writePod(out, ex.target)) return false;
                for (int cue : ex.cues) if (!writePod(out, cue)) return false;
            }
        }
        uint32_t paths = 0;
        for (const auto &[_, b] : st.tails.buckets)
            for (const auto &p : b) paths += p.hits >= 2;
        if (!writePod(out, paths)) return false;
        for (const auto &[_, b] : st.tails.buckets) {
            for (const auto &p : b) {
                if (p.hits < 2) continue;
                if (!writePod(out, p.anchor) || !writePod(out, p.previous) ||
                    !writePod(out, p.size) || !writePod(out, p.hits) ||
                    !writePod(out, p.ends)) return false;
                for (size_t j = 0; j < p.size; ++j)
                    if (!writePod(out, p.tail[j])) return false;
            }
        }
        // v6 anti-forgetting metadata (append-only at end of scope so v2..v5
        // binary prefix compatibility stays strictly preserved):
        // 1) L2 per-active-slot durability (hits, distinctDays, lastDay)
        if (!writePod(out, nActive)) return false;
        for (int k = 0; k < st.l2.size; ++k) {
            const int i = (startIdx + k) % st.l2.size;
            if (!st.l2.active[i]) continue;
            if (!writePod(out, st.l2.hits[i]) ||
                !writePod(out, st.l2.distinctDays[i]) ||
                !writePod(out, st.l2.lastDay[i])) {
                return false;
            }
        }
        // 2) L3a wall-clock decay timestamp + word stability
        if (!writePod(out, st.l3a.lastDecaySec)) return false;
        const uint32_t nDays = static_cast<uint32_t>(st.l3a.wordDays.size());
        if (!writePod(out, nDays)) return false;
        for (const auto &[wid, ws] : st.l3a.wordDays) {
            if (!writePod(out, wid) || !writePod(out, ws.distinctDays) ||
                !writePod(out, ws.lastDay)) {
                return false;
            }
        }
    }
    return static_cast<bool>(out.flush());
}

bool PinyinLivingModel::loadUserState(std::istream &in) {
    uint32_t magic = 0;
    uint32_t ver = 0;
    if (!readPod(in, magic) || magic != kUserMagic || !readPod(in, ver) ||
        (ver < kUserVersionV1 || ver > kUserVersion)) {
        return false;
    }
    ModelFingerprint fp{};
    if (ver >= 2) {
        if (!readPod(in, fp.V) || !readPod(in, fp.C) || !readPod(in, fp.dEmb) ||
            !readPod(in, fp.dModel) || !readPod(in, fp.vocabHash)) {
            return false;
        }
    }
    std::unordered_set<std::string, TransparentStrHash, TransparentStrEq>
        blocked;
    std::deque<std::string> blockedOrder;
    uint32_t nBlocked = 0;
    if (!readPod(in, nBlocked) || nBlocked > 65536) {
        return false;
    }
    for (uint32_t i = 0; i < nBlocked; ++i) {
        std::string w;
        if (!readStr(in, w)) {
            return false;
        }
        if (w.empty() || blocked.contains(w)) {
            continue;
        }
        while (blocked.size() >= kMaxBlockedWords && !blockedOrder.empty()) {
            blocked.erase(blockedOrder.front());
            blockedOrder.pop_front();
        }
        blocked.insert(w);
        blockedOrder.push_back(std::move(w));
    }

    uint32_t nScopes = 0;
    if (!readPod(in, nScopes) || nScopes > kMaxScopes * 4) {
        return false;
    }
    std::unordered_map<ScopeKey, ScopeState, ScopeKeyHash> loaded;
    for (uint32_t s = 0; s < nScopes; ++s) {
        ScopeKey key;
        ScopeState st;
        if (!readStr(in, key.app) || !readPod(in, key.role) ||
            !readPod(in, st.lastTouch)) {
            return false;
        }
        for (int oi = 0; oi < 3; ++oi) {
            uint32_t nr = 0;
            if (!readPod(in, nr) || nr > 8192) {
                return false;
            }
            for (uint32_t r = 0; r < nr; ++r) {
                std::string ctxStr;
                uint16_t ni = 0;
                if (!readStr(in, ctxStr) || !readPod(in, ni) || ni > 64) {
                    return false;
                }
                auto &b = st.l1.orders[oi][ctxStr];
                for (uint16_t k = 0; k < ni; ++k) {
                    std::string w;
                    int c = 0;
                    if (!readStr(in, w) || !readPod(in, c) || c <= 0) {
                        return false;
                    }
                    b.counts[w] = c;
                    b.total += c;
                }
            }
            while (st.l1.orders[oi].size() > kMaxL1Contexts) {
                st.l1.evictWeakestContext(st.l1.orders[oi]);
            }
        }
        uint32_t nWc = 0;
        if (!readPod(in, nWc) || nWc > 65536) {
            return false;
        }
        for (uint32_t i = 0; i < nWc; ++i) {
            std::string w;
            int c = 0;
            if (!readStr(in, w) || !readPod(in, c)) {
                return false;
            }
            st.l1.wordClauses[std::move(w)] = c;
        }
        st.l1.enforceWordClauseCap();
        uint32_t nPy = 0;
        if (!readPod(in, nPy) || nPy > 65536) {
            return false;
        }
        for (uint32_t i = 0; i < nPy; ++i) {
            std::string w, py;
            if (!readStr(in, w) || !readStr(in, py)) {
                return false;
            }
            if (st.l1.phrasePinyin.size() < kMaxL1PhrasePinyin) {
                st.l1.phrasePinyin[std::move(w)] = std::move(py);
            }
        }

        int dim = 0;
        int step = 0;
        uint32_t nActive = 0;
        if (!readPod(in, dim) || dim <= 0 || dim > 512 || !readPod(in, step) ||
            !readPod(in, nActive) || nActive > static_cast<uint32_t>(kL2Cap)) {
            return false;
        }
        st.l2.init(dim);
        st.l2.step = step;
        for (uint32_t i = 0; i < nActive; ++i) {
            int8_t *dst = st.l2.keys.data() + static_cast<size_t>(i) * dim;
            if (!in.read(reinterpret_cast<char *>(dst), dim) ||
                !readPod(in, st.l2.targetId[i]) || !readPod(in, st.l2.ts[i]) ||
                !readStr(in, st.l2.text[i]) || !readStr(in, st.l2.pinyin[i])) {
                return false;
            }
            if (ver >= 2) {
                if (!readStr(in, st.l2.initials[i])) {
                    return false;
                }
            }
            st.l2.hits[i] = 1;
            st.l2.distinctDays[i] = 1;
            st.l2.lastDay[i] = 0;
            st.l2.active[i] = 1;
            st.l2.adjustPhraseCount(st.l2.text[i], 1);
        }
        st.l2.size = static_cast<int>(nActive);
        st.l2.ptr = static_cast<int>(nActive) % kL2Cap;

        int dm = 0;
        int de = 0;
        if (!readPod(in, dm) || !readPod(in, de) || dm <= 0 || dm > 1024 ||
            de <= 0 || de > 512) {
            return false;
        }
        st.l3a.init(dm, de);
        if (!readPod(in, st.l3a.seenTokens) || !readPod(in, st.l3a.updates)) {
            return false;
        }
        if (!in.read(reinterpret_cast<char *>(st.l3a.A.data()),
                     static_cast<std::streamsize>(st.l3a.A.size() *
                                                  sizeof(float))) ||
            !in.read(reinterpret_cast<char *>(st.l3a.B.data()),
                     static_cast<std::streamsize>(st.l3a.B.size() *
                                                  sizeof(float))) ||
            !in.read(reinterpret_cast<char *>(st.l3a.dU.data()),
                     static_cast<std::streamsize>(st.l3a.dU.size() *
                                                  sizeof(float)))) {
            return false;
        }
        uint32_t nB = 0;
        if (!readPod(in, nB) || nB > 16384) {
            return false;
        }
        for (uint32_t i = 0; i < nB; ++i) {
            int wid = 0;
            float val = 0.0F;
            if (!readPod(in, wid) || !readPod(in, val)) {
                return false;
            }
            if (st.l3a.bUser.size() >= kMaxL3aBUser &&
                !st.l3a.bUser.contains(wid)) {
                st.l3a.evictWeakestBUser();
            }
            st.l3a.bUser[wid] = val;
        }
        uint32_t nH = 0;
        if (!readPod(in, nH) || nH > 65536) {
            return false;
        }
        for (uint32_t i = 0; i < nH; ++i) {
            int wid = 0;
            int cnt = 0;
            if (!readPod(in, wid) || !readPod(in, cnt)) {
                return false;
            }
            st.l3a.wordHits[wid] = cnt;
        }
        if (ver >= 3) {
            uint32_t words = 0, edits = 0;
            if (!readPod(in, words) || words > ExpressionStyle::maxWords) return false;
            for (uint32_t k = 0; k < words; ++k) {
                int id;
                ExpressionStyle::Counts c;
                if (!readPod(in, id) || id <= 0 || id >= fp.V ||
                    !readPod(in, c.start) || c.start < 0 || c.start > ExpressionStyle::maxWords ||
                    !readPod(in, c.inside) || c.inside < 0 || c.inside > ExpressionStyle::maxWords ||
                    !c.total() || !st.style.counts.emplace(id, c).second) return false;
                st.style.observations += c.total();
                if (st.style.observations > ExpressionStyle::maxWords) return false;
            }
            if (!readPod(in, edits) || edits > ExpressionStyle::maxEdits) return false;
            for (uint32_t k = 0; k < edits; ++k) {
                ExpressionStyle::Edit e;
                if (!readPod(in, e.from) || e.from <= 0 || e.from >= fp.V ||
                    !readPod(in, e.to) || e.to <= 0 || e.to >= fp.V || e.to == e.from ||
                    !readPod(in, e.votes) || e.votes <= 0 || e.votes > 8) return false;
                st.style.edits.push_back(e);
            }
        }
        if (ver >= 4) {
            uint32_t saved = 0, keys = 0;
            if (!readPod(in, key.peer) || key.peer < 0 || key.peer > 6 ||
                !readPod(in, saved) || saved > PersonalLexicon::limit) return false;
            for (uint32_t i = 0; i < saved; ++i) {
                PersonalLexicon::Entry e;
                if (!readStr(in, e.word) || !readStr(in, e.py) ||
                    !PersonalLexicon::valid(e.word, e.py) || !readPod(in, e.hits) ||
                    e.hits < 2 || e.hits > 64 || st.lexicon.words.contains(e.word)) return false;
                if (!blocked.contains(e.word)) st.lexicon.put(e);
            }
            if (!readPod(in, keys) || keys > IntentMemory::maxKeys) return false;
            for (uint32_t k = 0; k < keys; ++k) {
                int id;
                uint32_t n;
                if (!readPod(in, id) || id <= 0 || id >= fp.V || st.intent.byLast.contains(id) ||
                    !readPod(in, n) || !n || n > IntentMemory::maxExamples) return false;
                auto &bucket = st.intent.byLast[id];
                bucket.resize(n);
                for (auto &ex : bucket) {
                    if (!readPod(in, ex.target) || ex.target <= 0 || ex.target >= fp.V) return false;
                    for (int &cue : ex.cues) {
                        if (!readPod(in, cue) || cue < 0 || cue >= fp.V) return false;
                    }
                }
            }
        }
        if (ver >= 5) {
            uint32_t count;
            if (!readPod(in, count) || count > Continuations::capacity * Continuations::slots)
                return false;
            for (uint32_t i = 0; i < count; ++i) {
                Continuations::Path p;
                if (!readPod(in, p.anchor) || p.anchor <= 0 || p.anchor >= fp.V ||
                    !readPod(in, p.previous) || p.previous < 0 || p.previous >= fp.V ||
                    !readPod(in, p.size) || p.size < 2 || p.size > Continuations::width ||
                    !readPod(in, p.hits) || p.hits < 2 ||
                    !readPod(in, p.ends) || p.ends > p.hits) return false;
                for (size_t j = 0; j < p.size; ++j)
                    if (!readPod(in, p.tail[j]) || p.tail[j] <= 0 || p.tail[j] >= fp.V)
                        return false;
                auto &b = st.tails.buckets[Continuations::index(p.anchor, p.previous)];
                if (b.size() >= Continuations::capacity) return false;
                b.push_back(p);
            }
        }
        if (ver >= 6) {
            uint32_t nL2Meta = 0;
            if (!readPod(in, nL2Meta) || nL2Meta != nActive) {
                return false;
            }
            st.l2.phraseCounts.clear();
            for (uint32_t i = 0; i < nL2Meta; ++i) {
                if (!readPod(in, st.l2.hits[i]) ||
                    !readPod(in, st.l2.distinctDays[i]) ||
                    !readPod(in, st.l2.lastDay[i])) {
                    return false;
                }
                if (st.l2.hits[i] == 0) st.l2.hits[i] = 1;
                if (st.l2.distinctDays[i] == 0) st.l2.distinctDays[i] = 1;
                st.l2.adjustPhraseCount(st.l2.text[i],
                                        static_cast<int>(st.l2.hits[i]));
            }
            if (!readPod(in, st.l3a.lastDecaySec)) {
                return false;
            }
            uint32_t nDays = 0;
            if (!readPod(in, nDays) || nDays > 65536) {
                return false;
            }
            for (uint32_t i = 0; i < nDays; ++i) {
                int wid = 0;
                L3aState::WordStability ws{};
                if (!readPod(in, wid) || !readPod(in, ws.distinctDays) ||
                    !readPod(in, ws.lastDay)) {
                    return false;
                }
                if (ws.distinctDays == 0) ws.distinctDays = 1;
                st.l3a.wordDays[wid] = ws;
            }
        } else {
            st.l3a.lastDecaySec = st.lastTouch;
        }
        st.l3a.enforceWordStatsCap();
        if (!loaded.emplace(std::move(key), std::move(st)).second) return false;
    }

    while (loaded.size() > kMaxScopes) {
        const size_t before = loaded.size();
        Impl::evictWeakestScope(loaded);
        if (loaded.size() == before) {
            break;
        }
    }

    endSession();
    d_->blockedWords = std::move(blocked);
    d_->blockedWordsOrder = std::move(blockedOrder);
    d_->scopes = std::move(loaded);
    d_->loadedFp = fp;
    d_->reconciledWithModel = false;
    if (d_->ready.load(std::memory_order_acquire) && d_->model) {
        d_->reconcileWithModel(*d_->model);
    }
    d_->kv.reset();
    return true;
}

PinyinLivingModel::Stats PinyinLivingModel::stats() const {
    Stats s;
    s.ready = d_->ready.load(std::memory_order_acquire);
    s.loading = d_->loading.load(std::memory_order_acquire);
    s.scopes = d_->scopes.size();
    for (const auto &[_, st] : d_->scopes) {
        s.episodes += st.l2.activeCount();
        s.updates += static_cast<size_t>(std::max(0, st.l3a.updates));
        for (const auto *map : {&st.tails.buckets, &st.tails.undo})
            for (const auto &[_, b] : *map) s.bytes += 64 + b.capacity() * sizeof(Continuations::Path);
        s.bytes += st.lexicon.words.size() * 320 + st.intent.byLast.size() * 64;
        for (const auto &[_, b] : st.intent.byLast) s.bytes += b.capacity() * sizeof(IntentMemory::Example);
        s.bytes += st.style.counts.size() * 32 + st.style.edits.capacity() * sizeof(ExpressionStyle::Edit)
                   + st.style.undo.capacity() * sizeof(st.style.undo.front())
                   + st.style.oldEdits.capacity() * sizeof(ExpressionStyle::Edit);
        s.bytes += st.l1.approxBytes() + st.l2.approxBytes() + st.l3a.approxBytes();
    }
    return s;
}

} // namespace libime
