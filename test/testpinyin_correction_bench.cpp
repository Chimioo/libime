/*
 * SPDX-FileCopyrightText: 2026 Fcitx5 for Android Contributors
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <fcitx-utils/log.h>
#include "libime/core/userlanguagemodel.h"
#include "libime/pinyin/pinyincontext.h"
#include "libime/pinyin/pinyincorrectionprofile.h"
#include "libime/pinyin/pinyindecoder.h"
#include "libime/pinyin/pinyindictionary.h"
#include "libime/pinyin/pinyinime.h"
#include "libime/pinyin/pinyintap.h"
#include "libime/pinyin/shuangpinprofile.h"
#include "testdir.h"

using namespace libime;

namespace {

PinyinTapHint makeTapAt(char pressed, float dxFromPressed = 0.0F,
                        float dyFromPressed = 0.0F, float dtMs = 175.0F,
                        bool overlap = false, float dwellMs = 85.0F,
                        float touchSize = 0.07F, float moveDist = 0.06F) {
    PinyinTapHint h;
    h.dtMs = dtMs;
    h.overlapWithPrev = overlap;
    h.relDx = std::clamp(dxFromPressed, -1.0F, 1.0F);
    h.relDy = std::clamp(dyFromPressed, -1.0F, 1.0F);
    h.dwellMs = dwellMs;
    h.touchSize = touchSize;
    h.moveDist = moveDist;
    h.hasPhysical = true;

    auto p = canonicalQwertyPos(pressed);
    if (!p) {
        return h;
    }
    const float nx = p->x + dxFromPressed;
    const float ny = p->y + dyFromPressed;
    h.normX = nx;
    h.normY = ny;
    h.hasNormPos = true;

    // Populate top-4 spatial candidates matching KeyboardSpatialModel's prior
    // sigmaX = 0.42, sigmaY = 0.48.
    std::vector<std::pair<char, float>> all;
    all.reserve(26);
    float minMahal = 1e9F;
    for (char c = 'a'; c <= 'z'; ++c) {
        auto cp = canonicalQwertyPos(c);
        if (!cp) {
            continue;
        }
        const float ux = (nx - cp->x) / 0.42F;
        const float uy = (ny - cp->y) / 0.48F;
        const float mahal = 0.5F * (ux * ux + uy * uy);
        if (mahal < minMahal) {
            minMahal = mahal;
        }
        all.emplace_back(c, mahal);
    }
    std::partial_sort(
        all.begin(), all.begin() + 4, all.end(),
        [](const auto &a, const auto &b) { return a.second < b.second; });
    h.candidateCount = 4;
    for (size_t i = 0; i < 4; ++i) {
        h.candidates[i] = PinyinTapCandidate{
            all[i].first, std::clamp(all[i].second - minMahal, 0.0F, 10.0F)};
    }
    h.hasSpatial = true;
    return h;
}

// Compute a realistic borderline tap on `pressed` displaced toward `intended`
// (fraction `frac` of the vector from pressed center to intended center;
// frac = 0.46 places touch just inside `pressed` near the shared border).
PinyinTapHint makeBorderTap(char pressed, char intended, float frac = 0.46F,
                            float dtMs = 130.0F, bool overlap = false) {
    auto p1 = canonicalQwertyPos(pressed);
    auto p2 = canonicalQwertyPos(intended);
    if (!p1 || !p2) {
        return makeTapAt(pressed, 0.0F, 0.0F, dtMs, overlap);
    }
    return makeTapAt(pressed, (p2->x - p1->x) * frac, (p2->y - p1->y) * frac,
                     dtMs, overlap);
}

struct TapSpec {
    char ch;
    PinyinTapHint hint;
};

std::vector<TapSpec> makeCenteredSeq(std::string_view raw,
                                     float dtMs = 175.0F) {
    std::vector<TapSpec> seq;
    seq.reserve(raw.size());
    for (char c : raw) {
        seq.push_back({c, makeTapAt(c, 0.0F, 0.0F, dtMs, false)});
    }
    return seq;
}

std::vector<TapSpec> makeBorderSubSeq(std::string_view raw, size_t typoIdx,
                                      char intendedChar, float frac = 0.46F) {
    auto seq = makeCenteredSeq(raw, 145.0F);
    if (typoIdx < seq.size()) {
        seq[typoIdx].hint =
            makeBorderTap(raw[typoIdx], intendedChar, frac, 120.0F, false);
    }
    return seq;
}

std::vector<TapSpec> makeFastSwapSeq(std::string_view raw,
                                     std::vector<size_t> secondTapIndices) {
    auto seq = makeCenteredSeq(raw, 165.0F);
    for (size_t idx : secondTapIndices) {
        if (idx < seq.size()) {
            seq[idx].hint = makeTapAt(raw[idx], 0.0F, 0.0F, 48.0F, true);
        }
    }
    return seq;
}

std::vector<TapSpec> makeGrazeInsertSeq(std::string_view raw,
                                        std::vector<size_t> grazeIndices) {
    auto seq = makeCenteredSeq(raw, 165.0F);
    for (size_t idx : grazeIndices) {
        if (idx < seq.size()) {
            seq[idx].hint =
                makeTapAt(raw[idx], 0.36F, 0.0F, 45.0F, true, 18.0F, 0.21F, 0.50F);
        }
    }
    return seq;
}

struct ReplayResult {
    int rank = -1; // 0-based rank of target, -1 if not found
    int exactInTop5 = 0;
    int corrInTop3 = 0;
    int corrInTop5 = 0;
    int totalTop5 = 0;
    std::string top1;
    std::string top5Summary;
    std::vector<double> keyMs;
};

ReplayResult runReplay(PinyinIME &ime, const std::vector<TapSpec> &taps,
                       const std::vector<std::string> &acceptableTargets,
                       const std::vector<std::string> &contextWords = {},
                       bool useShuangpin = false, bool verbose = false) {
    PinyinContext ctx(&ime);
    ctx.setUseShuangpin(useShuangpin);
    if (!contextWords.empty()) {
        ctx.setContextWords(contextWords);
    }
    ReplayResult res;
    res.keyMs.reserve(taps.size());
    for (const auto &t : taps) {
        std::string s(1, t.ch);
        auto t0 = std::chrono::steady_clock::now();
        ctx.typeWithTapHint(s, t.hint);
        auto t1 = std::chrono::steady_clock::now();
        res.keyMs.push_back(
            std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    const auto &cands = ctx.candidates();
    if (!cands.empty()) {
        res.top1 = cands[0].toString();
    }
    const size_t topN = std::min<size_t>(5, cands.size());
    res.totalTop5 = static_cast<int>(topN);
    for (size_t i = 0; i < cands.size(); ++i) {
        const auto text = cands[i].toString();
        const bool isCorr = ctx.candidateIsCorrection(i);
        if (i < topN) {
            if (isCorr) {
                res.corrInTop5++;
                if (i < 3) {
                    res.corrInTop3++;
                }
            } else {
                res.exactInTop5++;
            }
            if (!res.top5Summary.empty()) {
                res.top5Summary += " | ";
            }
            res.top5Summary += text;
            if (isCorr) {
                res.top5Summary += "*";
            }
            if (verbose) {
                float cCost = 0.0F;
                for (const auto *n : cands[i].sentence()) {
                    cCost += n->as<PinyinLatticeNode>().corrCost();
                }
                char buf[96];
                std::snprintf(buf, sizeof(buf), "(%.2f,c=%.2f,n=%zu,%s)",
                              cands[i].score(), cCost,
                              cands[i].sentence().size(),
                              ctx.candidateFullPinyin(cands[i]).c_str());
                res.top5Summary += buf;
            }
        }
        if (res.rank < 0) {
            for (const auto &target : acceptableTargets) {
                if (text == target) {
                    res.rank = static_cast<int>(i);
                    if (verbose && i >= topN) {
                        float cCost = 0.0F;
                        for (const auto *n : cands[i].sentence()) {
                            cCost += n->as<PinyinLatticeNode>().corrCost();
                        }
                        char buf[128];
                        std::snprintf(
                            buf, sizeof(buf),
                            " [target@%zu:(%.2f,c=%.2f,n=%zu,%s)]", i,
                            cands[i].score(), cCost, cands[i].sentence().size(),
                            ctx.candidateFullPinyin(cands[i]).c_str());
                        res.top5Summary += buf;
                    }
                    break;
                }
            }
        }
    }
    if (verbose && res.rank < 0) {
        res.top5Summary += " ALL_LEN=" + std::to_string(cands.size()) + " [";
        for (size_t i = topN; i < cands.size(); ++i) {
            if (i > topN) res.top5Summary += ",";
            res.top5Summary += cands[i].toString() + "(" +
                               ctx.candidateFullPinyin(cands[i]) + ")";
        }
        res.top5Summary += "]";
    }
    return res;
}

struct GroupStats {
    std::string name;
    int total = 0;
    int top1 = 0;
    int top3 = 0;
    int recall = 0;
    int exactTop5Sum = 0;
    int totalTop5Sum = 0;
    int excessCorrTop3 = 0; // cases with >= 2 corrections in top 3
    std::vector<std::string> misses;
};

void printGroup(const GroupStats &g, bool showPurity = false) {
    auto pct = [](int num, int den) -> double {
        return den > 0 ? (100.0 * static_cast<double>(num) /
                          static_cast<double>(den))
                       : 0.0;
    };
    std::cout << std::left << std::setw(34) << g.name
              << " N=" << std::setw(2) << g.total
              << "  Top1=" << std::setw(2) << g.top1 << "/" << std::setw(2)
              << g.total << " (" << std::fixed << std::setprecision(1)
              << std::setw(5) << pct(g.top1, g.total) << "%)"
              << "  Top3=" << std::setw(2) << g.top3 << "/" << std::setw(2)
              << g.total << " (" << std::setw(5) << pct(g.top3, g.total) << "%)"
              << "  Recall=" << std::setw(2) << g.recall << "/" << std::setw(2)
              << g.total;
    if (showPurity) {
        std::cout << "  ExactTop5Purity=" << std::setw(5)
                  << pct(g.exactTop5Sum, g.totalTop5Sum) << "%"
                  << "  Top3>=2Corr=" << g.excessCorrTop3;
    }
    std::cout << "\n";
    for (const auto &m : g.misses) {
        std::cout << "    [MISS] " << m << "\n";
    }
}

} // namespace

int main(int argc, char **argv) {
    fcitx::Log::setLogRule("libime=0");
    const std::string lmPath =
        (argc > 1 && argv[1][0] != '\0') ? argv[1]
                                         : (LIBIME_BINARY_DIR "/zh_CN.lm");
    const std::string dictPath =
        (argc > 2 && argv[2][0] != '\0') ? argv[2]
                                         : (LIBIME_BINARY_DIR "/sc.dict");
    const bool verbose = (argc > 3 && std::string_view(argv[3]) == "--verbose");

    PinyinIME ime(std::make_unique<PinyinDictionary>(),
                  std::make_unique<UserLanguageModel>(lmPath.c_str()));
    ime.dict()->load(PinyinDictionary::SystemDict, dictPath.c_str(),
                     PinyinDictFormat::Binary);
    ime.setCorrectionProfile(std::make_shared<PinyinCorrectionProfile>(
        BuiltinPinyinCorrectionProfile::SmartQwerty));
    ime.setShuangpinProfile(std::make_shared<ShuangpinProfile>(
        ShuangpinBuiltinProfile::Xiaohe, ime.correctionProfile().get()));
    ime.setFuzzyFlags(PinyinFuzzyFlags{
        PinyinFuzzyFlag::VE_UE,
        PinyinFuzzyFlag::CommonTypo,
        PinyinFuzzyFlag::AdvancedTypo,
        PinyinFuzzyFlag::Inner,
        PinyinFuzzyFlag::InnerShort,
        PinyinFuzzyFlag::Correction,
        PinyinFuzzyFlag::SmartCorrection,
        PinyinFuzzyFlag::SmartCorrectionFar,
        PinyinFuzzyFlag::SmartCorrectionAmbiguous,
        PinyinFuzzyFlag::SmartCorrectionSwap,
        PinyinFuzzyFlag::SmartCorrectionInsert,
        PinyinFuzzyFlag::SmartCorrectionOmit,
        PinyinFuzzyFlag::SmartCorrectionOmitInitialAmbiguous,
    });
    ime.setNBest(2);
    ime.setScoreFilter(1.0F);
    ime.setWordCandidateLimit(15);
    ime.setAdaptiveCorrectionLearning(false);
    ime.setAdaptiveCandidateLearning(false);
    ime.setAdaptiveBackspaceLearning(false);

    std::vector<double> allKeyMs;

    auto evalCase = [&](GroupStats &g, std::string_view label,
                        const std::vector<TapSpec> &taps,
                        const std::vector<std::string> &targets,
                        const std::vector<std::string> &ctx = {},
                        bool sp = false, bool requireExactTop1 = false) {
        auto r = runReplay(ime, taps, targets, ctx, sp, verbose);
        allKeyMs.insert(allKeyMs.end(), r.keyMs.begin(), r.keyMs.end());
        g.total++;
        g.exactTop5Sum += r.exactInTop5;
        g.totalTop5Sum += r.totalTop5;
        if (r.corrInTop3 >= 2) {
            g.excessCorrTop3++;
        }
        if (r.rank == 0) {
            g.top1++;
        }
        if (r.rank >= 0 && r.rank < 3) {
            g.top3++;
        }
        if (r.rank >= 0) {
            g.recall++;
        }
        const bool bad = requireExactTop1
                             ? (r.rank != 0 || r.corrInTop3 >= 2)
                             : (r.rank != 0);
        if (bad) {
            std::string msg = std::string(label) + " -> want=" + targets[0] +
                              " rank=" + std::to_string(r.rank) +
                              " top5=[" + r.top5Summary + "]";
            g.misses.push_back(std::move(msg));
        }
    };

    // =========================================================================
    // Group 1: Centered Exact-Valid Inputs (Anti-False-Correction & Purity)
    // =========================================================================
    GroupStats g1{"1. Exact Centered (Protect/Purity)"};
    struct ExactCase {
        std::string raw;
        std::vector<std::string> targets;
        std::vector<std::string> ctx;
    };
    const std::vector<ExactCase> exactCases = {
        {"fou", {"否"}, {}},
        {"ni", {"你"}, {}},
        {"zhu", {"主", "住", "注", "祝"}, {}},
        {"ta", {"他", "她", "它"}, {}},
        {"jin", {"金", "进", "今", "近"}, {}},
        {"xian", {"先", "现", "线", "县"}, {}},
        {"huang", {"黄", "皇", "荒", "慌"}, {}},
        {"qie", {"且", "切"}, {}},
        {"dan", {"但", "单", "蛋", "淡"}, {}},
        {"zu", {"组", "足", "租", "族"}, {}},
        {"po", {"破", "婆", "迫", "坡"}, {}},
        {"ka", {"卡"}, {}},
        {"zhudao", {"主导"}, {}},
        {"fouding", {"否定"}, {}},
        {"zuzhi", {"组织"}, {}},
        {"zhushi", {"注释", "注视", "主食"}, {}},
        {"wenti", {"问题"}, {}},
        {"nihao", {"你好"}, {}},
        {"women", {"我们"}, {}},
        {"zhongguo", {"中国"}, {}},
        {"jintian", {"今天"}, {}},
        {"shenme", {"什么"}, {}},
        {"xianzai", {"现在"}, {}},
        {"xiexie", {"谢谢"}, {}},
        {"chengxu", {"程序"}, {}},
        {"jinan", {"济南"}, {}},
        {"huanjin", {"换金", "换进", "还进"}, {"以旧"}},
    };
    for (const auto &c : exactCases) {
        evalCase(g1, c.raw, makeCenteredSeq(c.raw), c.targets, c.ctx, false,
                 true);
    }

    // =========================================================================
    // Group 1b: Exact Natural Thumb Jitter (±0.22 key widths, still clearly inside key)
    // =========================================================================
    GroupStats g1b{"1b. Exact Natural Jitter (+-0.22)"};
    for (size_t ci = 0; ci < exactCases.size(); ++ci) {
        const auto &c = exactCases[ci];
        std::vector<TapSpec> taps;
        taps.reserve(c.raw.size());
        for (size_t k = 0; k < c.raw.size(); ++k) {
            const float signX = ((ci + k) % 2 == 0) ? 1.0F : -1.0F;
            const float signY = ((ci + k) % 3 == 0) ? 1.0F : -1.0F;
            taps.push_back(
                {c.raw[k], makeTapAt(c.raw[k], signX * 0.22F, signY * 0.16F,
                                     145.0F, false)});
        }
        evalCase(g1b, c.raw + "(jitter)", taps, c.targets, c.ctx, false, true);
    }

    // =========================================================================
    // Group 2: Valid-to-Valid Borderline Spatial Substitutions
    // =========================================================================
    GroupStats g2{"2. Border Sub (Valid -> Valid)"};
    struct BorderCase {
        std::string raw;
        size_t idx;
        char intended;
        std::vector<std::string> targets;
        std::vector<std::string> ctx;
    };
    const std::vector<BorderCase> borderCases = {
        {"zhudao", 2, 'i', {"知道"}, {}},
        {"zhushi", 2, 'i', {"知识"}, {}},
        {"bihao", 0, 'n', {"你好"}, {}},
        {"mihao", 0, 'n', {"你好"}, {}},
        {"yamen", 0, 't', {"他们"}, {}},
        {"shenne", 4, 'm', {"什么"}, {}},
        {"xiansai", 4, 'z', {"现在"}, {}},
        {"zhonghuo", 5, 'g', {"中国"}, {}},
        {"hongzuo", 0, 'g', {"工作"}, {}},
        {"pengtou", 4, 'y', {"朋友"}, {}},
        {"sajia", 0, 'd', {"大家"}, {}},
        {"wengua", 3, 'h', {"文化"}, {}},
        {"cihuan", 0, 'x', {"喜欢"}, {}},
        {"neiyou", 0, 'm', {"没有"}, {}},
        {"nihai", 4, 'o', {"你好"}, {}},
        {"shijue", 4, 'i', {"世界"}, {"这个"}},
        {"leyi", 0, 'k', {"可以"}, {"我们"}},
        {"wode", 2, 'f', {"我的"}, {}}, // sanity: exact valid wode shouldn't break
    };
    for (size_t i = 0; i + 1 < borderCases.size(); ++i) {
        const auto &c = borderCases[i];
        evalCase(g2, c.raw + "(" + c.raw[c.idx] + "->" + c.intended + ")",
                 makeBorderSubSeq(c.raw, c.idx, c.intended, 0.46F), c.targets,
                 c.ctx);
    }

    // =========================================================================
    // Group 3: Invalid-Spelling Substitutions (Close & Far/Non-Neighbor)
    // =========================================================================
    GroupStats g3{"3. Invalid Spelling Sub (Close/Far)"};
    evalCase(g3, "wosini(border)", makeBorderSubSeq("wosini", 2, 'a', 0.44F),
             {"我爱你"});
    evalCase(g3, "wosini(center)", makeCenteredSeq("wosini"), {"我爱你"});
    evalCase(g3, "qiamg(border)", makeBorderSubSeq("qiamg", 3, 'n', 0.44F),
             {"强", "抢", "墙", "枪"});
    evalCase(g3, "qiamg(center)", makeCenteredSeq("qiamg"),
             {"强", "抢", "墙", "枪"});
    evalCase(g3, "womwn(border)", makeBorderSubSeq("womwn", 3, 'e', 0.44F),
             {"我们"});
    evalCase(g3, "xirxie(border)", makeBorderSubSeq("xirxie", 2, 'e', 0.44F),
             {"谢谢"});
    evalCase(g3, "qo(border)", makeBorderSubSeq("qo", 0, 'w', 0.46F), {"我"});
    evalCase(g3, "zhovgguo(far)", makeCenteredSeq("zhovgguo"), {"中国"});
    evalCase(g3, "womvn(far)", makeCenteredSeq("womvn"), {"我们"});
    evalCase(g3, "shpnme(far)", makeCenteredSeq("shpnme"), {"什么"});
    evalCase(g3, "jinvian(far)", makeCenteredSeq("jinvian"), {"今天"});

    // =========================================================================
    // Group 4: Transpositions (Intra-Syllable, Cross-Boundary, Multi-Swap)
    // =========================================================================
    GroupStats g4{"4. Transpositions (Intra/Cross/Multi)"};
    evalCase(g4, "shiu", makeFastSwapSeq("shiu", {3}), {"水"});
    evalCase(g4, "zhonggou", makeFastSwapSeq("zhonggou", {7}), {"中国"});
    evalCase(g4, "wogou", makeFastSwapSeq("wogou", {4}), {"我国"});
    evalCase(g4, "nhiao", makeFastSwapSeq("nhiao", {2}), {"你好"});
    evalCase(g4, "wmoen", makeFastSwapSeq("wmoen", {2}), {"我们"});
    evalCase(g4, "shemne", makeFastSwapSeq("shemne", {4}), {"什么"});
    evalCase(g4, "nhiaozhonggou(2-swap)",
             makeFastSwapSeq("nhiaozhonggou", {2, 12}), {"你好中国"});
    evalCase(g4, "nhiaowmoen(2-cross)",
             makeFastSwapSeq("nhiaowmoen", {2, 7}), {"你好我们"});
    evalCase(g4, "wmoenshemne(2-cross)",
             makeFastSwapSeq("wmoenshemne", {2, 9}), {"我们什么"});

    // =========================================================================
    // Group 5: Bounce / Graze Insertions & Trailing-Initial Protection
    // =========================================================================
    GroupStats g5{"5. Bounce & Graze Insertions"};
    evalCase(g5, "nnihao", makeFastSwapSeq("nnihao", {1}), {"你好"});
    evalCase(g5, "niihao", makeFastSwapSeq("niihao", {2}), {"你好"});
    evalCase(g5, "nihaoi", makeGrazeInsertSeq("nihaoi", {5}), {"你好"});
    evalCase(g5, "niqhao", makeGrazeInsertSeq("niqhao", {2}), {"你好"});
    evalCase(g5, "zhoqngguo", makeGrazeInsertSeq("zhoqngguo", {3}), {"中国"});
    evalCase(g5, "shenvme", makeGrazeInsertSeq("shenvme", {4}), {"什么"});
    evalCase(g5, "qnihao", makeGrazeInsertSeq("qnihao", {0}), {"你好"});
    evalCase(g5, "nihaov", makeGrazeInsertSeq("nihaov", {5}), {"你好"});
    evalCase(g5, "woxmen", makeGrazeInsertSeq("woxmen", {2}), {"我们"});
    evalCase(g5, "zhongqvguo(2-ins)",
             makeGrazeInsertSeq("zhongqvguo", {5, 6}), {"中国"});
    evalCase(g5, "nizxhao(2-ins)", makeGrazeInsertSeq("nizxhao", {2, 3}),
             {"你好"});
    evalCase(g5, "niiihao(3-bounce)", makeFastSwapSeq("niiihao", {2, 3}),
             {"你好"});
    evalCase(g5, "niqhaowoxmen(2-sep)",
             makeGrazeInsertSeq("niqhaowoxmen", {2, 8}), {"你好我们"});
    evalCase(g5, "nihaoq(graze)", makeGrazeInsertSeq("nihaoq", {5}), {"你好"});
    // Anti-hijack check: intentional trailing initial "nihaoq" must NOT output "你好" at Top-1
    {
        auto r = runReplay(ime, makeCenteredSeq("nihaoq"), {"你好"});
        g5.total++;
        if (r.top1 != "你好") {
            g5.top1++;
            g5.top3++;
            g5.recall++;
        } else {
            g5.misses.push_back("nihaoq(intentional) falsely hijacked to 你好!");
        }
    }

    // =========================================================================
    // Group 6: Missing Key Omissions (incl. huanjin probe)
    // =========================================================================
    GroupStats g6{"6. Omissions & huanjin Probe"};
    evalCase(g6, "zhngguo", makeCenteredSeq("zhngguo"), {"中国"});
    evalCase(g6, "shnme", makeCenteredSeq("shnme"), {"什么"});
    evalCase(g6, "huanjin(ctx:保护自然)", makeCenteredSeq("huanjin"), {"环境"},
             {"保护", "自然"});
    evalCase(g6, "huanjin(ctx:国际)", makeCenteredSeq("huanjin"), {"黄金"},
             {"国际"});
    evalCase(g6, "wome", makeCenteredSeq("wome"), {"我们"});
    evalCase(g6, "jintia", makeCenteredSeq("jintia"), {"今天"});

    // =========================================================================
    // Group 7: Multi-Error Composed Sentences
    // =========================================================================
    GroupStats g7{"7. Multi-Error Sentences"};
    {
        auto taps = makeCenteredSeq("nhiaozhudao");
        taps[2].hint = makeTapAt('i', 0.0F, 0.0F, 48.0F, true);
        taps[7].hint = makeBorderTap('u', 'i', 0.46F, 120.0F, false);
        evalCase(g7, "nhiaozhudao(swap+sub)", taps, {"你好知道"});
    }
    {
        auto taps = makeCenteredSeq("niqhaoshijie");
        taps[2].hint = makeTapAt('q', 0.36F, 0.0F, 45.0F, true, 18.0F, 0.21F, 0.50F);
        evalCase(g7, "niqhaoshijie(ins+exact)", taps, {"你好世界"});
    }
    {
        auto taps = makeCenteredSeq("wmoenjintianquzhonggou");
        taps[2].hint = makeTapAt('o', 0.0F, 0.0F, 48.0F, true);
        taps[21].hint = makeTapAt('u', 0.0F, 0.0F, 48.0F, true);
        evalCase(g7, "wmoenjintianquzhonggou", taps, {"我们今天去中国"});
    }
    {
        auto taps = makeCenteredSeq("bihaozhonghuo");
        taps[0].hint = makeBorderTap('b', 'n', 0.46F, 120.0F, false);
        taps[10].hint = makeBorderTap('h', 'g', 0.46F, 120.0F, false);
        evalCase(g7, "bihaozhonghuo(2-border)", taps, {"你好中国"});
    }

    // =========================================================================
    // Group 8: Shuangpin (Xiaohe)
    // =========================================================================
    GroupStats g8{"8. Shuangpin (Xiaohe)"};
    evalCase(g8, "nihc(exact)", makeCenteredSeq("nihc"), {"你好"}, {}, true,
             true);
    evalCase(g8, "bkqilb(exact)", makeCenteredSeq("bkqilb"), {"冰淇淋"}, {},
             true, true);
    evalCase(g8, "nuhc(border u->i)", makeBorderSubSeq("nuhc", 1, 'i', 0.46F),
             {"你好"}, {}, true);
    evalCase(g8, "bkqiln(border n->b)",
             makeBorderSubSeq("bkqiln", 5, 'b', 0.46F), {"冰淇淋"}, {}, true);

    std::cout << "================ PINYIN CORRECTION BENCHMARK ================\n";
    printGroup(g1, true);
    printGroup(g1b, true);
    printGroup(g2);
    printGroup(g3);
    printGroup(g4);
    printGroup(g5);
    printGroup(g6);
    printGroup(g7);
    printGroup(g8, true);

    std::sort(allKeyMs.begin(), allKeyMs.end());
    double sumMs = 0.0;
    for (double v : allKeyMs) {
        sumMs += v;
    }
    const size_t nk = allKeyMs.size();
    const double avgMs = nk ? sumMs / static_cast<double>(nk) : 0.0;
    const double p50 = nk ? allKeyMs[nk / 2] : 0.0;
    const double p95 = nk ? allKeyMs[(nk * 95) / 100] : 0.0;
    const double p99 = nk ? allKeyMs[(nk * 99) / 100] : 0.0;
    const double mx = nk ? allKeyMs.back() : 0.0;
    std::cout << "-------------------------------------------------------------\n";
    std::cout << "Latency (" << nk << " keystrokes): avg=" << std::fixed
              << std::setprecision(3) << avgMs << "ms  P50=" << p50
              << "ms  P95=" << p95 << "ms  P99=" << p99 << "ms  Max=" << mx
              << "ms\n";
    std::cout << "=============================================================\n";
    return 0;
}
