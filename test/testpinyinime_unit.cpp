/*
 * SPDX-FileCopyrightText: 2017-2017 CSSlayer <wengxt@gmail.com>
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <iterator>
#include <memory>
#include <sstream>
#include <string>
#include <fcitx-utils/log.h>
#include "libime/core/historybigram.h"
#include "libime/core/lattice.h"
#include "libime/core/userlanguagemodel.h"
#include "libime/pinyin/pinyincontext.h"
#include "libime/pinyin/pinyincorrectionprofile.h"
#include "libime/pinyin/pinyindecoder.h"
#include "libime/pinyin/pinyindictionary.h"
#include "libime/pinyin/pinyinencoder.h"
#include "libime/pinyin/pinyinime.h"
#include "libime/pinyin/shuangpinprofile.h"
#include "testdir.h"

using namespace libime;

namespace {

size_t candidateIndex(PinyinContext &c, const std::string &candidate) {
    auto iter =
        std::ranges::find(c.candidates(), candidate, &SentenceResult::toString);
    FCITX_ASSERT(iter != c.candidates().end());
    return std::distance(c.candidates().begin(), iter);
}

void selectCandidate(PinyinContext &c, const std::string &candidate) {
    c.select(candidateIndex(c, candidate));
}

void testPinyin(PinyinIME &ime) {
    PinyinContext c(&ime);

    c.type("nihaozhongguo");
    FCITX_ASSERT(c.candidates().size() == c.candidateSet().size());
    FCITX_ASSERT(c.candidateSet().count("你好中国"));
    c.setCursor(5);
    FCITX_ASSERT(c.candidates().size() == c.candidateSet().size());
    FCITX_ASSERT(c.candidatesToCursor().size() ==
                 c.candidatesToCursorSet().size());
    FCITX_ASSERT(c.candidates().size() != c.candidatesToCursor().size())
        << c.candidatesToCursorSet();
    FCITX_ASSERT(!c.candidatesToCursorSet().count("你好中国"));
    FCITX_ASSERT(c.candidatesToCursorSet().count("你好"));
    c.setCursor(0);
    auto iter = std::ranges::find(c.candidates(), "你好中国",
                                  &SentenceResult::toString);
    FCITX_ASSERT(iter != c.candidates().end());
    FCITX_ASSERT(!ime.dict()->lookupWord(PinyinDictionary::UserDict,
                                         "ni'hao'zhong'guo", "你好中国"));
    c.select(std::distance(c.candidates().begin(), iter));
    c.learn();
    FCITX_ASSERT(ime.model()->history().containsBigram("你", "好"));
    FCITX_ASSERT(ime.model()->history().containsBigram("好", "中国"));
}

void testShuangpin(PinyinIME &ime) {
    PinyinContext c(&ime);

    c.setUseShuangpin(true);

    c.type("bkqilb");
    FCITX_ASSERT(c.candidates().size() == c.candidateSet().size());
    FCITX_ASSERT(c.candidateSet().count("冰淇淋"));
    c.clear();

    c.type("bkqiln");
    FCITX_ASSERT(c.candidates().size() == c.candidateSet().size());
    FCITX_ASSERT(!c.candidateSet().contains("冰淇淋"));
    c.clear();

    ime.setCorrectionProfile(std::make_shared<PinyinCorrectionProfile>(
        BuiltinPinyinCorrectionProfile::Qwerty));
    ime.setShuangpinProfile(std::make_shared<libime::ShuangpinProfile>(
        ShuangpinBuiltinProfile::Xiaohe, ime.correctionProfile().get()));
    ime.setFuzzyFlags({PinyinFuzzyFlag::Inner, PinyinFuzzyFlag::Correction});

    c.type("bkqiln");
    FCITX_ASSERT(c.candidates().size() == c.candidateSet().size());
    FCITX_ASSERT(c.candidateSet().contains("冰淇淋"));
    c.clear();
}

void testHistory(PinyinIME &ime) {
    PinyinContext c(&ime);
    c.type("kuai");
    FCITX_ASSERT(c.candidateSet().contains("会"));
    auto kuaiIndex = candidateIndex(c, "会");
    c.clear();
    c.type("hui");
    FCITX_ASSERT(c.candidateSet().contains("会"));
    selectCandidate(c, "会");
    FCITX_ASSERT(c.selected());
    c.learn();
    c.clear();
    c.type("kuai");
    auto kuaiIndexNew = candidateIndex(c, "会");
    FCITX_ASSERT(kuaiIndexNew == kuaiIndex);
}

void testSmartQwertyAndPersonalLearning(PinyinIME &ime) {
    ime.clearPersonalProfile();
    ime.setCorrectionProfile(std::make_shared<PinyinCorrectionProfile>(
        BuiltinPinyinCorrectionProfile::SmartQwerty));
    ime.setFuzzyFlags({
        PinyinFuzzyFlag::VE_UE,
        PinyinFuzzyFlag::CommonTypo,
        PinyinFuzzyFlag::AdvancedTypo,
        PinyinFuzzyFlag::Inner,
        PinyinFuzzyFlag::Correction,
        PinyinFuzzyFlag::SmartCorrection,
        PinyinFuzzyFlag::SmartCorrectionFar,
    });

    // Double-tap, ui->iu swap, and mobile row2 alignment.
    {
        PinyinContext c(&ime);
        c.type("niihao");
        FCITX_ASSERT(!c.candidates().empty());
        FCITX_ASSERT(c.candidates()[0].toString() == "你好");
    }
    {
        PinyinContext c(&ime);
        c.type("shiu");
        FCITX_ASSERT(!c.candidates().empty());
        FCITX_ASSERT(c.candidates()[0].toString() == "水");
    }
    // Single-syllable exact protection keeps "否" above "都".
    {
        PinyinContext c(&ime);
        c.type("fou");
        FCITX_ASSERT(!c.candidates().empty());
        FCITX_ASSERT(c.candidates()[0].toString() == "否");
    }

    // Personalized learning: selecting non-top-1 candidate promotes it on retry,
    // cancel() does not pollute, forget/clear/switches work cleanly.
    ime.setAdaptiveCorrectionLearning(true);
    ime.setAdaptiveCandidateLearning(true);
    {
        PinyinContext c(&ime);
        c.type("zhudao");
        FCITX_ASSERT(c.candidates().size() >= 2);
        const size_t zhiIdx = candidateIndex(c, "知道");
        FCITX_ASSERT(zhiIdx < c.candidates().size());
        c.select(zhiIdx);
        c.cancel(); // Must roll back pending observation cleanly.
        c.clear();
        FCITX_ASSERT(ime.personalProfile().opCount() == 0);
        FCITX_ASSERT(ime.personalProfile().candidatePrefCount() == 0);
    }
    {
        PinyinContext c(&ime);
        c.type("zhudao");
        const size_t zhiIdx = candidateIndex(c, "知道");
        c.select(zhiIdx);
        FCITX_ASSERT(c.selected());
        c.learn();
    }
    FCITX_ASSERT(ime.personalProfile().opCount() > 0);
    FCITX_ASSERT(ime.personalProfile().candidatePrefCount() > 0);
    {
        PinyinContext c(&ime);
        c.type("zhudao");
        FCITX_ASSERT(!c.candidates().empty());
        FCITX_ASSERT(c.candidates()[0].toString() == "知道");
    }
    // Roundtrip serialization + forget + toggle off.
    std::stringstream ss;
    ime.savePersonalProfile(ss);
    ime.clearPersonalProfile();
    FCITX_ASSERT(ime.personalProfile().candidatePrefCount() == 0);
    ss.seekg(0);
    ime.loadPersonalProfile(ss);
    FCITX_ASSERT(ime.personalProfile().candidatePrefCount() > 0);

    ime.setAdaptiveCandidateLearning(false);
    ime.setAdaptiveCorrectionLearning(false);
    {
        PinyinContext c(&ime);
        c.type("zhudao");
        FCITX_ASSERT(!c.candidates().empty());
        FCITX_ASSERT(c.candidates()[0].toString() == "主导");
    }
    ime.forgetPersonalWord("知道");
    ime.setAdaptiveCandidateLearning(true);
    ime.setAdaptiveCorrectionLearning(true);

    // Backspace similarity learning: low-similarity change of mind is ignored;
    // high-similarity typo correction before backspace is learned & obeys switch.
    ime.setAdaptiveBackspaceLearning(true);
    {
        PinyinContext c(&ime);
        c.type("pingguo");
        while (!c.empty()) {
            c.backspace();
        }
        c.type("xiangjiao");
        if (!c.candidates().empty()) {
            c.select(0);
            c.learn();
        }
    }
    FCITX_ASSERT(ime.personalProfile().backtrackCount() == 0);
}

void testCorrectionFeedback(const std::string &lmPath,
                            const std::string &dictPath) {
    using Feedback = PinyinCorrectionFeedback;
    PinyinPersonalProfile profile;
    const PinyinCorrectionOp op{PinyinCorrectionOpType::Sub, 'u', 'i'};
    const PinyinCorrectionOp unrelated{PinyinCorrectionOpType::Sub, 's', 'a'};
    const PinyinCorrectionOp repeated[] = {op, op};

    profile.recordCorrection(repeated, {}, Feedback::Selected);
    FCITX_ASSERT(profile.corrToleranceBias() == 0.0F);
    FCITX_ASSERT(std::abs(profile.scoreCorrectionOp(op) - 0.14F) < 1e-3F);
    FCITX_ASSERT(profile.scoreCorrectionOp(unrelated) == 0.0F);
    profile.recordCorrection({&op, 1}, {}, Feedback::Selected);
    FCITX_ASSERT(profile.corrToleranceBias() == 0.0F);
    profile.recordCorrection({&op, 1}, {}, Feedback::Selected);
    FCITX_ASSERT(profile.corrToleranceBias() > 0.0F);

    profile.recordCorrection({}, {&op, 1}, Feedback::Undone);
    profile.recordCorrection({}, {&op, 1}, Feedback::Rejected);
    FCITX_ASSERT(profile.corrToleranceBias() < 0.0F);
    FCITX_ASSERT(profile.scoreCorrectionOp(op) < 0.0F);

    std::stringstream saved;
    profile.save(saved);
    PinyinPersonalProfile restored;
    restored.load(saved);
    FCITX_ASSERT(std::abs(restored.corrToleranceBias() -
                          profile.corrToleranceBias()) < 1e-3F);
    FCITX_ASSERT(restored.scoreCorrectionOp(op) < 0.0F);

    std::stringstream legacy("LIBIME_PERSONAL_V7\nT\t10\nW\t0.4 1 1\n");
    restored.load(legacy);
    FCITX_ASSERT(std::abs(restored.corrToleranceBias() - 0.4F) < 1e-3F);

    std::stringstream stale("LIBIME_PERSONAL_V7\nT\t4000\nW\t0.4 1 1 5 1 1\n");
    restored.load(stale);
    FCITX_ASSERT(restored.corrToleranceBias() == 0.0F);

    PinyinIME ime(std::make_unique<PinyinDictionary>(),
                  std::make_unique<UserLanguageModel>(lmPath.c_str()));
    ime.dict()->load(PinyinDictionary::SystemDict, dictPath.c_str(),
                     PinyinDictFormat::Binary);
    ime.setCorrectionProfile(std::make_shared<PinyinCorrectionProfile>(
        BuiltinPinyinCorrectionProfile::SmartQwerty));
    ime.setFuzzyFlags({PinyinFuzzyFlag::SmartCorrection,
                       PinyinFuzzyFlag::SmartCorrectionAmbiguous});
    ime.setAdaptiveCorrectionLearning(true);
    const float defaultMargin = ime.exactCorrectionMargin();
    for (int i = 0; i < 3; ++i) {
        PinyinContext ctx(&ime);
        ctx.type("zhudao");
        const auto exact = candidateIndex(ctx, "主导");
        const auto corrected = candidateIndex(ctx, "知道");
        FCITX_ASSERT(exact < ctx.candidates().size());
        FCITX_ASSERT(corrected < ctx.candidates().size());
        PinyinContext::DisplayRerankSnapshot display;
        display.valid = true;
        display.displayedTopWord = "主导";
        display.displayedTopCandidateIdx = static_cast<int>(exact);
        display.displayToCandidateIdx = {static_cast<int>(exact),
                                         static_cast<int>(corrected)};
        ctx.setDisplayRerankSnapshot(std::move(display));
        ctx.select(corrected);
        ctx.learn();
        if (i < 2) {
            FCITX_ASSERT(ime.exactCorrectionMargin() == defaultMargin);
        }
    }
    FCITX_ASSERT(ime.exactCorrectionMargin() < defaultMargin);
    ime.setAdaptiveCorrectionLearning(false);
    FCITX_ASSERT(ime.exactCorrectionMargin() == defaultMargin);
}

void testOptimizationSuite(PinyinIME &ime) {
    ime.clearPersonalProfile();
    ime.setCorrectionProfile(std::make_shared<PinyinCorrectionProfile>(
        BuiltinPinyinCorrectionProfile::SmartQwerty));
    ime.setFuzzyFlags({
        PinyinFuzzyFlag::VE_UE,
        PinyinFuzzyFlag::CommonTypo,
        PinyinFuzzyFlag::AdvancedTypo,
        PinyinFuzzyFlag::Inner,
        PinyinFuzzyFlag::Correction,
        PinyinFuzzyFlag::SmartCorrection,
        PinyinFuzzyFlag::SmartCorrectionFar,
        PinyinFuzzyFlag::SmartCorrectionAmbiguous,
    });
    ime.setWordCandidateLimit(15);
    ime.setAdaptiveCorrectionLearning(true);
    ime.setAdaptiveCandidateLearning(true);
    ime.setAdaptiveBackspaceLearning(true);

    // 1. Typo correction regression checks.
    for (const auto &[input, expected] :
         std::vector<std::pair<std::string, std::string>>{
             {"niihao", "你好"},
             {"shiu", "水"},
             {"wosini", "我爱你"},
         }) {
        PinyinContext c(&ime);
        c.type(input);
        FCITX_ASSERT(!c.candidates().empty());
        FCITX_ASSERT(c.candidates()[0].toString() == expected)
            << input << " got " << c.candidates()[0].toString();
    }
    {
        PinyinContext c(&ime);
        c.type("qiamg");
        FCITX_ASSERT(!c.candidates().empty());
        const auto top = c.candidates()[0].toString();
        FCITX_ASSERT(top == "强" || top == "抢") << "qiamg got " << top;
    }

    // 2. Single-syllable exact candidates occupy front slots without neighbor flood.
    for (const std::string &syl : {"fou", "ni"}) {
        PinyinContext c(&ime);
        c.type(syl);
        FCITX_ASSERT(c.candidates().size() >= 3);
        size_t exactFrontCount = 0;
        for (size_t i = 0; i < std::min<size_t>(3, c.candidates().size()); ++i) {
            const auto &cand = c.candidates()[i];
            if (cand.sentence().size() == 1 &&
                !cand.sentence()[0]->as<PinyinLatticeNode>().isCorrection()) {
                exactFrontCount++;
            }
        }
        FCITX_ASSERT(exactFrontCount == 3)
            << syl << " exactFrontCount=" << exactFrontCount;
    }

    // 3. Multi-syllable exact protection & wordCandidateLimit slot budget.
    {
        PinyinContext c(&ime);
        c.type("zhudao");
        FCITX_ASSERT(!c.candidates().empty());
        FCITX_ASSERT(c.candidates()[0].toString() == "主导");
        size_t exactWordCount = 0;
        size_t corrWordCount = 0;
        for (const auto &cand : c.candidates()) {
            const bool isSingleSyl =
                cand.sentence().size() == 1 &&
                cand.sentence()[0]
                        ->as<PinyinLatticeNode>()
                        .encodedPinyin()
                        .size() == 2;
            if (isSingleSyl) {
                continue;
            }
            const bool isCorr = std::ranges::any_of(
                cand.sentence(), [](const LatticeNode *n) {
                    return n->as<PinyinLatticeNode>().isCorrection();
                });
            if (isCorr) {
                corrWordCount++;
            } else {
                exactWordCount++;
            }
        }
        FCITX_ASSERT(exactWordCount >= 4)
            << "exactWordCount=" << exactWordCount;
        FCITX_ASSERT(corrWordCount <= 5) << "corrWordCount=" << corrWordCount;
    }

    // 4. 'P' preference promotion & long-term Frecency durability after 800 ticks.
    ime.clearPersonalProfile();
    {
        for (int i = 0; i < 6; ++i) {
            PinyinContext c(&ime);
            c.type("zhudao");
            selectCandidate(c, "知道");
            c.learn();
        }
        // Simulate 800 unrelated commits.
        auto &prof = ime.personalProfile();
        for (int i = 0; i < 800; ++i) {
            prof.beginCommitTick();
            prof.recordCandidateSelection("ceshi", "ce'shi", "测试", "", "",
                                          false);
        }
        // Directly typing target pinyin 'zhidao' or 'zhudao' still recalls '知道' at Top-1.
        PinyinContext cTarget(&ime);
        cTarget.type("zhidao");
        FCITX_ASSERT(!cTarget.candidates().empty());
        FCITX_ASSERT(cTarget.candidates()[0].toString() == "知道")
            << "zhidao got " << cTarget.candidates()[0].toString();

        // Node-level 'P' preference propagates into multi-node sentence decoding.
        PinyinContext cLong(&ime);
        cLong.type("wozhidaole");
        FCITX_ASSERT(!cLong.candidates().empty());
        FCITX_ASSERT(cLong.candidates()[0].toString() == "我知道了")
            << "wozhidaole got " << cLong.candidates()[0].toString();
    }

    // 5. Partial-span selection does not falsely penalize full-span top candidate.
    ime.clearPersonalProfile();
    {
        PinyinContext c(&ime);
        c.type("nihaozhongguo");
        const auto fullTop = c.candidates()[0].toString();
        auto iter = std::ranges::find(c.candidates(), "你好",
                                      &SentenceResult::toString);
        FCITX_ASSERT(iter != c.candidates().end());
        c.select(std::distance(c.candidates().begin(), iter));
        selectCandidate(c, "中国");
        c.learn();
        // Full sentence should not have been penalized as skippedTopWord.
        FCITX_ASSERT(ime.personalProfile().rawPreferenceHits(
                         "nihaozhongguo", fullTop) == 0.0F);
    }

    // 6. Candidate preference ('P') & forgetWord/clear cleanup.
    ime.clearPersonalProfile();
    {
        for (int i = 0; i < 4; ++i) {
            PinyinContext c(&ime);
            c.setContextWords({"苹果"});
            c.type("shouji");
            if (c.candidateSet().contains("手机")) {
                selectCandidate(c, "手机");
                c.learn();
            }
        }
        FCITX_ASSERT(ime.personalProfile().candidatePrefCount() > 0);
        ime.forgetPersonalWord("手机");
        FCITX_ASSERT(ime.personalProfile().pinyinPreferenceHits("shou'ji", "手机") == 0.0F);
    }

    // 7. V1/V2 backward compatibility and roundtrip in the current format.
    {
        const std::string v1Data =
            "LIBIME_PERSONAL_V1\n"
            "T\t50\n"
            "P\tzhu'dao\t主导\t2.0\t45\n";
        std::istringstream v1In(v1Data);
        ime.loadPersonalProfile(v1In);
        FCITX_ASSERT(ime.personalProfile().candidatePrefCount() == 1);

        const std::string v2Data =
            "LIBIME_PERSONAL_V2\n"
            "T\t100\n"
            "P\tzhu'dao\t主导\t3.5\t95\n"
            "R\tzhudao\t主导\t2.5\t95\n";
        std::istringstream v2In(v2Data);
        ime.loadPersonalProfile(v2In);
        FCITX_ASSERT(ime.personalProfile().candidatePrefCount() == 2);
        FCITX_ASSERT(ime.personalProfile().pinyinPreferenceHits("zhu'dao", "主导") >
                     1.0F);

        std::stringstream saved;
        ime.savePersonalProfile(saved);
        FCITX_ASSERT(saved.str().starts_with("LIBIME_PERSONAL_V8\n"));
        ime.clearPersonalProfile();
        saved.seekg(0);
        ime.loadPersonalProfile(saved);
        FCITX_ASSERT(ime.personalProfile().candidatePrefCount() == 2);
    }

    // 8. UserDict OOV word survives > 200 unrelated learns (512 hot pool + 0.36 historyWeight).
    ime.clearPersonalProfile();
    ime.model()->setHistoryWeight(0.36F);
    ime.dict()->addWord(PinyinDictionary::UserDict, "zhu'dao", "祝道");
    {
        PinyinContext c(&ime);
        c.type("zhudao");
        if (c.candidateSet().contains("祝道")) {
            selectCandidate(c, "祝道");
            c.learn();
        }
    }
    for (int i = 0; i < 200; ++i) {
        auto code = PinyinEncoder::encodeFullPinyin("ce'shi");
        std::vector<HistoryBigram::WordWithCode> sent;
        sent.emplace_back("测试", std::string(code.begin(), code.end()));
        ime.model()->history().addWithContext({}, sent);
    }
    {
        PinyinContext c(&ime);
        c.type("zhudao");
        FCITX_ASSERT(c.candidateSet().contains("祝道"));
    }
}

void testSmartLatticeAndSpatialSuite(const std::string &lmPath,
                                     const std::string &dictPath) {
    using namespace libime;
    PinyinIME ime(
        std::make_unique<PinyinDictionary>(),
        std::make_unique<UserLanguageModel>(lmPath.c_str()));
    ime.dict()->load(PinyinDictionary::SystemDict,
                     dictPath.c_str(),
                     PinyinDictFormat::Binary);
    ime.setCorrectionProfile(std::make_shared<PinyinCorrectionProfile>(
        BuiltinPinyinCorrectionProfile::SmartQwerty));
    ime.setShuangpinProfile(std::make_shared<ShuangpinProfile>(
        ShuangpinBuiltinProfile::Xiaohe, ime.correctionProfile().get()));
    ime.setFuzzyFlags(PinyinFuzzyFlags{
        PinyinFuzzyFlag::Inner,
        PinyinFuzzyFlag::InnerShort,
        PinyinFuzzyFlag::SmartCorrection,
        PinyinFuzzyFlag::SmartCorrectionFar,
        PinyinFuzzyFlag::SmartCorrectionAmbiguous,
        PinyinFuzzyFlag::SmartCorrectionSwap,
        PinyinFuzzyFlag::SmartCorrectionInsert,
        PinyinFuzzyFlag::SmartCorrectionOmit,
        PinyinFuzzyFlag::SmartCorrectionOmitInitialAmbiguous,
    });
    ime.setScoreFilter(1.0F);

    auto topKContains = [](const PinyinContext &ctx, std::string_view target,
                           size_t k) {
        const auto &cands = ctx.candidates();
        for (size_t i = 0; i < std::min(k, cands.size()); ++i) {
            if (cands[i].toString() == target) {
                return true;
            }
        }
        return false;
    };

    // 1. Intra-syllable and cross-boundary adjacent transposition (Swap).
    {
        PinyinContext ctx(&ime);
        ctx.type("zhonggou");
        FCITX_ASSERT(!ctx.candidates().empty());
        FCITX_ASSERT(ctx.candidates().front().toString() == "中国");

        ctx.clear();
        ctx.type("wogou");
        FCITX_ASSERT(topKContains(ctx, "我国", 6));

        ctx.clear();
        ctx.type("nhiao");
        FCITX_ASSERT(!ctx.candidates().empty());
        FCITX_ASSERT(ctx.candidates().front().toString() == "你好");

        ctx.clear();
        ctx.type("wmoen");
        FCITX_ASSERT(!ctx.candidates().empty());
        FCITX_ASSERT(ctx.candidates().front().toString() == "我们");

        ctx.clear();
        ctx.type("shemne");
        FCITX_ASSERT(topKContains(ctx, "什么", 3));
    }

    // 2. Key bounce Double & adjacent graze Insert.
    {
        PinyinContext ctx(&ime);
        ctx.type("nnihao");
        FCITX_ASSERT(topKContains(ctx, "你好", 2));

        ctx.clear();
        ctx.type("niihao");
        FCITX_ASSERT(topKContains(ctx, "你好", 2));

        ctx.clear();
        ctx.type("nihaoi");
        FCITX_ASSERT(topKContains(ctx, "你好", 3));
    }

    // 3. Controlled omission & anti-false-correction exact protection.
    {
        PinyinContext ctx(&ime);
        ctx.type("zhngguo");
        FCITX_ASSERT(topKContains(ctx, "中国", 3));

        ctx.clear();
        ctx.type("shnme");
        FCITX_ASSERT(topKContains(ctx, "什么", 3));

        const std::pair<const char *, const char *> exactCases[] = {
            {"nihao", "你好"},   {"women", "我们"},   {"zhongguo", "中国"},
            {"shenme", "什么"},  {"jintian", "今天"}, {"xianzai", "现在"},
            {"xiexie", "谢谢"},
        };
        for (const auto &[py, expected] : exactCases) {
            ctx.clear();
            ctx.type(py);
            FCITX_ASSERT(!ctx.candidates().empty());
            FCITX_ASSERT(ctx.candidates().front().toString() == expected);
        }
    }

    // Isolate the omission path from system dictionary frequency and
    // fuzzy -n/-ng. A centered "jin" may extend a word, never a lone key.
    {
        PinyinIME probe(std::make_unique<PinyinDictionary>(),
                        std::make_unique<UserLanguageModel>(lmPath.c_str()));
        probe.setCorrectionProfile(std::make_shared<PinyinCorrectionProfile>(
            BuiltinPinyinCorrectionProfile::SmartQwerty));
        probe.setFuzzyFlags(PinyinFuzzyFlags{
            PinyinFuzzyFlag::SmartCorrectionOmit,
            PinyinFuzzyFlag::SmartCorrectionAmbiguous,
        });
        probe.dict()->addWord(PinyinDictionary::UserDict, "huan'jing", "环境");
        probe.dict()->addWord(PinyinDictionary::UserDict, "jing", "景");
        probe.dict()->addWord(PinyinDictionary::UserDict, "jin", "金");
        auto centered = [&](std::string_view raw, const std::string &word) {
            PinyinContext ctx(&probe);
            for (char ch : raw) {
                PinyinTapHint hint;
                hint.hasSpatial = true;
                hint.dtMs = 180.0F;
                hint.candidates[0] = {ch, 0.0F};
                hint.candidateCount = 1;
                ctx.typeWithTapHint(std::string_view(&ch, 1), hint);
            }
            return ctx.candidateSet().contains(word);
        };
        FCITX_ASSERT(centered("huanjing", "环境"));
        FCITX_ASSERT(centered("huanjin", "环境"));
        FCITX_ASSERT(centered("jin", "金"));
        FCITX_ASSERT(!centered("jin", "景"));
        probe.setFuzzyFlags(PinyinFuzzyFlags{});
        FCITX_ASSERT(!centered("huanjin", "环境"));
    }

    // 4. Continuous spatial tap distribution + multi-touch overlap timing.
    {
        PinyinContext borderCtx(&ime);
        PinyinTapHint qBorderW;
        qBorderW.hasSpatial = true;
        qBorderW.candidates = {{{'q', 0.14F}, {'w', 0.24F}}};
        qBorderW.candidateCount = 2;
        PinyinTapHint oCenter;
        oCenter.hasSpatial = true;
        oCenter.candidates = {{{'o', 0.02F}, {'i', 1.80F}}};
        oCenter.candidateCount = 2;
        borderCtx.typeWithTapHint("q", qBorderW);
        borderCtx.typeWithTapHint("o", oCenter);
        FCITX_ASSERT(topKContains(borderCtx, "我", 3));

        PinyinContext centerCtx(&ime);
        PinyinTapHint qDeadCenter;
        qDeadCenter.hasSpatial = true;
        qDeadCenter.candidates = {{{'q', 0.01F}}};
        qDeadCenter.candidateCount = 1;
        centerCtx.typeWithTapHint("q", qDeadCenter);
        centerCtx.typeWithTapHint("o", oCenter);
        // Border tap must score "我" significantly higher than dead-center.
        auto findScore = [](const PinyinContext &c, std::string_view word) {
            for (const auto &cand : c.candidates()) {
                if (cand.toString() == word) {
                    return cand.score();
                }
            }
            return -999.0F;
        };
        FCITX_ASSERT(findScore(borderCtx, "我") > findScore(centerCtx, "我") + 1.0F);

        PinyinContext overlapCtx(&ime);
        PinyinTapHint norm;
        norm.dtMs = 180.0F;
        PinyinTapHint fastOverlap;
        fastOverlap.dtMs = 42.0F;
        fastOverlap.overlapWithPrev = true;
        overlapCtx.typeWithTapHint("n", norm);
        overlapCtx.typeWithTapHint("h", norm);
        overlapCtx.typeWithTapHint("i", fastOverlap);
        overlapCtx.typeWithTapHint("a", norm);
        overlapCtx.typeWithTapHint("o", norm);
        FCITX_ASSERT(!overlapCtx.candidates().empty());
        FCITX_ASSERT(overlapCtx.candidates().front().toString() == "你好");
    }

    // 5. Shuangpin (Xiaohe) tiered smart correction & exact protection.
    {
        PinyinContext spCtx(&ime);
        spCtx.setUseShuangpin(true);
        // Xiaohe "nihc" -> "你好". Mistyping 'i' as neighbor 'u' ("nuhc")
        // should still surface "你好" via SmartCorrectionAmbiguous.
        spCtx.type("nuhc");
        FCITX_ASSERT(topKContains(spCtx, "你好", 3));

        // Spatial tap hint on Shuangpin key boosts intended "你好" over "不好".
        PinyinContext spSpatialCtx(&ime);
        spSpatialCtx.setUseShuangpin(true);
        PinyinTapHint uBorderI;
        uBorderI.hasSpatial = true;
        uBorderI.candidates = {{{'u', 0.18F}, {'i', 0.24F}}};
        uBorderI.candidateCount = 2;
        PinyinTapHint neutral;
        spSpatialCtx.typeWithTapHint("n", neutral);
        spSpatialCtx.typeWithTapHint("u", uBorderI);
        spSpatialCtx.typeWithTapHint("h", neutral);
        spSpatialCtx.typeWithTapHint("c", neutral);
        FCITX_ASSERT(topKContains(spSpatialCtx, "你好", 2));

        spCtx.clear();
        spCtx.type("nihc");
        FCITX_ASSERT(!spCtx.candidates().empty());
        FCITX_ASSERT(spCtx.candidates().front().toString() == "你好");
    }

    // 6. HistoryBigram::undoLatest + PinyinPersonalProfile::unlearnCommit
    //    (including cross-boundary swap selection & rollback).
    {
        PinyinContext ctx(&ime);
        ctx.type("nhiao");
        FCITX_ASSERT(!ctx.candidates().empty());
        FCITX_ASSERT(ctx.candidates().front().toString() == "你好");
        ctx.select(0);
        FCITX_ASSERT(ctx.selected());
        ctx.learn();
        const auto rec = ctx.lastLearnRecord();
        FCITX_ASSERT(rec.valid);
        FCITX_ASSERT(rec.wasCorrection);
        FCITX_ASSERT(!rec.correctionOps.empty());
        FCITX_ASSERT(ime.personalProfile().pinyinPreferenceHits(
                         "ni'hao", rec.committedWord) > 0.0F);
        FCITX_ASSERT(ctx.unlearnCommit(rec));
        FCITX_ASSERT(ime.personalProfile().pinyinPreferenceHits(
                         "ni'hao", rec.committedWord) == 0.0F);
        // Second undo must return false since latest commit already reverted.
        FCITX_ASSERT(!ime.model()->history().undoLatest(rec.sentence));
    }
}

void testClosedLoopSpatialAndLatencySuite(const std::string &lmPath,
                                          const std::string &dictPath) {
    using namespace libime;
    PinyinIME ime(std::make_unique<PinyinDictionary>(),
                  std::make_unique<UserLanguageModel>(lmPath.c_str()));
    ime.dict()->load(PinyinDictionary::SystemDict, dictPath.c_str(),
                     PinyinDictFormat::Binary);
    ime.setCorrectionProfile(std::make_shared<PinyinCorrectionProfile>(
        BuiltinPinyinCorrectionProfile::SmartQwerty));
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
    ime.setScoreFilter(1.0F);
    ime.setAdaptiveCorrectionLearning(true);
    ime.setAdaptiveCandidateLearning(true);
    ime.setAdaptiveBackspaceLearning(true);

    auto makeNormHint = [](char pressed, float dxFromPressed,
                           float dyFromPressed = 0.0F, float dtMs = 180.0F,
                           bool overlap = false) {
        PinyinTapHint h;
        h.dtMs = dtMs;
        h.overlapWithPrev = overlap;
        auto p = canonicalQwertyPos(pressed);
        if (p) {
            h.normX = p->x + dxFromPressed;
            h.normY = p->y + dyFromPressed;
            h.hasNormPos = true;
            h.hasSpatial = true;
            h.candidates[0] = {pressed, 0.0F};
            h.candidateCount = 1;
        }
        return h;
    };

    auto typeWordWithShiftedKey = [&](PinyinContext &ctx, std::string_view raw,
                                      size_t shiftedIdx, float dxFromPressed) {
        for (size_t i = 0; i < raw.size(); ++i) {
            char ch = raw[i];
            std::string s(1, ch);
            auto h = (i == shiftedIdx) ? makeNormHint(ch, dxFromPressed)
                                       : makeNormHint(ch, 0.0F);
            ctx.typeWithTapHint(s, h);
        }
    };

    auto findCandScore = [](const PinyinContext &ctx, std::string_view word) {
        for (const auto &c : ctx.candidates()) {
            if (c.toString() == word) {
                return c.score();
            }
        }
        return -999.0F;
    };

    // 1. Baseline score for unseen word "知识" when user aims for 'i' but hits
    //    right edge of 'u' (dx = +0.46 from 'u', i.e. -0.54 from 'i').
    float baselineScore = -999.0F;
    {
        PinyinContext ctx(&ime);
        typeWordWithShiftedKey(ctx, "zhushi", 2, 0.46F);
        baselineScore = findCandScore(ctx, "知识");
    }

    // 2. Closed-loop supervision: user types "zhudao" with the same shifted 'i'
    //    touch and commits "知道" 5 times. The per-key Gaussian for 'i' must
    //    adapt leftwards and generalize to UNSEEN words like "zhishi"!
    for (int iter = 0; iter < 5; ++iter) {
        PinyinContext ctx(&ime);
        typeWordWithShiftedKey(ctx, "zhudao", 2, 0.46F);
        selectCandidate(ctx, "知道");
        FCITX_ASSERT(ctx.selected());
        ctx.learn();
    }
    FCITX_ASSERT(ime.personalProfile().hasLearnedSpatialModel());
    FCITX_ASSERT(ime.personalProfile().learnedSpatialKeyCount() >= 5);
    const auto [meanIx, meanIy] = ime.personalProfile().keyGaussianMean('i');
    FCITX_ASSERT(meanIx < -0.22F) << "Expected negative meanIx, got " << meanIx;

    // 3. Persistence roundtrip preserves learned 2D Gaussians & online weights.
    std::stringstream saved;
    ime.savePersonalProfile(saved);
    const float biasBefore = ime.personalProfile().corrToleranceBias();
    ime.clearPersonalProfile();
    FCITX_ASSERT(!ime.personalProfile().hasLearnedSpatialModel());
    saved.seekg(0);
    ime.loadPersonalProfile(saved);
    FCITX_ASSERT(ime.personalProfile().hasLearnedSpatialModel());
    FCITX_ASSERT(std::abs(ime.personalProfile().keyGaussianMean('i').first -
                          meanIx) < 1e-3F);
    FCITX_ASSERT(std::abs(ime.personalProfile().corrToleranceBias() -
                          biasBefore) < 1e-3F);

    // 4. Generalization check: unseen word "zhushi" -> "知识" must now score
    //    meaningfully higher than unadapted baseline purely from learned 2D touch!
    {
        PinyinContext ctx(&ime);
        typeWordWithShiftedKey(ctx, "zhushi", 2, 0.46F);
        const float adaptedScore = findCandScore(ctx, "知识");
        FCITX_ASSERT(adaptedScore > baselineScore + 0.40F)
            << "adapted=" << adaptedScore << " baseline=" << baselineScore;
    }

    // 5. Online Passive-Aggressive tolerance adaptation: post-commit unlearn of
    //    a correction tightens corrToleranceBias.
    {
        const float beforeBias = ime.personalProfile().corrToleranceBias();
        PinyinContext ctx(&ime);
        ctx.type("nhiao");
        FCITX_ASSERT(!ctx.candidates().empty());
        ctx.select(0);
        ctx.learn();
        const auto rec = ctx.lastLearnRecord();
        FCITX_ASSERT(rec.valid && rec.wasCorrection);
        FCITX_ASSERT(ctx.unlearnCommit(rec));
        FCITX_ASSERT(ime.personalProfile().corrToleranceBias() < beforeBias);
    }

    // 6. Per-keystroke latency benchmark across clean, typo, and fast-overlap inputs.
    fcitx::Log::setLogRule("libime=0");
    const std::vector<std::string> benchInputs = {
        "nihaozhongguo",
        "jintiantianqizhenhao",
        "woxihuanxiedaima",
        "zhngguorenmin",
        "nhiaoshijie",
        "wmoenyibanshenme",
    };
    std::vector<double> keyLatencies;
    keyLatencies.reserve(100);
    double totalMs = 0.0;
    double maxKeyMs = 0.0;
    for (const auto &seq : benchInputs) {
        PinyinContext ctx(&ime);
        for (size_t i = 0; i < seq.size(); ++i) {
            std::string ch(1, seq[i]);
            auto hint = makeNormHint(seq[i], 0.04F, -0.02F,
                                     (i % 3 == 2) ? 75.0F : 165.0F,
                                     (i % 3 == 2));
            auto t0 = std::chrono::steady_clock::now();
            ctx.typeWithTapHint(ch, hint);
            auto t1 = std::chrono::steady_clock::now();
            const double ms =
                std::chrono::duration<double, std::milli>(t1 - t0).count();
            keyLatencies.push_back(ms);
            totalMs += ms;
            maxKeyMs = std::max(maxKeyMs, ms);
        }
        FCITX_ASSERT(!ctx.candidates().empty());
    }
    std::sort(keyLatencies.begin(), keyLatencies.end());
    const size_t totalKeys = keyLatencies.size();
    const double avgMs = totalKeys ? (totalMs / static_cast<double>(totalKeys))
                                   : 0.0;
    const double p50Ms = totalKeys ? keyLatencies[totalKeys / 2] : 0.0;
    const double p95Ms =
        totalKeys ? keyLatencies[(totalKeys * 95) / 100] : 0.0;
    std::cout << "[BENCH] SmartQwerty keys=" << totalKeys
              << " avg=" << avgMs << "ms p50=" << p50Ms
              << "ms p95=" << p95Ms << "ms max=" << maxKeyMs << "ms\n";
    fcitx::Log::setLogRule("libime=5");

    // 7. Unrelated extra-key deletion (1-key & 2-key), non-neighbor wildcard
    //    substitution, physical graze signal vs trailing abbreviation guard,
    //    and remapped preedit/commit span integrity.
    {
        auto topKHas = [](const PinyinContext &ctx, std::string_view target,
                          size_t k) {
            const auto &cands = ctx.candidates();
            for (size_t i = 0; i < std::min(k, cands.size()); ++i) {
                if (cands[i].toString() == target) {
                    return true;
                }
            }
            return false;
        };

        // 7a) Single unrelated stray insertion (interior, leading, impossible trailing)
        for (const auto &[raw, expected] :
             std::vector<std::pair<std::string, std::string>>{
                 {"niqhao", "你好"},
                 {"zhoqngguo", "中国"},
                 {"shenvme", "什么"},
                 {"qnihao", "你好"},
                 {"nihaov", "你好"},
                 {"woxmen", "我们"},
             }) {
            PinyinContext ctx(&ime);
            ctx.type(raw);
            FCITX_ASSERT(!ctx.candidates().empty());
            FCITX_ASSERT(ctx.candidates().front().toString() == expected)
                << raw << " got " << ctx.candidates().front().toString();
            // Verify preedit & full-span selection consume ALL raw chars cleanly.
            FCITX_ASSERT(ctx.preedit(PinyinPreeditMode::RawText) == raw)
                << "raw preedit mismatch: "
                << ctx.preedit(PinyinPreeditMode::RawText);
            ctx.select(0);
            FCITX_ASSERT(ctx.selected()) << raw << " did not consume full span";
            FCITX_ASSERT(ctx.selectedSentence() == expected);
        }

        // 7b) Contiguous 2-key accidental palm/brush deletion
        {
            PinyinContext ctx(&ime);
            ctx.type("zhongqvguo");
            FCITX_ASSERT(!ctx.candidates().empty());
            FCITX_ASSERT(ctx.candidates().front().toString() == "中国")
                << "zhongqvguo got " << ctx.candidates().front().toString();
            ctx.select(0);
            FCITX_ASSERT(ctx.selected());

            ctx.clear();
            ctx.type("nizxhao");
            FCITX_ASSERT(topKHas(ctx, "你好", 2))
                << "nizxhao top=" << ctx.candidates().front().toString();

            ctx.clear();
            ctx.type("niiihao");
            FCITX_ASSERT(topKHas(ctx, "你好", 2))
                << "niiihao top=" << ctx.candidates().front().toString();
        }

        // 7c) Anti-false-correction: intentional trailing consonant "nihaoq"
        //     keeps 3-char abbreviation ahead; brief physical edge brush rescues "你好".
        {
            PinyinContext intentionalCtx(&ime);
            const std::string seq = "nihaoq";
            for (char ch : seq) {
                auto h = makeNormHint(ch, 0.0F, 0.0F, 170.0F, false);
                h.dwellMs = 92.0F;
                h.hasPhysical = true;
                intentionalCtx.typeWithTapHint(std::string(1, ch), h);
            }
            FCITX_ASSERT(!intentionalCtx.candidates().empty());
            FCITX_ASSERT(intentionalCtx.candidates().front().toString() != "你好")
                << "Intentional trailing consonant should not hijack abbreviation";

            PinyinContext grazeCtx(&ime);
            for (size_t i = 0; i < seq.size(); ++i) {
                char ch = seq[i];
                auto h = makeNormHint(ch, (i == 5 ? 0.38F : 0.0F), 0.0F,
                                      (i == 5 ? 42.0F : 160.0F), (i == 5));
                h.dwellMs = (i == 5) ? 16.0F : 88.0F;
                h.touchSize = (i == 5) ? 0.20F : 0.06F;
                h.hasPhysical = true;
                grazeCtx.typeWithTapHint(std::string(1, ch), h);
            }
            FCITX_ASSERT(!grazeCtx.candidates().empty());
            FCITX_ASSERT(grazeCtx.candidates().front().toString() == "你好")
                << "Physical trailing edge brush got "
                << grazeCtx.candidates().front().toString();
        }

        // 7d) Non-neighbor single-key wildcard substitution
        for (const auto &[raw, expected] :
             std::vector<std::pair<std::string, std::string>>{
                 {"zhovgguo", "中国"},
                 {"womvn", "我们"},
                 {"shpnme", "什么"},
             }) {
            PinyinContext ctx(&ime);
            ctx.type(raw);
            FCITX_ASSERT(!ctx.candidates().empty());
            FCITX_ASSERT(ctx.candidates().front().toString() == expected)
                << raw << " got " << ctx.candidates().front().toString();
        }
        {
            PinyinContext ctx(&ime);
            ctx.type("jinvian");
            FCITX_ASSERT(topKHas(ctx, "今天", 3))
                << "jinvian top=" << ctx.candidates().front().toString();
        }
    }
}

void testScopedRanking(PinyinIME &ime) {
    auto &profile = ime.personalProfile();
    auto rank = [&](const std::string &app, bool select) {
        profile.setActiveApp(app);
        PinyinContext ctx(&ime);
        ctx.type("shijie");
        const auto index = candidateIndex(ctx, "视界");
        FCITX_ASSERT(index < ctx.candidates().size());
        if (select) {
            ctx.select(index);
            FCITX_ASSERT(ctx.selected());
            ctx.learn();
        }
        return index;
    };
    const auto initial = rank("app.first", true);
    FCITX_ASSERT(rank("app.first", false) < initial);
    FCITX_ASSERT(rank("app.second", false) == initial);
    FCITX_ASSERT(profile.clearAppProfile("app.first"));
    FCITX_ASSERT(rank("app.first", false) == initial);
    profile.setActiveApp("");
    profile.clear();
}

void testScopedHistory(PinyinIME &ime) {
    auto &profile = ime.personalProfile();
    auto &history = ime.model()->history();
    history.add({"共享", "记录"});
    profile.setActiveApp("app.first");
    FCITX_ASSERT(!history.containsBigram("共享", "记录"));
    history.add({"独立", "历史"});
    profile.setActiveApp("app.second");
    FCITX_ASSERT(!history.containsBigram("独立", "历史"));
    history.add({"另一", "记录"});
    std::stringstream data;
    ime.model()->save(data);
    history.clear();
    ime.model()->load(data);
    profile.setActiveApp("app.first");
    FCITX_ASSERT(history.containsBigram("独立", "历史"));
    FCITX_ASSERT(!history.containsBigram("另一", "记录"));
    FCITX_ASSERT(profile.mergeAppProfile("app.first", "app.second"));
    FCITX_ASSERT(history.containsBigram("独立", "历史"));
    FCITX_ASSERT(history.containsBigram("另一", "记录"));
    FCITX_ASSERT(profile.clearAppProfile("app.second"));
    FCITX_ASSERT(!history.containsBigram("独立", "历史"));
    profile.setAppIsolated("app.second", false);
    FCITX_ASSERT(history.containsBigram("共享", "记录"));
    history.clear();
    profile.setActiveApp("");
    profile.clear();
}

void testScopedPreferencesAndDecay() {
    PinyinPersonalProfile p;
    auto encoded = PinyinEncoder::encodeFullPinyinWithFlags(
        "ni'hao", PinyinFuzzyFlag::VE_UE);
    const std::string code(encoded.data(), encoded.size());
    auto check = [&](const PinyinPersonalProfile &profile, bool expected) {
        FCITX_ASSERT((profile.rawPreferenceHits("niho", "你好") > 0) == expected);
        FCITX_ASSERT((profile.pinyinPreferenceHits("ni'hao", "你好") > 0) == expected);
        FCITX_ASSERT((profile.scoreNodePinyinPrefEncoded(code, "你好") > 0) == expected);
        FCITX_ASSERT((profile.scoreCandidate("niho", "ni'hao", "你好") > 0) == expected);
        FCITX_ASSERT((profile.backtrackMatchStrength("NiHo", "你好") > 0) == expected);
    };
    p.setActiveApp("app.one");
    p.beginCommitTick();
    p.recordCandidateSelection("niho", "ni'hao", "你好", "", "", true);
    FCITX_ASSERT(p.recordBacktrackCorrection("niho", "nihao", "ni'hao", "你好", false));
    check(p, true);
    p.setAppIsolated("app.one", false);
    check(p, false);
    p.setAppIsolated("app.one", true);
    check(p, true);
    p.setActiveApp("app.two");
    check(p, false);
    p.setAppIsolated("app.two", false);
    check(p, false);
    p.recordEditorReplacement("实验", "食盐", "shi'yan");
    p.setActiveApp("app.one");
    FCITX_ASSERT(p.pinyinPreferenceHits("shi'yan", "食盐") == 0);
    check(p, true);
    std::stringstream data;
    p.save(data);
    PinyinPersonalProfile loaded;
    loaded.load(data);
    loaded.setActiveApp("app.two");
    check(loaded, false);
    FCITX_ASSERT(loaded.pinyinPreferenceHits("shi'yan", "食盐") > 0);
    loaded.setAppIsolated("app.two", true);
    FCITX_ASSERT(loaded.mergeAppProfile("app.one", "app.two"));
    check(loaded, true);
    FCITX_ASSERT(loaded.clearAppProfile("app.two"));
    check(loaded, false);
    loaded.setAppIsolated("app.two", false);
    FCITX_ASSERT(loaded.pinyinPreferenceHits("shi'yan", "食盐") > 0);
    // Applying negative feedback must not revive a stale preference.
    for (int i = 0; i < 60000; ++i) loaded.beginCommitTick();
    loaded.recordEditorReplacement("食盐", "实验", "shi'yan");
    FCITX_ASSERT(loaded.pinyinPreferenceHits("shi'yan", "食盐") == 0);
    FCITX_ASSERT(loaded.pinyinPreferenceHits("shi'yan", "实验") > 0);
}

void testProgressivePerAppPersonalization() {
    PinyinPersonalProfile profile;
    // 1. App tracking & implicit input role inference.
    profile.setActiveApp("org.zero.hardcode.alpha");
    profile.setActiveInputRole(InputRole::ShortMessage);
    for (int i = 0; i < 20; ++i) {
        profile.beginCommitTick();
        profile.recordCommitStats("org.zero.hardcode.alpha", "你好", 0);
    }
    FCITX_ASSERT(profile.inferredAppInputRole("org.zero.hardcode.alpha",
                                              InputRole::General) ==
                 InputRole::ShortMessage);

    // 2. Isolation toggle switches habit context to shared global ("*") while keeping resolved app id.
    profile.setAppIsolated("org.zero.hardcode.alpha", false);
    FCITX_ASSERT(!profile.isolateTransitions());
    FCITX_ASSERT(profile.habitContext().app == "*");
    profile.setAppIsolated("org.zero.hardcode.alpha", true);
    FCITX_ASSERT(profile.isolateTransitions());
    FCITX_ASSERT(profile.resolvedActiveApp() == "org.zero.hardcode.alpha");
    FCITX_ASSERT(profile.habitContext().app == "org.zero.hardcode.alpha");

    // 3. Merge app beta into alpha redirects active app transparently.
    profile.setActiveApp("org.zero.hardcode.beta");
    FCITX_ASSERT(
        profile.mergeAppProfile("org.zero.hardcode.beta",
                                "org.zero.hardcode.alpha"));
    FCITX_ASSERT(profile.resolvedActiveApp() == "org.zero.hardcode.alpha");

    // 4. V8 persistence roundtrip preserves per-app profiles and merges.
    std::stringstream ss;
    profile.save(ss);
    PinyinPersonalProfile reloaded;
    reloaded.load(ss);
    reloaded.setActiveApp("org.zero.hardcode.beta");
    FCITX_ASSERT(reloaded.resolvedActiveApp() == "org.zero.hardcode.alpha");
    const auto dash = reloaded.exportDashboardJson();
    FCITX_ASSERT(dash.find("\"appProfiles\"") != std::string::npos);
    FCITX_ASSERT(dash.find("org.zero.hardcode.alpha") != std::string::npos);
}

void testLearningArchitectureV2() {
    PinyinPersonalProfile profile;

    // 1. Full 2x2 covariance learning captures tilted thumb ellipse & single-pass O(26) deltas.
    {
        auto pos = canonicalQwertyPos('f');
        FCITX_ASSERT(pos.has_value());
        for (int i = 0; i < 30; ++i) {
            const float delta = (i % 2 == 0) ? 0.25F : -0.25F;
            PinyinTapHint h;
            h.hasNormPos = true;
            h.normX = pos->x + delta;
            h.normY = pos->y + delta; // positive x-y diagonal tilt
            h.hasPhysical = true;
            h.dwellMs = 82.0F;
            h.touchSize = 0.08F;
            h.moveDist = 0.12F;
            std::array<PinyinTapHint, 1> hints = {h};
            FCITX_ASSERT(profile.recordTouchCommit("f", "f", hints));
        }
        auto [vx, vy, cov] = profile.keyGaussianCov('f');
        FCITX_ASSERT(cov > 0.015F) << "Expected positive diagonal covXY, got " << cov;
        FCITX_ASSERT(vx > 0.0F && vy > 0.0F);

        // Along-tilt point should have lower Mahalanobis delta than orthogonal point at equal radius.
        PinyinTapHint along, ortho;
        along.hasNormPos = true;
        along.normX = pos->x + 0.35F;
        along.normY = pos->y + 0.35F;
        ortho.hasNormPos = true;
        ortho.normX = pos->x + 0.35F;
        ortho.normY = pos->y - 0.35F;
        std::array<float, 26> dAlong{}, dOrtho{};
        FCITX_ASSERT(profile.personalizedSpatialDeltas(along, dAlong));
        FCITX_ASSERT(profile.personalizedSpatialDeltas(ortho, dOrtho));
        FCITX_ASSERT(dAlong['f' - 'a'] <= dOrtho['f' - 'a'] + 1e-4F);
    }

    // 2. Device-calibrated graze Z-score detects brief high-size brush on calibrated device.
    {
        PinyinTapHint graze;
        graze.hasPhysical = true;
        graze.dwellMs = 20.0F;
        graze.touchSize = 0.24F;
        graze.moveDist = 0.65F;
        graze.overlapWithPrev = true;
        graze.dtMs = 50.0F;
        const float gs = profile.calibratedGrazeScore(graze, 'q');
        FCITX_ASSERT(gs >= 0.60F) << "Expected strong calibrated graze score, got " << gs;
    }

    // 3. Abbreviated pinyin (简拼 "nh" -> "ni'hao") and Shuangpin touch learning.
    {
        auto pN = canonicalQwertyPos('n');
        auto pH = canonicalQwertyPos('h');
        PinyinTapHint hN, hH;
        hN.hasNormPos = true;
        hN.normX = pN->x + 0.18F;
        hN.normY = pN->y;
        hH.hasNormPos = true;
        hH.normX = pH->x - 0.12F;
        hH.normY = pH->y;
        std::array<PinyinTapHint, 2> hints = {hN, hH};
        FCITX_ASSERT(profile.recordTouchCommit("nh", "ni'hao", hints, false));
        FCITX_ASSERT(profile.recordTouchCommit("nh", "ni'hao", hints, true));
    }

    // 4. L0 Zero-Shot Ephemeral Entity priming (in-memory only, never persisted).
    {
        profile.primeEphemeralEntity("林徽因", 1.50F, 240);
        FCITX_ASSERT(profile.ephemeralEntityCount() == 1);
        FCITX_ASSERT(profile.scoreEphemeralEntity("林徽因") > 1.0F);

        std::stringstream ss;
        profile.save(ss);
        PinyinPersonalProfile reloaded;
        reloaded.load(ss);
        // L0 ephemeral entities are intentionally NOT persisted to disk.
        FCITX_ASSERT(reloaded.ephemeralEntityCount() == 0);
        auto [rvx, rvy, rcov] = reloaded.keyGaussianCov('f');
        FCITX_ASSERT(rcov > 0.015F);
        const auto dash = reloaded.exportDashboardJson();
        FCITX_ASSERT(dash.find("\"ephemeralEntities\"") != std::string::npos);
    }
}

void testPreeditRawPreservationAndSingleSyllableIntegrity(
    const std::string &lmPath, const std::string &dictPath) {
    using namespace libime;
    PinyinIME ime(std::make_unique<PinyinDictionary>(),
                  std::make_unique<UserLanguageModel>(lmPath.c_str()));
    ime.dict()->load(PinyinDictionary::SystemDict, dictPath.c_str(),
                     PinyinDictFormat::Binary);
    ime.setCorrectionProfile(std::make_shared<PinyinCorrectionProfile>(
        BuiltinPinyinCorrectionProfile::SmartQwerty));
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
    ime.setScoreFilter(1.0F);

    auto stripSpaces = [](std::string_view s) {
        std::string out;
        out.reserve(s.size());
        for (char ch : s) {
            if (ch != ' ') {
                out.push_back(ch);
            }
        }
        return out;
    };

    // 1. Preedit must NEVER alter or delete original typed raw pinyin in
    //    either RawText or Pinyin preedit mode across Tier A/B/C corrections.
    for (const auto &[raw, expectedWord] :
         std::vector<std::pair<std::string, std::string>>{
             {"niqhao", "你好"},
             {"nihaov", "你好"},
             {"woxmen", "我们"},
             {"qnihao", "你好"},
             {"nhiao", "你好"},
             {"womvn", "我们"},
         }) {
        PinyinContext ctx(&ime);
        ctx.type(raw);
        FCITX_ASSERT(!ctx.candidates().empty());
        FCITX_ASSERT(ctx.candidates().front().toString() == expectedWord)
            << raw << " got " << ctx.candidates().front().toString();
        const auto rawPreedit = ctx.preedit(PinyinPreeditMode::RawText);
        const auto pyPreedit = ctx.preedit(PinyinPreeditMode::Pinyin);
        FCITX_ASSERT(stripSpaces(rawPreedit) == raw)
            << raw << " RawText preedit modified to: " << rawPreedit;
        FCITX_ASSERT(stripSpaces(pyPreedit) == raw)
            << raw << " Pinyin preedit modified to: " << pyPreedit;
        // Cursor placement mid-string must remain accurate on remapped aux.
        ctx.setCursor(2);
        const auto [pText, pCur] =
            ctx.preeditWithCursor(PinyinPreeditMode::Pinyin);
        FCITX_ASSERT(stripSpaces(pText) == raw);
        FCITX_ASSERT(pCur <= pText.size() && pCur >= 2)
            << raw << " bad cursor=" << pCur << " text=" << pText;
    }

    // 2. Single-character pinyin must not be forcibly split into 2 characters
    //    (covers Inner/InnerShort bare 'n', Inner vowel splits, spatial border
    //    taps, and fast-typing overlap).
    for (const std::string &syl :
         {"jin", "yin", "ren", "hen", "gen", "dan", "hun", "yun", "xian",
          "qie", "jie", "yue", "jue", "yuan", "tuan", "kuai", "tian", "lian",
          "huang", "guang", "xiang", "liang"}) {
        PinyinContext ctx(&ime);
        ctx.type(syl);
        FCITX_ASSERT(!ctx.candidates().empty()) << syl;
        const auto &top = ctx.candidates().front();
        FCITX_ASSERT(top.sentence().size() == 1 &&
                     top.sentence()
                             .front()
                             ->as<PinyinLatticeNode>()
                             .encodedPinyin()
                             .size() == 2)
            << "Single syllable '" << syl
            << "' was split into multi-char top-1: " << top.toString();
        FCITX_ASSERT(ctx.preedit(PinyinPreeditMode::RawText) == syl)
            << "Single syllable preedit split: "
            << ctx.preedit(PinyinPreeditMode::RawText);
    }

    // 2b. Fast overlap typing on valid single syllable ("xian", "lian", "chuan")
    //     must NOT trigger Tier A swap into 2-char words ("吸纳", "李娜", "出纳").
    for (const std::string &syl : {"xian", "lian", "chuan"}) {
        PinyinContext ctx(&ime);
        for (size_t i = 0; i < syl.size(); ++i) {
            PinyinTapHint h;
            h.dtMs = (i + 1 == syl.size()) ? 45.0F : 160.0F;
            h.overlapWithPrev = (i + 1 == syl.size());
            ctx.typeWithTapHint(std::string(1, syl[i]), h);
        }
        FCITX_ASSERT(!ctx.candidates().empty());
        const auto &top = ctx.candidates().front();
        FCITX_ASSERT(top.sentence().size() == 1 &&
                     top.sentence()
                             .front()
                             ->as<PinyinLatticeNode>()
                             .encodedPinyin()
                             .size() == 2)
            << "Fast-typed single syllable '" << syl
            << "' was split into: " << top.toString();
    }

    // 2c. Borderline spatial tap on "huang" (h near n -> probe "nuang" -> "nuan")
    //     must NOT slice "huang" into "huan + g" ("换个" / "还给").
    {
        PinyinContext ctx(&ime);
        PinyinTapHint hBorderN;
        hBorderN.hasSpatial = true;
        hBorderN.candidates = {{{'h', 0.12F}, {'n', 0.35F}}};
        hBorderN.candidateCount = 2;
        PinyinTapHint center;
        center.hasSpatial = true;
        center.candidateCount = 1;
        const std::string word = "huang";
        for (size_t i = 0; i < word.size(); ++i) {
            if (i == 0) {
                ctx.typeWithTapHint("h", hBorderN);
            } else {
                center.candidates[0] = {word[i], 0.02F};
                ctx.typeWithTapHint(std::string(1, word[i]), center);
            }
        }
        FCITX_ASSERT(!ctx.candidates().empty());
        const auto &top = ctx.candidates().front();
        FCITX_ASSERT(top.sentence().size() == 1 &&
                     top.sentence()
                             .front()
                             ->as<PinyinLatticeNode>()
                             .encodedPinyin()
                             .size() == 2)
            << "Border-tapped 'huang' split into: " << top.toString();
    }

    // 2d. Legitimate multi-syllable inner splits ("jinan" -> "济南",
    //     "xi'an" -> "西安", "xianshi" -> "西安市" reachable) still work!
    {
        PinyinContext ctx(&ime);
        ctx.type("jinan");
        FCITX_ASSERT(ctx.candidateSet().contains("济南"))
            << "jinan lost 济南";
        ctx.clear();
        ctx.type("xi'an");
        FCITX_ASSERT(!ctx.candidates().empty());
        FCITX_ASSERT(ctx.candidates().front().toString() == "西安")
            << "xi'an got " << ctx.candidates().front().toString();
        ctx.clear();
        ctx.type("xian");
        // "西安" must still be reachable in candidates without hardcoding slots
        FCITX_ASSERT(ctx.candidateSet().contains("西安"))
            << "西安 should remain reachable on xian";
        // Vowelless abbreviation "ng" naturally resolves to 2-char phrase (e.g. "那个"/"能够")
        ctx.clear();
        ctx.type("ng");
        FCITX_ASSERT(!ctx.candidates().empty());
        FCITX_ASSERT(ctx.candidates().front().sentence().front()
                         ->as<PinyinLatticeNode>()
                         .encodedPinyin()
                         .size() == 4)
            << "ng got " << ctx.candidates().front().toString();
    }
}

} // namespace

void testStagingPhrasePromotion(const std::string &lmPath,
                                const std::string &dictPath) {
    PinyinIME ime(std::make_unique<PinyinDictionary>(),
                  std::make_unique<UserLanguageModel>(lmPath.c_str()));
    ime.setNBest(2);
    ime.dict()->load(PinyinDictionary::SystemDict, dictPath.c_str(),
                     PinyinDictFormat::Binary);
    ime.setAdaptiveCandidateLearning(true);

    // 1st confirmation: manually segment into two selections ("测试" + "词").
    PinyinContext ctx(&ime);
    ctx.type("ceshici");
    bool selectedFirst = false;
    for (size_t i = 0; i < ctx.candidatesToCursor().size(); ++i) {
        if (ctx.candidatesToCursor()[i].toString() == "测试") {
            ctx.select(i);
            selectedFirst = true;
            break;
        }
    }
    FCITX_ASSERT(selectedFirst);
    bool selectedSecond = false;
    for (size_t i = 0; i < ctx.candidatesToCursor().size(); ++i) {
        if (ctx.candidatesToCursor()[i].toString() == "词") {
            ctx.select(i);
            selectedSecond = true;
            break;
        }
    }
    FCITX_ASSERT(selectedSecond);
    FCITX_ASSERT(ctx.selected());
    ctx.learn();
    ctx.clear();

    FCITX_ASSERT(ime.personalProfile().hasStagingPhrase("ce'shi'ci", "测试词"));
    FCITX_ASSERT(!ime.dict()->lookupWord(PinyinDictionary::UserDict,
                                         "ce'shi'ci", "测试词"));

    // 2nd confirmation: history bigram now forms "测试词" in a single
    // candidate (selected_.size() == 1). It must still promote!
    ctx.type("ceshici");
    bool selectedCombined = false;
    for (size_t i = 0; i < ctx.candidatesToCursor().size(); ++i) {
        if (ctx.candidatesToCursor()[i].toString() == "测试词") {
            ctx.select(i);
            selectedCombined = true;
            break;
        }
    }
    FCITX_ASSERT(selectedCombined);
    FCITX_ASSERT(ctx.selected());
    ctx.learn();
    ctx.clear();

    FCITX_ASSERT(
        !ime.personalProfile().hasStagingPhrase("ce'shi'ci", "测试词"));
    FCITX_ASSERT(ime.dict()->lookupWord(PinyinDictionary::UserDict, "ce'shi'ci",
                                        "测试词"));
    FCITX_ASSERT(ime.personalProfile().exportDashboardJson().find(
                     "\"stagingPromoted\":1") != std::string::npos);

    // Manual promoteStagingPhrase also removes from staging and counts.
    FCITX_ASSERT(!ime.personalProfile().observeCompositePhrase("a'b", "阿波"));
    FCITX_ASSERT(ime.personalProfile().hasStagingPhrase("a'b", "阿波"));
    FCITX_ASSERT(ime.personalProfile().promoteStagingPhrase("a'b", "阿波"));
    FCITX_ASSERT(!ime.personalProfile().hasStagingPhrase("a'b", "阿波"));
    FCITX_ASSERT(ime.personalProfile().exportDashboardJson().find(
                     "\"stagingPromoted\":2") != std::string::npos);
}

void testBacktrackSafetyAndMultiPartialUndo(const std::string &lmPath,
                                            const std::string &dictPath) {
    using namespace libime;
    PinyinIME ime(std::make_unique<PinyinDictionary>(),
                  std::make_unique<UserLanguageModel>(lmPath.c_str()));
    ime.dict()->load(PinyinDictionary::SystemDict, dictPath.c_str(),
                     PinyinDictFormat::Binary);
    ime.setCorrectionProfile(std::make_shared<PinyinCorrectionProfile>(
        BuiltinPinyinCorrectionProfile::SmartQwerty));
    ime.setFuzzyFlags(PinyinFuzzyFlags{
        PinyinFuzzyFlag::Inner,
        PinyinFuzzyFlag::SmartCorrection,
        PinyinFuzzyFlag::SmartCorrectionSwap,
        PinyinFuzzyFlag::SmartCorrectionInsert,
        PinyinFuzzyFlag::SmartCorrectionOmit,
    });
    ime.setAdaptiveCorrectionLearning(true);
    ime.setAdaptiveCandidateLearning(true);
    ime.setAdaptiveBackspaceLearning(true);

    // 1) P0 #1: Omitted-letter Tier-0 backtrack injection (btGraph.size() > graph.size())
    //    must NEVER read out of bounds AND must be marked as a correction candidate!
    auto &prof = ime.personalProfile();
    prof.beginCommitTick();
    prof.recordBacktrackCorrection("niho", "nihao", "ni'hao", "你好", true);
    prof.recordBacktrackCorrection("niho", "nihao", "ni'hao", "你好", true);
    {
        PinyinContext ctx(&ime);
        ctx.type("niho");
        bool foundBacktrack = false;
        for (size_t i = 0; i < ctx.candidatesToCursor().size(); ++i) {
            if (ctx.candidatesToCursor()[i].toString() == "你好") {
                foundBacktrack = true;
                FCITX_ASSERT(ctx.candidateIsCorrection(i));
                ctx.select(i);
                FCITX_ASSERT(ctx.selected());
                ctx.learn();
                FCITX_ASSERT(ctx.lastLearnRecord().wasCorrection);
                break;
            }
        }
        FCITX_ASSERT(foundBacktrack);
    }

    // 2) P0 #3: Multi-partial commit undo must increment postCommitUndos once
    //    (not once per partial) AND roll back UserTwin for the full sentence!
    {
        PinyinIME undoIme(std::make_unique<PinyinDictionary>(),
                          std::make_unique<UserLanguageModel>(lmPath.c_str()));
        undoIme.dict()->load(PinyinDictionary::SystemDict, dictPath.c_str(),
                             PinyinDictFormat::Binary);
        undoIme.setAdaptiveCandidateLearning(true);
        undoIme.personalProfile().setActiveApp("com.test.undo");
        PinyinContext ctx(&undoIme);
        ctx.type("nihaozhongguo");
        // Select "你好" (partial 1), then "中国" (partial 2)
        selectCandidate(ctx, "你好");
        FCITX_ASSERT(!ctx.selected());
        selectCandidate(ctx, "中国");
        FCITX_ASSERT(ctx.selected());
        ctx.learn();
        const auto rec = ctx.lastLearnRecord();
        FCITX_ASSERT(rec.valid && rec.partials.size() == 2);
        FCITX_ASSERT(rec.committedWord == "你好中国");
        FCITX_ASSERT(
            undoIme.personalProfile().userTwin().scoreHpypPrior("你好中国") >
            0.0F);
        FCITX_ASSERT(ctx.unlearnCommit(rec));
        FCITX_ASSERT(
            undoIme.personalProfile().userTwin().scoreHpypPrior("你好中国") ==
            0.0F);
        const auto dash = undoIme.personalProfile().exportDashboardJson();
        FCITX_ASSERT(dash.find("\"postCommitUndos\":1") != std::string::npos)
            << dash;
    }
}

int main(int argc, char **argv) {
    fcitx::Log::setLogRule("libime=5");
    const std::string lmPath =
        (argc > 1 && argv[1][0] != '\0') ? argv[1]
                                         : (LIBIME_BINARY_DIR "/data/sc.lm");
    const std::string dictPath =
        (argc > 2 && argv[2][0] != '\0') ? argv[2]
                                         : (LIBIME_BINARY_DIR "/data/sc.dict");
    libime::PinyinIME ime(
        std::make_unique<PinyinDictionary>(),
        std::make_unique<UserLanguageModel>(lmPath.c_str()));
    ime.setNBest(2);
    ime.dict()->load(PinyinDictionary::SystemDict, dictPath.c_str(),
                     PinyinDictFormat::Binary);
    PinyinFuzzyFlags flags = PinyinFuzzyFlag::Inner;
    ime.setFuzzyFlags(flags);
    ime.setScoreFilter(1.0F);
    ime.setShuangpinProfile(
        std::make_shared<ShuangpinProfile>(ShuangpinBuiltinProfile::Xiaohe));

    testScopedHistory(ime);
    testScopedRanking(ime);
    testPinyin(ime);
    testShuangpin(ime);
    testHistory(ime);
    testSmartQwertyAndPersonalLearning(ime);
    testCorrectionFeedback(lmPath, dictPath);
    testOptimizationSuite(ime);
    testSmartLatticeAndSpatialSuite(lmPath, dictPath);
    testClosedLoopSpatialAndLatencySuite(lmPath, dictPath);
    testScopedPreferencesAndDecay();
    testProgressivePerAppPersonalization();
    testLearningArchitectureV2();
    testPreeditRawPreservationAndSingleSyllableIntegrity(lmPath, dictPath);
    testStagingPhrasePromotion(lmPath, dictPath);
    testBacktrackSafetyAndMultiPartialUndo(lmPath, dictPath);
    // Regression: Batch 1-4 profile isolation, 40-app zero-commit focus,
    // zero-shot Twin gating, and UserDict graduation rollback.
    {
        PinyinPersonalProfile p;
        // 1. Focusing 40 apps with zero commits must not evict isolated app.
        p.setAppIsolated("com.pinned.isolated", true);
        p.setActiveApp("com.pinned.isolated");
        p.beginCommitTick();
        p.recordCandidateSelection("nihao", "ni'hao", "你好", "", "", false);
        p.recordCommitStats("com.pinned.isolated", "你好", 0);
        for (int i = 0; i < 40; ++i) {
            p.setActiveApp("com.zero.focus." + std::to_string(i));
        }
        p.setActiveApp("com.pinned.isolated");
        FCITX_ASSERT(p.pinyinPreferenceHits("ni'hao", "你好") > 0.0F);

        // 2. Scoped ephemeralEntities_, stagingPhrases_, mixedWords_
        p.setAppIsolated("com.app.a", true);
        p.setAppIsolated("com.app.b", true);
        p.setActiveApp("com.app.a");
        p.primeEphemeralEntityWithPinyin("星际穿越", "xing'ji'chuan'yue", 1.5F,
                                         240);
        p.observeMixedWord("OpenAI");
        p.observeCompositePhrase("ce'shi'ci", "测试词");
        FCITX_ASSERT(p.scoreEphemeralEntity("星际穿越") > 0.0F);
        FCITX_ASSERT(p.preferredMixedCase("openai") == "OpenAI");
        FCITX_ASSERT(p.hasStagingPhrase("ce'shi'ci", "测试词"));

        p.setActiveApp("com.app.b");
        FCITX_ASSERT(p.scoreEphemeralEntity("星际穿越") == 0.0F);
        FCITX_ASSERT(p.preferredMixedCase("openai").empty());
        FCITX_ASSERT(!p.hasStagingPhrase("ce'shi'ci", "测试词"));

        // 3. Evolution regressions:
        //    - exportDashboardJson strips scope prefix from stagingPhrases
        //      and scores ephemeralEntities properly in isolated apps
        //    - observeMixedWord lowercase decays prior mixed-case entry
        //    - ScopeTag enables Mio-HBT inside isolated app without leaking
        p.setActiveApp("com.app.a");
        const std::string dashA = p.exportDashboardJson();
        FCITX_ASSERT(dashA.find("\"pinyin\":\"ce'shi'ci\"") != std::string::npos)
            << dashA;
        FCITX_ASSERT(dashA.find("\"stageLoss\":{") != std::string::npos)
            << dashA;
        FCITX_ASSERT(dashA.find("\"word\":\"星际穿越\",\"score\":0.0000") ==
                     std::string::npos)
            << dashA;
        for (int i = 0; i < 6; ++i) {
            p.observeMixedWord("openai");
        }
        FCITX_ASSERT(p.preferredMixedCase("openai").empty());

        // 4. Isolated app Mio-HBT unified scoring works inside app.a, zero leak to app.b
        PinyinUserTwin::CommitObservation twinObs;
        twinObs.ctx = p.twinContext();
        twinObs.word = "私域专词";
        for (int i = 0; i < 4; ++i) {
            p.userTwin().observeCommit(twinObs);
        }
        FCITX_ASSERT(
            p.scoreUnifiedCandidate("siyu", "si'yu", "私域专词", true, true)
                .total > 0.0F);
        p.setActiveApp("com.app.b");
        FCITX_ASSERT(
            p.scoreUnifiedCandidate("siyu", "si'yu", "私域专词", true, true)
                .total == 0.0F);

        // 5. unlearnCommit rolls back backtrack strength under failedBacktrackRaw
        p.setActiveApp("com.app.a");
        p.beginCommitTick();
        FCITX_ASSERT(p.recordBacktrackCorrection("niho", "nihao", "ni'hao",
                                                 "你好", false));
        FCITX_ASSERT(p.backtrackMatchStrength("niho", "你好") > 0.5F);
        p.unlearnCommit("nihao", "ni'hao", "你好", false, {}, false, "niho");
        FCITX_ASSERT(p.backtrackMatchStrength("niho", "你好") < 0.05F);
    }

    // 6. Soft phonology must NOT pollute physical keyOps_
    {
        PinyinIME softIme(std::make_unique<PinyinDictionary>(),
                          std::make_unique<UserLanguageModel>(lmPath.c_str()));
        softIme.dict()->load(PinyinDictionary::SystemDict, dictPath.c_str(),
                             PinyinDictFormat::Binary);
        softIme.setFuzzyFlags(
            PinyinFuzzyFlags{PinyinFuzzyFlag::Inner,
                             PinyinFuzzyFlag::Correction,
                             PinyinFuzzyFlag::SmartCorrection});
        softIme.setCorrectionProfile(
            std::make_shared<PinyinCorrectionProfile>(
                BuiltinPinyinCorrectionProfile::SmartQwerty));
        softIme.setScoreFilter(1.0F);
        softIme.setAdaptiveCorrectionLearning(true);
        softIme.setAdaptiveCandidateLearning(true);
        auto &tw = softIme.personalProfile().userTwin();
        for (int r = 0; r < 3; ++r) {
            tw.observeBacktrackPhonology("zidao", "zhi'dao", "知道", 5);
            tw.observeBacktrackPhonology("ziji", "zhi'ji", "知己", 5);
            tw.observeBacktrackPhonology("zixing", "zhi'xing", "执行", 5);
        }
        PinyinContext ctx(&softIme);
        ctx.type("zidao");
        const auto idx = candidateIndex(ctx, "知道");
        if (idx < ctx.candidates().size()) {
            ctx.select(idx);
            ctx.learn();
            // No physical omission op for 'h' should have been learned from soft phonology
            FCITX_ASSERT(softIme.personalProfile().opCount() == 0);
        }
    }

    return 0;
}
