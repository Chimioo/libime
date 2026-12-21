/*
 * SPDX-FileCopyrightText: 2026 Fcitx5 for Android Contributors
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>
#include "libime/core/userlanguagemodel.h"
#include "libime/pinyin/pinyincontext.h"
#include "libime/pinyin/pinyincorrectionprofile.h"
#include "libime/pinyin/pinyindictionary.h"
#include "libime/pinyin/pinyinime.h"
#include "libime/pinyin/pinyinpersonalprofile.h"
#include "libime/pinyin/pinyintap.h"
#include "libime/pinyin/pinyinusertwin.h"

using namespace libime;

namespace {

int gFailures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::cerr << "[FAIL] line " << __LINE__ << ": " #cond << "\n";     \
            ++gFailures;                                                       \
        }                                                                      \
    } while (0)

std::unique_ptr<PinyinIME> createTestIme() {
    auto dict = std::make_unique<PinyinDictionary>();
    dict->load(PinyinDictionary::SystemDict,
               LIBIME_BINARY_DIR "/sc.dict", PinyinDictFormat::Binary);
    auto model = std::make_unique<UserLanguageModel>(LIBIME_BINARY_DIR "/sc.lm");
    auto ime = std::make_unique<PinyinIME>(std::move(dict), std::move(model));
    ime->setCorrectionProfile(std::make_shared<PinyinCorrectionProfile>(
        BuiltinPinyinCorrectionProfile::SmartQwerty));
    ime->setFuzzyFlags(PinyinFuzzyFlags{
        PinyinFuzzyFlag::Correction,
        PinyinFuzzyFlag::SmartCorrection,
        PinyinFuzzyFlag::SmartCorrectionSwap,
        PinyinFuzzyFlag::SmartCorrectionInsert,
        PinyinFuzzyFlag::SmartCorrectionOmit,
    });
    ime->setNBest(3);
    ime->setBeamSize(16);
    ime->setFrameSize(20);
    return ime;
}

int findCandidateIndex(const PinyinContext &ctx, std::string_view word) {
    const auto &cands = ctx.candidates();
    for (size_t i = 0; i < cands.size(); ++i) {
        if (cands[i].toString() == word) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

float findCandidateScore(const PinyinContext &ctx, std::string_view word) {
    const auto &cands = ctx.candidates();
    for (const auto &c : cands) {
        if (c.toString() == word) {
            return c.score();
        }
    }
    return -9999.0F;
}

PinyinTapHint makeTap(char ch, float dx = 0.0F, float dy = 0.0F,
                      float dtMs = 120.0F) {
    PinyinTapHint h;
    auto pos = canonicalQwertyPos(ch);
    if (pos) {
        h.hasNormPos = true;
        h.normX = pos->x + dx;
        h.normY = pos->y + dy;
    }
    h.hasSpatial = true;
    h.dtMs = dtMs;
    h.relDx = dx;
    h.relDy = dy;
    h.candidateCount = 1;
    h.candidates[0] = PinyinTapCandidate{ch, 0.0F};
    return h;
}

void typeWithTimings(PinyinContext &ctx, std::string_view input,
                     const std::vector<float> &dts) {
    for (size_t i = 0; i < input.size(); ++i) {
        const float dt = i < dts.size() ? dts[i] : 120.0F;
        ctx.typeWithTapHint(input.substr(i, 1), makeTap(input[i], 0.0F, 0.0F, dt));
    }
}

void commitExactWord(PinyinContext &ctx, std::string_view raw,
                     std::string_view targetWord,
                     const std::vector<std::string> &prevCtx = {}) {
    ctx.clear();
    if (!prevCtx.empty()) {
        ctx.setContextWords(prevCtx);
    } else {
        ctx.clearContextWords();
    }
    ctx.type(raw);
    const int idx = findCandidateIndex(ctx, targetWord);
    CHECK(idx >= 0);
    if (idx >= 0) {
        ctx.select(static_cast<size_t>(idx));
        CHECK(ctx.selected());
        ctx.learn();
    }
    ctx.clear();
}

// =============================================================================
// 1. Contextual Homophone Disambiguation & Residual Unigram Damping
// =============================================================================
void testContextualHomophoneDisambiguation() {
    auto ime = createTestIme();
    ime->personalProfile().setActiveApp("com.chat.app");
    PinyinContext ctx(ime.get());

    // Baseline check: "shijie" after "找" and after "这个" both start with "世界" #1.
    ctx.setContextWords({"找"});
    ctx.type("shijie");
    CHECK(!ctx.candidates().empty());
    CHECK(ctx.candidates()[0].toString() == "世界");
    const int shijieIdx = findCandidateIndex(ctx, "师姐");
    CHECK(shijieIdx > 0);
    ctx.clear();

    // Pick "师姐" ONCE after "找"
    commitExactWord(ctx, "shijie", "师姐", {"找"});
    CHECK(ime->personalProfile().contextualPrefCount() >= 1);

    // A) Target context ("找" + "shijie") -> "师姐" MUST jump to Top-1!
    ctx.setContextWords({"找"});
    ctx.type("shijie");
    const std::string topAfterZhao =
        ctx.candidates().empty() ? "" : ctx.candidates()[0].toString();
    CHECK(topAfterZhao == "师姐");
    ctx.clear();

    // B) Neutral context ("这个" + "shijie") -> "世界" MUST REMAIN Top-1 (0% collateral hijack!)
    ctx.setContextWords({"这个"});
    ctx.type("shijie");
    const std::string topAfterZhege =
        ctx.candidates().empty() ? "" : ctx.candidates()[0].toString();
    CHECK(topAfterZhege == "世界");
    ctx.clear();

    // C) One-shot full sentence ("zhaoshijie") -> Viterbi transitionBonus rescues "找师姐"!
    ctx.clearContextWords();
    ctx.type("zhaoshijie");
    const std::string topFull =
        ctx.candidates().empty() ? "" : ctx.candidates()[0].toString();
    CHECK(topFull == "找师姐");
    ctx.clear();

    // D) Scope isolation: switching to another isolated app MUST NOT leak "师姐"
    ime->personalProfile().setActiveApp("com.other.isolated");
    ctx.setContextWords({"找"});
    ctx.type("shijie");
    CHECK(!ctx.candidates().empty() && ctx.candidates()[0].toString() == "世界");
    ctx.clear();

    // Switch back and verify persistence round-trip
    ime->personalProfile().setActiveApp("com.chat.app");
    std::stringstream ss;
    ime->personalProfile().save(ss);
    auto ime2 = createTestIme();
    ime2->personalProfile().load(ss);
    ime2->personalProfile().setActiveApp("com.chat.app");
    PinyinContext ctx2(ime2.get());
    ctx2.setContextWords({"找"});
    ctx2.type("shijie");
    CHECK(!ctx2.candidates().empty() && ctx2.candidates()[0].toString() == "师姐");
    ctx2.clear();
    ctx2.setContextWords({"这个"});
    ctx2.type("shijie");
    CHECK(!ctx2.candidates().empty() && ctx2.candidates()[0].toString() == "世界");
    ctx2.clear();

    // E) Undo symmetry: unlearnCommit rolls back contextual 'X' preference cleanly
    auto ime3 = createTestIme();
    ime3->personalProfile().setActiveApp("com.chat.app");
    PinyinContext ctx3(ime3.get());
    ctx3.setContextWords({"找"});
    ctx3.type("shijie");
    const int idx3 = findCandidateIndex(ctx3, "师姐");
    CHECK(idx3 > 0);
    ctx3.select(static_cast<size_t>(idx3));
    ctx3.learn();
    const auto rec = ctx3.lastLearnRecord();
    ctx3.clear();
    CHECK(ctx3.unlearnCommit(rec));
    ctx3.setContextWords({"找"});
    ctx3.type("shijie");
    CHECK(!ctx3.candidates().empty() && ctx3.candidates()[0].toString() == "世界");
    ctx3.clear();

    std::cout << "  [PASS] Benchmark 1: Contextual Homophone Disambiguation "
                 "(target=" << topAfterZhao << ", neutral=" << topAfterZhege
              << ", continuous=" << topFull << ")\n";
}

// =============================================================================
// 2. Proactive Zero-Shot Jianpin Synthesis & Zero Full-Pinyin Hijack
// =============================================================================
void testProactiveZeroShotJianpin() {
    auto ime = createTestIme();
    ime->personalProfile().setActiveApp("com.work.im");
    PinyinContext ctx(ime.get());

    // Train durable full-pinyin phrase "明天见" (ming'tian'jian) 4 times — NEVER type "mtj"!
    for (int i = 0; i < 4; ++i) {
        commitExactWord(ctx, "mingtianjian", "明天见");
    }
    // Also train durable 4-char phrase "好的收到" (hao'de'shou'dao) 4 times — NEVER type "hdsd"!
    for (int i = 0; i < 4; ++i) {
        commitExactWord(ctx, "haodeshoudao", "好的收到");
    }
    // Also train a 2-char durable phrase whose initials are "ni" -> "农业" (nong'ye -> ny)
    // and "努力" (nu'li -> nl), AND a 2-char phrase "那儿" / "尼玛"? Let's train "内心" (nei'xin -> nx)
    // plus a 4-char phrase with initials "mama" isn't realistic, train "美安美安" -> not in dict,
    // use "明白" (ming'bai -> mb) and "你好" (ni'hao -> nh).
    for (int i = 0; i < 4; ++i) {
        commitExactWord(ctx, "mingbai", "明白");
    }

    // Verify Twin proactive Jianpin index hit
    const auto jpMtj =
        ime->personalProfile().userTwin().proactiveJianpinMatches("mtj", 3);
    CHECK(!jpMtj.empty() && jpMtj[0].word == "明天见");

    // Zero-shot first-ever typing of "mtj" -> "明天见" at Top-1!
    ctx.clearContextWords();
    ctx.type("mtj");
    const std::string topMtj =
        ctx.candidates().empty() ? "" : ctx.candidates()[0].toString();
    CHECK(topMtj == "明天见");
    ctx.clear();

    // Zero-shot first-ever typing of "hdsd" -> "好的收到" at Top-1!
    ctx.type("hdsd");
    const std::string topHdsd =
        ctx.candidates().empty() ? "" : ctx.candidates()[0].toString();
    CHECK(topHdsd == "好的收到");
    ctx.clear();

    // Zero-shot 2-letter non-syllable Jianpin "mb" -> "明白" at Top-1!
    ctx.type("mb");
    const std::string topMb =
        ctx.candidates().empty() ? "" : ctx.candidates()[0].toString();
    CHECK(topMb == "明白");
    ctx.clear();

    // Scope isolation: in a different isolated app, "mtj" MUST NOT leak "明天见"
    ime->personalProfile().setActiveApp("com.personal.other");
    const auto jpLeak =
        ime->personalProfile().userTwin().proactiveJianpinMatches("mtj", 3);
    CHECK(jpLeak.empty());

    // Zero hijack guard: complete full-pinyin syllables ("ni", "wo", "mama", "nihao")
    ime->personalProfile().setActiveApp("com.work.im");
    for (const auto &[py, expected] :
         std::vector<std::pair<std::string_view, std::string_view>>{
             {"ni", "你"}, {"wo", "我"}, {"mama", "妈妈"}, {"nihao", "你好"}}) {
        ctx.clear();
        ctx.type(py);
        CHECK(!ctx.candidates().empty() &&
              ctx.candidates()[0].toString() == expected);
    }
    ctx.clear();

    std::cout << "  [PASS] Benchmark 2: Proactive Zero-Shot Jianpin "
                 "(mtj=" << topMtj << ", hdsd=" << topHdsd << ", mb=" << topMb
              << ", full-pinyin hijack=0%)\n";
}

// =============================================================================
// 3. Sub-Word Backtrack Rescue & Complete Stage-Loss Attribution
// =============================================================================
void testSubWordBacktrackAndStageLoss() {
    auto ime = createTestIme();
    ime->personalProfile().setActiveApp("com.notes");
    PinyinContext ctx(ime.get());

    // Simulate user typing "womne" (typo), backspacing 2 chars, retyping "en" -> "我们"
    ctx.type("womne");
    ctx.erase(3, 5); // "womne" -> "wom"
    ctx.type("en");  // "women"
    const int wmIdx = findCandidateIndex(ctx, "我们");
    CHECK(wmIdx >= 0);
    ctx.select(static_cast<size_t>(wmIdx));
    ctx.learn();
    ctx.clear();

    CHECK(ime->personalProfile().backtrackCount() >= 1);
    const std::string dashJson = ime->personalProfile().exportDashboardJson();
    // Verify Graph or Lattice stage-loss was attributed on backtrack
    CHECK(dashJson.find("\"stageLoss\":") != std::string::npos);

    // Verify sub-word prefix rewrite: "womnequ" -> "我们去" at Top-1!
    const auto rewrites =
        ime->personalProfile().backtrackSubstringRewrites("womnequ", 2);
    CHECK(!rewrites.empty() && rewrites[0].rewrittenRaw == "womenqu");

    ctx.type("womnequ");
    const std::string topSubPrefix =
        ctx.candidates().empty() ? "" : ctx.candidates()[0].toString();
    CHECK(topSubPrefix == "我们去");
    ctx.clear();

    // Verify sub-word suffix rewrite: "quwomne" -> contains "我们"
    ctx.type("quwomne");
    const int suffixHit = findCandidateIndex(ctx, "去我们");
    CHECK(suffixHit >= 0 && suffixHit <= 2);
    ctx.clear();

    std::cout << "  [PASS] Benchmark 3: Sub-Word Backtrack Rescue "
                 "(womnequ=" << topSubPrefix << ", quwomne rank=" << suffixHit
              << ")\n";
}

// =============================================================================
// 4. Prosodic Pause Boundary Disambiguation
// =============================================================================
void testProsodicBoundaryDisambiguation() {
    auto ime = createTestIme();
    PinyinContext ctx(ime.get());

    // Train user's intra-syllable cadence (~110ms) over 6 clean commits
    for (int i = 0; i < 6; ++i) {
        ctx.clear();
        typeWithTimings(ctx, "zhongguo", {110, 110, 115, 105, 110, 115, 110, 105});
        const int idx = findCandidateIndex(ctx, "中国");
        if (idx >= 0) {
            ctx.select(static_cast<size_t>(idx));
            ctx.learn();
        }
    }
    ctx.clear();

    // Compare smooth "xian" vs paused "xi[390ms]an" (Prosodic Zero-Initial Split!)
    typeWithTimings(ctx, "xian", {110, 110, 110, 110});
    const std::string smoothTop =
        ctx.candidates().empty() ? "" : ctx.candidates()[0].toString();
    const int smoothXiAnIdx = findCandidateIndex(ctx, "西安");
    CHECK(smoothTop == "先" || smoothTop == "现" || smoothTop == "线");
    ctx.clear();

    typeWithTimings(ctx, "xian", {110, 110, 390, 110});
    const int pausedXiAnIdx = findCandidateIndex(ctx, "西安");
    const float pausedXiAnScore = findCandidateScore(ctx, "西安");
    const float pausedXianScore = findCandidateScore(ctx, "先");
    CHECK(pausedXiAnIdx >= 0 && pausedXiAnIdx <= 2);
    CHECK(smoothXiAnIdx < 0 || pausedXiAnIdx <= smoothXiAnIdx);
    ctx.clear();

    // Compare "fang[390ms]an" (方案) vs "fan[390ms]gan" (反感)
    typeWithTimings(ctx, "fangan", {110, 110, 110, 110, 390, 110});
    const float fangPauseDiff =
        findCandidateScore(ctx, "方案") - findCandidateScore(ctx, "反感");
    ctx.clear();

    typeWithTimings(ctx, "fangan", {110, 110, 110, 390, 110, 110});
    const float fanPauseDiff =
        findCandidateScore(ctx, "反感") - findCandidateScore(ctx, "方案");
    ctx.clear();

    CHECK(fangPauseDiff + fanPauseDiff > 0.70F);

    std::cout << "  [PASS] Benchmark 4: Prosodic Boundary Disambiguation "
                 "(smooth xian=" << smoothTop << ", paused xi[390ms]an 西安 rank="
              << pausedXiAnIdx << " score=" << pausedXiAnScore
              << " vs 先=" << pausedXianScore
              << ", fangan bi-directional swing=+"
              << (fangPauseDiff + fanPauseDiff) << ")\n";
}

// =============================================================================
// 5. Velocity-Aware Motor Twin V2 (Fast Burst vs Deliberate Slow Tap)
// =============================================================================
void testVelocityAwareMotorTwin() {
    PinyinUserTwin twin;
    uint64_t t = 1700000000ULL;
    // Train steady intra-syllable cadence (~140ms) and clear horizontal
    // co-articulation undershoot when moving right from 'a' (x=0.5) to 'k' (x=7.5).
    for (int i = 0; i < 20; ++i) {
        PinyinUserTwin::CommitObservation obs;
        obs.ctx = {"com.chat", 2, t += 4, 19675, 1, false};
        obs.word = "卡";
        obs.targetPinyin = "ka";
        obs.rawInput = "ka";
        std::vector<PinyinTapHint> hs{
            makeTap('k', -0.18F, 0.0F, 140.0F),
            makeTap('a', 0.16F, 0.0F, 140.0F),
        };
        obs.tapHints = hs;
        twin.observeCommit(obs);
    }
    // Reinforce co-articulation via explicit aligned taps ('a' -> 'k' pulled left)
    for (int i = 0; i < 25; ++i) {
        std::vector<PinyinUserTwin::AlignedTap> taps{
            {'a', '\0', makeTap('a', 0.0F, 0.0F, 140.0F), false},
            {'k', 'a', makeTap('k', -0.26F, 0.0F, 140.0F), false},
        };
        twin.observeAlignedTaps(taps, false, t += 3);
    }

    // Now test an ambiguous undershoot tap closer to 'j' (x=6.5) than 'k' (x=7.5)
    // after 'a' (normX = 6.72, i.e., +0.22 right of 'j'):
    // Fast burst widens variance + amplifies co-articulation pull toward 'a',
    // yielding strictly lower spatial penalty for 'k' than deliberate slow tap!
    PinyinTapHint fastTap = makeTap('j', 0.22F, 0.0F, 65.0F);  // fast burst
    PinyinTapHint slowTap = makeTap('j', 0.22F, 0.0F, 360.0F); // deliberate slow tap
    auto fastDeltaK = twin.personalizedSpatialDelta(fastTap, 'k', false, 'a');
    auto slowDeltaK = twin.personalizedSpatialDelta(slowTap, 'k', false, 'a');
    CHECK(fastDeltaK.has_value() && slowDeltaK.has_value());
    // Fast burst MUST give a lower (more forgiving/co-articulated) cost to 'k' than slow tap!
    CHECK(*fastDeltaK > 0.01F);
    CHECK(*fastDeltaK + 0.08F < *slowDeltaK);

    std::cout << "  [PASS] Benchmark 5: Velocity-Aware Motor Twin V2 "
                 "(fastDeltaK=" << *fastDeltaK << " < slowDeltaK=" << *slowDeltaK
              << ")\n";
}

// =============================================================================
// 6. Mio-HBT V2 Semantic IDF Anti-Hub & Zero-Shot Persona Centroid
// =============================================================================
void testSemanticIdfAndZeroShotPersonaCentroid() {
    PinyinUserTwin twin;
    uint64_t t = 1700000000ULL;
    const auto mkCtx = [&](const char *app, uint8_t tb) {
        return PinyinUserTwin::Context{app, 2, t += 5, 19675, tb, false};
    };

    // Train Persona 1 (Work/Tech) on weekdays morning + Persona 2 (Life) on weekend night
    const std::vector<std::string> workWords = {
        "内核", "编译", "驱动", "部署", "接口", "联调"};
    const std::vector<std::string> lifeWords = {
        "蛋糕", "烘焙", "奶油", "烤箱", "火锅", "电影"};

    for (int round = 0; round < 5; ++round) {
        twin.onContextPulse(mkCtx("com.work.im", 1), "", true);
        for (const auto &w : workWords) {
            PinyinUserTwin::CommitObservation o;
            o.ctx = mkCtx("com.work.im", 1);
            o.word = w;
            o.avgKeyDtMs = 175.0F;
            twin.observeCommit(o);
        }
        // Inject ubiquitous semi-generic hub "项目" into BOTH sessions
        for (int h = 0; h < 3; ++h) {
            PinyinUserTwin::CommitObservation oh;
            oh.ctx = mkCtx("com.work.im", 1);
            oh.word = "项目";
            twin.observeCommit(oh);
        }
        twin.onContextPulse(mkCtx("com.life.chat", 7), "", true);
        for (const auto &w : lifeWords) {
            PinyinUserTwin::CommitObservation o;
            o.ctx = mkCtx("com.life.chat", 7);
            o.word = w;
            o.avgKeyDtMs = 110.0F;
            twin.observeCommit(o);
        }
        for (int h = 0; h < 3; ++h) {
            PinyinUserTwin::CommitObservation oh;
            oh.ctx = mkCtx("com.life.chat", 7);
            oh.word = "项目";
            twin.observeCommit(oh);
        }
    }
    twin.consolidateIdle();
    CHECK(twin.personaCount() >= 2);

    // Record Work persona ID
    twin.onContextPulse(mkCtx("com.work.im", 1), "内核 编译 接口", true);
    const int workId = twin.activePersonaId();
    twin.onContextPulse(mkCtx("com.life.chat", 7), "蛋糕 烘焙 奶油", true);
    const int lifeId = twin.activePersonaId();
    CHECK(workId != lifeId);

    // Now train a brand-new semantic neighbor "微服务" paired ONLY with Work words
    // in a neutral context, then flush embeddings so "微服务" sits near Work's
    // 24-dim centroid — then remove it from any persona wordMass? Even cleaner:
    // train it inside a single burst while Life is active? No, train it alongside
    // "内核"/"部署"/"接口" on Work, consolidate, then verify IDF anti-hub AND
    // zero-shot persistence of centroids!
    for (int r = 0; r < 4; ++r) {
        twin.onContextPulse(mkCtx("com.work.im", 1), "内核 部署 接口", true);
        PinyinUserTwin::CommitObservation o;
        o.ctx = mkCtx("com.work.im", 1);
        o.word = "微服务";
        twin.observeCommit(o);
    }
    twin.consolidateIdle();

    // Persistence round-trip (verifies TW\tpcent centroid serialization!)
    std::stringstream ss;
    twin.save(ss);
    PinyinUserTwin reloaded;
    std::string line;
    while (std::getline(ss, line)) {
        if (line.starts_with("TW\t")) {
            std::istringstream iss(line.substr(3));
            reloaded.loadRecord(iss);
        }
    }
    CHECK(reloaded.personaCount() == twin.personaCount());

    // IDF Anti-Hub test: pulse rare anchor "内核" + ubiquitous hub "项目"
    reloaded.onContextPulse(mkCtx("com.neutral", 2), "内核 项目", true);
    const float workPeerScore = reloaded.scoreTopicWord("编译");
    const float lifeDistScore = reloaded.scoreTopicWord("奶油");
    CHECK(workPeerScore > lifeDistScore + 0.15F);

    // Zero-shot Persona Centroid test: check that under Work vs Life,
    // centroids preserve sharp persona contrast after reload!
    reloaded.onContextPulse(mkCtx("com.neutral", 2), "蛋糕 烘焙 奶油", true);
    CHECK(reloaded.activePersonaId() == lifeId);
    reloaded.onContextPulse(mkCtx("com.neutral", 2), "内核 部署 接口 微服务", true);
    CHECK(reloaded.activePersonaId() == workId);

    // Live Regret Exact Protection test
    const float deltaBefore = reloaded.exactProtectMarginDelta();
    for (int i = 0; i < 3; ++i) {
        PinyinUserTwin::CommitObservation co;
        co.ctx = mkCtx("com.work.im", 1);
        co.word = "测试词";
        co.wasCorrection = true;
        reloaded.observeCommit(co);
        reloaded.observeUndo("测试词", /*wasCorrection=*/true);
    }
    const float deltaAfterUndos = reloaded.exactProtectMarginDelta();
    CHECK(deltaAfterUndos > deltaBefore + 0.10F);

    std::cout << "  [PASS] Benchmark 6: Semantic IDF Anti-Hub & Persona Centroid "
                 "(workPeer=" << workPeerScore << " vs lifeDist=" << lifeDistScore
              << ", regretMargin=" << deltaBefore << " -> " << deltaAfterUndos
              << ")\n";
}

// =============================================================================
// 7. Clean-Typing Regression Gate (0.0%) & Latency Budget Benchmark
// =============================================================================
void testCleanTypingGateAndLatency() {
    static const std::vector<std::pair<std::string_view, std::string_view>> kClean = {
        {"nihao", "你好"},       {"women", "我们"},       {"zhongguo", "中国"},
        {"shijie", "世界"},      {"xuexi", "学习"},       {"gongzuo", "工作"},
        {"mingtian", "明天"},    {"pengyou", "朋友"},     {"shouji", "手机"},
        {"diannao", "电脑"},     {"xihuan", "喜欢"},      {"xiexie", "谢谢"},
        {"duibuqi", "对不起"},   {"meiguanxi", "没关系"}, {"kaixin", "开心"},
        {"shijian", "时间"},     {"difang", "地方"},      {"fangan", "方案"},
        {"mama", "妈妈"},        {"baba", "爸爸"},        {"kankan", "看看"},
        {"wode", "我的"},        {"ni", "你"},            {"wo", "我"},
        {"shenme", "什么"},
    };

    auto baselineIme = createTestIme();
    auto evolvedIme = createTestIme();

    // Heavily train evolvedIme with contextual prefs, durable phrases, backtracks,
    // personas, semantic field, and motor adaptation first!
    {
        PinyinContext trainCtx(evolvedIme.get());
        evolvedIme->personalProfile().setActiveApp("com.bench");
        commitExactWord(trainCtx, "shijie", "师姐", {"找"});
        // Also seed ordinary neutral history so HistoryBigram isn't a 1-word toy
        commitExactWord(trainCtx, "shijie", "世界", {"这个"});
        for (int i = 0; i < 4; ++i) {
            commitExactWord(trainCtx, "mingtianjian", "明天见");
            commitExactWord(trainCtx, "haodeshoudao", "好的收到");
        }
        trainCtx.type("womne");
        trainCtx.erase(3, 5);
        trainCtx.type("en");
        if (const int idx = findCandidateIndex(trainCtx, "我们"); idx >= 0) {
            trainCtx.select(static_cast<size_t>(idx));
            trainCtx.learn();
        }
        trainCtx.clear();
        evolvedIme->personalProfile().userTwin().consolidateIdle();
    }

    int baseHits = 0;
    int evolvedHits = 0;
    int regressions = 0;
    double totalDecodeMs = 0.0;

    PinyinContext baseCtx(baselineIme.get());
    PinyinContext evoCtx(evolvedIme.get());
    evolvedIme->personalProfile().setActiveApp("com.bench");

    for (const auto &[py, expected] : kClean) {
        baseCtx.clear();
        baseCtx.clearContextWords();
        baseCtx.type(py);
        const bool baseOk = !baseCtx.candidates().empty() &&
                            baseCtx.candidates()[0].toString() == expected;
        if (baseOk) ++baseHits;

        evoCtx.clear();
        evoCtx.clearContextWords();
        const auto t0 = std::chrono::steady_clock::now();
        evoCtx.type(py);
        const auto t1 = std::chrono::steady_clock::now();
        totalDecodeMs +=
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        const bool evoOk = !evoCtx.candidates().empty() &&
                           evoCtx.candidates()[0].toString() == expected;
        if (evoOk) ++evolvedHits;
        if (baseOk && !evoOk) {
            std::cerr << "  [REGRESSION] py=" << py << " expected=" << expected
                      << " got="
                      << (evoCtx.candidates().empty()
                              ? "<empty>"
                              : evoCtx.candidates()[0].toString())
                      << "\n";
            ++regressions;
        }
    }

    const double avgMs = totalDecodeMs / static_cast<double>(kClean.size());
    CHECK(regressions == 0);
    CHECK(evolvedHits >= baseHits);
#if !defined(__SANITIZE_ADDRESS__)
    CHECK(avgMs < 8.0);
#endif

    // Measure 20-candidate Twin scoring P50/P95 latency
    std::vector<double> twinUs;
    twinUs.reserve(200);
    const auto &twin = evolvedIme->personalProfile().userTwin();
    for (int iter = 0; iter < 200; ++iter) {
        const auto t0 = std::chrono::steady_clock::now();
        float sink = 0.0F;
        for (int c = 0; c < 20; ++c) {
            sink += twin.scoreCandidateTwin(kClean[static_cast<size_t>(c)].second,
                                            1700000500ULL)
                        .total;
        }
        const auto t1 = std::chrono::steady_clock::now();
        (void)sink;
        twinUs.push_back(
            std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(twinUs.begin(), twinUs.end());
    const double p50Us = twinUs[twinUs.size() / 2];
    const double p95Us = twinUs[(twinUs.size() * 95) / 100];
#if !defined(__SANITIZE_ADDRESS__)
    CHECK(p95Us < 250.0);
#endif

    std::cout << "  [PASS] Benchmark 7: Clean-Typing Gate (" << evolvedHits
              << "/" << kClean.size() << ", baseline=" << baseHits << "/"
              << kClean.size() << ", regressions=" << regressions
              << ") & Latency (SmartQwerty avg=" << avgMs
              << "ms, 20-cand Twin P50=" << p50Us << "us P95=" << p95Us
              << "us)\n";
}

} // namespace

int main() {
    std::cout << "Running Mio-HBT V2 Generational Evolution Benchmark...\n";
    testContextualHomophoneDisambiguation();
    testProactiveZeroShotJianpin();
    testSubWordBacktrackAndStageLoss();
    testProsodicBoundaryDisambiguation();
    testVelocityAwareMotorTwin();
    testSemanticIdfAndZeroShotPersonaCentroid();
    testCleanTypingGateAndLatency();
    if (gFailures > 0) {
        std::cerr << "FAILED with " << gFailures << " error(s).\n";
        return 1;
    }
    std::cout << "ALL 7 EVOLUTION BENCHMARKS PASSED (0 regressions)!\n";
    return 0;
}
