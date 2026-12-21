// SPDX-License-Identifier: LGPL-2.1-or-later
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <libime/pinyin/pinyincorrectionprofile.h>
#include <libime/pinyin/pinyinhabits.h>
#include <libime/pinyin/pinyinpersonalprofile.h>
#include <libime/pinyin/pinyinsyllablefst.h>
#include <libime/pinyin/pinyinusertwin.h>

using namespace libime;

#define CHECK(c)                                                               \
    do {                                                                       \
        if (!(c)) {                                                            \
            std::cerr << "[FAIL] line " << __LINE__ << ": " #c "\n";           \
            std::exit(1);                                                      \
        }                                                                      \
    } while (false)

namespace {

PinyinUserTwin::Context makeCtx(std::string app, int role, uint64_t now,
                                uint8_t timeBand) {
    return PinyinUserTwin::Context{
        .app = std::move(app),
        .role = role,
        .now = now,
        .day = static_cast<int>(now / 86400ULL),
        .timeBand = timeBand,
    };
}

PinyinTapHint makeTap(char key, float dx, float dy, float dtMs = 130.0F,
                      bool overlap = false) {
    PinyinTapHint h;
    auto p = canonicalQwertyPos(key);
    h.normX = (p ? p->x : 0.0F) + dx;
    h.normY = (p ? p->y : 0.0F) + dy;
    h.hasNormPos = true;
    h.hasSpatial = true;
    h.relDx = dx;
    h.relDy = dy;
    h.dtMs = dtMs;
    h.overlapWithPrev = overlap;
    h.candidateCount = 1;
    h.candidates[0] = {key, 0.0F};
    h.hasPhysical = true;
    h.dwellMs = 78.0F;
    h.touchSize = 0.08F;
    h.moveDist = 0.10F;
    return h;
}

void testLatentPersonasSameApp() {
    PinyinUserTwin twin;
    uint64_t t = 1800000000ULL;
    const std::string wechat = "com.tencent.mm";

    // Phase 1: Work chats inside WeChat (weekday morning, band 1)
    const std::vector<std::pair<std::string, std::string>> workWords = {
        {"发版", "fa'ban"}, {"接口", "jie'kou"}, {"排期", "pai'qi"},
        {"堆栈", "dui'zhan"}, {"联调", "lian'tiao"}, {"上线", "shang'xian"},
    };
    for (int r = 0; r < 3; ++r) {
        twin.onContextPulse(makeCtx(wechat, 2, t, 1), "", true);
        for (const auto &[w, py] : workWords) {
            PinyinUserTwin::CommitObservation obs;
            obs.ctx = makeCtx(wechat, 2, t += 8, 1);
            obs.word = w;
            obs.targetPinyin = py;
            obs.rawInput = "xx";
            obs.avgKeyDtMs = 155.0F;
            twin.observeCommit(obs);
        }
        t += 400;
    }

    // Phase 2: Intimate chats inside the SAME WeChat app (evening, band 3)
    const std::vector<std::pair<std::string, std::string>> intimateWords = {
        {"宝贝", "bao'bei"}, {"晚安", "wan'an"}, {"想你", "xiang'ni"},
        {"抱抱", "bao'bao"}, {"么么哒", "me'me'da"}, {"贴贴", "tie'tie"},
    };
    t += 7200;
    for (int r = 0; r < 3; ++r) {
        twin.onContextPulse(makeCtx(wechat, 2, t, 3), "", true);
        for (const auto &[w, py] : intimateWords) {
            PinyinUserTwin::CommitObservation obs;
            obs.ctx = makeCtx(wechat, 2, t += 6, 3);
            obs.word = w;
            obs.targetPinyin = py;
            obs.rawInput = "xx";
            obs.avgKeyDtMs = 110.0F;
            twin.observeCommit(obs);
        }
        t += 400;
    }

    CHECK(twin.personaCount() >= 2);

    // Same WeChat app, after message boundary: 1 Work word snaps belief to Work!
    t += 500;
    twin.onContextPulse(makeCtx(wechat, 2, t, 2), "", true);
    {
        PinyinUserTwin::CommitObservation obs;
        obs.ctx = makeCtx(wechat, 2, t += 5, 2);
        obs.word = "发版";
        obs.targetPinyin = "fa'ban";
        twin.observeCommit(obs);
    }
    const int workPid = twin.activePersonaId();
    CHECK(twin.scorePersonaWord("接口") > twin.scorePersonaWord("晚安") + 0.08F);

    // Same WeChat app, after message boundary: 1 Intimate word snaps to Intimate!
    t += 500;
    twin.onContextPulse(makeCtx(wechat, 2, t, 2), "", true);
    {
        PinyinUserTwin::CommitObservation obs;
        obs.ctx = makeCtx(wechat, 2, t += 5, 2);
        obs.word = "宝贝";
        obs.targetPinyin = "bao'bei";
        twin.observeCommit(obs);
    }
    const int intimatePid = twin.activePersonaId();
    CHECK(intimatePid != workPid);
    CHECK(twin.scorePersonaWord("晚安") > twin.scorePersonaWord("接口") + 0.08F);

    // Cross-app transfer: brand new app Feishu + 1 Work word locks onto Work Persona!
    t += 300;
    twin.onContextPulse(makeCtx("com.ss.android.lark", 2, t, 1), "排期", true);
    CHECK(twin.activePersonaId() == workPid);
    CHECK(twin.scorePersonaWord("联调") > twin.scorePersonaWord("抱抱") + 0.05F);
    std::cout << "  [PASS] testLatentPersonasSameApp (personas="
              << twin.personaCount() << ")\n";
}

void testPrivateSemanticFieldTransitive() {
    PinyinPersonalProfile profile;
    profile.setActiveApp("com.tencent.mm");
    auto &twin = profile.userTwin();
    uint64_t t = 1800100000ULL;

    // Session type A: "老王" co-occurs with bridge words "线上" & "部署"
    // Session type B: "回滚" & "熔断" co-occur with bridge words "线上" & "部署"
    // ("老王" and "回滚" NEVER appear together in the same session!)
    // Session type C (distractor cluster): "草莓", "蛋糕", "奶茶", "甜品"
    auto runSession = [&](const std::vector<std::string> &words) {
        t += 1200; // > 600s TTL so sessions are strictly separated!
        for (const auto &w : words) {
            PinyinUserTwin::CommitObservation obs;
            obs.ctx = makeCtx("com.tencent.mm", 2, t += 5, 1);
            obs.word = w;
            twin.observeCommit(obs);
        }
    };

    for (int epoch = 0; epoch < 10; ++epoch) {
        runSession({"老王", "线上", "部署"});
        runSession({"线上", "部署", "回滚", "熔断"});
        runSession({"草莓", "蛋糕", "奶茶", "甜品"});
    }
    twin.consolidateIdle();

    CHECK(twin.semanticVocabSize() >= 8);

    // Fresh session mentioning ONLY "老王" -> 2-hop transitive boost on "回滚"!
    t += 1500;
    twin.onContextPulse(makeCtx("com.tencent.mm", 2, t, 1), "老王", true);
    const float scRollback = twin.scoreTopicWord("回滚");
    const float scStrawberry = twin.scoreTopicWord("草莓");
    CHECK(scRollback > 0.10F);
    CHECK(scRollback > scStrawberry + 0.10F);
    // Anti-collapse: unrelated cluster must stay near zero
    CHECK(scStrawberry < 0.08F);

    // Wire directly into PinyinHabitMemory::complete TopicScore callback!
    auto &habits = profile.habits();
    auto hctx = profile.habitContext();
    hctx.now = t;
    hctx.day = static_cast<int>(t / 86400ULL);
    for (int i = 0; i < 3; ++i) {
        habits.commit(hctx, "", "回滚", "hui'gun", "hg", {});
        habits.commit(hctx, "", "海港", "hai'gang", "hg", {});
    }
    auto sug = habits.complete(
        hctx, "", "hg",
        [&twin](std::string_view w) { return twin.scoreTopicWord(w); });
    CHECK(!sug.empty() && sug.front().word == "回滚");
    CHECK((sug.front().reasons & PinyinHabitMemory::Topic) != 0);

    std::cout << "  [PASS] testPrivateSemanticFieldTransitive (2-hop score="
              << scRollback << " vs distractor=" << scStrawberry << ")\n";
}

void testKalmanSessionDriftAnd4Grip() {
    PinyinUserTwin twin;
    uint64_t t = 1800200000ULL;

    // 1) Baseline upright TwoThumb taps (fast cross-hemisphere rollover!)
    for (int r = 0; r < 6; ++r) {
        std::vector<PinyinTapHint> hints = {
            makeTap('n', 0.0F, 0.0F, 120.0F, false),
            makeTap('i', 0.0F, 0.0F, 70.0F, true),
            makeTap('h', 0.0F, 0.0F, 65.0F, true),
            makeTap('a', 0.0F, 0.0F, 60.0F, true),
            makeTap('o', 0.0F, 0.0F, 60.0F, true),
        };
        PinyinUserTwin::CommitObservation obs;
        obs.ctx = makeCtx("com.chat", 2, t += 10, 1);
        obs.word = "你好";
        obs.targetPinyin = "ni'hao";
        obs.rawInput = "nihao";
        obs.tapHints = hints;
        twin.observeCommit(obs);
    }
    CHECK(twin.inferredGrip() == MotorGrip::TwoThumb);
    CHECK(std::abs(twin.sessionDrift().first) < 0.06F);

    // 2) Sudden lying-in-bed session shift (+0.34 key-widths right) over ONLY 4 taps!
    t += 150;
    {
        std::vector<PinyinTapHint> bedHints = {
            makeTap('w', +0.34F, 0.0F, 130.0F, false),
            makeTap('o', +0.34F, 0.0F, 120.0F, false),
            makeTap('m', +0.34F, 0.0F, 125.0F, false),
            makeTap('e', +0.34F, 0.0F, 120.0F, false),
            makeTap('n', +0.34F, 0.0F, 120.0F, false),
        };
        PinyinUserTwin::CommitObservation obs;
        obs.ctx = makeCtx("com.chat", 2, t += 3, 3);
        obs.word = "我们";
        obs.targetPinyin = "wo'men";
        obs.rawInput = "women";
        obs.tapHints = bedHints;
        twin.observeCommit(obs);
    }
    const auto [dxBed, dyBed] = twin.sessionDrift();
    CHECK(dxBed > 0.18F);

    // Unseen key 'k' tapped at k.x + 0.34 should now have LOWER spatial NLL for 'k'
    // than its right neighbor 'l' thanks to shared Kalman session drift!
    PinyinTapHint unseenK = makeTap('k', +0.34F, 0.0F);
    std::array<float, 26> deltas{};
    deltas.fill(10.0F);
    CHECK(twin.personalizedSpatialDeltas(unseenK, '\0', false, deltas));
    CHECK(deltas['k' - 'a'] < deltas['l' - 'a']);

    // 3) RightOneHand detection: slow cross-hemisphere + left-edge keys hit right!
    for (int r = 0; r < 6; ++r) {
        std::vector<PinyinTapHint> rhHints = {
            makeTap('q', +0.24F, 0.0F, 240.0F, false),
            makeTap('i', +0.02F, 0.0F, 260.0F, false),
            makeTap('a', +0.26F, 0.0F, 250.0F, false),
            makeTap('n', +0.02F, 0.0F, 240.0F, false),
        };
        PinyinUserTwin::CommitObservation obs;
        obs.ctx = makeCtx("com.chat", 2, t += 15, 2);
        obs.word = "前";
        obs.targetPinyin = "qian";
        obs.rawInput = "qian";
        obs.tapHints = rhHints;
        twin.observeCommit(obs);
    }
    CHECK(twin.inferredGrip() == MotorGrip::RightOneHand);

    // 4) Co-articulation undershoot test: consistently undershoot from 'a' -> 'p'
    PinyinUserTwin coartTwin;
    for (int r = 0; r < 14; ++r) {
        // From 'a' (x=0.5) -> 'p' (x=9.0): vx = clamp(0.5 - 9.0, -3, 3) = -3.0
        // Undershoot lands left of 'p' (obsDx = -0.25) -> alphaX should become > 0!
        std::vector<PinyinTapHint> ch = {
            makeTap('a', 0.0F, 0.0F, 120.0F, false),
            makeTap('n', -0.18F, 0.0F, 120.0F, false),
            makeTap('p', -0.22F, 0.0F, 120.0F, false),
            makeTap('a', +0.20F, 0.0F, 120.0F, false),
            makeTap('i', -0.20F, 0.0F, 120.0F, false),
        };
        coartTwin.observeTouchOnly("anpai", "an'pai", ch, false, t += 5);
    }
    CHECK(coartTwin.coarticulationCoeff().first > 0.03F);

    // 5) Prosodic boundary bonus: normal cadence ~115ms -> 340ms pause gets bonus!
    CHECK(twin.prosodicBoundaryBonus(360.0F) > 0.02F);
    CHECK(twin.prosodicBoundaryBonus(110.0F) == 0.0F);

    std::cout << "  [PASS] testKalmanSessionDriftAnd4Grip (bedDriftX=" << dxBed
              << ", coartX=" << coartTwin.coarticulationCoeff().first << ")\n";
}

void testEmSoftPhonologyAsymmetry() {
    PinyinPersonalProfile profile;
    auto &twin = profile.userTwin();
    uint64_t t = 1800300000ULL;

    // User consistently drops trailing 'g' on in->ing dead-center across 4 distinct words!
    struct Case {
        const char *word;
        const char *raw;
        const char *py;
    };
    const std::vector<Case> cases = {
        {"环境", "huanjin", "huan'jing"},
        {"北京", "beijin", "bei'jing"},
        {"已经", "yijin", "yi'jing"},
        {"电影", "dianyi", "dian'ying"}, // 2nd syl 'yi' won't match in->ing, test 4th valid
        {"安静", "anjin", "an'jing"},
    };
    for (int round = 0; round < 2; ++round) {
        for (const auto &c : cases) {
            std::vector<PinyinTapHint> hints;
            for (char ch : std::string_view(c.raw)) {
                hints.push_back(makeTap(ch, 0.0F, 0.0F));
            }
            PinyinUserTwin::CommitObservation obs;
            obs.ctx = makeCtx("com.chat", 2, t += 10, 1);
            obs.word = c.word;
            obs.rawInput = c.raw;
            obs.targetPinyin = c.py;
            obs.tapHints = hints;
            obs.wasCorrection = true;
            twin.observeCommit(obs);
        }
    }
    // User types 'an' accurately (no an->ang habit)
    for (int i = 0; i < 6; ++i) {
        PinyinUserTwin::CommitObservation obs;
        obs.ctx = makeCtx("com.chat", 2, t += 10, 1);
        obs.word = "安排";
        obs.rawInput = "anpai";
        obs.targetPinyin = "an'pai";
        twin.observeCommit(obs);
    }

    // Verify asymmetric IN -> ING rule is active, while ING -> IN & AN -> ANG are NOT!
    const auto arcsInToIng =
        twin.softPhonologyTransitions(PinyinInitial::J, PinyinFinal::IN);
    bool foundIng = false;
    uint16_t inIngRuleId = 0;
    for (const auto &a : arcsInToIng) {
        if (a.initial == PinyinInitial::J && a.final_ == PinyinFinal::ING) {
            foundIng = true;
            inIngRuleId = a.ruleId;
            CHECK(a.log10Cost > -1.20F && a.log10Cost < -0.20F);
        }
    }
    CHECK(foundIng);
    CHECK(twin.softPhonologyTransitions(PinyinInitial::J, PinyinFinal::ING)
              .empty());
    CHECK(twin.softPhonologyTransitions(PinyinInitial::H, PinyinFinal::AN)
              .empty());

    // End-to-end FST check: buildSmartPhoneticGraph on "huanjin" emits J+ING
    // on edge (4, 7) with low soft-phonology cost!
    PinyinCorrectionProfile corrProfile(BuiltinPinyinCorrectionProfile::SmartQwerty);
    PinyinFuzzyFlags smartFlags =
        PinyinFuzzyFlags{PinyinFuzzyFlag::SmartCorrection};
    PhoneticEdgeArcMap arcsWithAccent;
    buildSmartPhoneticGraph("huanjin", &corrProfile, smartFlags, {}, &profile,
                            true, &arcsWithAccent);
    const uint64_t jinEdge = packSegmentEdgeKey(4, 7);
    bool hasSoftJing = false;
    float softJingCost = -10.0F;
    if (auto it = arcsWithAccent.find(jinEdge); it != arcsWithAccent.end()) {
        for (const auto &arc : it->second) {
            if (arc.initial1 == PinyinInitial::J &&
                arc.final1 == PinyinFinal::ING) {
                hasSoftJing = true;
                softJingCost = arc.extraCost;
            }
        }
    }
    CHECK(hasSoftJing && softJingCost > -1.20F);

    // Clean user without accent must NOT get spurious soft-phonology J+ING arc
    PinyinPersonalProfile cleanProfile;
    PhoneticEdgeArcMap arcsClean;
    buildSmartPhoneticGraph("huanjin", &corrProfile, smartFlags, {},
                            &cleanProfile, true, &arcsClean);
    bool cleanHasJing = false;
    if (auto it = arcsClean.find(jinEdge); it != arcsClean.end()) {
        for (const auto &arc : it->second) {
            if (arc.initial1 == PinyinInitial::J &&
                arc.final1 == PinyinFinal::ING) {
                cleanHasJing = true;
            }
        }
    }
    CHECK(!cleanHasJing);

    // Blocking/forgetting the rule disables it immediately
    CHECK(twin.forgetPhonologyRule(inIngRuleId));
    CHECK(twin.softPhonologyTransitions(PinyinInitial::J, PinyinFinal::IN)
              .empty());

    std::cout << "  [PASS] testEmSoftPhonologyAsymmetry (softJingCost="
              << softJingCost << ")\n";
}

void testTypedSlotsTimeBandsAndProposals() {
    PinyinUserTwin twin;
    uint64_t day1 = 1800400000ULL;
    uint64_t day2 = day1 + 86400ULL;
    uint64_t day3 = day2 + 86400ULL;

    // Typed-slot <NUM>: "明天 3 点开会", "明天 8 点开会"
    for (const auto &[before, ts] :
         std::vector<std::pair<std::string, uint64_t>>{
             {"明天 3 ", day1}, {"明天 8 ", day2}, {"明天 10 ", day3}}) {
        PinyinUserTwin::CommitObservation obs;
        obs.ctx = makeCtx("com.work", 2, ts, 1);
        obs.beforeText = before;
        obs.word = "点开会";
        obs.targetPinyin = "dian'kai'hui";
        twin.observeCommit(obs);
    }
    auto numSlots = twin.matchSlotTemplates("明天 5 ", "", 3);
    CHECK(!numSlots.empty() && numSlots.front().word == "点开会");
    auto numPrefix = twin.matchSlotTemplates("明天 5 ", "dkh", 3);
    CHECK(!numPrefix.empty() && numPrefix.front().word == "点开会");

    // Typed-slot <ENG>: "排查 Kotlin 报错", "排查 CMake 报错"
    for (const auto &[before, ts] :
         std::vector<std::pair<std::string, uint64_t>>{
             {"排查 Kotlin ", day1 + 20}, {"排查 CMake ", day2 + 20}}) {
        PinyinUserTwin::CommitObservation obs;
        obs.ctx = makeCtx("com.work", 2, ts, 1);
        obs.beforeText = before;
        obs.word = "报错";
        obs.targetPinyin = "bao'cuo";
        twin.observeCommit(obs);
    }
    auto engSlots = twin.matchSlotTemplates("排查 Rust ", "bc", 3);
    CHECK(!engSlots.empty() && engSlots.front().word == "报错");

    // Recurring multi-day phrase proposal + circadian time band
    for (uint64_t ts : {day1 + 50, day2 + 50, day3 + 50}) {
        PinyinUserTwin::CommitObservation obs;
        obs.ctx = makeCtx("com.chat", 2, ts, 0); // Early morning (band 0)
        obs.word = "早上好呀";
        obs.targetPinyin = "zao'shang'hao'ya";
        twin.observeCommit(obs);
    }
    CHECK(twin.scoreOpenerTimeBand("早上好呀", 0) >
          twin.scoreOpenerTimeBand("早上好呀", 3) + 0.30F);
    auto props = twin.phraseProposals(6);
    bool foundMorning = false;
    for (const auto &p : props) {
        if (p.text == "早上好呀" && p.distinctDays >= 2) {
            foundMorning = true;
        }
    }
    CHECK(foundMorning);
    twin.dismissPhraseProposal("早上好呀");
    auto propsAfter = twin.phraseProposals(6);
    for (const auto &p : propsAfter) {
        CHECK(p.text != "早上好呀");
    }

    std::cout << "  [PASS] testTypedSlotsTimeBandsAndProposals\n";
}

void testCounterfactualUndoForgetPersistence() {
    PinyinPersonalProfile profile;
    profile.setActiveApp("com.tencent.mm");
    auto &twin = profile.userTwin();
    uint64_t t = 1800500000ULL;

    // Seed two personas + semantic edges
    for (int i = 0; i < 6; ++i) {
        PinyinUserTwin::CommitObservation o1;
        o1.ctx = makeCtx("com.tencent.mm", 2, t += 5, 1);
        o1.word = "编译器";
        o1.targetPinyin = "bian'yi'qi";
        twin.observeCommit(o1);
        PinyinUserTwin::CommitObservation o2;
        o2.ctx = makeCtx("com.tencent.mm", 2, t += 5, 1);
        o2.word = "链接器";
        o2.targetPinyin = "lian'jie'qi";
        twin.observeCommit(o2);
    }
    twin.consolidateIdle();

    // Test exact Undo rollback + counterfactual regret penalty
    const float preTrust = twin.channelTrust("topic");
    {
        PinyinUserTwin::CommitObservation obs;
        obs.ctx = makeCtx("com.tencent.mm", 2, t += 5, 1);
        obs.word = "链接器";
        obs.targetPinyin = "lian'jie'qi";
        obs.wasCorrection = false;
        twin.observeCommit(obs);
    }
    CHECK(twin.observeUndo("链接器", false));
    CHECK(twin.channelTrust("topic") < preTrust);

    // Save + Reload round-trip via PinyinPersonalProfile V8 stream
    std::stringstream ss;
    profile.save(ss);
    PinyinPersonalProfile reloaded;
    reloaded.load(ss);
    CHECK(reloaded.userTwin().personaCount() == twin.personaCount());
    CHECK(reloaded.userTwin().semanticVocabSize() == twin.semanticVocabSize());

    // Dashboard JSON contains "userTwin"
    const std::string json = reloaded.exportDashboardJson();
    CHECK(json.find("\"userTwin\":{") != std::string::npos);
    CHECK(json.find("\"personas\":[") != std::string::npos);
    CHECK(json.find("\"channels\":[") != std::string::npos);

    // Surgical forgetWord removes word everywhere
    reloaded.forgetWord("编译器");
    reloaded.userTwin().onContextPulse(makeCtx("com.tencent.mm", 2, t + 20, 1),
                                       "链接器", false);
    CHECK(reloaded.userTwin().scoreTopicWord("编译器") == 0.0F);
    CHECK(reloaded.userTwin().scoreHpypPrior("编译器") == 0.0F);

    std::cout << "  [PASS] testCounterfactualUndoForgetPersistence\n";
}

void testThreeWayAblationBaselineVsRealVsShuffled() {
    // Rigorous 3-way ablation following pinyin-touch-review.md:
    //   (A) No-Twin Baseline
    //   (B) Real Mio-HBT
    //   (C) Shuffled-Memory Control (same words/counts, mismatched persona/topic)
    struct EvalQuery {
        std::string app;
        uint8_t timeBand;
        std::string cueWord;
        std::string targetWord;
        std::string distractorWord;
    };

    const std::vector<std::pair<std::vector<std::string>, uint8_t>> trainSessions = {
        {{"内核", "中断", "驱动", "寄存器"}, 1},
        {{"驱动", "内存", "页表", "崩溃"}, 1},
        {{"火锅", "毛肚", "鸭肠", "麻酱"}, 3},
        {{"烧烤", "羊肉串", "啤酒", "毛肚"}, 3},
    };
    const std::vector<EvalQuery> heldOut = {
        {"com.tencent.mm", 1, "内核", "崩溃", "毛肚"},
        {"com.tencent.mm", 1, "寄存器", "页表", "啤酒"},
        {"com.tencent.mm", 3, "火锅", "啤酒", "页表"},
        {"com.tencent.mm", 3, "麻酱", "羊肉串", "内核"},
    };

    auto evalTwin = [&](PinyinUserTwin &tw) -> int {
        int wins = 0;
        uint64_t qt = 1800900000ULL;
        for (const auto &q : heldOut) {
            qt += 1000;
            tw.onContextPulse(makeCtx(q.app, 2, qt, q.timeBand), q.cueWord, true);
            const float sTgt = tw.scoreCandidateTwin(q.targetWord).total;
            const float sDis = tw.scoreCandidateTwin(q.distractorWord).total;
            if (sTgt > sDis + 0.03F) {
                ++wins;
            }
        }
        return wins;
    };

    // (A) Baseline (disabled)
    PinyinUserTwin baseline;
    baseline.setEnabled(false);
    const int baseWins = evalTwin(baseline);

    // (B) Real Mio-HBT
    PinyinUserTwin realTwin;
    uint64_t t = 1800600000ULL;
    for (int ep = 0; ep < 8; ++ep) {
        for (const auto &[words, band] : trainSessions) {
            t += 1200;
            realTwin.onContextPulse(makeCtx("com.tencent.mm", 2, t, band), "",
                                    true);
            for (const auto &w : words) {
                PinyinUserTwin::CommitObservation obs;
                obs.ctx = makeCtx("com.tencent.mm", 2, t += 5, band);
                obs.word = w;
                realTwin.observeCommit(obs);
            }
        }
    }
    realTwin.consolidateIdle();
    const int realWins = evalTwin(realTwin);

    // (C) Shuffled-Memory Control: scramble pairs across opposite domains!
    PinyinUserTwin shuffledTwin;
    uint64_t st = 1800600000ULL;
    const std::vector<std::pair<std::vector<std::string>, uint8_t>> scrambled = {
        {{"内核", "毛肚", "驱动", "啤酒"}, 3},
        {{"火锅", "页表", "麻酱", "崩溃"}, 1},
        {{"寄存器", "羊肉串", "内存", "鸭肠"}, 3},
        {{"烧烤", "中断", "驱动", "毛肚"}, 1},
    };
    for (int ep = 0; ep < 8; ++ep) {
        for (const auto &[words, band] : scrambled) {
            st += 1200;
            shuffledTwin.onContextPulse(makeCtx("com.tencent.mm", 2, st, band),
                                        "", true);
            for (const auto &w : words) {
                PinyinUserTwin::CommitObservation obs;
                obs.ctx = makeCtx("com.tencent.mm", 2, st += 5, band);
                obs.word = w;
                shuffledTwin.observeCommit(obs);
            }
        }
    }
    shuffledTwin.consolidateIdle();
    const int shufWins = evalTwin(shuffledTwin);

    std::cout << "  [ABLATION] Baseline=" << baseWins << "/" << heldOut.size()
              << "  Shuffled=" << shufWins << "/" << heldOut.size()
              << "  RealMioHBT=" << realWins << "/" << heldOut.size() << "\n";
    CHECK(realWins == static_cast<int>(heldOut.size()));
    CHECK(realWins > baseWins);
    CHECK(realWins > shufWins);
}

void benchmarkLatencyAndMemory() {
    using Clock = std::chrono::steady_clock;
    PinyinUserTwin twin;
    uint64_t t = 1801000000ULL;

    // Populate realistic heavy user profile: 6 domains, 600 unique words
    std::vector<std::string> vocab;
    vocab.reserve(600);
    for (int i = 0; i < 600; ++i) {
        vocab.push_back("词项" + std::to_string(i));
    }
    for (int sess = 0; sess < 120; ++sess) {
        const int dom = sess % 6;
        t += 700;
        twin.onContextPulse(
            makeCtx("org.app." + std::to_string(dom), 2, t,
                    static_cast<uint8_t>(dom % 8)),
            "", true);
        for (int k = 0; k < 8; ++k) {
            PinyinUserTwin::CommitObservation obs;
            obs.ctx = makeCtx("org.app." + std::to_string(dom), 2, t += 4,
                              static_cast<uint8_t>(dom % 8));
            obs.word = vocab[static_cast<size_t>(dom * 100 + ((sess * 7 + k) % 100))];
            twin.observeCommit(obs);
        }
    }
    twin.consolidateIdle();

    // Benchmark 20-candidate hot-path scoring batch
    std::vector<double> batchUs;
    batchUs.reserve(500);
    volatile float sink = 0.0F;
    for (int iter = 0; iter < 500; ++iter) {
        const auto s0 = Clock::now();
        float acc = 0.0F;
        for (int c = 0; c < 20; ++c) {
            acc += twin.scoreCandidateTwin(
                           vocab[static_cast<size_t>((iter + c * 17) % 600)])
                       .total;
        }
        sink = acc;
        const double us =
            std::chrono::duration<double, std::micro>(Clock::now() - s0).count();
        batchUs.push_back(us);
    }
    (void)sink;
    std::sort(batchUs.begin(), batchUs.end());
    std::ostringstream saved;
    twin.save(saved);
    std::cout << "  [BENCH] 20-cand Twin scoring: P50=" << batchUs[250]
              << "us P95=" << batchUs[475] << "us P99=" << batchUs[495]
              << "us | serialized=" << saved.str().size() << " bytes\n";
    // Hot-path 20-candidate scoring must remain well under 250us in normal builds
    // (relaxed under AddressSanitizer instrumentation).
#if defined(__SANITIZE_ADDRESS__)
    CHECK(batchUs[475] < 1500.0);
#else
    CHECK(batchUs[475] < 250.0);
#endif
}

void testAuditRegressions() {
    uint64_t t = 1802000000ULL;

    // 1) P0 #2: Two-pass sem/cooc persistence must preserve ALL co-occurrence edges
    {
        PinyinPersonalProfile prof;
        auto &tw = prof.userTwin();
        const std::vector<std::string> cluster = {
            "编译", "链接", "调试", "性能", "内存", "缓存",
            "线程", "互斥", "异步", "协程", "网络", "协议",
        };
        for (int ep = 0; ep < 6; ++ep) {
            t += 1200;
            for (size_t i = 0; i < cluster.size(); ++i) {
                PinyinUserTwin::CommitObservation obs;
                obs.ctx = makeCtx("com.dev", 2, t += 4, 1);
                obs.word = cluster[i];
                tw.observeCommit(obs);
            }
        }
        tw.consolidateIdle();
        std::stringstream ss;
        prof.save(ss);
        PinyinPersonalProfile reloaded;
        reloaded.load(ss);
        // Every adjacent pair should survive persistence without 50% hash-order loss
        int survived = 0;
        for (size_t i = 0; i + 1 < cluster.size(); ++i) {
            reloaded.userTwin().onContextPulse(
                makeCtx("com.dev", 2, t += 700, 1), cluster[i], true);
            if (reloaded.userTwin().scoreTopicWord(cluster[i + 1]) > 0.05F) {
                ++survived;
            }
        }
        CHECK(survived == static_cast<int>(cluster.size() - 1));
    }

    // 2) P0 #2: Phonology wordHashes must persist so repeating 1 word after reload
    //    never inflates distinctWords to activate a rule prematurely.
    {
        PinyinPersonalProfile prof;
        auto &tw = prof.userTwin();
        auto obsOne = [&](PinyinUserTwin &target) {
            PinyinUserTwin::CommitObservation obs;
            obs.ctx = makeCtx("com.chat", 2, t += 10, 1);
            obs.word = "环境";
            obs.rawInput = "huanjin";
            obs.targetPinyin = "huan'jing";
            obs.wasCorrection = true;
            target.observeCommit(obs);
        };
        obsOne(tw);
        obsOne(tw);
        std::stringstream ss;
        prof.save(ss);
        PinyinPersonalProfile reloaded;
        reloaded.load(ss);
        // Repeat the SAME word once more -> errors ~= 2.7, distinctWords must stay 1 (< 2)
        obsOne(reloaded.userTwin());
        CHECK(reloaded.userTwin()
                  .softPhonologyTransitions(PinyinInitial::J, PinyinFinal::IN)
                  .empty());
    }

    // 3) P0 #2: Slot table load cap must allow additional entries for existing patterns
    {
        PinyinPersonalProfile prof;
        auto &tw = prof.userTwin();
        for (int p = 0; p < 256; ++p) {
            const std::string before =
                "前" + std::to_string(p) + " 5 ";
            for (int k = 0; k < 2; ++k) {
                PinyinUserTwin::CommitObservation obs;
                obs.ctx = makeCtx("com.work", 2, t += 5, 1);
                obs.beforeText = before;
                obs.word = "条目甲";
                obs.targetPinyin = "tiao'mu'jia";
                tw.observeCommit(obs);
            }
        }
        // Add a 2nd word under pattern #0 when table is already at 256 patterns
        for (int k = 0; k < 2; ++k) {
            PinyinUserTwin::CommitObservation obs;
            obs.ctx = makeCtx("com.work", 2, t += 5, 1);
            obs.beforeText = "前0 5 ";
            obs.word = "条目乙";
            obs.targetPinyin = "tiao'mu'yi";
            tw.observeCommit(obs);
        }
        const size_t beforeSlots = tw.slotTemplateCount();
        std::stringstream ss;
        prof.save(ss);
        PinyinPersonalProfile reloaded;
        reloaded.load(ss);
        CHECK(reloaded.userTwin().slotTemplateCount() == beforeSlots);
        auto m0 = reloaded.userTwin().matchSlotTemplates("前0 9 ", "", 4);
        CHECK(m0.size() == 2);
    }

    // 4) P0 #3: Complete Motor + Phonology rollback in observeUndo
    {
        PinyinUserTwin tw;
        std::vector<PinyinTapHint> shifted = {
            makeTap('h', +0.25F, 0.0F), makeTap('u', +0.25F, 0.0F),
            makeTap('a', +0.25F, 0.0F), makeTap('n', +0.25F, 0.0F),
            makeTap('j', +0.25F, 0.0F), makeTap('i', +0.25F, 0.0F),
            makeTap('n', +0.25F, 0.0F),
        };
        PinyinUserTwin::CommitObservation obs;
        obs.ctx = makeCtx("com.chat", 2, t += 10, 1);
        obs.word = "环境";
        obs.rawInput = "huanjin";
        obs.targetPinyin = "huan'jing";
        obs.tapHints = shifted;
        obs.wasCorrection = true;
        tw.observeCommit(obs);
        CHECK(std::abs(tw.motorKeyGaussianMean('h', false).first) > 0.01F);
        CHECK(tw.observeUndo("环境", true));
        CHECK(std::abs(tw.motorKeyGaussianMean('h', false).first) < 1e-5F);
        CHECK(std::abs(tw.sessionDrift().first) < 1e-5F);
    }

    // 5) P1 #5: Adjacent swaps never corrupt key Gaussians; Shuangpin updates
    //    unified motor twin; posture switch resets drift; uniform shift keeps TwoThumb
    {
        PinyinPersonalProfile prof;
        auto &tw = prof.userTwin();
        for (int r = 0; r < 8; ++r) {
            std::vector<PinyinTapHint> swapHints = {
                makeTap('s', 0.0F, 0.0F),
                makeTap('h', 0.0F, 0.0F),
                makeTap('i', 0.0F, 0.0F), // swapped: pressed 'i' first
                makeTap('u', 0.0F, 0.0F), // swapped: pressed 'u' second
            };
            PinyinUserTwin::CommitObservation obs;
            obs.ctx = makeCtx("com.chat", 2, t += 5, 1);
            obs.word = "水";
            obs.rawInput = "shiu";
            obs.targetPinyin = "shui";
            obs.tapHints = swapHints;
            obs.wasCorrection = true;
            tw.observeCommit(obs);
        }
        CHECK(std::abs(tw.motorKeyGaussianMean('u', false).first) < 0.06F);
        CHECK(std::abs(tw.motorKeyGaussianMean('i', false).first) < 0.06F);
        CHECK(std::abs(tw.sessionDrift().first) < 0.06F);

        // Shuangpin updates unified motor twin
        std::vector<PinyinTapHint> spHints = {
            makeTap('v', +0.20F, 0.0F),
            makeTap('k', +0.20F, 0.0F),
        };
        CHECK(prof.recordTouchCommit("vk", "zhi'dao", spHints, /*isShuangpin=*/true));
        CHECK(prof.keyGaussianMean('v').first > 0.01F);

        // Posture switch resets transient Kalman session drift cleanly
        CHECK(std::abs(tw.sessionDrift().first) > 0.01F);
        prof.setTouchPosture(TouchPosture::Landscape);
        CHECK(std::abs(tw.sessionDrift().first) < 1e-5F);

        // Uniform rightward shift (lying in bed) must NOT trigger RightOneHand
        PinyinUserTwin bedTw;
        for (int r = 0; r < 6; ++r) {
            std::vector<PinyinTapHint> bed = {
                makeTap('q', +0.34F, 0.0F, 130.0F, false),
                makeTap('i', +0.34F, 0.0F, 125.0F, false),
                makeTap('a', +0.34F, 0.0F, 130.0F, false),
                makeTap('n', +0.34F, 0.0F, 125.0F, false),
            };
            PinyinUserTwin::CommitObservation obs;
            obs.ctx = makeCtx("com.chat", 2, t += 10, 3);
            obs.word = "前";
            obs.rawInput = "qian";
            obs.targetPinyin = "qian";
            obs.tapHints = bed;
            bedTw.observeCommit(obs);
        }
        CHECK(bedTw.inferredGrip() == MotorGrip::TwoThumb);
    }

    // 6) P1 #6: Counterfactual shadow evaluation recovers from muted trust (0.0)
    //    and tracks phonology / slots channels.
    {
        PinyinUserTwin tw;
        for (int i = 0; i < 6; ++i) {
            PinyinUserTwin::CommitObservation o1;
            o1.ctx = makeCtx("com.dev", 2, t += 5, 1);
            o1.word = "数据库";
            tw.observeCommit(o1);
            PinyinUserTwin::CommitObservation o2;
            o2.ctx = makeCtx("com.dev", 2, t += 5, 1);
            o2.word = "索引";
            tw.observeCommit(o2);
        }
        tw.consolidateIdle();
        // Drive topic trust down to <= 0.05 via repeated undos
        for (int i = 0; i < 12 && tw.channelTrust("topic") > 0.05F; ++i) {
            PinyinUserTwin::CommitObservation obs;
            obs.ctx = makeCtx("com.dev", 2, t += 5, 1);
            obs.word = "索引";
            tw.observeCommit(obs);
            tw.observeUndo("索引", false);
        }
        CHECK(tw.channelTrust("topic") <= 0.05F);
        CHECK(tw.scoreTopicWord("索引") == 0.0F);
        // Now shadow evaluation sees topic consistently favoring "索引" over unrelated Top-1
        for (int i = 0; i < 5; ++i) {
            tw.onContextPulse(makeCtx("com.dev", 2, t += 10, 1), "数据库", true);
            PinyinUserTwin::CommitObservation obs;
            obs.ctx = makeCtx("com.dev", 2, t += 5, 1);
            obs.word = "索引";
            obs.skippedTopWord = "草莓";
            obs.displayedRank = 1;
            tw.observeCommit(obs);
        }
        CHECK(tw.channelTrust("topic") > 0.05F);
        CHECK(tw.scoreTopicWord("索引") > 0.05F);
    }

    // 7) P1 #7: Normal chat with many unseen words must NOT explode to 8 personas,
    //    and repeated identical onContextPulse calls must be idempotent.
    {
        PinyinUserTwin tw;
        for (int i = 0; i < 30; ++i) {
            const std::string wordStr = "日常词" + std::to_string(i);
            PinyinUserTwin::CommitObservation obs;
            obs.ctx = makeCtx("com.tencent.mm", 2, t += 6, 1);
            obs.word = wordStr;
            obs.avgKeyDtMs = 150.0F;
            tw.observeCommit(obs);
        }
        CHECK(tw.personaCount() == 1);

        // Build 2 distinct personas, then verify identical repeated pulses don't collapse belief
        for (int i = 0; i < 6; ++i) {
            const std::string wordStr = "夜间词" + std::to_string(i);
            PinyinUserTwin::CommitObservation obs;
            obs.ctx = makeCtx("com.other.app", 2, t += 6, 3);
            obs.word = wordStr;
            obs.avgKeyDtMs = 105.0F;
            tw.observeCommit(obs);
        }
        CHECK(tw.personaCount() == 2);
        tw.onContextPulse(makeCtx("com.tencent.mm", 2, t += 200, 2), "日常词0", true);
        const float b1 = tw.activePersonaBelief();
        for (int p = 0; p < 15; ++p) {
            tw.onContextPulse(makeCtx("com.tencent.mm", 2, t += 1, 2), "日常词0", false);
        }
        const float bAfter = tw.activePersonaBelief();
        CHECK(std::abs(bAfter - b1) < 1e-4F);
    }

    // 8) P1 #8: Backtrack phonology learning + P1 #9 HPYP real-time burst decay
    {
        PinyinUserTwin tw;
        const int day = static_cast<int>(t / 86400ULL);
        for (int r = 0; r < 2; ++r) {
            tw.observeBacktrackPhonology("zidao", "zhi'dao", "知道", day);
            tw.observeBacktrackPhonology("ziji", "zhi'ji", "知己", day);
            tw.observeBacktrackPhonology("zixing", "zhi'xing", "执行", day);
        }
        auto arcs = tw.softPhonologyTransitions(PinyinInitial::Z, PinyinFinal::I);
        bool hasZh = false;
        for (const auto &a : arcs) {
            if (a.initial == PinyinInitial::ZH && a.final_ == PinyinFinal::I) {
                hasZh = true;
            }
        }
        CHECK(hasZh);

        PinyinUserTwin::CommitObservation obs;
        obs.ctx = makeCtx("com.chat", 2, t += 10, 1);
        obs.word = "突发词";
        tw.observeCommit(obs);
        const float freshPrior = tw.scoreHpypPrior("突发词");
        tw.onContextPulse(makeCtx("com.chat", 2, t += 3600, 1), "", true);
        const float decayedPrior = tw.scoreHpypPrior("突发词");
        CHECK(decayedPrior < freshPrior - 0.02F);
    }

    std::cout << "  [PASS] testAuditRegressions\n";
}

void testEvolutionRegressions() {
    uint64_t t = 1800000000ULL;

    // 1) UAF stress at kMaxSemanticVocab (4096 at 128d, 2048 at 24/64d) during
    //    runSgdPair + ScopeTag isolation
    {
        PinyinUserTwin tw;
        const size_t maxVocab =
            PinyinUserTwin::embeddingDimension() >= 128 ? 4096U : 2048U;
        const size_t totalCommits = maxVocab + 52U;
        tw.setActiveScope("com.stress.a", true);
        for (size_t i = 0; i < totalCommits; ++i) {
            const std::string wordStr = "词" + std::to_string(i);
            PinyinUserTwin::CommitObservation obs;
            obs.ctx = makeCtx("com.stress.a", 2, t += 2, 1);
            obs.ctx.isolated = true;
            obs.word = wordStr;
            tw.observeCommit(obs);
        }
        CHECK(tw.semanticVocabSize() <= maxVocab);
        const std::string lastWord = "词" + std::to_string(totalCommits - 1U);
        // Switch to another isolated app: entries from com.stress.a must NOT leak
        tw.setActiveScope("com.stress.b", true);
        CHECK(tw.scoreHpypPrior(lastWord) == 0.0F);
        CHECK(tw.scoreTopicWord(lastWord) == 0.0F);
        // Switch back: visible in com.stress.a
        tw.setActiveScope("com.stress.a", true);
        CHECK(tw.scoreHpypPrior(lastWord) > 0.0F);
        // clearApp purges isolated-only entries completely
        tw.clearApp("com.stress.a");
        CHECK(tw.scoreHpypPrior(lastWord) == 0.0F);
    }

    // 2) Stack OOB protection on >7 syllable backtrack phonology
    {
        PinyinUserTwin tw;
        tw.observeBacktrackPhonology(
            "zheshiyigefeichangchangdejuzi",
            "zhe'shi'yi'ge'fei'chang'chang'de'ju'zi",
            "这是一个非常长的句子", 10);
        // Must not crash or corrupt stack under ASan/UBSan.
        CHECK(tw.semanticVocabSize() == 0);
    }

    // 3) consolidateIdle daily decay throttle (calling 20x in same minute must NOT wipe cooc)
    {
        PinyinUserTwin tw;
        for (int i = 0; i < 6; ++i) {
            PinyinUserTwin::CommitObservation o1;
            o1.ctx = makeCtx("com.dev", 2, t += 3, 1);
            o1.word = "内核";
            tw.observeCommit(o1);
            PinyinUserTwin::CommitObservation o2;
            o2.ctx = makeCtx("com.dev", 2, t += 3, 1);
            o2.word = "驱动";
            tw.observeCommit(o2);
        }
        tw.onContextPulse(makeCtx("com.dev", 2, t += 5, 1), "内核", true);
        const float s0 = tw.scoreTopicWord("驱动");
        for (int i = 0; i < 20; ++i) {
            tw.consolidateIdle();
        }
        tw.onContextPulse(makeCtx("com.dev", 2, t += 5, 1), "内核", true);
        const float s1 = tw.scoreTopicWord("驱动");
        CHECK(s0 > 0.05F && s1 >= s0 * 0.85F);
    }

    // 4) Kalman trust/enable gating & Landscape independence from Portrait
    {
        PinyinUserTwin tw;
        for (int r = 0; r < 10; ++r) {
            std::vector<PinyinTapHint> pHints = {
                makeTap('n', +0.30F, 0.0F),
                makeTap('i', +0.30F, 0.0F),
            };
            PinyinUserTwin::CommitObservation obs;
            obs.ctx = makeCtx("com.chat", 2, t += 5, 1);
            obs.word = "你";
            obs.rawInput = "ni";
            obs.targetPinyin = "ni";
            obs.tapHints = pHints;
            obs.isLandscape = false;
            tw.observeCommit(obs);
        }
        CHECK(tw.hasLearnedMotorModel(false));
        CHECK(!tw.hasLearnedMotorModel(true));
        // Portrait learned shift must NOT leak into Landscape key mean
        CHECK(std::abs(tw.motorKeyGaussianMean('n', true).first) < 1e-4F);
        // Disabling kalman channel mutes motor model completely
        CHECK(tw.setChannelEnabled("kalman", false));
        CHECK(!tw.hasLearnedMotorModel(false));
        CHECK(!tw.personalizedSpatialDelta(makeTap('n', +0.30F, 0.0F), 'n', false).has_value());
    }

    // 5) New Typed-Slot wildcards (<TIME>/<DATE>/<MONEY>) + reinforceSlotSelection + forgetWord purge
    {
        PinyinUserTwin tw;
        for (int i = 0; i < 2; ++i) {
            const std::string beforeStr =
                "一共¥" + std::to_string(10 + i * 5) + " ";
            PinyinUserTwin::CommitObservation obs;
            obs.ctx = makeCtx("com.pay", 2, t += 10, 1);
            obs.beforeText = beforeStr;
            obs.word = "包邮";
            obs.targetPinyin = "bao'you";
            tw.observeCommit(obs);
        }
        auto moneyHits = tw.matchSlotTemplates("一共¥99 ", "", 4);
        CHECK(!moneyHits.empty() && moneyHits.front().word == "包邮");
        const float beforeScore = moneyHits.front().score;
        tw.reinforceSlotSelection(makeCtx("com.pay", 2, t += 10, 1),
                                  "一共¥88 ", "包邮", "bao'you", true);
        auto moneyHits2 = tw.matchSlotTemplates("一共¥77 ", "", 4);
        CHECK(!moneyHits2.empty() && moneyHits2.front().score > beforeScore);
        tw.forgetWord("包邮");
        CHECK(tw.matchSlotTemplates("一共¥77 ", "", 4).empty());

        for (int i = 0; i < 2; ++i) {
            const std::string beforeStr =
                "预约 14:" + std::to_string(10 + i) + " ";
            PinyinUserTwin::CommitObservation obs;
            obs.ctx = makeCtx("com.cal", 2, t += 10, 1);
            obs.beforeText = beforeStr;
            obs.word = "开会";
            obs.targetPinyin = "kai'hui";
            tw.observeCommit(obs);
        }
        auto timeHits = tw.matchSlotTemplates("预约 09:30 ", "", 4);
        CHECK(!timeHits.empty() && timeHits.front().word == "开会");
    }

    // 6) renamePersona, pinPersona, unblockPhonologyRule + persistence + word-level segmentWords
    {
        PinyinPersonalProfile prof;
        auto &tw = prof.userTwin();
        const std::array<std::string_view, 2> segs = {"算法", "架构"};
        PinyinUserTwin::CommitObservation obs;
        obs.ctx = makeCtx("com.work", 2, t += 10, 1);
        obs.word = "算法架构";
        obs.segmentWords = segs;
        tw.observeCommit(obs);
        CHECK(tw.scoreHpypPrior("算法") > 0.0F);
        CHECK(tw.scoreHpypPrior("架构") > 0.0F);
        const int pid = tw.activePersonaId();
        CHECK(pid > 0);
        CHECK(tw.renamePersona(pid, "工作场景"));
        CHECK(tw.pinPersona(pid, true));

        // Coupled eng->ong (id=29) + block/unblock round-trip
        for (int r = 0; r < 2; ++r) {
            tw.observeBacktrackPhonology("zeng", "zhong", "中", 10);
            tw.observeBacktrackPhonology("feng", "fong", "风", 10);
        }
        CHECK(tw.forgetPhonologyRule(1));
        CHECK(tw.unblockPhonologyRule(1));

        std::stringstream ss;
        prof.save(ss);
        PinyinPersonalProfile loadedProf;
        loadedProf.load(ss);
        std::ostringstream dash;
        loadedProf.userTwin().writeDashboard(dash, makeCtx("com.work", 2, t += 5, 1));
        const std::string j = dash.str();
        CHECK(j.find("\"customLabel\":\"工作场景\"") != std::string::npos);
        CHECK(j.find("\"pinned\":true") != std::string::npos);
    }

    std::cout << "  [PASS] testEvolutionRegressions\n";
}

} // namespace

int main() {
    std::cout << "Running Mio-HBT PinyinUserTwin test suite...\n";
    testLatentPersonasSameApp();
    testPrivateSemanticFieldTransitive();
    testKalmanSessionDriftAnd4Grip();
    testEmSoftPhonologyAsymmetry();
    testTypedSlotsTimeBandsAndProposals();
    testCounterfactualUndoForgetPersistence();
    testThreeWayAblationBaselineVsRealVsShuffled();
    testAuditRegressions();
    testEvolutionRegressions();
    {
        PinyinUserTwin tw;
        CHECK(tw.setChannelEnabled("topic", false));
        CHECK(tw.setChannelEnabled("slots", false));
        const auto revision = tw.revision();
        tw.clear();
        CHECK(tw.revision() > revision);
        CHECK(!tw.channelEnabled("topic"));
        CHECK(!tw.channelEnabled("slots"));
        CHECK(tw.channelEnabled("persona"));
    }
    // Regression: spellsPrefixOrFull continuity & zh/ch/sh + complete observeUndo
    {
        PinyinUserTwin tw;
        auto ctx = makeCtx("com.chat", 2, 50000, 1);
        // Prime an ephemeral entity or test spellsPrefixOrFull via HPYP/Twin
        // Observe non-top1 first-time commit ("突发新词", displayedRank=2 -> gain=1.25F)
        PinyinUserTwin::CommitObservation obs;
        obs.ctx = ctx;
        obs.rawInput = "tufaxinci";
        obs.targetPinyin = "tu'fa'xin'ci";
        obs.word = "突发新词";
        obs.displayedRank = 2;
        obs.beforeText = "第123个";
        tw.observeCommit(obs);
        CHECK(tw.scoreHpypPrior("突发新词") > 0.0F);
        CHECK(tw.observeUndo("突发新词", false));
        CHECK(tw.scoreHpypPrior("突发新词") == 0.0F);

        // Regression: dismissOpener persists & suppresses durableOpenerCandidates,
        // resetSessionDrift zeroes Kalman drift, <DATE> slot & forgetContextualPref work.
        const uint64_t baseNow = static_cast<uint64_t>(std::time(nullptr));
        for (int i = 0; i < 4; ++i) {
            PinyinUserTwin::CommitObservation o;
            o.ctx = makeCtx("com.chat", 2, baseNow - (3 - i) * 86400ULL, 1);
            o.word = "早上好呀";
            o.rawInput = "zaoshanghaoya";
            o.targetPinyin = "zao'shang'hao'ya";
            o.beforeText = "2026年5月1日";
            tw.observeCommit(o);
        }
        auto opsBefore = tw.durableOpenerCandidates(1, 5);
        bool hasMorning = false;
        for (const auto &w : opsBefore) if (w == "早上好呀") hasMorning = true;
        CHECK(hasMorning);
        CHECK(tw.dismissOpener("早上好呀"));
        auto opsAfter = tw.durableOpenerCandidates(1, 5);
        for (const auto &w : opsAfter) CHECK(w != "早上好呀");
        // Slot <DATE> generalization: unseen date "2027年8月9日" matches!
        auto dateSlots = tw.matchSlotTemplates("2027年8月9日", "zs", 3);
        CHECK(!dateSlots.empty() && dateSlots.front().word == "早上好呀");
        // resetSessionDrift zeroes drift
        tw.resetSessionDrift();
        CHECK(std::abs(tw.sessionDrift().first) < 1e-5F);
        CHECK(std::abs(tw.sessionDrift().second) < 1e-5F);

        // forgetContextualPref removes only the contextual rule, preserving unigram pref
        PinyinPersonalProfile prof;
        prof.setActiveApp("com.ctx.test");
        prof.beginCommitTick();
        prof.recordCandidateSelection("ce'shi", "ce'shi", "测试", "", "", false, false, "跑");
        prof.beginCommitTick();
        prof.recordCandidateSelection("ce'shi", "ce'shi", "测试", "", "", false, false, "跑");
        CHECK(prof.scoreContextualCandidate("跑", "ce'shi", "测试") > 0.0F);
        CHECK(prof.forgetContextualPref("跑", "ce'shi", "测试"));
        CHECK(prof.scoreContextualCandidate("跑", "ce'shi", "测试") == 0.0F);
        CHECK(prof.scoreCandidate("ce'shi", "ce'shi", "测试") > 0.0F);

        // Prefix extension must NOT be treated as backtrack typo similarity
        CHECK(!prof.recordBacktrackCorrection("wo", "women", "wo'men", "我们", true));
    }
    benchmarkLatencyAndMemory();
    std::cout << "ALL Mio-HBT PinyinUserTwin tests passed!\n";
    return 0;
}
