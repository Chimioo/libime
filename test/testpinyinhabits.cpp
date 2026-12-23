// SPDX-License-Identifier: LGPL-2.1-or-later
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <fcitx-utils/utf8.h>
#ifdef __ANDROID__
#include <sys/resource.h>
#endif
#include <libime/pinyin/pinyinhabits.h>
#include <libime/pinyin/pinyinpersonalprofile.h>
#include <libime/pinyin/pinyinprediction.h>

using namespace libime;
using Memory = PinyinHabitMemory;
using Ctx = Memory::Context;
using Exposure = Memory::Exposure;
using Suggestions = std::vector<Memory::Suggestion>;
using Source = PinyinPredictionSource;

#define CHECK(c)                                                               \
    do {                                                                       \
        if (!(c)) {                                                            \
            std::cerr << __LINE__ << ": " #c "\n";                             \
            std::exit(1);                                                      \
        }                                                                      \
    } while (false)

static Ctx chat{"org.chat", 2, 1800000000, 300};
bool has(const Suggestions &s, std::string_view word) {
    return std::ranges::find(s, word, &Memory::Suggestion::word) != s.end();
}
bool first(const Suggestions &s, std::string_view word) {
    return !s.empty() && s[0].word == word;
}
std::string dashboard(Memory &m) {
    std::ostringstream out;
    m.writeDashboard(out, chat);
    return out.str();
}

void shortcuts() {
    PinyinPersonalProfile profile;
    auto &m = profile.habits();
    auto ctx = chat;
    CHECK(!m.commit({}, "", "姓名", "xing'ming", "xm", {}));
    CHECK(m.commit(ctx, "", "姓名", "xing'ming", "xm", {}));
    CHECK(has(m.complete(ctx, "", "xm"), "姓名"));
    CHECK(!m.complete(ctx, "", "xm")[0].promote);
    // Single incidental word pair must not hijack next-word prediction.
    CHECK(m.commit(ctx, "今天", "手机", "shou'ji", "sj", {}));
    CHECK(!has(m.complete(ctx, "今天"), "手机"));
    CHECK(m.complete(ctx, "", "x").empty());
    CHECK(m.complete(ctx, "", "xn").empty());
    auto later = ctx;
    later.now += 601;
    CHECK(m.complete(later, "", "xm").empty());
    std::stringstream tmp;
    m.save(tmp);
    CHECK(tmp.str().find("姓名") == std::string::npos);
    m.clearSession();
    CHECK(m.size() == 0);
    for (int i = 0; i < 4; ++i) {
        m.commit(ctx, "新建", "项目", "xiang'mu", "xiangmu", {});
        m.commit(ctx, "下周去", "厦门", "xia'men", "xm", {});
        m.commit(ctx, "我换了", "小米", "xiao'mi", "xm", {});
    }
    CHECK(m.complete(ctx, "", "xm").size() == 3);
    CHECK(first(m.complete(ctx, "新建", "xm"), "项目"));
    CHECK(first(m.complete(ctx, "下周去", "xm"), "厦门"));
    CHECK(first(m.complete(ctx, "我换了", "xm"), "小米"));
    CHECK(first(m.complete(ctx, "新建", "xmu"), "项目"));
    CHECK(first(m.complete(ctx, "新建", "xiangm"), "项目"));
    CHECK(first(m.complete(ctx, "新建", "xiangmu"), "项目"));
    CHECK(m.complete(ctx, "新建", "xm")[0].promote);
    CHECK(!m.complete(ctx, "", "xm")[0].promote);
    auto topic = m.complete(
        ctx, "", "xm", [](auto word) { return word == "项目" ? .55f : 0.f; });
    CHECK(first(topic, "项目") && (topic.front().reasons & Memory::Topic));
    CHECK(dashboard(m).find("\"flags\":49") != std::string::npos);
    auto other = ctx;
    other.app = "org.other";
    CHECK(m.complete(other, "新建", "xm").empty());
    other = ctx;
    other.role = 1;
    CHECK(m.complete(other, "新建", "xm").empty());
    for (int i = 0; i < 2; ++i) {
        m.commit(ctx, "", "我知道了", "wo'zhi'dao'le", "wzl", {});
    }
    CHECK(first(m.complete(ctx, "", "wzl"), "我知道了"));
    std::stringstream file;
    profile.save(file);
    PinyinPersonalProfile reloaded;
    reloaded.load(file);
    auto &r = reloaded.habits();
    CHECK(r.size() == m.size());
    CHECK(first(r.complete(ctx, "新建", "xm"), "项目"));
    r.forget("项目");
    CHECK(!has(r.complete(ctx, "新建", "xm"), "项目"));
    CHECK(has(r.complete(ctx, "", "xm"), "小米"));
    r.mergeApp("org.chat", "org.office");
    CHECK(r.complete(ctx, "", "xm").empty());
    ctx.app = "org.office";
    CHECK(has(r.complete(ctx, "", "xm"), "小米"));
    reloaded.setActiveApp(ctx.app);
    reloaded.clearAppProfile(ctx.app);
    CHECK(r.size() == 0);
}

void sequences() {
    Memory m;
    auto ctx = chat;
    for (int i = 0; i < 4; ++i) {
        m.commit(ctx, "", "我", "wo", "wo", {});
        m.commit(ctx, "我", "等一下", "deng'yi'xia", "dyx", {});
        m.commit(ctx, "我等一下", "就", "jiu", "j", {});
        m.commit(ctx, "一下就", "过去了", "guo'qu'le", "gql", {});
        ctx.now += 100;
    }
    CHECK(has(m.complete(ctx, "我"), "等一下就过去了"));
    CHECK(!has(m.complete(ctx, "我等"), "一下就过去了"));
    CHECK(has(m.complete(ctx, "我等一下"), "就过去了"));
    CHECK(has(m.complete(ctx, "我等一下", "j"), "就过去了"));
    CHECK(has(m.complete(ctx, "就", "gql"), "过去了"));
    CHECK(!has(m.complete(ctx, "我等一下", "b"), "就过去了"));
    CHECK(!has(m.complete(ctx, "我等一下"), "我等一下就过去了"));
    const auto partial = m.complete(ctx, "", "wd");
    CHECK(first(partial, "我等一下就过去了"));
    CHECK(partial.size() == 1 && partial.front().partial &&
          !partial.front().promote);
    auto before = m.size();
    CHECK(!m.commit(ctx, "", "123456", "", "", {}));
    CHECK(!m.commit(ctx, "", "a.b@c.com", "", "", {}));
    CHECK(!m.commit(ctx, "", "https://ab", "", "", {}));
    CHECK(!m.commit(ctx, "", "\xff", "", "", {}));
    CHECK(before == m.size());
    m.commit(ctx, "升级", "GitHub", "", "", {});
    m.commit(ctx, "升级", "GitHub", "", "", {});
    CHECK(first(m.complete(ctx, "升级"), "GitHub"));
    CHECK(m.complete(ctx, "升级", "gi").empty());
    m.commit(ctx, "", "𠀀人", "he'ren", "hr", {});
    CHECK(first(m.complete(ctx, "", "hr"), "𠀀人"));
    m.setOption("phrases", false);
    CHECK(m.complete(ctx, "我等一下").empty());
    CHECK(m.complete(ctx, "", "wdyxjgql").empty());
    m.setOption("enabled", false);
    CHECK(m.complete(ctx, "", "dyx").empty());
    CHECK(!m.commit(ctx, "新建", "项目", "xiang'mu", "xm", {}));
    m.clear();
    CHECK(!m.options().enabled && m.size() == 0);
    m.setOption("enabled", true);
    m.setOption("phrases", true);
    for (int i = 0; i < 3; ++i) {
        m.commit(ctx, "", "好的", "hao'de", "hd", {});
        ctx.now += 60;
        m.commit(ctx, "好的", "知道", "zhi'dao", "zd", {});
    }
    CHECK(!has(m.complete(ctx, "", "hdzd"), "好的知道"));
}

void decay() {
    Memory m;
    auto ctx = chat;
    for (int i = 0; i < 4; ++i) {
        m.commit(ctx, "我到", "公司了", "gong'si'le", "gsl", {});
        ++ctx.day;
        ctx.now += 86400;
    }
    CHECK(first(m.complete(ctx, "我到"), "公司了"));
    ctx.now += 500ULL * 86400;
    CHECK(m.complete(ctx, "我到").empty());
}

void feedback() {
    Memory m;
    auto ctx = chat;
    for (int i = 0; i < 3; ++i)
        m.commit(ctx, "新建", "项目", "xiang'mu", "xm", {});
    Exposure e;
    e.context = ctx;
    e.generation = m.generation();
    e.personal = m.complete(ctx, "新建");
    CHECK(first(e.personal, "项目"));
    e.baseline = {"文件", "文档", "目录"};
    e.displayed = {"项目", "文件", "文档"};
    auto n = m.commit(ctx, "新建", "项目", "xiang'mu", "xm", e);
    CHECK(dashboard(m).find("\"manual\":1") != std::string::npos);
    CHECK(dashboard(m).find("\"picked\":0") != std::string::npos);
    CHECK(dashboard(m).find("\"saved\":0") != std::string::npos);
    CHECK(m.undo(n, ctx));
    CHECK(!m.undo(n, ctx));
    CHECK(dashboard(m).find("\"trials\":0") != std::string::npos);
    n = m.commit(ctx, "新建", "项目", "", "", e, true);
    CHECK(dashboard(m).find("\"picked\":1") != std::string::npos);
    CHECK(dashboard(m).find("\"saved\":6") != std::string::npos);
    CHECK(m.undo(n, ctx));
    CHECK(dashboard(m).find("\"undos\":1") != std::string::npos);
    CHECK(dashboard(m).find("\"saved\":0") != std::string::npos);
    auto reduced = m.complete(ctx, "新建");
    CHECK(reduced.empty() || reduced.front().score < e.personal.front().score);
    n = m.commit(ctx, "", "示例", "shi'li", "sl", {});
    m.forget("示例");
    CHECK(!m.undo(n, ctx));
    CHECK(!has(m.complete(ctx, "", "sl"), "示例"));
    m.clear();
    m.commit(ctx, "新建", "项目", "xiang'mu", "xm", e);
    CHECK(dashboard(m).find("\"trials\":0") != std::string::npos);

    // Zero-prefix opener chips must NOT self-reinforce or synthesize habits;
    // genuine turn-start manual commits build openers, and undoing an accepted
    // opener penalizes its score.
    m.acceptOpener(ctx, "早上好");
    m.acceptOpener(ctx, "早上好");
    CHECK(!has(m.openers(ctx, 4), "早上好"));
    for (int i = 0; i < 2; ++i) {
        m.commit(ctx, "", "早上好", "zao'shang'hao", "zsh", {}, false, nullptr,
                 /*isTurnStart=*/true);
    }
    auto opsBefore = m.openers(ctx, 4);
    CHECK(has(opsBefore, "早上好"));
    const float opScoreBefore = opsBefore.front().score;
    const uint64_t opId = m.acceptOpener(ctx, "早上好");
    CHECK(opId != 0);
    auto opsAfterTap = m.openers(ctx, 4);
    CHECK(has(opsAfterTap, "早上好"));
    CHECK(opsAfterTap.front().score <= opScoreBefore + 1e-4f);
    CHECK(m.undo(opId, ctx));
    auto opsAfterUndo = m.openers(ctx, 4);
    CHECK(opsAfterUndo.empty() || opsAfterUndo.front().score < opScoreBefore);
}

void changingPreference() {
    Memory m;
    auto ctx = chat;
    for (int i = 0; i < 16; ++i) {
        m.commit(ctx, "选择", "项目", "xiang'mu", "xm", {});
        m.commit(ctx, "新建", "项目", "xiang'mu", "xm", {});
    }
    auto choose = [&](const std::string &before) {
        Exposure e;
        e.context = ctx;
        e.generation = m.generation();
        e.predict = false;
        e.personal = m.complete(ctx, before, "xm");
        e.displayed = {"项目", "姓名", "小米"};
        return m.commit(ctx, before, "姓名", "xing'ming", "xm", {}, false, &e);
    };
    const auto old = m.complete(ctx, "选择", "xm").front().score;
    CHECK(m.undo(choose("选择"), ctx));
    CHECK(m.complete(ctx, "选择", "xm").front().score == old);
    for (int i = 0; i < 4; ++i)
        choose("选择");
    CHECK(first(m.complete(ctx, "选择", "xm"), "姓名"));
    CHECK(first(m.complete(ctx, "新建", "xm"), "项目"));
    for (int i = 0; i < 3; ++i)
        m.commit(ctx, "他喜欢", "春天", "chun'tian", "ct", {});
    CHECK(first(m.complete(ctx, "我喜欢"), "春天"));
    CHECK(!has(m.complete(ctx, "很欢"), "春天"));
    m.setOption("shortcuts", false);
    CHECK(m.complete(ctx, "新建", "xm").empty());
    CHECK(!m.complete(ctx, "新建").empty());
}

void legacy() {
    PinyinPersonalProfile p;
    p.setActiveApp("org.chat");
    p.setActiveInputRole(InputRole::ShortMessage);
    // Loading legacy V8 records containing retired tags (NB/NT/OV/CO/C/AB/GW/DP)
    // must gracefully skip retired rows while keeping valid H4/P/AP entries.
    std::istringstream mixed(
        "LIBIME_PERSONAL_V8\n"
        "T\t24\n"
        "GW\t0.85\n"
        "OV\tni'hao\t你好\t0.8\t10\t0\n"
        "NB\torg.chat\t喜欢\t春天\t2.0\t10\t0\n"
        "CO\t显卡\t帧率\t2.5\t10\t0\n"
        "AB\twkl\two'kan'le\t我看了\t2\t10\t0\n"
        "P\tni'hao\t你好\t2.0\t1.0\t20\t0\n"
        "H4\tentry x 1 \"abc\" \"bad'\" \"ab\" \"\" "
        "20 2 1 1 1 2 1 0 0 0 0 0 0 0 0 0\n"
        "H4\toptions 1 1 0 1\n");
    p.load(mixed);
    CHECK(p.candidatePrefCount() == 1);
    CHECK(p.habits().size() == 0 && !p.habits().options().phrases);
}

void auditRegressions() {
    // 1) P0 #4: Backward NTP clock step must never wipe durable habit memory
    {
        Memory m;
        auto ctx = chat;
        for (int i = 0; i < 4; ++i) {
            m.commit(ctx, "新建", "项目", "xiang'mu", "xm", {});
            ++ctx.day;
            ctx.now += 86400;
        }
        CHECK(first(m.complete(ctx, "新建", "xm"), "项目"));
        // Step clock backwards by 60s
        ctx.now -= 60;
        CHECK(first(m.complete(ctx, "新建", "xm"), "项目"));
        const float preScore = m.complete(ctx, "新建", "xm").front().score;
        m.commit(ctx, "新建", "项目", "xiang'mu", "xm", {});
        CHECK(m.complete(ctx, "新建", "xm").front().score >= preScore);
    }

    // 2) P1 #10: reconsider() must penalize promoted Shortcut even when prefix is
    //    non-empty, AND penalize suffix-matched ContextMatch entries!
    {
        Memory m;
        auto ctx = chat;
        for (int i = 0; i < 6; ++i) {
            m.commit(ctx, "", "小米", "xiao'mi", "xm", {});
        }
        const auto orig = m.complete(ctx, "新建", "xm");
        CHECK(first(orig, "小米") && orig.front().promote);
        const float preScore = orig.front().score;
        Exposure comp;
        comp.context = ctx;
        comp.generation = m.generation();
        comp.predict = false;
        comp.personal = orig;
        comp.displayed = {"小米", "项目"};
        m.commit(ctx, "新建", "项目", "xiang'mu", "xm", {}, false, &comp);
        const auto after = m.complete(ctx, "", "xm");
        CHECK(!after.empty() && after.front().score < preScore - 0.5f);

        // Suffix-matched contextual reconsider: trained on "他喜欢" -> "春天",
        // skipped on "我喜欢" -> user picks "春风"
        for (int i = 0; i < 6; ++i) {
            m.commit(ctx, "他喜欢", "春天", "chun'tian", "ct", {});
        }
        const auto prePred = m.complete(ctx, "我喜欢");
        CHECK(first(prePred, "春天"));
        const float prePredScore = prePred.front().score;
        const auto ctxSug = m.complete(ctx, "我喜欢", "ct");
        CHECK(first(ctxSug, "春天") && ctxSug.front().promote);
        const float preCtxScore = ctxSug.front().score;
        Exposure ctxComp;
        ctxComp.context = ctx;
        ctxComp.generation = m.generation();
        ctxComp.predict = false;
        ctxComp.personal = ctxSug;
        ctxComp.displayed = {"春天", "春田"};
        m.commit(ctx, "我喜欢", "春田", "chun'tian", "ct", {}, false, &ctxComp);
        const auto afterPred = m.complete(ctx, "我喜欢");
        auto predSpring =
            std::ranges::find(afterPred, "春天", &Memory::Suggestion::word);
        CHECK(predSpring == afterPred.end() ||
              predSpring->score < prePredScore - 0.8f);
        const auto afterCtx = m.complete(ctx, "我喜欢", "ct");
        auto springIt =
            std::ranges::find(afterCtx, "春天", &Memory::Suggestion::word);
        CHECK(springIt == afterCtx.end() || springIt->score < preCtxScore - 0.25f);
    }

    // 3) P1 #10: inferredAppInputRole must NOT flip normal LongText apps to ShortMessage
    {
        PinyinPersonalProfile p;
        p.setActiveApp("org.notes.editor");
        p.setActiveInputRole(InputRole::LongText);
        for (int i = 0; i < 20; ++i) {
            p.beginCommitTick();
            p.recordCommitStats("org.notes.editor", "今天", 0);
        }
        CHECK(p.inferredAppInputRole("org.notes.editor", InputRole::LongText) ==
              InputRole::LongText);
    }

    // 4) P2 #11: Turn-start openers work with shortcuts disabled, persist,
    //    and acceptOpener supports undo without self-reinforcing.
    {
        Memory m;
        auto ctx = chat;
        m.setOption("shortcuts", false);
        for (int i = 0; i < 2; ++i) {
            m.commit(ctx, "", "早上好", "zao'shang'hao", "zsh", {}, false,
                     nullptr, /*isTurnStart=*/true);
        }
        CHECK(has(m.openers(ctx, 4), "早上好"));
        std::stringstream ss;
        m.save(ss);
        Memory reloaded;
        std::string line;
        while (std::getline(ss, line)) {
            if (line.starts_with("H4\t")) {
                std::istringstream iss(line.substr(3));
                reloaded.loadRecord(iss);
            }
        }
        CHECK(has(reloaded.openers(ctx, 4), "早上好"));
        const uint64_t undoId = m.acceptOpener(ctx, "早上好");
        CHECK(undoId != 0);
        CHECK(m.undo(undoId, ctx));
    }
}

static long peakKb() {
#ifdef __ANDROID__
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0)
        return usage.ru_maxrss;
#endif
    return 0;
}

// Exercise the most crowded abbreviation bucket and a saturated next-word
// bucket. The generated homophones are deliberately synthetic, not a corpus.
void benchmark() {
    using Clock = std::chrono::steady_clock;
    auto measure = [](auto start) {
        return std::chrono::duration<double, std::micro>(Clock::now() - start)
            .count();
    };
    const auto base = peakKb();
    Memory m;
    auto ctx = chat;
    std::vector<double> commits, complete, predict;
    for (int app = 0; app < 31; ++app) {
        ctx.app = "org.example." + std::to_string(app);
        for (int n = 0; n < 96; ++n) {
            const auto word = fcitx::utf8::UCS4ToUTF8(0x4e00 + n) + "目";
            for (int i = 0; i < 3; ++i) {
                ++ctx.now;
                const auto start = Clock::now();
                m.commit(ctx, "新建", word, "xiang'mu", "xm", {});
                commits.push_back(measure(start));
                CHECK(m.size() <= 4096);
            }
        }
    }
    CHECK(m.size() > 3500);
    size_t hits = 0;
    for (int i = 0; i < 3200; ++i) {
        auto start = Clock::now();
        auto c = m.complete(ctx, "新建", i % 2 ? "xm" : "xiangm");
        if (i >= 200)
            complete.push_back(measure(start));
        hits += c.size();
        start = Clock::now();
        c = m.complete(ctx, "新建");
        if (i >= 200)
            predict.push_back(measure(start));
        hits += c.size();
    }
    CHECK(hits == 3200 * 6);
    const auto extra = peakKb() - base;
    std::ostringstream profile;
    m.save(profile);
    std::cout << "[HABITS] entries=" << m.size()
              << " serialized_bytes=" << profile.str().size()
              << " peak_rss_delta_KiB=" << extra << '\n';
    auto report = [](auto &times, const char *name) {
        std::ranges::sort(times);
        std::cout << "[HABITS] " << name << " n=" << times.size()
                  << " p50_us=" << times[times.size() / 2]
                  << " p95_us=" << times[times.size() * 95 / 100]
                  << " p99_us=" << times[times.size() * 99 / 100]
                  << " max_us=" << times.back() << '\n';
    };
    report(complete, "spelling");
    report(predict, "next");
    report(commits, "commit");
}

int main(int argc, char **argv) {
    if (argc > 1 && std::string_view(argv[1]) == "--bench") {
        benchmark();
        return 0;
    }
    shortcuts();
    sequences();
    decay();
    feedback();
    changingPreference();
    legacy();
    auditRegressions();
    // Regression: undo suffix matching on long prefix & zh/ch/sh initials
    {
        PinyinHabitMemory m;
        PinyinHabitMemory::Context ctx{"com.chat", 2, 1000, 1, {}};
        PinyinHabitMemory::Exposure emptyExp;
        m.commit(ctx, "我喜欢", "苹果", "ping'guo", "pg", emptyExp);
        m.commit(ctx, "我喜欢", "苹果", "ping'guo", "pg", emptyExp);
        // Recall after longer prefix ending in "我喜欢"
        auto items = m.complete(ctx, "今天早上我喜欢", "");
        FCITX_ASSERT(!items.empty());
        PinyinHabitMemory::Exposure exp;
        exp.personal = items;
        exp.displayed = {items.front().word};
        exp.baseline = {"香蕉"};
        exp.context = ctx;
        exp.predict = true;
        exp.generation = m.generation();
        // Accept first suggestion then undo with longer prefix
        auto uid = m.commit(ctx, "今天早上我喜欢", items.front().word, "ping'guo",
                            "", exp, /*prediction=*/true);
        FCITX_ASSERT(uid != 0);
        FCITX_ASSERT(m.undo(uid, ctx));
        // Double-letter initial "zhg" for "zhong'guo" must not be treated as
        // an abnormal composite shortcut.
        auto id = m.commit(ctx, "", "中国", "zhong'guo", "zhg", emptyExp);
        FCITX_ASSERT(id != 0);
        auto zhgItems = m.complete(ctx, "", "zhg");
        FCITX_ASSERT(!zhgItems.empty());
    }
    // Evolution regressions: '*' metric protection, isTurnStart openers,
    // forgetOpener, mixed alphanumeric tokens, and backoffApp fallback.
    {
        PinyinHabitMemory m;
        PinyinHabitMemory::Exposure emptyExp;
        PinyinHabitMemory::Context sharedCtx{"*", 2, 1000, 1, {}};
        // Establish a strong shared habit and opener
        for (int i = 0; i < 4; ++i) {
            m.commit(sharedCtx, "", "晚上好", "wan'shang'hao", "wsh", emptyExp,
                     false, nullptr, /*isTurnStart=*/true);
            m.commit(sharedCtx, "", "好的收到", "hao'de'shou'dao", "hdsd",
                     emptyExp, false, nullptr, /*isTurnStart=*/false);
            m.commit(sharedCtx, "今天", "顺便说下", "shun'bian'shuo'xia", "",
                     emptyExp, false, nullptr, /*isTurnStart=*/false);
        }
        // Flood > 200 distinct apps to verify '*' metric slot is never evicted
        for (int a = 0; a < 210; ++a) {
            PinyinHabitMemory::Context c{"com.app." + std::to_string(a), 2,
                                         2000ULL + static_cast<uint64_t>(a), 1,
                                         {}};
            PinyinHabitMemory::Exposure e;
            e.displayed = {"你好"};
            e.baseline = {"其他"};
            e.context = c;
            e.generation = m.generation();
            m.commit(c, "", "你好", "ni'hao", "nh", e, false, nullptr, true);
        }
        // Start-of-turn opener must outrank mid-sentence phrase
        auto ops = m.openers(sharedCtx, 4);
        FCITX_ASSERT(!ops.empty() && ops.front().word == "晚上好");
        // acceptOpener must NOT cross-contaminate 'A' shortcuts
        auto accId = m.acceptOpener(sharedCtx, "收到谢谢");
        FCITX_ASSERT(accId != 0);
        // forgetOpener removes opener from openers()
        FCITX_ASSERT(m.forgetOpener(sharedCtx, "晚上好"));
        auto opsAfterForget = m.openers(sharedCtx, 6);
        for (const auto &o : opsAfterForget) {
            FCITX_ASSERT(o.word != "晚上好");
        }
        // Mixed alphanumeric/symbol words accepted by safeWord
        PinyinHabitMemory::Context devCtx{"com.dev", 2, 3000, 2, "*"};
        for (int i = 0; i < 3; ++i) {
            m.commit(devCtx, "升级", "GPT4", "", "", emptyExp, false, nullptr,
                     false);
            m.commit(devCtx, "明年", "2026年", "", "", emptyExp, false, nullptr,
                     false);
        }
        auto gptSug = m.complete(devCtx, "升级", "");
        FCITX_ASSERT(!gptSug.empty() && gptSug.front().word == "GPT4");
        auto yrSug = m.complete(devCtx, "明年", "");
        FCITX_ASSERT(!yrSug.empty() && yrSug.front().word == "2026年");
        // Hierarchical backoffApp="*" finds shared shortcut when isolated app has none
        auto backoffSug = m.complete(devCtx, "", "hdsd");
        FCITX_ASSERT(!backoffSug.empty() && backoffSug.front().word == "好的收到");

        // forgetOpener suppresses opener from openers() while preserving 'A*' shortcut
        auto wshShortcut = m.complete(sharedCtx, "", "wsh");
        FCITX_ASSERT(!wshShortcut.empty() && wshShortcut.front().word == "晚上好");

        // AdaptiveOrder batch-size invariance & exact-token forget
        PinyinHabitMemory ao;
        ao.setOption("variableOrder", true);
        PinyinHabitMemory::Context aCtx{"org.batch", 2, 5000, 1, {}};
        for (int i = 0; i < 3; ++i) {
            ao.breakSequence();
            aCtx.penultimate = "";
            aCtx.previous = "";
            ao.commit(aCtx, "", "明天", "ming'tian", "", emptyExp);
            aCtx.previous = "明天";
            ao.commit(aCtx, "明天", "出发", "chu'fa", "", emptyExp);
        }
        ao.breakSequence();
        aCtx.penultimate = "";
        aCtx.previous = "";
        ao.commit(aCtx, "", "明天", "ming'tian", "", emptyExp);
        aCtx.previous = "明天";
        const std::string_view oneWord[] = {"出发"};
        const std::string_view manyWords[] = {"出发", "睡觉", "吃饭", "回家", "开会"};
        float b1[1]{0.f}, b5[5]{0.f, 0.f, 0.f, 0.f, 0.f};
        ao.scoreCandidatesBatch(aCtx, "明天", oneWord, {}, b1);
        ao.scoreCandidatesBatch(aCtx, "明天", manyWords, {}, b5);
        FCITX_ASSERT(b1[0] > 0.1f);
        FCITX_ASSERT(std::abs(b1[0] - b5[0]) < 1e-4f);
        // Forgetting substring "天" must NOT delete exact token "明天" in AdaptiveOrder
        ao.forget("天");
        aCtx.penultimate = "";
        aCtx.previous = "";
        ao.commit(aCtx, "", "明天", "ming'tian", "", emptyExp);
        aCtx.previous = "明天";
        float bAfter[1]{0.f};
        ao.scoreCandidatesBatch(aCtx, "明天", oneWord, {}, bAfter);
        FCITX_ASSERT(bAfter[0] > 0.1f);
        // Forgetting exact token "明天" DOES delete it
        ao.forget("明天");
        aCtx.previous = "";
        ao.commit(aCtx, "", "明天", "ming'tian", "", emptyExp);
        aCtx.previous = "明天";
        float bErased[1]{0.f};
        ao.scoreCandidatesBatch(aCtx, "明天", oneWord, {}, bErased);
        FCITX_ASSERT(bErased[0] == 0.f);
    }
    std::cout << "Habit tests passed\n";
    return 0;
}
