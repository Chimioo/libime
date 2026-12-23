/*
 * SPDX-FileCopyrightText: 2023-2023 CSSlayer <wengxt@gmail.com>
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include <algorithm>
#include <string>
#include <fcitx-utils/log.h>
#include "libime/core/userlanguagemodel.h"
#include "libime/pinyin/pinyindictionary.h"
#include "libime/pinyin/pinyinencoder.h"
#include "libime/pinyin/pinyinime.h"
#include "libime/pinyin/pinyinpersonalprofile.h"
#include "libime/pinyin/pinyinprediction.h"
#include "testdir.h"

using namespace libime;

namespace fcitx {

LogMessageBuilder &operator<<(LogMessageBuilder &log,
                              PinyinPredictionSource type) {
    switch (type) {
    case PinyinPredictionSource::Dictionary:
        log << "Dict";
        break;
    case PinyinPredictionSource::Model:
        log << "Model";
        break;
    }
    return log;
}

} // namespace fcitx

int main() {
    PinyinIME ime(
        std::make_unique<PinyinDictionary>(),
        std::make_unique<UserLanguageModel>(LIBIME_BINARY_DIR "/data/sc.lm"));
    ime.setNBest(2);
    ime.dict()->load(PinyinDictionary::SystemDict,
                     LIBIME_BINARY_DIR "/data/sc.dict",
                     PinyinDictFormat::Binary);
    ime.model()->history().addWithCode({{"可", "JF"}});
    auto &model = *ime.model();
    auto &dict = *ime.dict();

    PinyinPrediction prediction;
    prediction.setUserLanguageModel(ime.model());
    prediction.setPinyinDictionary(ime.dict());

    auto py = PinyinEncoder::encodeFullPinyin("zhong'guo");
    auto result = prediction.predict(model.nullState(), {"我", "喜欢", "中国"},
                                     {py.data(), py.size()}, 20);
    auto noPyResult = prediction.predict({"我", "喜欢", "中国"}, 20);
    FCITX_ASSERT(result.size() > noPyResult.size())
        << result << " " << noPyResult;

    // Check if word that exists in multiple sub dicts won't generate multiple
    // result.
    py = PinyinEncoder::encodeFullPinyin("guan'xi");
    FCITX_ASSERT(
        dict.lookupWord(PinyinDictionary::SystemDict, "guan'xi'ren", "关系人"));
    dict.addWord(PinyinDictionary::UserDict, "guan'xi'ren", "关系人");
    result = prediction.predict(model.nullState(), {"关系"},
                                {py.data(), py.size()}, 49);
    FCITX_ASSERT(
        std::count_if(result.begin(), result.end(), [](const auto &item) {
            return std::get<std::string>(item) == "人";
        }) == 1);

    // Ephemeral document entities and one-off HistoryBigram pairs must not
    // pollute next-word predictions.
    auto &profile = ime.personalProfile();
    profile.setActiveApp("org.test.pred");
    profile.setActiveInputRole(InputRole::ShortMessage);
    profile.primeEphemeralEntity("量子纠错芯片", 1.8F, 240);
    model.setHistoryWeight(0.36F);
    model.history().add({"喜欢", "香蕉皮"});
    auto cleanPred = prediction.predictWithScore(model.nullState(), {"喜欢"}, {}, 20);
    auto hasWord = [&cleanPred](std::string_view w) {
        return std::any_of(cleanPred.begin(), cleanPred.end(),
                           [w](const auto &item) { return std::get<0>(item) == w; });
    };
    FCITX_ASSERT(!hasWord("量子纠错芯片"));
    FCITX_ASSERT(!hasWord("香蕉皮"));

    // Evolution regressions: setPersonalProfile Mio-HBT reranking + blendHabitsScored monotonicity.
    prediction.setPersonalProfile(&profile);
    auto baseScored = prediction.predictWithScore(model.nullState(), {"我"}, {}, 10);
    FCITX_ASSERT(baseScored.size() >= 3);
    const std::string targetWord = std::get<0>(baseScored.back());
    // Train Mio-HBT strongly on targetWord in this active app
    for (int i = 0; i < 8; ++i) {
        PinyinUserTwin::CommitObservation obs;
        obs.ctx = profile.twinContext();
        obs.word = targetWord;
        profile.userTwin().observeCommit(obs);
    }
    auto twinScored = prediction.predictWithScore(model.nullState(), {"我"}, {}, 10);
    auto rankOf = [](const auto &list, std::string_view w) -> size_t {
        for (size_t i = 0; i < list.size(); ++i) {
            if (std::get<0>(list[i]) == w) return i;
        }
        return list.size();
    };
    FCITX_ASSERT(rankOf(twinScored, targetWord) <= rankOf(baseScored, targetWord));

    // Verify blendHabitsScored keeps candidate scores monotonically non-increasing
    PinyinHabitMemory::Exposure exp;
    PinyinHabitMemory::Suggestion s1;
    s1.word = "自定义短语甲";
    s1.score = 2.6F;
    s1.promote = true;
    PinyinHabitMemory::Suggestion s2;
    s2.word = "自定义短语乙";
    s2.score = 1.1F;
    s2.promote = false;
    exp.personal = {s1, s2};
    PinyinPrediction::blendHabitsScored(twinScored, exp, 12);
    for (size_t i = 1; i < twinScored.size(); ++i) {
        FCITX_ASSERT(std::get<1>(twinScored[i - 1]) >=
                     std::get<1>(twinScored[i]) - 1e-4F);
    }

    // Living already incorporated weak personal evidence. A second pass
    // must not promote it again, even when the word is in the top three.
    using Source = PinyinPredictionSource;
    const PinyinPrediction::ScoredCandidates initial{
        {"甲", -1.0F, Source::Model}, {"乙", -1.1F, Source::Dictionary},
        {"丙", -1.2F, Source::Model}, {"丁", -1.3F, Source::Model}};
    auto ranked = initial;
    PinyinHabitMemory::Exposure weak;
    s1.confirmations = 2;
    s1.reasons = PinyinHabitMemory::ContextMatch;
    s2.word = "乙";
    weak.personal = {s1, s2};
    PinyinPrediction::blendHabitsScored(ranked, weak, 4, true);
    FCITX_ASSERT(ranked.size() == 4 && std::get<0>(ranked[3]) == s1.word);
    FCITX_ASSERT(std::equal(initial.begin(), initial.begin() + 3, ranked.begin()));
    FCITX_ASSERT(weak.baseline.size() == 3 && weak.baseline[1] == "乙");
    ranked = initial;
    weak.personal.front().confirmations = 3;
    PinyinPrediction::blendHabitsScored(ranked, weak, 3, true);
    FCITX_ASSERT(ranked.size() == 3 && std::get<0>(ranked.front()) == s1.word);
    FCITX_ASSERT(std::get<2>(ranked[2]) == Source::Dictionary);
    return 0;
}
