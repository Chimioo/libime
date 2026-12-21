/*
 * SPDX-FileCopyrightText: 2017-2017 CSSlayer <wengxt@gmail.com>
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include "prediction.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>
#include <fcitx-utils/macros.h>
#include "datrie.h"
#include "historybigram.h"
#include "languagemodel.h"
#include "userlanguagemodel.h"

namespace libime {

class PredictionPrivate {
public:
    const LanguageModel *model_ = nullptr;
    const HistoryBigram *bigram_ = nullptr;
};

Prediction::Prediction() : d_ptr(std::make_unique<PredictionPrivate>()) {}

Prediction::~Prediction() = default;

void Prediction::setLanguageModel(const LanguageModel *model) {
    FCITX_D();
    d->model_ = model;
}

void Prediction::setHistoryBigram(const HistoryBigram *bigram) {
    FCITX_D();
    d->bigram_ = bigram;
}

const LanguageModel *Prediction::model() const {
    FCITX_D();
    return d->model_;
}

const HistoryBigram *Prediction::historyBigram() const {
    FCITX_D();
    return d->bigram_;
}

std::vector<std::string>
Prediction::predict(const std::vector<std::string> &sentence,
                    size_t realMaxSize) {
    FCITX_D();
    if (!d->model_) {
        return {};
    }

    State state = d->model_->nullState();
    State outState;
    std::vector<WordNode> nodes;
    nodes.reserve(sentence.size());
    for (const auto &word : sentence) {
        auto idx = d->model_->index(word);
        nodes.emplace_back(word, idx);
        d->model_->score(state, nodes.back(), outState);
        state = outState;
    }
    return predict(state, sentence, realMaxSize);
}

std::vector<std::pair<std::string, float>>
Prediction::predictWithScore(const State &state,
                             const std::vector<std::string> &sentence,
                             size_t realMaxSize) {
    FCITX_D();
    if (!d->model_) {
        return {};
    }
    // Keep HistoryBigram quota bounded so one-off recent words cannot crowd out
    // fluent static LM continuations from the .predict trie.
    const size_t userBudget =
        realMaxSize > 0
            ? std::min<size_t>(std::max<size_t>(realMaxSize / 3, 8), 16)
            : 0;
    const size_t staticBudget = realMaxSize * 2;
    std::unordered_set<std::string> words;
    std::unordered_set<std::string> staticWords;
    if (realMaxSize > 0) {
        words.reserve(userBudget + staticBudget);
        staticWords.reserve(staticBudget);
    }

    if (d->bigram_) {
        d->bigram_->fillPredict(words, sentence, userBudget);
    }

    if (auto file = d->model_->languageModelFile()) {
        std::string search = "<unk>";
        if (!sentence.empty()) {
            search = sentence.back();
        }
        search += "|";
        const auto &trie = file->predictionTrie();
        // Scan beyond staticBudget and keep the highest-scoring trie entries
        // instead of stopping at UTF-8 lexicographically smallest words.
        const size_t scanLimit =
            staticBudget > 0 ? std::max<size_t>(staticBudget * 16, 1024) : 0;
        std::vector<std::pair<float, std::string>> staticPool;
        if (staticBudget > 0) {
            staticPool.reserve(std::min<size_t>(scanLimit, 512));
        }
        size_t scanned = 0;
        trie.foreach(search, [&trie, &words, &staticWords, &staticPool,
                              staticBudget, scanLimit,
                              &scanned](DATrie<float>::value_type val,
                                        size_t len,
                                        DATrie<float>::position_type pos) {
            std::string buf;
            trie.suffix(buf, len, pos);
            staticWords.insert(buf);
            if (!words.contains(buf)) {
                if (staticBudget == 0) {
                    words.emplace(std::move(buf));
                } else {
                    staticPool.emplace_back(val, std::move(buf));
                }
            }
            ++scanned;
            return scanLimit == 0 || scanned < scanLimit;
        });
        if (staticBudget > 0 && !staticPool.empty()) {
            if (staticPool.size() > staticBudget) {
                std::nth_element(
                    staticPool.begin(),
                    staticPool.begin() + staticBudget,
                    staticPool.end(),
                    [](const auto &lhs, const auto &rhs) {
                        return lhs.first > rhs.first;
                    });
                staticPool.resize(staticBudget);
            }
            for (auto &item : staticPool) {
                words.emplace(std::move(item.second));
            }
        }
    }

    // Score predictions primarily by static LM conditional fluency instead of
    // UserLanguageModel::score (whose 0.36 historyWeight + 128-entry hot pool
    // would otherwise push any 1-hit recent bigram above fluent static words).
    // Confirmed repeated bigrams receive a smooth, bounded log boost.
    const std::string_view prevWord =
        !sentence.empty() ? std::string_view(sentence.back())
                          : std::string_view{};
    const auto *userLm = dynamic_cast<const UserLanguageModel *>(d->model_);
    const State &evalState =
        (userLm && userLm->useOnlyUnigram()) ? d->model_->nullState() : state;
    std::vector<std::pair<std::string, float>> temps;
    temps.reserve(words.size());
    for (const auto &word : words) {
        const bool fromStatic = staticWords.contains(word);
        const int32_t rawBi =
            (d->bigram_ && !prevWord.empty())
                ? d->bigram_->rawBigramFrequency({prevWord, ""}, {word, ""})
                : 0;
        if (!prevWord.empty() && word == prevWord && !fromStatic && rawBi < 2) {
            continue;
        }
        const auto idx = d->model_->index(word);
        const bool isStaticOov = (idx == d->model_->unknown());
        WordNode node(word, idx);
        State dummyOut;
        float score = d->model_->LanguageModel::score(evalState, node, dummyOut);
        if (d->bigram_ && !prevWord.empty()) {
            // Incorporate recency-weighted pool frequency alongside raw count
            // so recent bigrams naturally outrank 6-month-old stale pairs.
            // Pool 0 has poolWeight_[0] = 0.5 / 128 = 1/256 per hit, so
            // weightedBi * 256 recovers effective recent pool-0 hit count.
            const float weightedBi =
                d->bigram_->bigramFrequency({prevWord, ""}, {word, ""});
            const float recentEffHits = weightedBi * 256.0F;
            const float recencyBonus =
                std::min(0.28F, 0.14F * std::log1p(recentEffHits));
            if (isStaticOov) {
                if (rawBi < 3) {
                    continue;
                }
                score = std::max(score, -4.5F) +
                        std::min(0.75F,
                                 0.25F * std::log1p(
                                             static_cast<float>(rawBi - 2))) +
                        recencyBonus;
            } else if (!fromStatic && rawBi < 2) {
                // One-off HistoryBigram pairs absent from the static .predict
                // trie must not pollute next-word predictions.
                continue;
            } else if (rawBi == 1) {
                score += 0.06F + recencyBonus * 0.35F;
            } else if (rawBi >= 2) {
                score += std::min(
                             0.75F,
                             0.25F * std::log1p(static_cast<float>(rawBi - 1))) +
                         recencyBonus;
            }
        } else if (isStaticOov) {
            continue;
        }
        temps.emplace_back(word, score);
    }
    std::sort(temps.begin(), temps.end(), [](auto &lhs, auto &rhs) {
        if (lhs.second != rhs.second) {
            return lhs.second > rhs.second;
        }
        return lhs.first < rhs.first;
    });

    if (realMaxSize && temps.size() > realMaxSize) {
        temps.resize(realMaxSize);
    }
    return temps;
}

std::vector<std::string>
Prediction::predict(const State &state,
                    const std::vector<std::string> &sentence,
                    size_t realMaxSize) {

    auto temps = predictWithScore(state, sentence, realMaxSize);
    std::vector<std::string> result;
    result.reserve(temps.size());
    for (auto &temp : temps) {
        result.emplace_back(std::move(temp.first));
    }
    return result;
}

} // namespace libime
