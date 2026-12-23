/*
 * SPDX-FileCopyrightText: 2017-2017 CSSlayer <wengxt@gmail.com>
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include "prediction.h"
#include <algorithm>
#ifdef MIO_ENABLE_SMART_LEARNING
#include <cmath>
#endif
#include <cstddef>
#ifdef MIO_ENABLE_SMART_LEARNING
#include <cstdint>
#endif
#include <memory>
#include <string>
#ifdef MIO_ENABLE_SMART_LEARNING
#include <string_view>
#endif
#include <unordered_set>
#include <utility>
#include <vector>
#include <fcitx-utils/macros.h>
#include "datrie.h"
#include "historybigram.h"
#include "languagemodel.h"
#include "predictionfilter_p.h"
#ifdef MIO_ENABLE_SMART_LEARNING
#include "userlanguagemodel.h"
#endif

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
#ifdef MIO_ENABLE_SMART_LEARNING
    // Keep HistoryBigram quota bounded so one-off recent words cannot crowd out
    // fluent static LM continuations from the .predict trie.
    const size_t userBudget =
        realMaxSize > 0
            ? std::min<size_t>(std::max<size_t>(realMaxSize / 3, 8), 16)
            : 0;
    const size_t staticBudget = realMaxSize * 2;
#else
    // Search more get less.
    size_t maxSize = realMaxSize * 2;
#endif
    std::unordered_set<std::string> words;
#ifdef MIO_ENABLE_SMART_LEARNING
    std::unordered_set<std::string> staticWords;
    if (realMaxSize > 0) {
        words.reserve(userBudget + staticBudget);
        staticWords.reserve(staticBudget);
    }

    if (d->bigram_) {
        d->bigram_->fillPredict(words, sentence, userBudget);
    }
#endif

    if (auto file = d->model_->languageModelFile()) {
        std::string search = "<unk>";
        if (!sentence.empty()) {
            search = sentence.back();
        }
        search += "|";
        const auto &trie = file->predictionTrie();
#ifdef MIO_ENABLE_SMART_LEARNING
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
                              &sentence, staticBudget, scanLimit,
                              &scanned](DATrie<float>::value_type val,
                                        size_t len,
                                        DATrie<float>::position_type pos) {
#else
        trie.foreach(search, [&trie, &words,
                              maxSize](DATrie<float>::value_type, size_t len,
                                       DATrie<float>::position_type pos) {
#endif
            std::string buf;
            trie.suffix(buf, len, pos);
#ifdef MIO_ENABLE_SMART_LEARNING
            if (prediction_filter::isInvalidPredictionTarget(buf) ||
                prediction_filter::isImmediateEchoForSentence(sentence, buf)) {
                ++scanned;
                return scanLimit == 0 || scanned < scanLimit;
            }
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
#else
            words.emplace(std::move(buf));

            return maxSize <= 0 || words.size() < maxSize;
#endif
        });
#ifdef MIO_ENABLE_SMART_LEARNING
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
#endif
    }

#ifdef MIO_ENABLE_SMART_LEARNING
    // Score predictions primarily by static LM conditional fluency instead of
    // UserLanguageModel::score (whose 0.36 historyWeight + 128-entry hot pool
    // would otherwise push any 1-hit recent bigram above fluent static words).
    // Confirmed repeated bigrams receive a smooth, bounded log boost.
    const std::string_view prevWord =
        !sentence.empty() ? std::string_view(sentence.back())
                          : std::string_view{};
    const bool prevIsFnWord =
        !prevWord.empty() &&
        prediction_filter::isHighEntropyFunctionWord(prevWord);
    const auto *userLm = dynamic_cast<const UserLanguageModel *>(d->model_);
    const State &evalState =
        (userLm && userLm->useOnlyUnigram()) ? d->model_->nullState() : state;
#else
    if (d->bigram_) {
        d->bigram_->fillPredict(words, sentence, maxSize);
    }

#endif
    std::vector<std::pair<std::string, float>> temps;
#ifdef MIO_ENABLE_SMART_LEARNING
    temps.reserve(words.size());
    for (const auto &word : words) {
        if (prediction_filter::isInvalidPredictionTarget(word) ||
            prediction_filter::isImmediateEchoForSentence(sentence, word)) {
            continue;
        }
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
                const int32_t minOovBi = prevIsFnWord ? 4 : 3;
                if (rawBi < minOovBi) {
                    continue;
                }
                const float oovBoost =
                    std::min(0.75F,
                             0.25F * std::log1p(static_cast<float>(rawBi - 2))) +
                    recencyBonus;
                score = std::max(score, -4.5F) +
                        (prevIsFnWord ? std::min(0.15F, oovBoost) : oovBoost);
            } else if (!fromStatic && rawBi < (prevIsFnWord ? 4 : 2)) {
                // One-off HistoryBigram pairs (and noisy <4-hit pairs after
                // high-entropy function words) absent from the static .predict
                // trie must not pollute next-word predictions.
                continue;
            } else if (rawBi == 1) {
                const float boost = 0.06F + recencyBonus * 0.35F;
                score += prevIsFnWord ? std::min(0.08F, boost) : boost;
            } else if (rawBi >= 2) {
                const float boost =
                    std::min(0.75F,
                             0.25F * std::log1p(static_cast<float>(rawBi - 1))) +
                    recencyBonus;
                score += prevIsFnWord ? std::min(0.15F, boost) : boost;
            }
        } else if (isStaticOov) {
            continue;
        }
        if (prediction_filter::isShortWindowContentEcho(sentence, word)) {
            if (!fromStatic) {
                continue;
            }
            score -= 0.85F;
        }
        temps.emplace_back(word, score);
#else
    for (auto word : words) {
        auto score = d->model_->singleWordScore(state, word);
        temps.emplace_back(std::move(word), score);
#endif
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
