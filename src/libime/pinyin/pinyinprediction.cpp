/*
 * SPDX-FileCopyrightText: 2023-2023 CSSlayer <wengxt@gmail.com>
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#include "pinyinprediction.h"
#include <algorithm>
#ifdef MIO_ENABLE_SMART_LEARNING
#include <array>
#include <cmath>
#endif
#include <cstddef>
#include <iterator>
#include <memory>
#include <string>
#include <string_view>
#include <tuple>
#ifdef MIO_ENABLE_SMART_LEARNING
#include <unordered_map>
#endif
#include <unordered_set>
#include <utility>
#include <vector>
#include <fcitx-utils/macros.h>
#include <fcitx-utils/misc.h>
#include <fcitx-utils/stringutils.h>
#ifdef MIO_ENABLE_SMART_LEARNING
#include <fcitx-utils/utf8.h>
#endif
#include "libime/core/historybigram.h"
#include "libime/core/languagemodel.h"
#include "libime/core/prediction.h"
#include "libime/core/predictionfilter_p.h"
#include "libime/pinyin/pinyindictionary.h"
#ifdef MIO_ENABLE_SMART_LEARNING
#include "libime/pinyin/pinyinpersonalprofile.h"
#endif

namespace libime {

class PinyinPredictionPrivate {
public:
    const PinyinDictionary *dict_ = nullptr;
#ifdef MIO_ENABLE_SMART_LEARNING
    const PinyinPersonalProfile *personal_ = nullptr;
#endif
};

PinyinPrediction::PinyinPrediction()
    : d_ptr(std::make_unique<PinyinPredictionPrivate>()) {}

PinyinPrediction::~PinyinPrediction() {}

#ifdef MIO_ENABLE_SMART_LEARNING
bool PinyinPrediction::isEchoCandidate(std::span<const std::string> sentence,
                                       std::string_view candidate,
                                       bool isDictSuffix) {
    return prediction_filter::isImmediateEchoForSentence(sentence, candidate,
                                                         isDictSuffix);
}

bool PinyinPrediction::isLegalReduplication(std::string_view prev,
                                            std::string_view candidate,
                                            std::string_view prev2) {
    return prediction_filter::isLegalChineseReduplication(prev, candidate,
                                                          prev2);
}

bool PinyinPrediction::isInvalidTarget(std::string_view candidate) {
    return prediction_filter::isInvalidPredictionTarget(candidate);
}

bool PinyinPrediction::blendContinuation(ScoredCandidates &candidates, std::string tail,
                                         size_t limit) {
    const size_t pos = std::min<size_t>(3, candidates.size());
    if (tail.empty() || prediction_filter::isInvalidPredictionTarget(tail) ||
        (limit && pos >= limit)) return false;
    // The current next-word model must agree with the start of a long
    // suggestion. Never promote a dictionary suffix as a standalone reply.
    if (!candidates.empty() && (std::get<2>(candidates.front()) != PinyinPredictionSource::Model ||
                                !tail.starts_with(std::get<0>(candidates.front())))) return false;
    auto existing = std::find_if(candidates.begin(), candidates.end(),
                                 [&](const auto &c) { return std::get<0>(c) == tail; });
    if (existing != candidates.end()) {
        // A dictionary suffix has different selection semantics.
        if (existing <= candidates.begin() + pos ||
            std::get<2>(*existing) != PinyinPredictionSource::Model) return false;
        candidates.erase(existing);
    }
    const float score = pos < candidates.size() ? std::get<1>(candidates[pos])
                        : pos ? std::get<1>(candidates.back()) - 0.1F : -2.0F;
    candidates.emplace(candidates.begin() + pos, std::move(tail), score,
                       PinyinPredictionSource::Model);
    if (limit && candidates.size() > limit) candidates.resize(limit);
    return true;
}

void PinyinPrediction::blendHabitsScored(ScoredCandidates &candidates,
                                         PinyinHabitMemory::Exposure &exposure,
                                         size_t limit, bool livingActive) {
    // Preserve caller-captured pre-personalization baseline when already set.
    if (exposure.baseline.empty()) {
        for (size_t i = 0; i < std::min<size_t>(3, candidates.size()); ++i) {
            exposure.baseline.push_back(std::get<0>(candidates[i]));
        }
    }
    const float topScore =
        candidates.empty() ? -2.0F : std::get<1>(candidates[0]);
    const bool strongCalibratedTop = (!candidates.empty() && topScore >= -0.35F);
    size_t position = 0;
    for (const auto &s : exposure.personal) {
        if (prediction_filter::isInvalidPredictionTarget(s.word) ||
            prediction_filter::isImmediatePredictionEcho(
                exposure.context.previous, exposure.context.penultimate,
                s.word)) {
            continue;
        }
        // With Living, soft habits have already had a chance to rank via
        // personal memory. Only a confirmed contextual phrase can override it.
        const bool deferHabit = livingActive &&
            !(s.promote && s.confirmations >= 3 &&
              (s.reasons & PinyinHabitMemory::ContextMatch));
        // Don't let a borderline Habit entry unconditionally override a very
        // confident calibrated neural top-1 unless it has strong confirmations.
        const bool allowPromoteTop =
            s.promote && !deferHabit &&
            (!strongCalibratedTop ||
             (s.score >= 2.65F && s.confirmations >= 3));
        const size_t minSlot =
            deferHabit ? 3U : allowPromoteTop ? 0U : (s.confirmations > 1 ? 1U : 2U);
        const size_t targetPos = std::max(position, minSlot);
        // Scale lift smoothly by Habit score (decay + context + trust + topic)
        // instead of discarding s.score. Damp slightly if `s` already lives in
        // `candidates` with Topic support (already scored by applyPersonalRerank).
        auto found = std::ranges::find_if(candidates, [&](const auto &item) {
            return std::get<0>(item) == s.word;
        });
        const float topicDamp =
            (found != candidates.end() &&
             (s.reasons & PinyinHabitMemory::Topic) != 0)
                ? 0.72F
                : 1.0F;
        const float scoreScale =
            std::clamp(s.score / 2.20F, 0.55F, 1.45F) * topicDamp;
        if (found != candidates.end() &&
            static_cast<size_t>(found - candidates.begin()) <= targetPos) {
            if (deferHabit) continue;
            size_t curIdx = static_cast<size_t>(found - candidates.begin());
            const float boost =
                (allowPromoteTop ? 0.45F : 0.18F) * scoreScale;
            std::get<1>(*found) += boost;
            // Bubble up cleanly if the boosted score legitimately beat higher
            // entries above `minSlot`, instead of silently clamping it down!
            while (curIdx > minSlot &&
                   std::get<1>(candidates[curIdx]) >
                       std::get<1>(candidates[curIdx - 1])) {
                std::swap(candidates[curIdx], candidates[curIdx - 1]);
                --curIdx;
            }
            position = std::max(position, curIdx + 1);
            continue;
        }
        const auto source = found == candidates.end()
                                ? PinyinPredictionSource::Model
                                : std::get<2>(*found);
        const float existingScore =
            found == candidates.end() ? (topScore - 1.5F) : std::get<1>(*found);
        if (found != candidates.end()) {
            candidates.erase(found);
        }
        const size_t insertPos = std::min(targetPos, candidates.size());
        float targetScore = existingScore;
        if (allowPromoteTop) {
            targetScore = std::max(existingScore + 0.55F * scoreScale,
                                   topScore + 0.20F * scoreScale);
        } else if (insertPos < candidates.size()) {
            const float neighborScore = std::get<1>(candidates[insertPos]);
            targetScore = std::max(existingScore + 0.25F * scoreScale,
                                   neighborScore + 0.08F * scoreScale);
        } else {
            targetScore = std::max(existingScore, topScore - 0.65F);
        }
        candidates.emplace(candidates.begin() + insertPos, s.word, targetScore,
                           source);
        position = insertPos + 1;
    }
    // Enforce non-increasing monotonic scores so downstream Android reranking
    // receives properly ordered baseScores.
    for (size_t i = 1; i < candidates.size(); ++i) {
        if (std::get<1>(candidates[i]) > std::get<1>(candidates[i - 1])) {
            std::get<1>(candidates[i]) =
                std::get<1>(candidates[i - 1]) - 0.005F;
        }
    }
    if (limit && candidates.size() > limit) {
        candidates.resize(limit);
    }
}

#endif
void PinyinPrediction::setPinyinDictionary(const PinyinDictionary *dict) {
    FCITX_D();
    d->dict_ = dict;
}

#ifdef MIO_ENABLE_SMART_LEARNING
void PinyinPrediction::setPersonalProfile(const PinyinPersonalProfile *profile) {
#else
std::vector<std::pair<std::string, PinyinPredictionSource>>
PinyinPrediction::predict(const State &state,
                          const std::vector<std::string> &sentence,
                          std::string_view lastEncodedPinyin, size_t maxSize) {
#endif
    FCITX_D();
#ifdef MIO_ENABLE_SMART_LEARNING
    d->personal_ = profile;
}
#else
    std::vector<std::pair<std::string, PinyinPredictionSource>> finalResult;

    if (lastEncodedPinyin.empty() || sentence.empty()) {
        auto result = Prediction::predictWithScore(state, sentence, maxSize);
        std::ranges::transform(result, std::back_inserter(finalResult),
                               [](std::pair<std::string, float> &value) {
                                   return std::make_pair(
                                       std::move(value.first),
                                       PinyinPredictionSource::Model);
                               });
        return finalResult;
    }
#endif

#ifdef MIO_ENABLE_SMART_LEARNING
PinyinPrediction::ScoredCandidates
PinyinPrediction::predictWithScore(const State &state,
                                   const std::vector<std::string> &sentence,
                                   std::string_view lastEncodedPinyin,
                                   size_t maxSize) {
    FCITX_D();
    auto cmp = [](const auto &lhs, const auto &rhs) {
        if (std::get<float>(lhs) != std::get<float>(rhs)) {
#else
    auto cmp = [](auto &lhs, auto &rhs) {
        if (std::get<float>(lhs) != std::get<float>((rhs))) {
#endif
            return std::get<float>(lhs) > std::get<float>(rhs);
        }
        return std::get<std::string>(lhs) < std::get<std::string>(rhs);
    };

#ifdef MIO_ENABLE_SMART_LEARNING
    auto makeHabitCtxAndBefore = [&]() -> std::pair<PinyinHabitMemory::Context, std::string> {
        PinyinHabitMemory::Context hctx;
        std::string before;
        if (!d->personal_) return {hctx, before};
        hctx = d->personal_->habitContext();
        if (!sentence.empty()) {
            hctx.previous = sentence.back();
            if (sentence.size() >= 2) {
                hctx.penultimate = sentence[sentence.size() - 2];
            }
            const size_t bStart =
                sentence.size() > 6 ? (sentence.size() - 6) : 0;
            for (size_t k = bStart; k < sentence.size(); ++k) {
                before += sentence[k];
            }
        }
        return {std::move(hctx), std::move(before)};
    };

    auto applyPersonalRerank = [&](ScoredCandidates &items,
                                   float scoreAdjust) {
        if (!d->personal_ || !d->personal_->candidateLearningEnabled()) {
            return;
        }
        if (items.empty()) return;
        const auto &twin = d->personal_->userTwin();
        const uint64_t cachedNow = d->personal_->twinContext().now;
        bool changed = false;

        // Batch 2..6-gram AdaptiveOrder + T-trigram + 5-Scene scoring across
        // the native fallback pool.
        constexpr size_t kMaxSeqBatch = 96;
        std::array<float, kMaxSeqBatch> seqBonuses{};
        std::array<uint8_t, kMaxSeqBatch> seqOrders{};
        const size_t seqN = std::min(items.size(), kMaxSeqBatch);
        uint8_t activeScene = 0;
        if (d->personal_->habits().options().enabled &&
            d->personal_->activeInputRole() != InputRole::SearchQuery &&
            !sentence.empty()) {
            auto [hctx, before] = makeHabitCtxAndBefore();
            activeScene = d->personal_->habits().activeSceneId(hctx);
            std::array<std::string_view, kMaxSeqBatch> wordViews{};
            for (size_t i = 0; i < seqN; ++i) {
                wordViews[i] = std::get<0>(items[i]);
            }
            // AdaptiveOrder handles 48 items per call; chunk cleanly if > 48
            for (size_t off = 0; off < seqN; off += 48) {
                const size_t chunk = std::min<size_t>(48, seqN - off);
                d->personal_->habits().scoreCandidatesBatch(
                    hctx, before,
                    std::span<const std::string_view>(wordViews.data() + off,
                                                      chunk),
                    {},
                    std::span<float>(seqBonuses.data() + off, chunk),
                    std::span<uint8_t>(seqOrders.data() + off, chunk));
            }
        }
        const float wSeqPred = twin.rerankWeight(
            PinyinUserTwin::RerankMode::Predict,
            PinyinUserTwin::RerankChannel::Sequence);
        const float wEphPred = twin.rerankWeight(
            PinyinUserTwin::RerankMode::Predict,
            PinyinUserTwin::RerankChannel::Ephemeral);

        for (size_t idx = 0; idx < items.size(); ++idx) {
            auto &item = items[idx];
            const auto &w = std::get<0>(item);
            float lift = 0.0F;
            if (twin.enabled() && fcitx::utf8::length(w) >= 2) {
                lift += twin.scoreCandidateTwinFast(w, cachedNow,
                                                    /*isPredict=*/true) *
                        0.75F;
            }
            const float eph = d->personal_->scoreEphemeralEntity(w) * wEphPred;
            if (eph > 0.01F) {
                lift += std::min(0.65F, eph * 0.45F);
            }
            lift = std::min(0.95F, lift);

            float seqLift = (idx < seqN) ? (seqBonuses[idx] * wSeqPred) : 0.0F;
            if (activeScene > 0 && seqLift < 0.05F) {
                const float semScene =
                    twin.scoreSceneSemantic(activeScene, w, /*isPredict=*/true);
                if (semScene > seqLift) {
                    seqLift = semScene;
                }
            }
            const float origScore = std::get<1>(item);
            float newScore = origScore + lift + seqLift;
            if (seqLift > 0.01F && idx < seqN && seqOrders[idx] >= 3) {
                // Confirmed multi-word sequence continuations (order >= 3):
                // apply a single bounded Bayesian mixture floor WITHOUT
                // double-adding seqLift on top of the floor!
                const float seqFloor =
                    std::min(-0.35F, -1.95F + seqLift * 0.85F) + scoreAdjust;
                newScore = std::max(newScore, seqFloor);
            }
            // Anti-echo guard: gently penalize immediately repeating the last
            // committed token unless backed by a confirmed high-order habit.
            if (!sentence.empty() && w == sentence.back() &&
                !(idx < seqN && seqOrders[idx] >= 3)) {
                newScore -= 0.45F;
            }
            newScore = std::min(newScore, -0.05F + scoreAdjust);
            if (std::fabs(newScore - origScore) > 1e-4F) {
                std::get<1>(item) = newScore;
                changed = true;
            }
        }
        if (changed) {
            std::ranges::sort(items, cmp);
        }
        if (maxSize > 0 && items.size() > maxSize) {
            items.resize(maxSize);
        }
    };

    auto pruneEchoes = [&](ScoredCandidates &items) {
        std::erase_if(items, [&](const auto &row) {
            const auto &w = std::get<0>(row);
            const bool isDict =
                (std::get<2>(row) == PinyinPredictionSource::Dictionary);
            return prediction_filter::isInvalidPredictionTarget(w) ||
                   prediction_filter::isImmediateEchoForSentence(sentence, w,
                                                                 isDict);
        });
    };

    auto rankPredictions = [&](ScoredCandidates &items, float scoreAdjust) {
        pruneEchoes(items);
        if (!d->personal_ || !d->personal_->candidateLearningEnabled()) return;
        const auto &options = d->personal_->habits().options();
        const bool useHabits = options.enabled && !sentence.empty() &&
            d->personal_->activeInputRole() != InputRole::SearchQuery;
        if (useHabits && options.livingModel && d->personal_->living().isReady()) {
            // Living already scores personal transitions, similarity and style.
            // Keep native words as recall hints, without paying for a second
            // personalization pass or mixing joint and conditional log scores.
            std::vector<std::string_view> hints;
            hints.reserve(48);
            for (const auto &[word, score, source] : items) {
                if (source == PinyinPredictionSource::Model) hints.push_back(word);
                if (hints.size() == 48) break;
            }
            bool endLikely = false;
            const auto preds = d->personal_->living().predictNext(
                d->personal_->livingContext(), sentence, hints, 12, &endLikely);
            constexpr float minProb = 0.008F;
            if (!preds.empty() && preds.front().prob >= minProb &&
                (!endLikely || preds.front().prob >= 0.06F || preds.front().isPersonal)) {
                // Joint dictionary scores compete with P(stem) * P(next).
                // A single character is more likely to be a partial word.
                const float suffixPenalty =
                    fcitx::utf8::length(sentence.back()) == 1 ? 0.30F : 0.65F;
                for (auto &[word, score, source] : items) {
                    score -= source == PinyinPredictionSource::Model ? 1.5F : suffixPenalty;
                }
                for (const auto &p : preds) {
                    if (p.word.empty() || p.prob < minProb ||
                        prediction_filter::isInvalidPredictionTarget(p.word) ||
                        prediction_filter::isImmediateEchoForSentence(sentence,
                                                                      p.word)) {
                        continue;
                    }
                    const float score = scoreAdjust + std::log10(p.prob);
                    auto it = std::ranges::find_if(items, [&](const auto &row) {
                        return std::get<0>(row) == p.word;
                    });
                    if (it == items.end()) {
                        items.emplace_back(p.word, score, PinyinPredictionSource::Model);
                    } else if (std::get<2>(*it) == PinyinPredictionSource::Model) {
                        std::get<1>(*it) = score;
                    } else {
                        // Preserve suffix selection/undo semantics on overlap.
                        std::get<1>(*it) = std::max(std::get<1>(*it), score);
                    }
                }
                pruneEchoes(items);
                // Preserve Living's calibrated distribution while applying a
                // lightweight, bounded rerank for active ephemeral entities
                // (<= +0.35 log10) and burst-free Mio-HBT persona/topic signals
                // (<= +0.25 log10, combined <= +0.45 log10) on multi-char words.
                const auto &twin = d->personal_->userTwin();
                const bool hasEph = d->personal_->ephemeralEntityCount() > 0;
                if (twin.enabled() || hasEph) {
                    const uint64_t cachedNow = d->personal_->twinContext().now;
                    for (auto &row : items) {
                        const auto &w = std::get<0>(row);
                        if (fcitx::utf8::length(w) < 2) {
                            continue;
                        }
                        float extra = 0.0F;
                        if (hasEph) {
                            const float eph =
                                d->personal_->scoreEphemeralEntity(w);
                            if (eph > 0.01F) {
                                extra += std::min(0.35F, eph * 0.25F);
                            }
                        }
                        if (twin.enabled()) {
                            const float tScore = twin.scoreCandidateTwinFast(
                                w, cachedNow, /*isPredict=*/true);
                            if (tScore > 0.01F) {
                                extra += std::min(0.25F, tScore * 0.30F);
                            }
                        }
                        if (extra > 1e-4F) {
                            extra = std::min(0.45F, extra);
                            std::get<1>(row) = std::min(
                                -0.05F + scoreAdjust, std::get<1>(row) + extra);
                        }
                    }
                }
                std::ranges::sort(items, cmp);
                if (maxSize && items.size() > maxSize) items.resize(maxSize);
                return;
            }
        }
        if (!useHabits || !model()) {
            applyPersonalRerank(items, scoreAdjust);
            pruneEchoes(items);
            return;
        }
        auto [hctx, before] = makeHabitCtxAndBefore();
        const auto seqCands =
            d->personal_->habits().recallSequenceCandidates(hctx, before, 8);
        for (const auto &[w, bonus] : seqCands) {
            if (prediction_filter::isInvalidPredictionTarget(w) ||
                prediction_filter::isImmediateEchoForSentence(sentence, w)) {
                continue;
            }
            // At most eight recalls. Avoid storing views into a growing vector.
            if (std::ranges::any_of(items, [&](const auto &row) {
                    return std::get<0>(row) == w;
                })) continue;
            const auto idx = model()->index(w);
            WordNode node(w, idx);
            State dummyOut;
            float s = model()->LanguageModel::score(state, node, dummyOut);
            if (idx == model()->unknown()) {
                s = std::max(s, -4.5F);
            }
            items.emplace_back(w, s + scoreAdjust,
                               PinyinPredictionSource::Model);
        }
        applyPersonalRerank(items, scoreAdjust);
        pruneEchoes(items);
    };

    const size_t fetchSize =
        (maxSize > 0 && d->personal_ && d->personal_->candidateLearningEnabled())
            ? std::max<size_t>(maxSize * 2, maxSize + 24)
            : maxSize;
    auto result = Prediction::predictWithScore(state, sentence, fetchSize);
    if (lastEncodedPinyin.empty() || sentence.empty()) {
        ScoredCandidates scored;
        scored.reserve(result.size() + 14);
        for (auto &[w, s] : result) {
            scored.emplace_back(std::move(w), s, PinyinPredictionSource::Model);
        }
        rankPredictions(scored, 0.0F);
        return scored;
    }

    ScoredCandidates intermedidateResult;
    intermedidateResult.reserve(result.size() + 16);
#else
    auto result = Prediction::predictWithScore(state, sentence, maxSize);
    std::vector<std::tuple<std::string, float, PinyinPredictionSource>>
        intermedidateResult;
#endif
    std::ranges::transform(result, std::back_inserter(intermedidateResult),
                           [](std::pair<std::string, float> &value) {
                               return std::make_tuple(
                                   std::move(value.first), value.second,
                                   PinyinPredictionSource::Model);
                           });
    std::ranges::make_heap(intermedidateResult, cmp);

    State prevState = model()->nullState();
    State outState;
    std::vector<WordNode> nodes;
    std::unordered_set<std::string> dup;
#ifdef MIO_ENABLE_SMART_LEARNING
    float adjust = 0.0F;
#endif
    if (!sentence.empty()) {
        nodes.reserve(sentence.size());
        for (const auto &word : fcitx::MakeIterRange(
                 sentence.begin(), std::prev(sentence.end()))) {
            auto idx = model()->index(word);
            nodes.emplace_back(word, idx);
#ifdef MIO_ENABLE_SMART_LEARNING
            model()->LanguageModel::score(prevState, nodes.back(), outState);
#else
            model()->score(prevState, nodes.back(), outState);
#endif
            prevState = outState;
        }
#ifndef MIO_ENABLE_SMART_LEARNING
        // We record the last score for the sentence word to adjust the partial
        // score. E.g. for 无, model may contain 压力 and dict contain 聊 score
        // of 聊 should be P(...|无聊) and score of 压力 should be P(...|无) *
        // P(...无|压力) adjust is the P(...|无) here.
#endif
        nodes.emplace_back(sentence.back(), model()->index(sentence.back()));
#ifdef MIO_ENABLE_SMART_LEARNING
        adjust =
            model()->LanguageModel::score(prevState, nodes.back(), outState);
        for (auto &item : intermedidateResult) {
            std::get<float>(item) += adjust;
            dup.insert(std::get<std::string>(item));
#else
        float adjust = model()->score(prevState, nodes.back(), outState);
        for (auto &result : intermedidateResult) {
            std::get<float>(result) += adjust;
            dup.insert(std::get<std::string>(result));
#endif
        }
    }

#ifdef MIO_ENABLE_SMART_LEARNING
    if (d->dict_ && !sentence.empty()) {
        d->dict_->matchWordsPrefix(
            lastEncodedPinyin.data(), lastEncodedPinyin.size(),
            [this, &sentence, &prevState, &cmp, &intermedidateResult, &dup,
             fetchSize](std::string_view, std::string_view hz, float cost) {
                if (sentence.back().size() < hz.size() &&
                    hz.starts_with(sentence.back())) {
#else
    d->dict_->matchWordsPrefix(
        lastEncodedPinyin.data(), lastEncodedPinyin.size(),
        [this, &sentence, &prevState, &cmp, &intermedidateResult, &dup,
         maxSize](std::string_view, std::string_view hz, float cost) {
            if (sentence.back().size() < hz.size() &&
                hz.starts_with(sentence.back())) {
#endif

#ifdef MIO_ENABLE_SMART_LEARNING
                    std::string newWord(hz.substr(sentence.back().size()));
                    if (dup.contains(newWord)) {
                        return true;
                    }
#else
                std::string newWord(hz.substr(sentence.back().size()));
                if (dup.contains(newWord)) {
                    return true;
                }
#endif

#ifdef MIO_ENABLE_SMART_LEARNING
                    const auto hzIdx = model()->index(hz);
                    WordNode hzNode(hz, hzIdx);
                    State hzOut;
                    float hzScore =
                        model()->LanguageModel::score(prevState, hzNode, hzOut);
                    if (hzIdx == model()->unknown() && historyBigram() &&
                        historyBigram()->rawUnigramFrequency({hz, ""}) >= 2) {
                        hzScore = std::max(hzScore, -4.5F);
                    }
                    std::tuple<std::string, float, PinyinPredictionSource> newItem{
                        std::move(newWord),
                        cost + hzScore,
                        PinyinPredictionSource::Dictionary};

                    dup.insert(std::get<std::string>(newItem));
                    intermedidateResult.push_back(std::move(newItem));
                    std::ranges::push_heap(intermedidateResult, cmp);
                    while (fetchSize > 0 &&
                           intermedidateResult.size() > fetchSize) {
                        std::ranges::pop_heap(intermedidateResult, cmp);
                        dup.erase(
                            std::get<std::string>(intermedidateResult.back()));
                        intermedidateResult.pop_back();
                    }
#else
                std::tuple<std::string, float, PinyinPredictionSource> newItem{
                    std::move(newWord),
                    cost + model()->singleWordScore(prevState, hz),
                    PinyinPredictionSource::Dictionary};

                dup.insert(std::get<std::string>(newItem));
                intermedidateResult.push_back(std::move(newItem));
                std::ranges::push_heap(intermedidateResult, cmp);
                while (intermedidateResult.size() > maxSize) {
                    std::ranges::pop_heap(intermedidateResult, cmp);
                    dup.erase(
                        std::get<std::string>(intermedidateResult.back()));
                    intermedidateResult.pop_back();
#endif
                }
#ifdef MIO_ENABLE_SMART_LEARNING
                return true;
            });
    }
#else
            }
            return true;
        });
#endif

    std::ranges::sort_heap(intermedidateResult, cmp);
#ifdef MIO_ENABLE_SMART_LEARNING
    rankPredictions(intermedidateResult, adjust);
    return intermedidateResult;
#else
    std::ranges::transform(
        intermedidateResult, std::back_inserter(finalResult), [](auto &value) {
            return std::make_pair(std::move(std::get<std::string>(value)),
                                  std::get<PinyinPredictionSource>(value));
        });

    return finalResult;
#endif
}

#ifdef MIO_ENABLE_SMART_LEARNING
PinyinPrediction::ScoredCandidates PinyinPrediction::predictWithScore(
#else
std::vector<std::pair<std::string, PinyinPredictionSource>>
PinyinPrediction::predict(
#endif
    const State &state,
    const std::vector<libime::HistoryBigram::WordWithCode> &sentence,
    size_t maxSize) {
    std::vector<std::string> words;
    words.reserve(sentence.size());
    for (const auto &[word, code] : sentence) {
        words.push_back(word);
    }
    std::string_view lastPinyin;
    if (!sentence.empty()) {
        lastPinyin = sentence.back().second;
    }
#ifdef MIO_ENABLE_SMART_LEARNING
    return predictWithScore(state, words, lastPinyin, maxSize);
}

std::vector<std::pair<std::string, PinyinPredictionSource>>
PinyinPrediction::predict(const State &state,
                          const std::vector<std::string> &sentence,
                          std::string_view lastEncodedPinyin, size_t maxSize) {
    auto scored = predictWithScore(state, sentence, lastEncodedPinyin, maxSize);
    std::vector<std::pair<std::string, PinyinPredictionSource>> finalResult;
    finalResult.reserve(scored.size());
    for (auto &value : scored) {
        finalResult.emplace_back(std::move(std::get<0>(value)),
                                 std::get<2>(value));
    }
    return finalResult;
}

std::vector<std::pair<std::string, PinyinPredictionSource>>
PinyinPrediction::predict(
    const State &state,
    const std::vector<libime::HistoryBigram::WordWithCode> &sentence,
    size_t maxSize) {
    auto scored = predictWithScore(state, sentence, maxSize);
    std::vector<std::pair<std::string, PinyinPredictionSource>> finalResult;
    finalResult.reserve(scored.size());
    for (auto &value : scored) {
        finalResult.emplace_back(std::move(std::get<0>(value)),
                                 std::get<2>(value));
    }
    return finalResult;
#else
    return predict(state, words, lastPinyin, maxSize);
#endif
}

std::vector<std::string>
PinyinPrediction::predict(const std::vector<std::string> &sentence,
                          size_t maxSize) {
    return Prediction::predict(sentence, maxSize);
}

} // namespace libime
