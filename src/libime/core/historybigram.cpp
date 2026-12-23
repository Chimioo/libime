/*
 * SPDX-FileCopyrightText: 2017-2017 CSSlayer <wengxt@gmail.com>
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#include "historybigram.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <istream>
#include <iterator>
#include <list>
#include <memory>
#include <ostream>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#ifdef MIO_ENABLE_SMART_LEARNING
#include <unordered_map>
#endif
#include <unordered_set>
#include <utility>
#include <vector>
#include <fcitx-utils/macros.h>
#include <fcitx-utils/stringutils.h>
#include "constants.h"
#include "datrie.h"
#include "lattice.h"
#include "predictionfilter_p.h"
#include "utils_p.h"
#include "zstdfilter.h"

namespace libime {

namespace {

using WordWithCode = HistoryBigram::WordWithCode;
using WordWithCodeView = HistoryBigram::WordWithCodeView;

constexpr uint32_t historyBinaryFormatMagic = 0x000fc315;
constexpr uint32_t historyBinaryFormatVersion = 0x4;
#ifdef MIO_ENABLE_SMART_LEARNING
constexpr uint32_t scopedHistoryVersion = 0x5;
#endif
constexpr char bigramSeparator = '\x01';
constexpr char wordCodeSeparator = '\x02';

std::string wordWithCodeToString(WordWithCodeView wordAndCode) {
    std::string s{std::get<0>(wordAndCode)};
    if (s.empty()) {
        return s;
    }
    auto code = std::get<1>(wordAndCode);
    if (!code.empty()) {
        s += wordCodeSeparator;
        s += code;
    }
    return s;
}

std::string bigramWordWithCodeToString(WordWithCodeView prev,
                                       WordWithCodeView cur) {
    std::string s;
    const auto &word1 = std::get<0>(prev);
    const auto &word2 = std::get<0>(cur);
    const auto &code1 = std::get<1>(prev);
    const auto &code2 = std::get<1>(cur);
    const bool hasCode = !code1.empty() || !code2.empty();
    s.reserve(word1.size() + word2.size() + code1.size() + code2.size() + 1 +
              (hasCode ? 2 : 0));
    s += word1;
    s += bigramSeparator;
    s += word2;

    if (hasCode) {
        s += wordCodeSeparator;
        s += code1;
        s += bigramSeparator;
        s += code2;
    }
    return s;
}

struct WeightedTrie {
    using TrieType = DATrie<int32_t>;

public:
    WeightedTrie() = default;

#ifdef MIO_ENABLE_SMART_LEARNING
    void clear() {
        trie_.clear();
        weightedSize_ = 0;
    }
#else
    void clear() { trie_.clear(); }
#endif

    const TrieType &trie() const { return trie_; }

    int32_t weightedSize() const { return weightedSize_; }

    int32_t freq(WordWithCodeView wordAndCode) const {
        // If query with code, the match will be {word, ""} + {word, code}.
        // If query without code, the match will be {word, ""} + {word,
        // separator}.
        TrieType::position_type pos = 0;
        auto result = 0;
        auto v = trie_.traverse(wordAndCode.first, pos);
        if (TrieType::isValid(v)) {
            result += v;
        } else if (TrieType::isNoPath(v)) {
            return 0;
        }
        const char separator[] = {wordCodeSeparator, '\0'};
        v = trie_.traverse(separator, pos);
        if (!TrieType::isNoPath(v)) {
            if (!wordAndCode.second.empty()) {
                v = trie_.traverse(wordAndCode.second, pos);
                if (TrieType::isValid(v)) {
                    result += v;
                }
            } else {
                trie_.foreach(
                    [&result](TrieType::value_type value, size_t len,
                              TrieType::position_type /*pos*/) {
                        if (len == 0) {
                            return true;
                        }
                        result += value;
                        return true;
                    },
                    pos);
            }
        }
        return result;
    }

    int32_t freq(WordWithCodeView prev, WordWithCodeView next) const {
        const char bigramSeparatorString[] = {bigramSeparator, '\0'};
        TrieType::position_type pos = 0;
        auto result = 0;
        auto v =
            trie_.traverse(pos, prev.first, bigramSeparatorString, next.first);
        if (TrieType::isValid(v)) {
            result += v;
        } else if (TrieType::isNoPath(v)) {
            return 0;
        }
        const char separator[] = {wordCodeSeparator, '\0'};
        v = trie_.traverse(separator, pos);
        if (!TrieType::isNoPath(v)) {
            if (!prev.second.empty() && !next.second.empty()) {
                v = trie_.traverse(pos, prev.second, bigramSeparatorString,
                                   next.second);
                if (TrieType::isValid(v)) {
                    result += v;
                }
            } else {
                if (!prev.second.empty()) {
                    v = trie_.traverse(pos, prev.second, bigramSeparatorString);
                    if (TrieType::isNoPath(v)) {
                        return result;
                    }
                }
                if (!next.second.empty()) {
                    trie_.foreach(
                        [this, &result, &next](TrieType::value_type value,
                                               size_t len,
                                               TrieType::position_type pos) {
                            if (len < next.second.size()) {
                                return true;
                            }
                            std::string codeInTrie;
                            trie().suffix(codeInTrie, len, pos);
#ifdef MIO_ENABLE_SMART_LEARNING
                            if (codeInTrie.ends_with(next.second) &&
                                (codeInTrie.size() == next.second.size() ||
                                 codeInTrie[codeInTrie.size() -
                                            next.second.size() - 1] ==
                                     bigramSeparator)) {
#else
                            if (codeInTrie.ends_with(next.second)) {
#endif
                                result += value;
                            }
                            return true;
                        },
                        pos);
                } else {
                    trie_.foreach(
                        [&result](TrieType::value_type value, size_t /*len*/,
                                  TrieType::position_type /*pos*/) {
                            result += value;
                            return true;
                        },
                        pos);
                }
            }
        }
        return result;
    }

    void incFreqImpl(const std::string &s, int32_t delta) {
        trie_.update(s.data(), s.size(),
                     [delta](int32_t v) { return v + delta; });
        weightedSize_ += delta;
    }

    void incFreq(WordWithCodeView wordAndCode, int32_t delta) {
        incFreqImpl(wordWithCodeToString(wordAndCode), delta);
    }

    void incFreq(WordWithCodeView prev, WordWithCodeView next, int32_t delta) {
        incFreqImpl(bigramWordWithCodeToString(prev, next), delta);
    }

    void decFreqImpl(const std::string &s, int32_t delta) {
        auto v = trie_.exactMatchSearch(s.data(), s.size());
        if (TrieType::isNoValue(v)) {
            return;
        }
        if (v <= delta) {
            trie_.erase(s.data(), s.size());
            decWeightedSize(v);
        } else {
            v -= delta;
            trie_.set(s.data(), s.size(), v);
            decWeightedSize(delta);
        }
    }

    void decFreq(WordWithCodeView wordAndCode, int32_t delta) {
        decFreqImpl(wordWithCodeToString(wordAndCode), delta);
    }

    void decFreq(WordWithCodeView prev, WordWithCodeView next, int32_t delta) {
        decFreqImpl(bigramWordWithCodeToString(prev, next), delta);
    }

    void fillPredict(std::unordered_set<std::string> &words,
                     std::string_view word, size_t maxSize) const {
#ifdef MIO_ENABLE_SMART_LEARNING
        const size_t scanLimit =
            maxSize > 0 ? std::max<size_t>(maxSize * 12, 192) : 0;
        std::vector<std::pair<int32_t, std::string>> ranked;
        if (maxSize > 0) {
            ranked.reserve(std::min<size_t>(scanLimit, 192));
        }
        size_t scanned = 0;
#endif
        trie_.foreach(word,
#ifdef MIO_ENABLE_SMART_LEARNING
                      [this, &words, &ranked, maxSize, scanLimit,
                       &scanned](TrieType::value_type val, size_t len,
                                  TrieType::position_type pos) {
#else
                      [this, &words, maxSize](TrieType::value_type, size_t len,
                                              TrieType::position_type pos) {
#endif
                          std::string buf;
                          trie().suffix(buf, len, pos);
                          auto separatorPos = buf.find(wordCodeSeparator);
                          if (separatorPos != std::string::npos) {
                              buf.erase(separatorPos);
                          }
                          // Skip special word.
                          if (buf == "<s>" || buf == "</s>") {
                              return true;
                          }
#ifdef MIO_ENABLE_SMART_LEARNING
                          if (maxSize == 0) {
                              words.emplace(std::move(buf));
                              return true;
                          }
                          ranked.emplace_back(val, std::move(buf));
                          ++scanned;
                          return scanned < scanLimit;
                      });
        if (maxSize == 0 || ranked.empty()) {
            return;
        }
        const size_t remain = words.size() < maxSize ? (maxSize - words.size()) : 0;
        if (remain == 0) {
            return;
        }
        if (ranked.size() > remain) {
            std::nth_element(
                ranked.begin(), ranked.begin() + remain, ranked.end(),
                [](const auto &lhs, const auto &rhs) {
                    return lhs.first > rhs.first;
                });
            ranked.resize(remain);
        }
        for (auto &item : ranked) {
            words.emplace(std::move(item.second));
        }
    }

    struct PredictAgg {
        float weighted = 0.0F;
        int32_t raw = 0;
    };
#else
                          words.emplace(std::move(buf));
#endif

#ifdef MIO_ENABLE_SMART_LEARNING
    void fillPredictWeighted(
        std::unordered_map<std::string, PredictAgg> &scores,
        std::string_view word, float poolWeight, size_t scanLimit) const {
        size_t scanned = 0;
        trie_.foreach(word,
                      [this, &scores, poolWeight, scanLimit,
                       &scanned](TrieType::value_type val, size_t len,
                                  TrieType::position_type pos) {
                          std::string buf;
                          trie().suffix(buf, len, pos);
                          auto separatorPos = buf.find(wordCodeSeparator);
                          if (separatorPos != std::string::npos) {
                              buf.erase(separatorPos);
                          }
                          if (buf == "<s>" || buf == "</s>") {
                              return true;
                          }
                          auto &agg = scores[std::move(buf)];
                          agg.weighted += static_cast<float>(val) * poolWeight;
                          agg.raw += val;
                          ++scanned;
                          return scanLimit == 0 || scanned < scanLimit;
#else
                          return maxSize <= 0 || words.size() < maxSize;
#endif
                      });
    }

private:
    void decWeightedSize(int32_t v) {
        weightedSize_ -= v;
        weightedSize_ = std::max(weightedSize_, 0);
    }

    int32_t weightedSize_ = 0;
    TrieType trie_;
};

class HistoryBigramPool {
public:
    HistoryBigramPool(size_t maxSize) : maxSize_(maxSize) {}

    void load(std::istream &in) {
        clear();
        uint32_t count = 0;
        throw_if_io_fail(unmarshall(in, count));
        while (count--) {
            uint32_t size = 0;
            throw_if_io_fail(unmarshall(in, size));
            std::vector<WordWithCode> sentence;
            while (size--) {
                std::string buffer;
                throw_if_io_fail(unmarshallString(in, buffer));
                std::string_view bufferView{buffer};
                size_t separatorPos = bufferView.find(wordCodeSeparator);
                if (separatorPos != std::string_view::npos) {
                    sentence.emplace_back(
                        std::string(bufferView.substr(0, separatorPos)),
                        std::string(bufferView.substr(separatorPos + 1)));
                } else {
                    sentence.emplace_back(std::move(buffer), "");
                }
            }
            add(sentence);
        }
    }

    void loadText(std::istream &in) {
        clear();
        std::string buf;
        std::vector<std::string> lines;
        while (std::getline(in, buf)) {
            lines.emplace_back(buf);
            if (lines.size() >= maxSize_) {
                break;
            }
        }
        for (auto &line : lines | std::views::reverse) {
            std::string_view lineView{line};
            std::vector<std::string> tokens;
            bool withCode = false;
            while (!lineView.empty()) {
                std::string token;
                auto consumed = fcitx::stringutils::consumeMaybeEscapedValue(
                    lineView, FCITX_WHITESPACE, &token);
                if (!consumed.empty()) {
                    tokens.push_back(std::move(token));
                }
                if (tokens.size() == 1 && !lineView.empty() &&
                    lineView.front() == '\t') {
                    withCode = true;
                }
            }

            if (withCode) {
                if (tokens.size() % 2 != 0) {
                    continue;
                }
                add(std::views::iota(static_cast<size_t>(0),
                                     tokens.size() / 2) |
                    std::views::transform([&tokens](size_t i) {
                        return WordWithCode{tokens[i * 2], tokens[(i * 2) + 1]};
                    }));

            } else {
                add(tokens |
                    std::views::transform([](const auto &word) -> WordWithCode {
                        std::vector<std::string> wordWithMaybeCode =
                            fcitx::stringutils::split(
                                word, "\t",
                                fcitx::stringutils::SplitBehavior::KeepEmpty);
                        if (wordWithMaybeCode.size() == 2) {
                            return WordWithCode{wordWithMaybeCode[0],
                                                wordWithMaybeCode[1]};
                        }
                        return WordWithCode{word, ""};
                    }));
            }
        }
    }

    void save(std::ostream &out) {
        uint32_t count = recent_.size();
        throw_if_io_fail(marshall(out, count));
        // When we do save, we need to reverse the history order.
        // Because loading the history is done by call "add", which basically
        // expect the history from old to new.
        for (auto &sentence : recent_ | std::views::reverse) {
            uint32_t size = sentence.size();
            throw_if_io_fail(marshall(out, size));
            for (const auto &s : sentence) {
                throw_if_io_fail(marshallString(out, wordWithCodeToString(s)));
            }
        }
    }

    void dump(std::ostream &out) const {
        for (const auto &sentence : recent_) {
            bool first = true;
            bool hasCode = std::ranges::any_of(sentence, [](const auto &item) {
                return !std::get<1>(item).empty();
            });
            for (const auto &s : sentence) {
                if (first) {
                    first = false;
                } else {
                    out << " ";
                }
                out << fcitx::stringutils::escapeForValue(std::get<0>(s));
                if (hasCode) {
                    out << "\t"
                        << fcitx::stringutils::escapeForValue(std::get<1>(s));
                }
            }
            out << '\n';
        }
    }

    void clear() {
        recent_.clear();
        unigram_.clear();
        bigram_.clear();
        size_ = 0;
    }

    template <typename R>
    std::list<std::vector<WordWithCode>> add(const R &sentence) {
        std::list<std::vector<WordWithCode>> popedSentence;
        if (sentence.empty()) {
            return popedSentence;
        }
        // Validate data.
        if (std::ranges::any_of(sentence, [](const auto &item) {
                const auto &[word, code] = item;
                return word.find('\0') != std::string::npos;
            })) {
            return popedSentence;
        }
        while (recent_.size() >= maxSize_) {
            remove(recent_.back());
            popedSentence.splice(popedSentence.end(), recent_,
                                 std::prev(recent_.end()));
        }

        std::vector<WordWithCode> newSentence;
        auto delta = 1;
        for (auto iter = sentence.begin(), end = sentence.end(); iter != end;
             iter++) {
            unigram_.incFreq(*iter, delta);
            auto next = std::ranges::next(iter);
            if (next != end) {
                incBigram(*iter, *next, delta);
            }
            newSentence.push_back(*iter);
        }
        recent_.push_front(std::move(newSentence));
        unigram_.incFreq({"<s>", ""}, delta);
        unigram_.incFreq({"</s>", ""}, delta);
        incBigram({"<s>", ""}, sentence.front(), delta);
        incBigram(sentence.back(), {"</s>", ""}, delta);

        return popedSentence;
    }

    int32_t unigramFreq(WordWithCodeView s) const { return unigram_.freq(s); }

    int32_t bigramFreq(WordWithCodeView s, WordWithCodeView s2) const {
        return bigram_.freq(s, s2);
    }

    bool isUnknown(WordWithCodeView word) const {
        return unigramFreq(word) == 0;
    }

    size_t maxSize() const { return maxSize_; }

#ifdef MIO_ENABLE_SMART_LEARNING
    std::list<std::vector<WordWithCode>>
    appendFrom(const HistoryBigramPool &other) {
        std::list<std::vector<WordWithCode>> evicted;
        for (const auto &sentence : other.recent_ | std::views::reverse) {
            auto popped = add(sentence);
            evicted.splice(evicted.end(), popped);
        }
        return evicted;
    }

    int32_t unigramWeightedSize() const { return unigram_.weightedSize(); }

    void fillPredictWeighted(
        std::unordered_map<std::string, WeightedTrie::PredictAgg> &scores,
        std::string_view word, float poolWeight, size_t scanLimit) const {
        bigram_.fillPredictWeighted(scores, word, poolWeight, scanLimit);
    }

#endif
    size_t realSize() const { return recent_.size(); }

    void forget(std::string_view word, std::string_view code) {
        auto iter = recent_.begin();
        while (iter != recent_.end()) {
            if (std::find_if(
                    iter->begin(), iter->end(), [word, code](const auto &item) {
                        const auto &[w, c] = item;
                        return w == word && (code.empty() || c == code);
                    }) != iter->end()) {
                remove(*iter);
                iter = recent_.erase(iter);
            } else {
                ++iter;
            }
        }
    }

    void fillPredict(std::unordered_set<std::string> &words,
                     std::string_view word, size_t maxSize = 0) const {
        bigram_.fillPredict(words, word, maxSize);
    }

    bool maybeAppendToLatestSentence(const std::vector<WordWithCode> &context,
                                     std::vector<WordWithCode> &newSentence) {
        if (recent_.empty() || newSentence.empty()) {
            return false;
        }
        auto &latestSentence = recent_.front();
#ifdef MIO_ENABLE_SMART_LEARNING
        // Bound appended mega-sentences so a continuous dictation/chat stream
        // cannot monopolize a Pool-0 slot indefinitely.
        constexpr size_t kMaxAppendedSentenceLen = 24;
        if (latestSentence.size() >= kMaxAppendedSentenceLen ||
            latestSentence.size() < context.size() ||
#else
        if (latestSentence.size() < context.size() ||
#endif
            !std::ranges::equal(
                context,
                std::views::drop(latestSentence,
                                 latestSentence.size() - context.size()))) {
            return false;
        }

        const int delta = 1;
        decBigram(latestSentence.back(), {"</s>", ""}, delta);
        for (auto &item : newSentence) {
            unigram_.incFreq(item, delta);
            incBigram(latestSentence.back(), item, delta);
            latestSentence.push_back(std::move(item));
        }
        incBigram(latestSentence.back(), {"</s>", ""}, delta);

        return true;
    }

#ifdef MIO_ENABLE_SMART_LEARNING
    bool undoLatest(const std::vector<WordWithCode> &sentence) {
        if (recent_.empty() || sentence.empty()) {
            return false;
        }
        auto &latestSentence = recent_.front();
        if (latestSentence.size() == sentence.size()) {
            if (latestSentence != sentence) {
                return false;
            }
            remove(latestSentence);
            recent_.pop_front();
            return true;
        }
        if (latestSentence.size() > sentence.size()) {
            const size_t prefixSize = latestSentence.size() - sentence.size();
            if (!std::ranges::equal(
                    sentence, std::views::drop(latestSentence, prefixSize))) {
                return false;
            }
            const int delta = 1;
            decBigram(latestSentence.back(), {"</s>", ""}, delta);
            for (size_t i = prefixSize; i < latestSentence.size(); ++i) {
                unigram_.decFreq(latestSentence[i], delta);
                decBigram(latestSentence[i - 1], latestSentence[i], delta);
            }
            latestSentence.resize(prefixSize);
            incBigram(latestSentence.back(), {"</s>", ""}, delta);
            return true;
        }
        return false;
    }

#endif
private:
    template <typename R>
    void remove(const R &sentence) {
        const int delta = 1;
        for (auto iter = sentence.begin(), end = sentence.end(); iter != end;
             iter++) {
            unigram_.decFreq(*iter, delta);
            auto next = std::next(iter);
            if (next != end) {
                decBigram(*iter, *next, delta);
            }
        }
#ifdef MIO_ENABLE_SMART_LEARNING
        unigram_.decFreq({"<s>", ""}, delta);
        unigram_.decFreq({"</s>", ""}, delta);
#endif
        decBigram({"<s>", ""}, sentence.front(), delta);
        decBigram(sentence.back(), {"</s>", ""}, delta);
    }

    void decBigram(WordWithCodeView s1, WordWithCodeView s2, int32_t delta) {
        bigram_.decFreq(s1, s2, delta);
    }

    void incBigram(WordWithCodeView s1, WordWithCodeView s2, int delta) {
        bigram_.incFreq(s1, s2, delta);
    }

    const size_t maxSize_;

    // Used when maxSize_ != 0.
    size_t size_ = 0;
    std::list<std::vector<WordWithCode>> recent_;

    // Used for look up
    WeightedTrie unigram_;
    WeightedTrie bigram_;
};

} // namespace

// We define the frequency as following.
// (1 - p) the frequency belongs to first pool.
// p * (1 - p) Second pool
// p^2 * (1 - p) Third pool
// ...
// p^(n-1) n-th pool.
// In sum, it's (1-p) * p^(i - 1)
// And then we define alpha as p = 1 / (1 + alpha).
class HistoryBigramPrivate {
public:
#ifdef MIO_ENABLE_SMART_LEARNING
    using Pools = std::vector<HistoryBigramPool>;

    void populateSentenceIn(Pools &targetPools, size_t startPoolIdx,
                            std::list<std::vector<WordWithCode>> popedSentence) {
        for (size_t i = startPoolIdx;
             !popedSentence.empty() && i < targetPools.size(); i++) {
#else
    void populateSentence(std::list<std::vector<WordWithCode>> popedSentence) {
        for (size_t i = 1; !popedSentence.empty() && i < pools_.size(); i++) {
#endif
            std::list<std::vector<WordWithCode>> nextSentences;
            while (!popedSentence.empty()) {
#ifdef MIO_ENABLE_SMART_LEARNING
                auto newPopedSentence =
                    targetPools[i].add(popedSentence.front());
#else
                auto newPopedSentence = pools_[i].add(popedSentence.front());
#endif
                popedSentence.pop_front();
                nextSentences.splice(nextSentences.end(), newPopedSentence);
            }
            popedSentence = std::move(nextSentences);
        }
    }

#ifdef MIO_ENABLE_SMART_LEARNING
    void populateSentence(std::list<std::vector<WordWithCode>> popedSentence) {
        populateSentenceIn(pools_, 1, std::move(popedSentence));
    }

#endif
    float unigramFreq(WordWithCodeView word) const {
        assert(pools_.size() == poolWeight_.size());
        float freq = 0;
        for (size_t i = 0; i < pools_.size(); i++) {
            freq += pools_[i].unigramFreq(word) * poolWeight_[i];
        }
        return freq;
    }

    float bigramFreq(WordWithCodeView prev, WordWithCodeView cur) const {
        assert(pools_.size() == poolWeight_.size());
        float freq = 0;
        for (size_t i = 0; i < pools_.size(); i++) {
            freq += pools_[i].bigramFreq(prev, cur) * poolWeight_[i];
        }
        return freq;
    }

    float unigramSize() const {
        float size = 0;
        for (size_t i = 0; i < pools_.size(); i++) {
            size += pools_[i].maxSize() * poolWeight_[i];
        }
        return size;
    }

#ifdef MIO_ENABLE_SMART_LEARNING
    float unigramMass() const {
        float mass = 0.0F;
        for (size_t i = 0; i < pools_.size(); i++) {
            mass += static_cast<float>(pools_[i].unigramWeightedSize()) *
                    poolWeight_[i];
        }
        return mass;
    }

#endif
    // A log probabilty.
    float unknown_ =
        std::log10(DEFAULT_LANGUAGE_MODEL_UNKNOWN_PROBABILITY_PENALTY);
    bool useOnlyUnigram_ = false;
#ifdef MIO_ENABLE_SMART_LEARNING
    static constexpr size_t kMaxHistoryScopes = 32;
    Pools pools_;
    std::string activeScope_;
    std::unordered_map<std::string, Pools> inactive_;
    std::unordered_map<std::string, uint64_t> scopeTouch_;
    uint64_t scopeTick_ = 0;

    void touchScope(const std::string &id) {
        scopeTouch_[id] = ++scopeTick_;
    }

    void enforceScopeCap() {
        // Total scopes = inactive_.size() + 1 (activeScope_).
        // Never evict the shared "" scope or activeScope_.
        while (inactive_.size() + 1 > kMaxHistoryScopes) {
            auto victim = inactive_.end();
            uint64_t oldestTick = std::numeric_limits<uint64_t>::max();
            for (auto it = inactive_.begin(); it != inactive_.end(); ++it) {
                if (it->first.empty()) {
                    continue;
                }
                auto tit = scopeTouch_.find(it->first);
                const uint64_t t = (tit != scopeTouch_.end()) ? tit->second : 0;
                if (t < oldestTick) {
                    oldestTick = t;
                    victim = it;
                }
            }
            if (victim == inactive_.end()) {
                break;
            }
            scopeTouch_.erase(victim->first);
            inactive_.erase(victim);
        }
    }

    Pools &scope(const std::string &id) {
        if (id == activeScope_) {
            touchScope(id);
            return pools_;
        }
        auto [it, added] = inactive_.try_emplace(id);
        if (added) {
            for (const auto &pool : pools_) {
                it->second.emplace_back(pool.maxSize());
            }
        }
        touchScope(id);
        enforceScopeCap();
        return it->second;
    }

    static bool empty(const Pools &pools) {
        return std::ranges::all_of(pools, [](const auto &p) {
            return p.realSize() == 0;
        });
    }
#else
    std::vector<HistoryBigramPool> pools_;
#endif
    std::vector<float> poolWeight_;
};

HistoryBigram::HistoryBigram()
    : d_ptr(std::make_unique<HistoryBigramPrivate>()) {
    FCITX_D();
    const float p = 1.0 / (1 + HISTORY_BIGRAM_ALPHA_VALUE);
    constexpr std::array<int, 3> poolSize = {128, 8192, 65536};
    d->pools_.reserve(poolSize.size());
    d->poolWeight_.reserve(poolSize.size());
    for (auto size : poolSize) {
        d->pools_.emplace_back(size);
        float portion = 1.0F;
        if (d->pools_.size() != poolSize.size()) {
            portion *= 1 - p;
        }
        portion *= std::pow(p, d->pools_.size() - 1);
        d->poolWeight_.push_back(portion / d->pools_.back().maxSize());
    }
    setUnknownPenalty(
        std::log10(DEFAULT_LANGUAGE_MODEL_UNKNOWN_PROBABILITY_PENALTY));
}

FCITX_DEFINE_DEFAULT_DTOR_AND_MOVE(HistoryBigram)

#ifdef MIO_ENABLE_SMART_LEARNING
const std::string &HistoryBigram::scope() const {
    return d_ptr->activeScope_;
}

void HistoryBigram::setScope(const std::string &scope) {
    FCITX_D();
    if (scope == d->activeScope_) {
        d->touchScope(scope);
        return;
    }
    HistoryBigramPrivate::Pools next;
    if (auto it = d->inactive_.find(scope); it != d->inactive_.end()) {
        next = std::move(it->second);
        d->inactive_.erase(it);
    } else {
        next.reserve(d->pools_.size());
        for (const auto &pool : d->pools_) {
            next.emplace_back(pool.maxSize());
        }
    }
    if (!d->empty(d->pools_)) {
        d->inactive_.emplace(d->activeScope_, std::move(d->pools_));
    } else {
        d->scopeTouch_.erase(d->activeScope_);
    }
    d->pools_ = std::move(next);
    d->activeScope_ = scope;
    d->touchScope(scope);
    d->enforceScopeCap();
}

bool HistoryBigram::clearScope(const std::string &scope) {
    FCITX_D();
    if (scope.empty()) return false;
    d->scopeTouch_.erase(scope);
    if (scope != d->activeScope_) return d->inactive_.erase(scope) != 0;
    const bool changed = !d->empty(d->pools_);
    for (auto &pool : d->pools_) pool.clear();
    return changed;
}

void HistoryBigram::mergeScope(const std::string &source, const std::string &target) {
    FCITX_D();
    if (source.empty() || source == target) return;
    if (source != d->activeScope_ && !d->inactive_.contains(source)) return;
    const auto &from = d->scope(source);
    auto &to = d->scope(target);
    // Merge oldest pool to hottest pool and cascade evictions downward so
    // hot sentences in target pool[0] are preserved in pool[1] rather than dropped.
    for (size_t i = from.size(); i-- > 0;) {
        auto evicted = to[i].appendFrom(from[i]);
        if (!evicted.empty() && i + 1 < to.size()) {
            d->populateSentenceIn(to, i + 1, std::move(evicted));
        }
    }
    clearScope(source);
}

#endif
void HistoryBigram::setUnknownPenalty(float unknown) {
    FCITX_D();
    d->unknown_ = unknown;
}

float HistoryBigram::unknownPenalty() const {
    FCITX_D();
    return d->unknown_;
}

void HistoryBigram::setUseOnlyUnigram(bool useOnlyUnigram) {
    FCITX_D();
    d->useOnlyUnigram_ = useOnlyUnigram;
}

bool HistoryBigram::useOnlyUnigram() const {
    FCITX_D();
    return d->useOnlyUnigram_;
}

void HistoryBigram::add(const libime::SentenceResult &sentence) {
    addWithCode(sentence, nullptr);
}

void HistoryBigram::addWithCode(
    const libime::SentenceResult &sentence,
    const ValidationCodeExtractor &validationCodeExtractor) {
    FCITX_D();
    d->populateSentence(d->pools_[0].add(
        sentence.sentence() |
        std::views::transform(
            [&validationCodeExtractor](const auto &item) -> WordWithCode {
                return {item->word(), validationCodeExtractor
                                          ? validationCodeExtractor(item)
                                          : ""};
            })));
}

void HistoryBigram::add(const std::vector<std::string> &sentence) {
    FCITX_D();
    d->populateSentence(d->pools_[0].add(
        sentence | std::views::transform([](const auto &word) -> WordWithCode {
            return WordWithCode{word, ""};
        })));
}

void HistoryBigram::addWithCode(
    const std::vector<WordWithCode> &sentenceWithValidationCode) {
    FCITX_D();
    d->populateSentence(d->pools_[0].add(sentenceWithValidationCode));
}

bool HistoryBigram::isUnknown(std::string_view v) const {
    FCITX_D();
    return std::ranges::all_of(d->pools_, [v](const HistoryBigramPool &pool) {
        return pool.isUnknown({v, ""});
    });
}

float HistoryBigram::score(std::string_view prev, std::string_view cur) const {
    return scoreWithCode({prev, ""}, {cur, ""});
}

float HistoryBigram::scoreWithCode(WordWithCodeView prev,
                                   WordWithCodeView cur) const {
    FCITX_D();
    if (prev.first.empty()) {
        prev.first = "<s>";
    }
    if (cur.first.empty()) {
        cur.first = "<unk>";
    }

    const float bigramWeight = d->useOnlyUnigram_ ? 0.0F : 0.8F;
    const float unigramWeight = 1.0F - bigramWeight;
    const float poolWeightHalf = d->poolWeight_[0] / 2.0F;

#ifdef MIO_ENABLE_SMART_LEARNING
    // Normalize unigrams by actual weighted token mass (at least nominal
    // unigramSize) so multi-word sentences don't over-inflate probabilities.
    const float unigramDenom =
        std::max(d->unigramSize(), d->unigramMass()) + poolWeightHalf;
    float pr = unigramWeight * d->unigramFreq(cur) / unigramDenom;
#else
    // add 0.5 to avoid div 0
    float pr = unigramWeight * d->unigramFreq(cur) /
               (d->unigramSize() + poolWeightHalf);
#endif
    if (!d->useOnlyUnigram_) {
#ifdef MIO_ENABLE_SMART_LEARNING
        float biWeighted = 0.0F;
        int32_t rawBi = 0;
        for (size_t i = 0; i < d->pools_.size(); ++i) {
            const int32_t c = d->pools_[i].bigramFreq(prev, cur);
            if (c > 0) {
                rawBi += c;
                biWeighted += static_cast<float>(c) * d->poolWeight_[i];
            }
        }
        if (biWeighted > 0.0F) {
            // Attenuate 1-hit accidental Pool-0 bigrams while preserving full
            // probability mass for repeated (confirmed) user bigrams.
            const float biConf =
                (rawBi <= 1) ? 0.25F : (rawBi == 2 ? 0.72F : 1.0F);
            pr += bigramWeight * biConf * biWeighted /
                  (d->unigramFreq(prev) + poolWeightHalf);
        }
#else
        pr += bigramWeight * d->bigramFreq(prev, cur) /
              (d->unigramFreq(prev) + poolWeightHalf);
#endif
    }

    pr = std::min<float>(pr, 1.0F);
    if (pr == 0) {
        return d->unknown_;
    }

    return std::log10(pr);
}

void HistoryBigram::load(std::istream &in) {
    FCITX_D();
    uint32_t magic = 0;
    uint32_t version = 0;
    throw_if_io_fail(unmarshall(in, magic));
    if (magic != historyBinaryFormatMagic) {
        throw std::invalid_argument("Invalid history magic.");
    }
    throw_if_io_fail(unmarshall(in, version));
#ifdef MIO_ENABLE_SMART_LEARNING
    // Transactional load: parse into temporary buffers so a corrupted file
    // never destroys existing in-memory state.
    const auto previous = d->activeScope_;
    HistoryBigramPrivate::Pools loadedPools;
    loadedPools.reserve(d->pools_.size());
    for (const auto &pool : d->pools_) {
        loadedPools.emplace_back(pool.maxSize());
    }
    std::unordered_map<std::string, HistoryBigramPrivate::Pools> loadedInactive;
    std::unordered_map<std::string, uint64_t> loadedTouch;
    uint64_t loadedTick = 0;
    auto loadedScope = [&](const std::string &id) -> HistoryBigramPrivate::Pools & {
        loadedTouch[id] = ++loadedTick;
        if (id.empty()) {
            return loadedPools;
        }
        auto [it, added] = loadedInactive.try_emplace(id);
        if (added) {
            it->second.reserve(d->pools_.size());
            for (const auto &pool : d->pools_) {
                it->second.emplace_back(pool.maxSize());
            }
        }
        return it->second;
    };
#endif
    switch (version) {
#ifdef MIO_ENABLE_SMART_LEARNING
    case scopedHistoryVersion:
        readZSTDCompressed(in, [&](std::istream &stream) {
            uint32_t count = 0;
            throw_if_io_fail(unmarshall(stream, count));
            if (count > 512) {
                throw std::invalid_argument("Too many history scopes.");
            }
            while (count--) {
                std::string id;
                throw_if_io_fail(unmarshallString(stream, id));
                for (auto &pool : loadedScope(id)) pool.load(stream);
            }
        });
        break;
#endif
    case 1:
#ifdef MIO_ENABLE_SMART_LEARNING
        std::ranges::for_each(loadedPools | std::views::take(2),
                              [&in](auto &pool) { pool.load(in); });
#else
        std::ranges::for_each(d->pools_ | std::views::take(2),
                              [&in](auto &pool) { pool.load(in); });
#endif
        break;
    case 2:
#ifdef MIO_ENABLE_SMART_LEARNING
        std::ranges::for_each(loadedPools, [&in](auto &pool) { pool.load(in); });
#else
        std::ranges::for_each(d->pools_, [&in](auto &pool) { pool.load(in); });
#endif
        break;
    case 3:
    case historyBinaryFormatVersion:
        // For version 3 and version 4, the format is the same, but version 4
        // contains additional code data, bump the version to it not backward
        // compatible with version 3.
        readZSTDCompressed(in, [&](std::istream &compressIn) {
#ifdef MIO_ENABLE_SMART_LEARNING
            std::ranges::for_each(loadedPools, [&compressIn](auto &pool) {
                pool.load(compressIn);
            });
#else
            std::ranges::for_each(d->pools_, [&compressIn](auto &pool) {
                pool.load(compressIn);
            });
#endif
        });
        break;
    default:
        throw std::invalid_argument("Invalid history version.");
    }
#ifdef MIO_ENABLE_SMART_LEARNING
    d->pools_ = std::move(loadedPools);
    d->inactive_ = std::move(loadedInactive);
    d->scopeTouch_ = std::move(loadedTouch);
    d->scopeTick_ = loadedTick;
    d->activeScope_.clear();
    d->enforceScopeCap();
    setScope(previous);
#endif
}

void HistoryBigram::loadText(std::istream &in) {
    FCITX_D();
    std::ranges::for_each(d->pools_, [&in](auto &pool) { pool.loadText(in); });
}

void HistoryBigram::save(std::ostream &out) {
    FCITX_D();
    throw_if_io_fail(marshall(out, historyBinaryFormatMagic));
#ifdef MIO_ENABLE_SMART_LEARNING
    if (!d->inactive_.empty() || !d->activeScope_.empty()) {
        throw_if_io_fail(marshall(out, scopedHistoryVersion));
        writeZSTDCompressed(out, [d](std::ostream &stream) {
            const uint32_t count = d->inactive_.size() + 1;
            throw_if_io_fail(marshall(stream, count));
            auto saveScope = [&](const std::string &id, auto &pools) {
                throw_if_io_fail(marshallString(stream, id));
                for (auto &pool : pools) pool.save(stream);
            };
            saveScope(d->activeScope_, d->pools_);
            for (auto &[id, pools] : d->inactive_) saveScope(id, pools);
        });
        return;
    }
#endif
    throw_if_io_fail(marshall(out, historyBinaryFormatVersion));

    writeZSTDCompressed(out, [d](std::ostream &compressOut) {
        std::ranges::for_each(
            d->pools_, [&compressOut](auto &pool) { pool.save(compressOut); });
    });
}

#ifdef MIO_ENABLE_SMART_LEARNING
void HistoryBigram::saveLegacyV4(std::ostream &out) {
    FCITX_D();
    throw_if_io_fail(marshall(out, historyBinaryFormatMagic));
    throw_if_io_fail(marshall(out, historyBinaryFormatVersion));

    writeZSTDCompressed(out, [d](std::ostream &compressOut) {
        if (d->activeScope_.empty()) {
            std::ranges::for_each(d->pools_, [&compressOut](auto &pool) {
                pool.save(compressOut);
            });
            return;
        }
        if (auto it = d->inactive_.find(""); it != d->inactive_.end()) {
            std::ranges::for_each(it->second, [&compressOut](auto &pool) {
                pool.save(compressOut);
            });
            return;
        }
        std::vector<HistoryBigramPool> emptyPools;
        emptyPools.reserve(d->pools_.size());
        for (const auto &p : d->pools_) {
            emptyPools.emplace_back(p.maxSize());
        }
        std::ranges::for_each(emptyPools, [&compressOut](auto &pool) {
            pool.save(compressOut);
        });
    });
}

#endif
void HistoryBigram::dump(std::ostream &out) {
    FCITX_D();
    std::ranges::for_each(d->pools_,
                          [&out](const auto &pool) { pool.dump(out); });
}

void HistoryBigram::clear() {
    FCITX_D();
#ifdef MIO_ENABLE_SMART_LEARNING
    d->inactive_.clear();
    d->scopeTouch_.clear();
    d->scopeTick_ = 0;
#endif
    std::ranges::for_each(d->pools_, std::mem_fn(&HistoryBigramPool::clear));
}

void HistoryBigram::forget(std::string_view word) { forget(word, ""); }

void HistoryBigram::forget(std::string_view word, std::string_view code) {
    FCITX_D();
#ifdef MIO_ENABLE_SMART_LEARNING
    for (auto &[_, pools] : d->inactive_) {
        for (auto &pool : pools) pool.forget(word, code);
    }
#endif
    std::ranges::for_each(
        d->pools_, [word, code](auto &pool) { pool.forget(word, code); });
}

void HistoryBigram::fillPredict(std::unordered_set<std::string> &words,
                                const std::vector<std::string> &sentence,
                                size_t maxSize) const {
    FCITX_D();
    if (maxSize > 0 && words.size() >= maxSize) {
        return;
    }
    std::string lookup;
    if (!sentence.empty()) {
        lookup = sentence.back();
    } else {
        lookup = "<s>";
    }
    lookup += bigramSeparator;
#ifdef MIO_ENABLE_SMART_LEARNING
    if (maxSize == 0) {
        std::ranges::for_each(
            d->pools_, [&words, &lookup](const HistoryBigramPool &pool) {
                pool.fillPredict(words, lookup, 0);
            });
        return;
    }
    // Aggregate recency-weighted frequencies and raw counts across all pools
    // before selecting top-K so UTF-8 lexicographic trie order cannot starve
    // high-frequency words and 1-hit Pool-0 noise cannot starve confirmed
    // Pool-1/2 bigrams before Prediction filters rawBi < 2.
    const size_t scanLimit = std::max<size_t>(maxSize * 48, 2048);
    std::unordered_map<std::string, WeightedTrie::PredictAgg> scored;
    scored.reserve(std::min<size_t>(scanLimit, 512));
    for (size_t i = 0; i < d->pools_.size(); ++i) {
        d->pools_[i].fillPredictWeighted(scored, lookup, d->poolWeight_[i],
                                         scanLimit);
    }
    struct RankedItem {
        bool confirmed = false;
        float weighted = 0.0F;
        int32_t raw = 0;
        std::string word;
    };
    std::vector<RankedItem> ranked;
    ranked.reserve(scored.size());
    for (auto &[w, agg] : scored) {
        if (prediction_filter::isInvalidPredictionTarget(w) ||
            prediction_filter::isImmediateEchoForSentence(sentence, w)) {
            continue;
        }
        if (!words.contains(w)) {
            ranked.push_back(
                {agg.raw >= 2, agg.weighted, agg.raw, std::move(w)});
        }
    }
    const size_t remain = maxSize - words.size();
    if (ranked.size() > remain) {
        std::nth_element(
            ranked.begin(), ranked.begin() + remain, ranked.end(),
            [](const RankedItem &lhs, const RankedItem &rhs) {
                if (lhs.confirmed != rhs.confirmed) {
                    return lhs.confirmed > rhs.confirmed;
                }
                if (lhs.weighted != rhs.weighted) {
                    return lhs.weighted > rhs.weighted;
                }
                return lhs.raw > rhs.raw;
            });
        ranked.resize(remain);
    }
    for (auto &item : ranked) {
        words.emplace(std::move(item.word));
    }
#else
    std::ranges::for_each(
        d->pools_, [&words, &lookup, maxSize](const HistoryBigramPool &pool) {
            pool.fillPredict(words, lookup, maxSize);
        });
#endif
}

bool HistoryBigram::containsBigram(std::string_view prev,
                                   std::string_view cur) const {
    FCITX_D();
    return std::ranges::any_of(
        d->pools_, [&prev, &cur](const HistoryBigramPool &pool) {
            return pool.bigramFreq({prev, ""}, {cur, ""}) > 0;
        });
}

float HistoryBigram::unigramFrequency(WordWithCodeView word) const {
    FCITX_D();
    return d->unigramFreq(word);
}

float HistoryBigram::bigramFrequency(WordWithCodeView prev,
                                     WordWithCodeView cur) const {
    FCITX_D();
    return d->bigramFreq(prev, cur);
}

int32_t HistoryBigram::rawUnigramFrequency(WordWithCodeView word) const {
    FCITX_D();
    int32_t freq = 0;
    for (const auto &pool : d->pools_) {
        freq += pool.unigramFreq(word);
    }
    return freq;
}

int32_t HistoryBigram::rawBigramFrequency(WordWithCodeView prev,
                                          WordWithCodeView cur) const {
    FCITX_D();
    int32_t freq = 0;
    for (const auto &pool : d->pools_) {
        freq += pool.bigramFreq(prev, cur);
    }
    return freq;
}

float HistoryBigram::score(const WordNode *prev, const WordNode *cur) const {
    return scoreWithCode(prev, cur, nullptr);
}

float HistoryBigram::scoreWithCode(
    const WordNode *prev, const WordNode *cur,
    const ValidationCodeExtractor &extractor) const {
    return scoreWithCode(
        {prev ? prev->word() : "", extractor && prev ? extractor(prev) : ""},
        {cur ? cur->word() : "", extractor && cur ? extractor(cur) : ""});
}

void HistoryBigram::addWithContext(const std::vector<WordWithCode> &context,
                                   std::vector<WordWithCode> newSentence) {
    FCITX_D();
    if (context.empty() ||
        !d->pools_[0].maybeAppendToLatestSentence(context, newSentence)) {
        addWithCode(newSentence);
    }
}

#ifdef MIO_ENABLE_SMART_LEARNING
bool HistoryBigram::undoLatest(const std::vector<WordWithCode> &sentence) {
    FCITX_D();
    return d->pools_[0].undoLatest(sentence);
}

#endif
} // namespace libime
