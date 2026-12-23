/*
 * SPDX-FileCopyrightText: 2026 Fcitx5 for Android Contributors
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */
#ifndef _FCITX_LIBIME_CORE_PREDICTIONFILTER_P_H_
#define _FCITX_LIBIME_CORE_PREDICTIONFILTER_P_H_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace libime::prediction_filter {

inline size_t decodeUtf8Char(const char *p, size_t rem, uint32_t &cpOut) {
    if (rem == 0) {
        cpOut = 0;
        return 0;
    }
    const auto b0 = static_cast<unsigned char>(p[0]);
    if ((b0 & 0x80U) == 0) {
        cpOut = b0;
        return 1;
    }
    if ((b0 & 0xE0U) == 0xC0U && rem >= 2) {
        const auto b1 = static_cast<unsigned char>(p[1]);
        if ((b1 & 0xC0U) == 0x80U) {
            cpOut = ((b0 & 0x1FU) << 6) | (b1 & 0x3FU);
            return 2;
        }
    }
    if ((b0 & 0xF0U) == 0xE0U && rem >= 3) {
        const auto b1 = static_cast<unsigned char>(p[1]);
        const auto b2 = static_cast<unsigned char>(p[2]);
        if ((b1 & 0xC0U) == 0x80U && (b2 & 0xC0U) == 0x80U) {
            cpOut = ((b0 & 0x0FU) << 12) | ((b1 & 0x3FU) << 6) | (b2 & 0x3FU);
            return 3;
        }
    }
    if ((b0 & 0xF8U) == 0xF0U && rem >= 4) {
        const auto b1 = static_cast<unsigned char>(p[1]);
        const auto b2 = static_cast<unsigned char>(p[2]);
        const auto b3 = static_cast<unsigned char>(p[3]);
        if ((b1 & 0xC0U) == 0x80U && (b2 & 0xC0U) == 0x80U &&
            (b3 & 0xC0U) == 0x80U) {
            cpOut = ((b0 & 0x07U) << 18) | ((b1 & 0x3FU) << 12) |
                    ((b2 & 0x3FU) << 6) | (b3 & 0x3FU);
            return 4;
        }
    }
    cpOut = b0;
    return 1;
}

inline size_t utf8CharLength(std::string_view s) {
    size_t n = 0;
    for (unsigned char c : s) {
        if ((c & 0xC0U) != 0x80U) {
            ++n;
        }
    }
    return n;
}

inline bool isHanCodePoint(uint32_t cp) {
    return (cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0x4E00 && cp <= 0x9FFF) ||
           (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0x20000 && cp <= 0x2FA1F);
}

inline bool isAllHan(std::string_view s) {
    if (s.empty()) {
        return false;
    }
    for (size_t i = 0; i < s.size();) {
        uint32_t cp = 0;
        const size_t step = decodeUtf8Char(s.data() + i, s.size() - i, cp);
        if (step == 0 || !isHanCodePoint(cp)) {
            return false;
        }
        i += step;
    }
    return true;
}

inline bool isPunctuationOrSymbolCodePoint(uint32_t cp) {
    if (cp <= 0x20 || cp == 0x7F) {
        return true;
    }
    if ((cp >= 0x21 && cp <= 0x2F) || (cp >= 0x3A && cp <= 0x40) ||
        (cp >= 0x5B && cp <= 0x60) || (cp >= 0x7B && cp <= 0x7E)) {
        return true;
    }
    if ((cp >= 0x00A0 && cp <= 0x00BF) || // Latin-1 punctuation & symbols
        (cp >= 0x2000 && cp <= 0x206F) || // General Punctuation (—, …, “, ”)
        (cp >= 0x2190 && cp <= 0x27BF) || // Arrows, math, box, dingbats
        (cp >= 0x3000 && cp <= 0x303F) || // CJK Symbols and Punctuation
        (cp >= 0xFE10 && cp <= 0xFE1F) || // Vertical Forms
        (cp >= 0xFE30 && cp <= 0xFE6F) || // CJK Compatibility / Small Forms
        (cp >= 0xFF01 && cp <= 0xFF0F) || // Fullwidth punctuation
        (cp >= 0xFF1A && cp <= 0xFF20) || // Fullwidth colon..at
        (cp >= 0xFF3B && cp <= 0xFF40) || // Fullwidth brackets
        (cp >= 0xFF5B && cp <= 0xFF65)) { // Fullwidth braces & halfwidth punc
        return true;
    }
    return false;
}

inline bool isInvalidPredictionTarget(std::string_view w) {
    if (w.empty() || w == "<unk>" || w == "<s>" || w == "</s>") {
        return true;
    }
    for (size_t i = 0; i < w.size();) {
        uint32_t cp = 0;
        const size_t step = decodeUtf8Char(w.data() + i, w.size() - i, cp);
        if (step == 0) {
            return true;
        }
        if (!isPunctuationOrSymbolCodePoint(cp)) {
            return false;
        }
        i += step;
    }
    return true;
}

// Curated productive Chinese reduplicable single characters (AA pattern:
// verbs, adjectives, kinship, measure/time words, and common interjections).
inline bool isReduplicableSingleHan(std::string_view w) {
    static constexpr std::array<std::string_view, 126> kTable = {
        "个", "丝", "买", "亮", "亲", "人", "件", "低", "住", "停",
        "偷", "写", "冷", "凉", "准", "动", "单", "句", "叫", "吃",
        "吹", "呀", "呆", "味", "呼", "呵", "响", "哑", "哥", "哭",
        "哼", "啊", "啦", "喂", "喜", "喝", "嗯", "嘟", "嘀", "嘻",
        "嘿", "回", "圆", "处", "多", "大", "天", "好", "妈", "妹",
        "姐", "姑", "姨", "娃", "娘", "嫂", "宝", "家", "宽", "对",
        "小", "少", "尝", "层", "常", "干", "平", "年", "度", "座",
        "开", "张", "强", "快", "怕", "急", "怪", "总", "想", "慢",
        "懂", "打", "拍", "抱", "拉", "按", "挑", "换", "排", "推",
        "提", "搞", "搬", "摸", "擦", "改", "放", "整", "新", "早",
        "时", "明", "星", "暖", "暗", "更", "月", "次", "歇", "步",
        "段", "每", "气", "洗", "浅", "清", "深", "温", "游", "满",
        "滴", "点", "热", "爸", "爷", "玩",
    };
    static constexpr std::array<std::string_view, 79> kTable2 = {
        "白", "看", "真", "睡", "稳", "空", "站", "笑", "算", "紧",
        "红", "细", "练", "绿", "缓", "老", "聊", "听", "胖", "自",
        "苦", "蓝", "行", "装", "见", "记", "讲", "试", "说", "读",
        "谈", "调", "谢", "走", "起", "跑", "跟", "跳", "踩", "轻",
        "转", "近", "远", "逛", "通", "遍", "重", "长", "问", "闲",
        "闻", "静", "高", "黑", "齐", "哇", "哈", "查", "找", "帮",
        "陪", "猜", "碰", "收", "理", "奶", "叔", "弟", "舅", "日",
        "声", "字", "趟", "阵", "片", "块", "条", "颗", "粒",
    };
    static constexpr std::array<std::string_view, 56> kTable3 = {
        "哎", "诶", "哦", "噢", "呦", "哟", "嗬", "瞅", "瞧", "别",
        "来", "去", "等", "坐", "给", "数", "切", "贴", "摇", "晒",
        "泡", "穿", "戴", "带", "溜", "飞", "飘", "闪", "晃", "乖",
        "棒", "香", "甜", "酸", "辣", "咸", "软", "硬", "滑", "湿",
        "直", "弯", "瘦", "美", "帅", "嫩", "旧", "假", "错", "咦",
        "嗨", "嘛", "吧", "呢", "背", "扫",
    };
    for (std::string_view item : kTable) {
        if (item == w) {
            return true;
        }
    }
    for (std::string_view item : kTable2) {
        if (item == w) {
            return true;
        }
    }
    for (std::string_view item : kTable3) {
        if (item == w) {
            return true;
        }
    }
    return false;
}

// Curated productive Chinese ABAB reduplicable 2-character verbs & expressions
// (e.g. "考虑考虑", "休息休息", "研究研究", "商量商量", "放松放松").
inline bool isReduplicableDoubleHan(std::string_view w) {
    static constexpr std::array<std::string_view, 96> kTable = {
        "休息", "放松", "考虑", "研究", "商量", "讨论", "沟通", "交流",
        "了解", "学习", "练习", "锻炼", "调整", "整理", "清理", "检查",
        "核对", "确认", "测试", "体验", "尝试", "感受", "体会", "思考",
        "琢磨", "打听", "观察", "照顾", "收拾", "打扫", "活动", "溜达",
        "散步", "热闹", "高兴", "开心", "舒服", "明白", "清楚", "仔细",
        "认真", "好好", "慢慢", "轻轻", "悄悄", "哈哈", "呵呵", "嘿嘿",
        "嘻嘻", "谢谢", "拜拜", "辛苦", "帮忙", "解释", "介绍", "说明",
        "汇报", "总结", "复盘", "反思", "对比", "比较", "评估", "规划",
        "安排", "准备", "复习", "预习", "巩固", "消化", "适应", "配合",
        "协调", "平衡", "优化", "改进", "改善", "完善", "梳理", "排查",
        "验证", "校验", "演示", "展示", "表现", "培养", "提醒", "鼓励",
        "安慰", "陪伴", "招待", "感谢", "欣赏", "品尝", "回味", "回忆",
    };
    for (std::string_view item : kTable) {
        if (item == w) {
            return true;
        }
    }
    return false;
}

inline bool isLegalChineseReduplication(std::string_view prev,
                                        std::string_view cand,
                                        std::string_view prev2 = {}) {
    if (prev.empty() || prev != cand) {
        return false;
    }
    // Block triple stuttering (e.g. "看 看 -> 看").
    if (!prev2.empty() && prev2 == prev) {
        return false;
    }
    if (!isAllHan(cand)) {
        return false;
    }
    const size_t chars = utf8CharLength(cand);
    if (chars == 1) {
        return isReduplicableSingleHan(cand);
    }
    if (chars == 2) {
        return isReduplicableDoubleHan(cand);
    }
    return false;
}

// Suffix-overlap echo: e.g. prev = "没问题", cand = "问题" or "题";
// prev = "工作计划", cand = "计划"; prev = "可以", cand = "以".
inline bool isSuffixOverlapEcho(std::string_view prev, std::string_view cand) {
    if (prev.empty() || cand.empty() || prev.size() <= cand.size()) {
        return false;
    }
    if (utf8CharLength(prev) < 2) {
        return false;
    }
    return prev.ends_with(cand);
}

// Multi-char words that commonly recur within a single clause at distance >= 2
// (pronouns, auxiliaries, conjunctions) and should not be hard-blocked at dist 2..5.
inline bool isCommonClauseRecurrentMulti(std::string_view w) {
    static constexpr std::array<std::string_view, 28> kTable = {
        "我们", "你们", "他们", "她们", "自己", "大家", "什么", "怎么",
        "这个", "那个", "这样", "那样", "可以", "不是", "没有", "就是",
        "还是", "已经", "应该", "觉得", "知道", "因为", "所以", "但是",
        "如果", "而且", "或者", "然后",
    };
    for (std::string_view item : kTable) {
        if (item == w) {
            return true;
        }
    }
    return false;
}

// High-entropy single-Han structural/auxiliary function words with huge
// follower fan-out (excludes demonstratives/classifiers/causatives like
// "这/那/一/把/让/给/跟" that carry strong personal collocations).
// Governed ONLY as order-1 / single-character context keys (never banned as
// prediction targets themselves); order-2/3 anchors like "朋友 的 -> 生日"
// remain completely intact.
inline bool isHighEntropyFunctionWord(std::string_view w) {
    static constexpr std::array<std::string_view, 13> kTable = {
        "的", "了", "在", "是", "着", "过", "地",
        "和", "与", "对", "就", "都", "也",
    };
    for (std::string_view item : kTable) {
        if (item == w) {
            return true;
        }
    }
    return false;
}

// Immediate echo check against the most recently committed token (distance 1).
// Returns true if `cand` should be suppressed as an abnormal immediate echo.
inline bool isImmediatePredictionEcho(std::string_view prev,
                                      std::string_view prev2,
                                      std::string_view cand,
                                      bool isDictSuffix = false) {
    if (prev.empty() || cand.empty()) {
        return false;
    }
    if (cand == prev) {
        return !isLegalChineseReduplication(prev, cand, prev2);
    }
    if (!isDictSuffix && isSuffixOverlapEcho(prev, cand)) {
        return true;
    }
    if (isDictSuffix && utf8CharLength(cand) >= 2 &&
        isSuffixOverlapEcho(prev, cand)) {
        return true;
    }
    return false;
}

// Check if `cand` echoes any token in the recent clause window (distance 2..5),
// returning true for non-recurrent multi-char content words (or their suffix overlap
// with distance-1/2 tokens).
inline bool isShortWindowContentEcho(std::span<const std::string> recentTokens,
                                     std::string_view cand) {
    if (recentTokens.size() < 2 || cand.empty()) {
        return false;
    }
    if (utf8CharLength(cand) < 2 || !isAllHan(cand) ||
        isCommonClauseRecurrentMulti(cand)) {
        return false;
    }
    const size_t n = recentTokens.size();
    const size_t start = n > 5 ? n - 5 : 0;
    for (size_t i = start; i + 1 < n; ++i) {
        const std::string_view tok = recentTokens[i];
        if (tok == cand || isSuffixOverlapEcho(tok, cand)) {
            return true;
        }
    }
    return false;
}

inline bool isImmediateEchoForSentence(std::span<const std::string> sentence,
                                       std::string_view cand,
                                       bool isDictSuffix = false) {
    if (sentence.empty()) {
        return false;
    }
    const std::string_view prev = sentence.back();
    const std::string_view prev2 =
        sentence.size() >= 2 ? std::string_view(sentence[sentence.size() - 2])
                             : std::string_view{};
    return isImmediatePredictionEcho(prev, prev2, cand, isDictSuffix);
}

} // namespace libime::prediction_filter

#endif // _FCITX_LIBIME_CORE_PREDICTIONFILTER_P_H_
