# -*- coding: utf-8 -*-
import os
import re
import json
import math
from typing import Dict, List, Any

import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

# =========================================================
# 路径配置
# =========================================================
INPUT_JSON = "test_results_t5_visual_dualbranch_mixdecode.json"
OUTPUT_JSON = "test_dualbranch_mixdecode_reranked.json"

EMBED_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"

# ===== 候选重排权重 =====
MASK3_WEIGHTS = {
    "role_fit": 0.30,
    "progression": 0.30,
    "non_repetition": 0.25,
    "context": 0.10,
    "emotion": 0.05,
}

MASK4_WEIGHTS = {
    "role_fit": 0.30,
    "closure": 0.30,
    "non_repetition": 0.25,
    "context": 0.10,
    "emotion": 0.05,
}

# ===== 轻量附加项 =====
SOURCE_BONUS = {
    "beam": 0.02,
    "sample": 0.04,
    "contrastive": 0.01,
    "unknown": 0.00
}

WEIRD_WORDS = [
    "fucking", "wtf", "god damn", "fuck", "shit"
]

BAD_PATTERNS = [
    r"\bconfused and confused\b",
    r"\bpeaceful, and peaceful\b",
    r"\bnow in a wheelchair\b",
    r"\bnow wearing a t-shirt\b",
    r"\bnow dressed as a police officer\b",
    r"\bnow dressed as a vampire\b",
    r"\bwith a knife\b",
]

# =========================================================
# 工具函数
# =========================================================
def safe_text(x):
    if x is None:
        return ""
    return str(x).strip()


def normalize_text(text: str) -> str:
    text = safe_text(text).lower()
    text = text.replace("’", "'").replace("“", '"').replace("”", '"')
    return text


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    return float(np.dot(a, b) / denom)


def word_count(text: str) -> int:
    text = safe_text(text)
    if not text:
        return 0
    return len(text.split())


def sentence_count(text: str) -> int:
    text = safe_text(text)
    if not text:
        return 0
    seps = [".", "!", "?", "。", "！", "？"]
    cnt = 0
    for s in seps:
        cnt += text.count(s)
    return max(1, cnt) if len(text.split()) > 0 else 0


def has_reaction_style(text: str) -> int:
    text = normalize_text(text)
    markers = [
        "!", "oh", "ah", "wow", "oops", "whoops", "haha", "ha ha",
        "really", "seriously", "finally", "i missed", "no way",
        "what", "why", "ugh", "great", "fine", "red!", "it's red"
    ]
    for m in markers:
        if m in text:
            return 1
    return 0


def extract_visible_panels(input_text: str) -> Dict[int, str]:
    """
    从 input_text 解析：
    Panel 1: ...
    Panel 2: ...
    Panel 3: ...
    Panel 4: ...
    """
    input_text = safe_text(input_text)
    pattern = r"Panel\s+([1-4]):\s*(.*?)(?=\nPanel\s+[1-4]:|\n\nTask:|$)"
    matches = re.findall(pattern, input_text, flags=re.DOTALL)

    panels = {}
    for idx_str, content in matches:
        panels[int(idx_str)] = safe_text(content)
    return panels


def get_prev_text(mask_panel: int, visible_panels: Dict[int, str]) -> str:
    if mask_panel == 3:
        return safe_text(visible_panels.get(2, ""))
    elif mask_panel == 4:
        return safe_text(visible_panels.get(3, ""))
    return ""


def get_visible_context(mask_panel: int, visible_panels: Dict[int, str]) -> str:
    ordered = []
    for i in [1, 2, 3, 4]:
        if i == mask_panel:
            continue
        if i in visible_panels:
            ordered.append(safe_text(visible_panels[i]))
    return " ".join([x for x in ordered if x]).strip()


def deduplicate_keep_order(text_list):
    seen = set()
    results = []
    for x in text_list:
        x = safe_text(x)
        if x and x not in seen:
            seen.add(x)
            results.append(x)
    return results


def pick_candidates_from_sample(sample: Dict[str, Any]) -> List[str]:
    """
    优先读取 mixdecode 的 candidates_all。
    否则回退到旧版 candidates。
    """
    candidates_all = sample.get("candidates_all", [])
    candidates_old = sample.get("candidates", [])

    if isinstance(candidates_all, list) and len(candidates_all) > 0:
        return deduplicate_keep_order(candidates_all)

    if isinstance(candidates_old, list) and len(candidates_old) > 0:
        return deduplicate_keep_order(candidates_old)

    pred = safe_text(sample.get("prediction", ""))
    return [pred] if pred else []


def build_candidate_source_map(sample: Dict[str, Any]) -> Dict[str, str]:
    """
    记录每条候选最早来自哪一路：
    beam / sample / contrastive / unknown
    """
    source_map = {}

    for text in sample.get("candidates_beam", []) or []:
        text = safe_text(text)
        if text and text not in source_map:
            source_map[text] = "beam"

    for text in sample.get("candidates_sample", []) or []:
        text = safe_text(text)
        if text and text not in source_map:
            source_map[text] = "sample"

    for text in sample.get("candidates_contrastive", []) or []:
        text = safe_text(text)
        if text and text not in source_map:
            source_map[text] = "contrastive"

    return source_map


# =========================================================
# 各种评分项
# =========================================================
def non_repetition_score(sim_pred_prev: float) -> float:
    """
    和前一格越像，分越低
    """
    score = 1.0 - sigmoid((sim_pred_prev - 0.55) * 10)
    return clamp01(score)


def context_consistency_score(sim_pred_context: float, sim_pred_prev: float) -> float:
    """
    与整体上下文要有一定一致性，但不能只是复述前一格
    """
    context_part = sigmoid((sim_pred_context - 0.20) * 8)
    repeat_penalty = sigmoid((sim_pred_prev - 0.60) * 10)
    score = context_part * (1.0 - 0.6 * repeat_penalty)
    return clamp01(score)


def progression_score(sim_pred_prev: float, sim_pred_context: float, pred_len: int, pred_sent_cnt: int) -> float:
    """
    mask3: 更像推进/桥接/中介转折
    """
    anti_rep = non_repetition_score(sim_pred_prev)

    context_part = sigmoid((sim_pred_context - 0.18) * 8)

    len_part = 1.0 if 4 <= pred_len <= 30 else 0.7 if 2 <= pred_len <= 40 else 0.4
    sent_part = 1.0 if 1 <= pred_sent_cnt <= 2 else 0.7

    score = 0.45 * anti_rep + 0.30 * context_part + 0.15 * len_part + 0.10 * sent_part
    return clamp01(score)


def closure_quality_score(sim_pred_prev: float, pred_len: int, pred_sent_cnt: int, reaction_style: int) -> float:
    """
    mask4: 更像结尾/反应/payoff
    """
    anti_rep = non_repetition_score(sim_pred_prev)

    if 1 <= pred_len <= 12:
        len_part = 1.0
    elif pred_len <= 20:
        len_part = 0.8
    elif pred_len <= 35:
        len_part = 0.5
    else:
        len_part = 0.2

    sent_part = 1.0 if pred_sent_cnt <= 2 else 0.5
    reaction_part = 1.0 if reaction_style == 1 else 0.5

    score = (
        0.35 * anti_rep +
        0.25 * len_part +
        0.20 * sent_part +
        0.20 * reaction_part
    )
    return clamp01(score)


def role_fit_score(mask_panel: int, progression: float, closure: float, sim_pred_prev: float) -> float:
    anti_rep = non_repetition_score(sim_pred_prev)

    if mask_panel == 3:
        score = 0.65 * progression + 0.35 * anti_rep
    else:
        score = 0.65 * closure + 0.35 * anti_rep
    return clamp01(score)


def emotion_consistency_score(mask_panel: int, candidate: str, sim_pred_context: float) -> float:
    candidate = safe_text(candidate)
    pred_len = word_count(candidate)
    react = has_reaction_style(candidate)

    base = sigmoid((sim_pred_context - 0.15) * 8)

    if mask_panel == 4:
        react_bonus = 1.0 if react == 1 else 0.6
        len_bonus = 1.0 if pred_len <= 16 else 0.7
        score = 0.6 * base + 0.25 * react_bonus + 0.15 * len_bonus
    else:
        len_bonus = 1.0 if 4 <= pred_len <= 28 else 0.7
        react_bonus = 0.8 if react == 1 else 1.0
        score = 0.7 * base + 0.15 * len_bonus + 0.15 * react_bonus

    return clamp01(score)


def source_bonus(source: str) -> float:
    return SOURCE_BONUS.get(source, 0.0)


def weirdness_penalty(candidate: str) -> float:
    """
    给明显胡话 / 脏话 / 奇怪模板句一点轻惩罚。
    这里只做轻量，不要过强，以免误伤开放式合理解。
    """
    text = normalize_text(candidate)
    penalty = 0.0

    for w in WEIRD_WORDS:
        if w in text:
            penalty += 0.12

    for pat in BAD_PATTERNS:
        if re.search(pat, text):
            penalty += 0.10

    # 太长又没什么标点，常是拖沓描述
    wc = word_count(candidate)
    sc = sentence_count(candidate)
    if wc > 28 and sc <= 1:
        penalty += 0.05

    return min(penalty, 0.30)


# =========================================================
# 单条样本重排
# =========================================================
def rerank_one_sample(sample: Dict[str, Any], embedder: SentenceTransformer) -> Dict[str, Any]:
    sample_id = safe_text(sample.get("sample_id", ""))
    mask_panel = int(sample.get("mask_panel", 0))
    input_text = safe_text(sample.get("input_text", ""))

    candidates = pick_candidates_from_sample(sample)
    source_map = build_candidate_source_map(sample)

    visible_panels = extract_visible_panels(input_text)
    prev_text = get_prev_text(mask_panel, visible_panels)
    context_text = get_visible_context(mask_panel, visible_panels)

    if not candidates:
        sample["reranked_prediction"] = safe_text(sample.get("prediction", ""))
        sample["reranked_candidates"] = []
        return sample

    texts = [safe_text(c) if safe_text(c) else "[EMPTY]" for c in candidates]
    texts += [prev_text if prev_text else "[EMPTY]"]
    texts += [context_text if context_text else "[EMPTY]"]

    embs = embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=False)

    cand_embs = embs[:len(candidates)]
    prev_emb = embs[len(candidates)]
    context_emb = embs[len(candidates) + 1]

    scored_candidates = []

    for cand, cand_emb in zip(candidates, cand_embs):
        cand = safe_text(cand)
        cand_source = source_map.get(cand, "unknown")

        sim_pred_prev = cosine_sim(cand_emb, prev_emb)
        sim_pred_context = cosine_sim(cand_emb, context_emb)

        pred_len = word_count(cand)
        pred_sent_cnt = sentence_count(cand)
        reaction_style = has_reaction_style(cand)

        nonrep = non_repetition_score(sim_pred_prev)
        context_score = context_consistency_score(sim_pred_context, sim_pred_prev)

        progression = 0.0
        closure = 0.0

        if mask_panel == 3:
            progression = progression_score(
                sim_pred_prev, sim_pred_context, pred_len, pred_sent_cnt
            )
        elif mask_panel == 4:
            closure = closure_quality_score(
                sim_pred_prev, pred_len, pred_sent_cnt, reaction_style
            )

        rolefit = role_fit_score(mask_panel, progression, closure, sim_pred_prev)
        emotion = emotion_consistency_score(mask_panel, cand, sim_pred_context)

        if mask_panel == 3:
            base_score = (
                MASK3_WEIGHTS["role_fit"] * rolefit +
                MASK3_WEIGHTS["progression"] * progression +
                MASK3_WEIGHTS["non_repetition"] * nonrep +
                MASK3_WEIGHTS["context"] * context_score +
                MASK3_WEIGHTS["emotion"] * emotion
            )
        else:
            base_score = (
                MASK4_WEIGHTS["role_fit"] * rolefit +
                MASK4_WEIGHTS["closure"] * closure +
                MASK4_WEIGHTS["non_repetition"] * nonrep +
                MASK4_WEIGHTS["context"] * context_score +
                MASK4_WEIGHTS["emotion"] * emotion
            )

        s_bonus = source_bonus(cand_source)
        w_pen = weirdness_penalty(cand)

        final_score = base_score + s_bonus - w_pen
        final_score = max(0.0, final_score)

        scored_candidates.append({
            "text": cand,
            "candidate_source": cand_source,
            "final_score": float(final_score),
            "base_score": float(base_score),
            "source_bonus": float(s_bonus),
            "weirdness_penalty": float(w_pen),

            "role_fit_score": float(rolefit),
            "event_progression_score": float(progression),
            "closure_quality_score": float(closure),
            "non_repetition_score": float(nonrep),
            "context_consistency_score": float(context_score),
            "emotion_consistency_score": float(emotion),

            "sim_pred_prev": float(sim_pred_prev),
            "sim_pred_context": float(sim_pred_context),
            "pred_len": int(pred_len),
            "pred_sent_cnt": int(pred_sent_cnt),
            "reaction_style": int(reaction_style),
        })

    scored_candidates = sorted(scored_candidates, key=lambda x: x["final_score"], reverse=True)

    sample["reranked_prediction"] = scored_candidates[0]["text"]
    sample["reranked_candidates"] = scored_candidates

    return sample


# =========================================================
# 主程序
# =========================================================
def main():
    print(f"Loading candidate results from: {INPUT_JSON}")
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Loaded {len(data)} samples")
    print(f"Loading embedding model: {EMBED_MODEL_NAME}")
    embedder = SentenceTransformer(EMBED_MODEL_NAME)

    reranked_results = []
    for sample in tqdm(data, desc="Reranking mixdecode candidates"):
        reranked_sample = rerank_one_sample(sample, embedder)
        reranked_results.append(reranked_sample)

    os.makedirs(os.path.dirname(OUTPUT_JSON), exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(reranked_results, f, ensure_ascii=False, indent=2)

    print(f"✅ Reranked results saved to: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()