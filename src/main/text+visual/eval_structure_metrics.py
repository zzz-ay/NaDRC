# -*- coding: utf-8 -*-
import os
import re
import json
import math
from typing import Dict, Any

import numpy as np
import pandas as pd
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

# =========================================================
# 路径配置：直接在这里改
# =========================================================
INPUT_JSON = "results_t5_visual_v4.json"
OUTPUT_CSV = "textvisual_test.csv"
OUTPUT_SUMMARY_JSON = "text+visual_test_summary.json"

# sentence embedding 模型
EMBED_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"


# =========================================================
# 基础工具函数
# =========================================================
def safe_text(x):
    if x is None:
        return ""
    return str(x).strip()


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    return float(np.dot(a, b) / denom)


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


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
    text = safe_text(text).lower()
    markers = [
        "!", "oh", "ah", "wow", "oops", "whoops", "haha", "ha ha",
        "really", "seriously", "finally", "i missed", "no way",
        "what", "why", "ugh", "great", "fine"
    ]
    for m in markers:
        if m in text:
            return 1
    return 0


# =========================================================
# 从 input_text 中解析可见 panels
# =========================================================
def extract_visible_panels(input_text: str) -> Dict[int, str]:
    """
    从 input_text 中提取：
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
        idx = int(idx_str)
        panels[idx] = safe_text(content)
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


# =========================================================
# 结构评分函数
# =========================================================
def anti_repetition_score(pred_sim_prev: float) -> float:
    """
    和前一格越像，分越低
    """
    score = 1.0 - sigmoid((pred_sim_prev - 0.55) * 10)
    return clamp01(score)


def target_semantic_score(pred_sim_target: float) -> float:
    score = (pred_sim_target + 1.0) / 2.0
    return clamp01(score)


def context_consistency_score(pred_sim_context: float, pred_sim_prev: float) -> float:
    """
    和整体上下文要有一定一致性，但不能只是前一格复述
    """
    context_part = sigmoid((pred_sim_context - 0.20) * 8)
    repeat_penalty = sigmoid((pred_sim_prev - 0.60) * 10)
    score = context_part * (1.0 - 0.6 * repeat_penalty)
    return clamp01(score)


def progression_score(pred_sim_prev: float, pred_sim_target: float, pred_len: int, pred_sent_cnt: int) -> float:
    """
    mask3 用：更强调推进，不要复述上一格
    """
    anti_rep = anti_repetition_score(pred_sim_prev)
    target_part = target_semantic_score(pred_sim_target)

    len_part = 1.0 if 4 <= pred_len <= 30 else 0.7 if 2 <= pred_len <= 40 else 0.4
    sent_part = 1.0 if 1 <= pred_sent_cnt <= 2 else 0.7

    score = 0.45 * anti_rep + 0.35 * target_part + 0.10 * len_part + 0.10 * sent_part
    return clamp01(score)


def closure_score(pred_sim_prev: float, pred_sim_target: float, pred_len: int, pred_sent_cnt: int, reaction_style: int) -> float:
    """
    mask4 用：更强调收束、短句、反应感
    """
    anti_rep = anti_repetition_score(pred_sim_prev)
    target_part = target_semantic_score(pred_sim_target)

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
        0.30 * anti_rep +
        0.30 * target_part +
        0.20 * len_part +
        0.10 * sent_part +
        0.10 * reaction_part
    )
    return clamp01(score)


def overall_structure_score(sample_scores: Dict[str, float], mask_panel: int) -> float:
    if mask_panel == 3:
        used = [
            sample_scores["anti_repetition_score"],
            sample_scores["context_consistency_score"],
            sample_scores["target_semantic_score"],
            sample_scores["progression_score"],
        ]
    else:
        used = [
            sample_scores["anti_repetition_score"],
            sample_scores["context_consistency_score"],
            sample_scores["target_semantic_score"],
            sample_scores["closure_score"],
        ]
    return float(np.mean(used))


# =========================================================
# 主程序
# =========================================================
def main():
    print(f"Loading inference results from: {INPUT_JSON}")
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Loaded {len(data)} samples")
    print(f"Loading embedding model: {EMBED_MODEL_NAME}")
    embedder = SentenceTransformer(EMBED_MODEL_NAME)

    rows = []

    for sample in tqdm(data, desc="Evaluating structure"):
        sample_id = safe_text(sample.get("sample_id", ""))
        file_name = safe_text(sample.get("file_name", ""))
        mask_panel = int(sample.get("mask_panel", 0))
        input_text = safe_text(sample.get("input_text", ""))
        target_text = safe_text(sample.get("target_text", ""))
        pred_text = safe_text(sample.get("prediction", sample.get("pred_text", "")))
        # pred_text = safe_text(sample.get("reranked_prediction", sample.get("pred_text", "")))

        visible_panels = extract_visible_panels(input_text)

        panel1 = safe_text(visible_panels.get(1, ""))
        panel2 = safe_text(visible_panels.get(2, ""))
        panel3 = safe_text(visible_panels.get(3, ""))
        panel4 = safe_text(visible_panels.get(4, ""))

        prev_text = get_prev_text(mask_panel, visible_panels)
        context_text = get_visible_context(mask_panel, visible_panels)

        texts_to_encode = [
            pred_text if pred_text else "[EMPTY]",
            target_text if target_text else "[EMPTY]",
            prev_text if prev_text else "[EMPTY]",
            context_text if context_text else "[EMPTY]",
        ]
        embs = embedder.encode(texts_to_encode, convert_to_numpy=True, normalize_embeddings=False)
        pred_emb, target_emb, prev_emb, context_emb = embs

        sim_pred_target = cosine_sim(pred_emb, target_emb)
        sim_pred_prev = cosine_sim(pred_emb, prev_emb)
        sim_pred_context = cosine_sim(pred_emb, context_emb)

        pred_len = word_count(pred_text)
        pred_sent_cnt = sentence_count(pred_text)
        reaction_style = has_reaction_style(pred_text)

        scores = {
            "anti_repetition_score": anti_repetition_score(sim_pred_prev),
            "context_consistency_score": context_consistency_score(sim_pred_context, sim_pred_prev),
            "target_semantic_score": target_semantic_score(sim_pred_target),
            "progression_score": 0.0,
            "closure_score": 0.0,
        }

        if mask_panel == 3:
            scores["progression_score"] = progression_score(
                sim_pred_prev, sim_pred_target, pred_len, pred_sent_cnt
            )
        elif mask_panel == 4:
            scores["closure_score"] = closure_score(
                sim_pred_prev, sim_pred_target, pred_len, pred_sent_cnt, reaction_style
            )

        scores["overall_structure_score"] = overall_structure_score(scores, mask_panel)

        row = {
            "sample_id": sample_id,
            "file_name": file_name,
            "mask_panel": mask_panel,
            "panel1": panel1,
            "panel2": panel2,
            "panel3": panel3,
            "panel4": panel4,
            "prev_text": prev_text,
            "context_text": context_text,
            "target_text": target_text,
            "pred_text": pred_text,
            "pred_len": pred_len,
            "pred_sent_cnt": pred_sent_cnt,
            "reaction_style": reaction_style,
            "sim_pred_target": sim_pred_target,
            "sim_pred_prev": sim_pred_prev,
            "sim_pred_context": sim_pred_context,
            **scores
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    print(f"Saved per-sample results to: {OUTPUT_CSV}")

    summary = {
        "overall": {
            "count": int(len(df)),
            "anti_repetition_score": float(df["anti_repetition_score"].mean()),
            "context_consistency_score": float(df["context_consistency_score"].mean()),
            "target_semantic_score": float(df["target_semantic_score"].mean()),
            "progression_score_mask3": float(df[df["mask_panel"] == 3]["progression_score"].mean()) if (df["mask_panel"] == 3).any() else None,
            "closure_score_mask4": float(df[df["mask_panel"] == 4]["closure_score"].mean()) if (df["mask_panel"] == 4).any() else None,
            "overall_structure_score": float(df["overall_structure_score"].mean())
        },
        "mask3": {},
        "mask4": {}
    }

    for mp in [3, 4]:
        sub = df[df["mask_panel"] == mp]
        if len(sub) == 0:
            continue
        summary[f"mask{mp}"] = {
            "count": int(len(sub)),
            "anti_repetition_score": float(sub["anti_repetition_score"].mean()),
            "context_consistency_score": float(sub["context_consistency_score"].mean()),
            "target_semantic_score": float(sub["target_semantic_score"].mean()),
            "progression_score": float(sub["progression_score"].mean()) if mp == 3 else None,
            "closure_score": float(sub["closure_score"].mean()) if mp == 4 else None,
            "overall_structure_score": float(sub["overall_structure_score"].mean())
        }

    with open(OUTPUT_SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Saved summary to: {OUTPUT_SUMMARY_JSON}")
    print("\n===== Summary =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()