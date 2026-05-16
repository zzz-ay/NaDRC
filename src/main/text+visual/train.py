# -*- coding: utf-8 -*-
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AdamW, get_linear_schedule_with_warmup
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

# from dataset_t5 import ComicCompletionDatasetT5
from dataset_t5_mask import ComicCompletionDatasetT5
from model_t5 import VisualT5


# =========================
# 基本配置
# =========================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TRAIN_JSON = "text_completion_train.json"
VALID_JSON = "text_completion_valid.json"


FEATURES_DIR = "en_manga_visual_features"

T5_MODEL_PATH = "flan_t5_comic_completion/best_model"
SAVE_DIR = "t5_visual_best"

MAX_INPUT_LENGTH = 256
MAX_TARGET_LENGTH = 64
VISUAL_DIM = 768

BATCH_SIZE = 4
EPOCHS = 20
LR = 3e-5
WARMUP_RATIO = 0.1
NUM_WORKERS = 2

ALPHA_ROLE = 0.2

# ===== 新增：生成级约束超参数 =====
STRUCT_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
LAMBDA_REP = 0.10
LAMBDA_CTR = 0.20
MARGIN_REP = 0.00
MARGIN_CTR = 0.20


def collate_fn(batch):
    return {
        "input_ids": torch.stack([x["input_ids"] for x in batch], dim=0),
        "attention_mask": torch.stack([x["attention_mask"] for x in batch], dim=0),
        "labels": torch.stack([x["labels"] for x in batch], dim=0),
        "visual_feats": torch.stack([x["visual_feats"] for x in batch], dim=0),
        "visual_panel_ids": torch.stack([x["visual_panel_ids"] for x in batch], dim=0),
        "mask_panel": torch.stack([x["mask_panel"] for x in batch], dim=0),
        "task_id": torch.stack([x["task_id"] for x in batch], dim=0),

        # ===== 新增：文本约束字段 =====
        "prev_text": [x["prev_text"] for x in batch],
        "gt_text": [x["gt_text"] for x in batch],
        "neg_text": [x["neg_text"] for x in batch],

        "sample_id": [x["sample_id"] for x in batch],
        "file_name": [x["file_name"] for x in batch]
    }


def encode_texts(struct_encoder, texts):
    """
    用冻结的 sentence encoder 编码文本，返回 [B, D] tensor
    """
    texts = [str(x).strip() if x is not None else "" for x in texts]
    texts = [x if x else "[EMPTY]" for x in texts]

    embs = struct_encoder.encode(
        texts,
        convert_to_tensor=True,
        normalize_embeddings=True
    )
    return embs.to(DEVICE)


def compute_rep_loss(pred_repr, prev_repr, margin_rep=MARGIN_REP):
    """
    anti-repetition loss:
    pred_repr 不应太接近 prev_repr
    """
    rep_sim = F.cosine_similarity(pred_repr, prev_repr, dim=-1)   # [B]
    rep_loss = F.relu(rep_sim - margin_rep).mean()
    return rep_loss, rep_sim.mean().item()


def compute_ctr_loss(pred_repr, gt_repr, neg_repr, margin_ctr=MARGIN_CTR):
    """
    contrastive structural loss:
    """
    pos_sim = F.cosine_similarity(pred_repr, gt_repr, dim=-1)     # [B]
    neg_sim = F.cosine_similarity(pred_repr, neg_repr, dim=-1)    # [B]

    ctr_loss = F.relu(neg_sim - pos_sim + margin_ctr).mean()
    return ctr_loss, pos_sim.mean().item(), neg_sim.mean().item()


def evaluate(model, dataloader, struct_encoder):
    model.eval()

    total_loss = 0.0
    total_base_loss = 0.0
    total_gen_loss = 0.0
    total_role_loss = 0.0
    total_rep_loss = 0.0
    total_ctr_loss = 0.0

    total_role_correct = 0
    total_role_count = 0

    total_pos_sim = 0.0
    total_neg_sim = 0.0
    total_prev_sim = 0.0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)
            visual_feats = batch["visual_feats"].to(DEVICE)
            visual_panel_ids = batch["visual_panel_ids"].to(DEVICE)
            mask_panel = batch["mask_panel"].to(DEVICE)
            task_id = batch["task_id"].to(DEVICE)

            prev_text = batch["prev_text"]
            gt_text = batch["gt_text"]
            neg_text = batch["neg_text"]

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                visual_feats=visual_feats,
                visual_panel_ids=visual_panel_ids,
                mask_panel=mask_panel,
                task_id=task_id,
                labels=labels
            )

            base_loss = outputs["loss"]
            gen_loss = outputs["gen_loss"]
            role_loss = outputs["role_loss"]
            role_logits = outputs["role_logits"]
            pred_repr = outputs["pred_repr"]  # [B, struct_dim]

            # 编码辅助文本
            prev_repr = encode_texts(struct_encoder, prev_text)
            gt_repr = encode_texts(struct_encoder, gt_text)
            neg_repr = encode_texts(struct_encoder, neg_text)

            rep_loss, mean_prev_sim = compute_rep_loss(pred_repr, prev_repr, MARGIN_REP)
            ctr_loss, mean_pos_sim, mean_neg_sim = compute_ctr_loss(pred_repr, gt_repr, neg_repr, MARGIN_CTR)

            loss = base_loss + LAMBDA_REP * rep_loss + LAMBDA_CTR * ctr_loss

            total_loss += loss.item()
            total_base_loss += base_loss.item()
            total_gen_loss += gen_loss.item()
            total_role_loss += role_loss.item()
            total_rep_loss += rep_loss.item()
            total_ctr_loss += ctr_loss.item()

            total_prev_sim += mean_prev_sim
            total_pos_sim += mean_pos_sim
            total_neg_sim += mean_neg_sim

            role_pred = role_logits.argmax(dim=-1)
            total_role_correct += (role_pred == task_id).sum().item()
            total_role_count += task_id.size(0)

    avg_loss = total_loss / len(dataloader)
    avg_base_loss = total_base_loss / len(dataloader)
    avg_gen_loss = total_gen_loss / len(dataloader)
    avg_role_loss = total_role_loss / len(dataloader)
    avg_rep_loss = total_rep_loss / len(dataloader)
    avg_ctr_loss = total_ctr_loss / len(dataloader)

    avg_prev_sim = total_prev_sim / len(dataloader)
    avg_pos_sim = total_pos_sim / len(dataloader)
    avg_neg_sim = total_neg_sim / len(dataloader)

    role_acc = total_role_correct / total_role_count if total_role_count > 0 else 0.0

    return {
        "loss": avg_loss,
        "base_loss": avg_base_loss,
        "gen_loss": avg_gen_loss,
        "role_loss": avg_role_loss,
        "rep_loss": avg_rep_loss,
        "ctr_loss": avg_ctr_loss,
        "role_acc": role_acc,
        "mean_prev_sim": avg_prev_sim,
        "mean_pos_sim": avg_pos_sim,
        "mean_neg_sim": avg_neg_sim
    }


def main():
    os.makedirs(SAVE_DIR, exist_ok=True)

    print("Loading datasets...")
    train_dataset = ComicCompletionDatasetT5(
        json_path=TRAIN_JSON,
        tokenizer_name=T5_MODEL_PATH,
        features_dir=FEATURES_DIR,
        max_input_length=MAX_INPUT_LENGTH,
        max_target_length=MAX_TARGET_LENGTH,
        use_v_patch=False
    )

    valid_dataset = ComicCompletionDatasetT5(
        json_path=VALID_JSON,
        tokenizer_name=T5_MODEL_PATH,
        features_dir=FEATURES_DIR,
        max_input_length=MAX_INPUT_LENGTH,
        max_target_length=MAX_TARGET_LENGTH,
        use_v_patch=False
    )

    print(f"Train size: {len(train_dataset)}")
    print(f"Valid size: {len(valid_dataset)}")

    # sanity check
    first_item = train_dataset[0]
    print("\n===== CHECK one sample =====")
    print("sample_id   :", first_item["sample_id"])
    print("file_name   :", first_item["file_name"])
    print("mask_panel  :", first_item["mask_panel"].item())
    print("task_id     :", first_item["task_id"].item())   # 0=twist, 1=resolution
    print("prev_text   :", first_item["prev_text"])
    print("gt_text     :", first_item["gt_text"])
    print("neg_text    :", first_item["neg_text"])
    print("============================\n")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        collate_fn=collate_fn
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        collate_fn=collate_fn
    )

    print("Loading model...")
    model = VisualT5(
        t5_model_path=T5_MODEL_PATH,
        visual_dim=VISUAL_DIM,
        dropout=0.1,
        alpha_role=ALPHA_ROLE,
        struct_dim=768   # 和 mpnet 对齐更省事
    ).to(DEVICE)

    print("Loading frozen structural text encoder...")
    struct_encoder = SentenceTransformer(STRUCT_MODEL_NAME,device=DEVICE)
    struct_encoder.eval()

    optimizer = AdamW(model.parameters(), lr=LR)

    total_steps = len(train_loader) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    best_val_loss = float("inf")
    best_val_gen_loss = float("inf")

    print("Start training...")
    for epoch in range(EPOCHS):
        model.train()

        total_train_loss = 0.0
        total_train_base_loss = 0.0
        total_train_gen_loss = 0.0
        total_train_role_loss = 0.0
        total_train_rep_loss = 0.0
        total_train_ctr_loss = 0.0

        total_train_role_correct = 0
        total_train_role_count = 0

        total_train_prev_sim = 0.0
        total_train_pos_sim = 0.0
        total_train_neg_sim = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

        for batch in pbar:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)
            visual_feats = batch["visual_feats"].to(DEVICE)
            visual_panel_ids = batch["visual_panel_ids"].to(DEVICE)
            mask_panel = batch["mask_panel"].to(DEVICE)
            task_id = batch["task_id"].to(DEVICE)

            prev_text = batch["prev_text"]
            gt_text = batch["gt_text"]
            neg_text = batch["neg_text"]

            optimizer.zero_grad()

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                visual_feats=visual_feats,
                visual_panel_ids=visual_panel_ids,
                mask_panel=mask_panel,
                task_id=task_id,
                labels=labels
            )

            base_loss = outputs["loss"]       # gen + alpha_role * role
            gen_loss = outputs["gen_loss"]
            role_loss = outputs["role_loss"]
            role_logits = outputs["role_logits"]
            pred_repr = outputs["pred_repr"]

            prev_repr = encode_texts(struct_encoder, prev_text)
            gt_repr = encode_texts(struct_encoder, gt_text)
            neg_repr = encode_texts(struct_encoder, neg_text)

            rep_loss, mean_prev_sim = compute_rep_loss(pred_repr, prev_repr, MARGIN_REP)
            ctr_loss, mean_pos_sim, mean_neg_sim = compute_ctr_loss(pred_repr, gt_repr, neg_repr, MARGIN_CTR)

            loss = base_loss + LAMBDA_REP * rep_loss + LAMBDA_CTR * ctr_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()
            scheduler.step()

            total_train_loss += loss.item()
            total_train_base_loss += base_loss.item()
            total_train_gen_loss += gen_loss.item()
            total_train_role_loss += role_loss.item()
            total_train_rep_loss += rep_loss.item()
            total_train_ctr_loss += ctr_loss.item()

            total_train_prev_sim += mean_prev_sim
            total_train_pos_sim += mean_pos_sim
            total_train_neg_sim += mean_neg_sim

            role_pred = role_logits.argmax(dim=-1)
            batch_role_correct = (role_pred == task_id).sum().item()
            batch_role_count = task_id.size(0)

            total_train_role_correct += batch_role_correct
            total_train_role_count += batch_role_count

            batch_role_acc = batch_role_correct / batch_role_count if batch_role_count > 0 else 0.0

            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                base=f"{base_loss.item():.4f}",
                gen=f"{gen_loss.item():.4f}",
                role=f"{role_loss.item():.4f}",
                rep=f"{rep_loss.item():.4f}",
                ctr=f"{ctr_loss.item():.4f}",
                r_acc=f"{batch_role_acc:.4f}",
                p_sim=f"{mean_pos_sim:.3f}",
                n_sim=f"{mean_neg_sim:.3f}",
                prev=f"{mean_prev_sim:.3f}"
            )

        avg_train_loss = total_train_loss / len(train_loader)
        avg_train_base_loss = total_train_base_loss / len(train_loader)
        avg_train_gen_loss = total_train_gen_loss / len(train_loader)
        avg_train_role_loss = total_train_role_loss / len(train_loader)
        avg_train_rep_loss = total_train_rep_loss / len(train_loader)
        avg_train_ctr_loss = total_train_ctr_loss / len(train_loader)

        avg_train_prev_sim = total_train_prev_sim / len(train_loader)
        avg_train_pos_sim = total_train_pos_sim / len(train_loader)
        avg_train_neg_sim = total_train_neg_sim / len(train_loader)

        avg_train_role_acc = (
            total_train_role_correct / total_train_role_count
            if total_train_role_count > 0 else 0.0
        )

        val_metrics = evaluate(model, valid_loader, struct_encoder)

        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        print(
            f"Train | loss: {avg_train_loss:.4f} | "
            f"base_loss: {avg_train_base_loss:.4f} | "
            f"gen_loss: {avg_train_gen_loss:.4f} | "
            f"role_loss: {avg_train_role_loss:.4f} | "
            f"rep_loss: {avg_train_rep_loss:.4f} | "
            f"ctr_loss: {avg_train_ctr_loss:.4f} | "
            f"role_acc: {avg_train_role_acc:.4f}"
        )
        print(
            f"Train | pos_sim: {avg_train_pos_sim:.4f} | "
            f"neg_sim: {avg_train_neg_sim:.4f} | "
            f"prev_sim: {avg_train_prev_sim:.4f}"
        )

        print(
            f"Valid | loss: {val_metrics['loss']:.4f} | "
            f"base_loss: {val_metrics['base_loss']:.4f} | "
            f"gen_loss: {val_metrics['gen_loss']:.4f} | "
            f"role_loss: {val_metrics['role_loss']:.4f} | "
            f"rep_loss: {val_metrics['rep_loss']:.4f} | "
            f"ctr_loss: {val_metrics['ctr_loss']:.4f} | "
            f"role_acc: {val_metrics['role_acc']:.4f}"
        )
        print(
            f"Valid | pos_sim: {val_metrics['mean_pos_sim']:.4f} | "
            f"neg_sim: {val_metrics['mean_neg_sim']:.4f} | "
            f"prev_sim: {val_metrics['mean_prev_sim']:.4f}"
        )

        # 保存 last
        last_dir = os.path.join(SAVE_DIR, "lastmodel")
        os.makedirs(last_dir, exist_ok=True)
        model.t5.save_pretrained(last_dir)
        torch.save(model.state_dict(), os.path.join(SAVE_DIR, "last_visual_t5.pth"))

        # 保存 best by total loss
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]

            best_total_dir = os.path.join(SAVE_DIR, "best_by_total_loss")
            os.makedirs(best_total_dir, exist_ok=True)
            model.t5.save_pretrained(best_total_dir)
            torch.save(
                model.state_dict(),
                os.path.join(SAVE_DIR, "best_visual_t5_by_total_loss.pth")
            )
            print("Best model by total loss saved.")

        # 保存 best by gen loss
        if val_metrics["gen_loss"] < best_val_gen_loss:
            best_val_gen_loss = val_metrics["gen_loss"]

            best_gen_dir = os.path.join(SAVE_DIR, "best_by_gen_loss")
            os.makedirs(best_gen_dir, exist_ok=True)
            model.t5.save_pretrained(best_gen_dir)
            torch.save(
                model.state_dict(),
                os.path.join(SAVE_DIR, "best_visual_t5_by_gen_loss.pth")
            )
            print(" Best model by gen loss saved.")


if __name__ == "__main__":
    main()