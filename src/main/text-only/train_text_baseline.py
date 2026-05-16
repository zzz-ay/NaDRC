# -*- coding: utf-8 -*-
import os
import json
import random
import numpy as np
import torch

os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ["LOCAL_RANK"] = "-1"
os.environ["RANK"] = "0"
os.environ["WORLD_SIZE"] = "1"

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)

# =========================
# Config
# =========================
TRAIN_JSON = "text_completion_train_v2.json"
VALID_JSON = "text_completion_valid_v2.json"
MODEL_NAME = "flan-t5-base"
OUTPUT_DIR = "flan_t5_comic_completion_v2"

MAX_INPUT_LEN = 320
MAX_TARGET_LEN = 128
SEED = 42

BATCH_SIZE = 8
NUM_EPOCHS = 20
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def load_json_as_dataset(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return Dataset.from_list(data)

def preprocess_function(examples, tokenizer):
    model_inputs = tokenizer(
        examples["input_text"],
        max_length=MAX_INPUT_LEN,
        truncation=True,
        padding="max_length"
    )

    labels = tokenizer(
        text_target=examples["target_text"],
        max_length=MAX_TARGET_LEN,
        truncation=True,
        padding="max_length"
    )

    labels_ids = labels["input_ids"]
    for i in range(len(labels_ids)):
        labels_ids[i] = [
            (l if l != tokenizer.pad_token_id else -100)
            for l in labels_ids[i]
        ]

    model_inputs["labels"] = labels_ids
    return model_inputs

def main():
    set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading datasets...")
    train_dataset = load_json_as_dataset(TRAIN_JSON)
    valid_dataset = load_json_as_dataset(VALID_JSON)

    print(f"Train size: {len(train_dataset)}")
    print(f"Valid size: {len(valid_dataset)}")

    print("\n===== CHECK target_text =====")
    for i in range(min(5, len(train_dataset))):
        print(f"[{i}] {train_dataset[i]['target_text']}")
    print("================================\n")

    print("Loading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    print("Tokenizing datasets...")
    train_dataset = train_dataset.map(
        lambda x: preprocess_function(x, tokenizer),
        batched=True,
        remove_columns=train_dataset.column_names
    )
    valid_dataset = valid_dataset.map(
        lambda x: preprocess_function(x, tokenizer),
        batched=True,
        remove_columns=valid_dataset.column_names
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model
    )

    print("Sample check:")
    print(train_dataset[0]["labels"][:20])

    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,

        # 改成按 step 评估和保存
        evaluation_strategy="steps",
        save_strategy="steps",
        eval_steps=200,
        save_steps=200,

        logging_strategy="steps",
        logging_steps=50,

        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,

        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        num_train_epochs=NUM_EPOCHS,

        predict_with_generate=True,
        generation_max_length=MAX_TARGET_LEN,

        # 只保留一个最优checkpoint
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        # label_smoothing_factor=0.1,
        max_grad_norm=1.0,

        fp16=False,
        report_to="none"
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    print("Start training...")
    trainer.train()

    print("Saving best model...")
    best_model_dir = os.path.join(OUTPUT_DIR, "best_model")
    trainer.save_model(best_model_dir)
    tokenizer.save_pretrained(best_model_dir)

    print("Done.")

if __name__ == "__main__":
    main()