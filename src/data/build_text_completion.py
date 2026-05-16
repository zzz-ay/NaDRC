# -*- coding: utf-8 -*-
import pandas as pd
import json
import os

CSV_PATH = "train_en1.csv"
OUTPUT_JSON = "text_completion_v2.json"

def clean_text(x):
    if pd.isna(x):
        return ""
    x = str(x).strip()
    x = x.replace("\n", " ").replace("\r", " ")
    x = " ".join(x.split())
    return x

def build_input_text(mask_panel, p1, p2, p3, p4):
    if mask_panel == 3:
        return (
            "You are given a four-panel comic with a narrative structure: setup, development, twist, and resolution.\n"
            "The third panel (twist) is missing.\n"
            "First, briefly reason about:\n"
            "- What is happening in the first two panels?\n"
            "- What outcome is shown in the fourth panel?\n"
            "- What kind of twist could logically connect them?\n\n"
            
            "Visible panels:\n"
            f"Panel 1: {p1}\n"
            f"Panel 2: {p2}\n"
            f"Panel 4: {p4}\n\n"
            "Task: Write the content description for the missing Panel 3."
        )
    elif mask_panel == 4:
        return (
            "You are given a four-panel comic with a narrative structure: setup, development, twist, and resolution.\n"
            "The fourth panel (resolution) is missing.\n"
            "First, briefly reason about:\n"
            "- What events lead up to the twist?\n"
            "- What kind of ending would complete the story?\n\n"
            
            "Visible panels:\n"
            f"Panel 1: {p1}\n"
            f"Panel 2: {p2}\n"
            f"Panel 3: {p3}\n\n"
            "Task: Write the content description for the missing Panel 4."
        )
    else:
        raise ValueError("mask_panel must be 3 or 4")

def build_sample(file_name, p1, p2, p3, p4, mask_panel):
    if mask_panel == 3:
        target_text = p3
    else:
        target_text = p4

    return {
        "sample_id": f"{os.path.splitext(file_name)[0]}_mask{mask_panel}",
        "file_name": file_name,
        "mask_panel": mask_panel,
        "input_text": build_input_text(mask_panel, p1, p2, p3, p4),
        "target_text": target_text
    }

def main():
    df = pd.read_csv(CSV_PATH)

    required_cols = ["file_name", "panel1", "panel2", "panel3", "panel4"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    results = []

    for _, row in df.iterrows():
        file_name = clean_text(row["file_name"])
        p1 = clean_text(row["panel1"])
        p2 = clean_text(row["panel2"])
        p3 = clean_text(row["panel3"])
        p4 = clean_text(row["panel4"])

        if not file_name or not p1 or not p2 or not p3 or not p4:
            continue

        results.append(build_sample(file_name, p1, p2, p3, p4, 3))
        results.append(build_sample(file_name, p1, p2, p3, p4, 4))

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Done. Saved {len(results)} samples to {OUTPUT_JSON}")

if __name__ == "__main__":
    main()