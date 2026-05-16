# -*- coding: utf-8 -*-
import os
import re
import json
import torch
from torch.utils.data import Dataset
from transformers import T5Tokenizer


class ComicCompletionDatasetT5(Dataset):
    """
    四格漫画缺失格文本补全 Dataset

    额外返回：
    - prev_text: 前一格文本（用于 anti-repetition）
    - gt_text  : 真实缺失格文本（用于 contrastive positive）
    - neg_text : 错误角色 / 错位文本（用于 contrastive negative）
    """

    def __init__(
        self,
        json_path,
        tokenizer_name=None,
        features_dir=None,
        max_input_length=256,
        max_target_length=64,
        use_v_patch=False,
        prompt_mode="original"
    ):
        super().__init__()

        with open(json_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)

        self.tokenizer = T5Tokenizer.from_pretrained(tokenizer_name)
        self.features_dir = features_dir
        self.max_input_length = max_input_length
        self.max_target_length = max_target_length
        self.use_v_patch = use_v_patch
        self.prompt_mode = prompt_mode

        if self.prompt_mode not in ["original", "infilling_v1"]:
            raise ValueError(f"Unsupported prompt_mode: {self.prompt_mode}")

    def __len__(self):
        return len(self.data)

    # =========================================================
    # 基础工具
    # =========================================================
    def panel_to_feature_role(self, panel_idx_1based):
        """
        数据里 panel 编号是 1,2,3,4
        pt 里的 narrative_role 是 0,1,2,3
        所以这里做映射
        """
        return panel_idx_1based - 1

    def get_known_panels(self, mask_panel):
        """
        根据缺失格，确定已知的是哪三格
        """
        if mask_panel == 3:
            return [1, 2, 4]
        elif mask_panel == 4:
            return [1, 2, 3]
        else:
            raise ValueError(f"Unsupported mask_panel: {mask_panel}")

    def load_visual_feature(self, file_name, panel_idx_1based):
        """
        根据 file_name 和 panel_idx(1~4) 读取对应 visual feature
        """
        if self.features_dir is None:
            raise ValueError("features_dir is None, cannot load visual features.")

        base_id = os.path.splitext(file_name)[0]
        pt_path = os.path.join(self.features_dir, f"{base_id}.pt")

        if not os.path.exists(pt_path):
            raise FileNotFoundError(f"Visual feature file not found: {pt_path}")

        feats = torch.load(pt_path, map_location="cpu")
        target_role = self.panel_to_feature_role(panel_idx_1based)

        for item in feats:
            if item["narrative_role"] == target_role:
                if self.use_v_patch:
                    v = item["v_patch"]
                else:
                    v = item["v_cls"]

                if not isinstance(v, torch.Tensor):
                    v = torch.tensor(v, dtype=torch.float)

                v = v.float()

                # v_cls 目标形状：[768]
                if (not self.use_v_patch) and v.dim() > 1:
                    v = v.squeeze(0)

                return v

        raise ValueError(
            f"Panel {panel_idx_1based} (mapped role={target_role}) not found in {pt_path}"
        )

    def extract_visible_panels_from_input(self, input_text):
        """
        从 input_text 中提取可见面板文本。
        例如：
        Panel 1: ...
        Panel 2: ...
        Panel 4: ...
        """
        input_text = str(input_text).strip()
        pattern = r"Panel\s+([1-4]):\s*(.*?)(?=\nPanel\s+[1-4]:|\n\nTask:|$)"
        matches = re.findall(pattern, input_text, flags=re.DOTALL)

        panels = {}
        for idx_str, content in matches:
            panels[int(idx_str)] = content.strip()
        return panels

    def normalize_panel_text(self, text):
        """
        统一清洗 panel 文本，避免多余空白影响 prompt 质量
        """
        text = str(text).strip()
        text = re.sub(r"\s+", " ", text)
        return text

    # =========================================================
    # 训练辅助文本
    # =========================================================
    def get_prev_text(self, mask_panel, visible_panels):
        """
        前一格文本：
        - mask3 -> panel2
        - mask4 -> panel3
        """
        if mask_panel == 3:
            return visible_panels.get(2, "")
        elif mask_panel == 4:
            return visible_panels.get(3, "")
        else:
            raise ValueError(f"Unsupported mask_panel: {mask_panel}")

    def get_gt_text(self, target_text):
        """
        真实缺失格文本，直接用 target_text
        """
        return str(target_text).strip()

    def get_neg_text(self, mask_panel, visible_panels):
        """
        第一版简单负样本：
        - mask3 -> panel4（错误角色：结尾）
        - mask4 -> panel2（错误位置：发展段）
        """
        if mask_panel == 3:
            return visible_panels.get(4, "")
        elif mask_panel == 4:
            return visible_panels.get(2, "")
        else:
            raise ValueError(f"Unsupported mask_panel: {mask_panel}")

    # =========================================================
    # Prompt 构造
    # =========================================================
    def build_original_input_text(self, raw_input_text):
        """
        兼容旧版：直接使用原始 input_text
        """
        return str(raw_input_text).strip()

    def build_infilling_input_text(self, mask_panel, visible_panels):
        """
        infilling_v1:
        - mask3: prefix-suffix 条件补全
        - mask4: prefix-only + ending constraint 条件补全
        """
        p1 = self.normalize_panel_text(visible_panels.get(1, ""))
        p2 = self.normalize_panel_text(visible_panels.get(2, ""))
        p3 = self.normalize_panel_text(visible_panels.get(3, ""))
        p4 = self.normalize_panel_text(visible_panels.get(4, ""))

        if mask_panel == 3:
            # 已知 1/2/4，补中间桥接格
            input_text = (
                "You are completing a four-panel comic that follows the narrative flow: "
                "setup, development, twist, and resolution.\n\n"
                "The missing panel is Panel 3, which is the twist.\n\n"
                "Your task is to infer the missing middle panel from BOTH:\n"
                "- the prefix context (Panels 1 and 2), and\n"
                "- the suffix outcome (Panel 4).\n\n"
                "Requirements:\n"
                "- The missing panel should bridge the earlier context and the final outcome.\n"
                "- It should create a natural twist, transition, escalation, delay, contrast, misunderstanding, or emotionally meaningful intermediate moment.\n"
                "- It should NOT conclude the story.\n"
                "- It should NOT simply restate Panel 4.\n"
                "- It should make the final panel feel logical, natural, or humorous.\n"
                "- Write one concise content description only.\n\n"
                "Prefix:\n"
                f"Panel 1: {p1}\n"
                f"Panel 2: {p2}\n\n"
                "Blank:\n"
                "Panel 3: [MISSING TWIST PANEL]\n\n"
                "Suffix:\n"
                f"Panel 4: {p4}\n\n"
                "Task:\n"
                "Write the content description for the missing Panel 3."
            )
            return input_text

        elif mask_panel == 4:
            # 已知 1/2/3，补最终收束格
            input_text = (
                "You are completing a four-panel comic that follows the narrative flow: "
                "setup, development, twist, and resolution.\n\n"
                "The missing panel is Panel 4, which is the resolution.\n\n"
                "Your task is to infer the final panel from the preceding context.\n\n"
                "Requirements:\n"
                "- The missing panel should read like the final payoff, reaction, consequence, or resolution.\n"
                "- It should feel like the natural ending after Panel 3.\n"
                "- It should provide closure.\n"
                "- It should NOT merely repeat Panel 3.\n"
                "- It should NOT introduce a new unresolved event.\n"
                "- Write one concise content description only.\n\n"
                "Prefix:\n"
                f"Panel 1: {p1}\n"
                f"Panel 2: {p2}\n"
                f"Panel 3: {p3}\n\n"
                "Blank:\n"
                "Panel 4: [MISSING RESOLUTION PANEL]\n\n"
                "Task:\n"
                "Write the content description for the missing Panel 4."
            )
            return input_text

        else:
            raise ValueError(f"Unsupported mask_panel: {mask_panel}")

    def build_input_text(self, raw_input_text, mask_panel, visible_panels):
        """
        根据 prompt_mode 选择输入构造方式
        """
        if self.prompt_mode == "original":
            return self.build_original_input_text(raw_input_text)
        elif self.prompt_mode == "infilling_v1":
            return self.build_infilling_input_text(mask_panel, visible_panels)
        else:
            raise ValueError(f"Unsupported prompt_mode: {self.prompt_mode}")

    # =========================================================
    # 主逻辑
    # =========================================================
    def __getitem__(self, idx):
        sample = self.data[idx]

        sample_id = sample["sample_id"]
        file_name = sample["file_name"]
        mask_panel = int(sample["mask_panel"])
        task_id = 0 if mask_panel == 3 else 1  # 0=twist, 1=resolution
        raw_input_text = sample["input_text"]
        target_text = sample["target_text"]

        known_panels = self.get_known_panels(mask_panel)

        # 解析可见面板
        visible_panels = self.extract_visible_panels_from_input(raw_input_text)

        # 构造新的输入 prompt
        input_text = self.build_input_text(
            raw_input_text=raw_input_text,
            mask_panel=mask_panel,
            visible_panels=visible_panels
        )

        # 训练辅助文本
        prev_text = self.get_prev_text(mask_panel, visible_panels)
        gt_text = self.get_gt_text(target_text)
        neg_text = self.get_neg_text(mask_panel, visible_panels)

        # tokenize input
        model_inputs = self.tokenizer(
            input_text,
            max_length=self.max_input_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )

        # tokenize target
        labels = self.tokenizer(
            text_target=target_text,
            max_length=self.max_target_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )["input_ids"].squeeze(0)

        labels[labels == self.tokenizer.pad_token_id] = -100

        # load known panel visual features
        visual_feats = []
        for panel_id in known_panels:
            v = self.load_visual_feature(file_name, panel_id)
            visual_feats.append(v)

        visual_feats = torch.stack(visual_feats, dim=0)   # [3, 768]
        visual_panel_ids = torch.tensor(known_panels, dtype=torch.long)

        return {
            "input_ids": model_inputs["input_ids"].squeeze(0),            # [L]
            "attention_mask": model_inputs["attention_mask"].squeeze(0),  # [L]
            "labels": labels,                                             # [T]
            "visual_feats": visual_feats,                                 # [3, 768]
            "visual_panel_ids": visual_panel_ids,                         # [3]
            "mask_panel": torch.tensor(mask_panel, dtype=torch.long),
            "task_id": torch.tensor(task_id, dtype=torch.long),

            # 训练约束文本
            "prev_text": prev_text,
            "gt_text": gt_text,
            "neg_text": neg_text,

            # 调试字段
            "sample_id": sample_id,
            "file_name": file_name,
            "raw_input_text": input_text,          # 注意：这里保存的是“当前实际送入模型的输入”
            "raw_target_text": target_text,
            "raw_input_text_original": raw_input_text,
            "prompt_mode": self.prompt_mode
        }


def test_dataset(
    json_path,
    features_dir,
    tokenizer_name="t5-base",
    max_input_length=256,
    max_target_length=64,
    num_samples_to_check=3,
    prompt_mode="original"
):
    """
    用于直接检查 dataset 是否正确
    """
    print("Loading dataset...")

    dataset = ComicCompletionDatasetT5(
        json_path=json_path,
        tokenizer_name=tokenizer_name,
        features_dir=features_dir,
        max_input_length=max_input_length,
        max_target_length=max_target_length,
        use_v_patch=False,
        prompt_mode=prompt_mode
    )

    print(f"Dataset size: {len(dataset)}")
    print(f"Prompt mode : {prompt_mode}")

    for i in range(min(num_samples_to_check, len(dataset))):
        print("\n" + "=" * 80)
        print(f"[Sample {i}]")

        item = dataset[i]

        print(f"sample_id               : {item['sample_id']}")
        print(f"file_name               : {item['file_name']}")
        print(f"mask_panel              : {item['mask_panel'].item()}")
        print(f"task_id                 : {item['task_id'].item()}")
        print(f"visual_panel_ids        : {item['visual_panel_ids'].tolist()}")
        print(f"prompt_mode             : {item['prompt_mode']}")
        print(f"input_ids shape         : {tuple(item['input_ids'].shape)}")
        print(f"attn_mask shape         : {tuple(item['attention_mask'].shape)}")
        print(f"labels shape            : {tuple(item['labels'].shape)}")
        print(f"visual_feats shape      : {tuple(item['visual_feats'].shape)}")

        print("\n[Original Input Text]")
        print(item["raw_input_text_original"][:1500])

        print("\n[Model Input Text]")
        print(item["raw_input_text"][:2000])

        print("\n[Target Text]")
        print(item["raw_target_text"])

        print("\n[Auxiliary Texts]")
        print("prev_text:", item["prev_text"])
        print("gt_text  :", item["gt_text"])
        print("neg_text :", item["neg_text"])

        print("\n[Visual feature check]")
        print("visual_feats dtype:", item["visual_feats"].dtype)
        print("visual_feats[0][:8]:", item["visual_feats"][0][:8])

    print("\n Dataset check finished.")


if __name__ == "__main__":
    JSON_PATH = "text_completion_train_v3.json"
    FEATURES_DIR = "en_manga_visual_features"
    TOKENIZER_PATH = "flan_t5_comic_completion/best_model"

    test_dataset(
        json_path=JSON_PATH,
        features_dir=FEATURES_DIR,
        tokenizer_name=TOKENIZER_PATH,
        max_input_length=256,
        max_target_length=64,
        num_samples_to_check=3,
        prompt_mode="original"
    )