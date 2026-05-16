# -*- coding: utf-8 -*-
import os
import torch
from PIL import Image, ImageDraw
from tqdm import tqdm
from transformers import AutoProcessor, AutoModelForCausalLM

# =========================
# 1. 初始化设置
# =========================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"正在使用设备: {device}")

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

model_id = "microsoft/Florence-2-base"
print(f" 正在加载 Florence-2 基座模型 {model_id} ...")

processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True).to(device)
model.eval()


# =========================
# 2. 2x2 漫画切图函数
# =========================
def crop_2x2_manga_from_pil(img):
    """
    输入 PIL.Image，按 2x2 切成四格：
    0: 左上 (Panel 1)
    1: 右上 (Panel 2)
    2: 左下 (Panel 3)
    3: 右下 (Panel 4)
    """
    img = img.convert("RGB")
    w, h = img.size
    mid_w, mid_h = w // 2, h // 2

    top_left = img.crop((0, 0, mid_w, mid_h))
    top_right = img.crop((mid_w, 0, w, mid_h))
    bottom_left = img.crop((0, mid_h, mid_w, h))
    bottom_right = img.crop((mid_w, mid_h, w, h))

    return [top_left, top_right, bottom_left, bottom_right]


# =========================
# 3. 给整张漫画某一格盖白块
# =========================
def apply_white_mask_to_panel(img, mask_panel):
    """
    在整张 2x2 四格漫画图上，把指定 panel 盖成白块。
    mask_panel:
        3 -> 左下
        4 -> 右下
    """
    img = img.convert("RGB").copy()
    w, h = img.size
    mid_w, mid_h = w // 2, h // 2

    draw = ImageDraw.Draw(img)

    if mask_panel == 3:
        # 左下
        box = (0, mid_h, mid_w, h)
    elif mask_panel == 4:
        # 右下
        box = (mid_w, mid_h, w, h)
    else:
        raise ValueError(f"Only mask_panel 3 or 4 is supported, got {mask_panel}")

    draw.rectangle(box, fill=(255, 255, 255))
    return img


# =========================
# 4. 从单张 PIL 图提取四格特征
# =========================
def extract_features_from_masked_image(img):
    """
    对已经处理好的整张漫画图切成四格，并提取每格特征
    """
    panels = crop_2x2_manga_from_pil(img)
    manga_features = []

    with torch.no_grad():
        for i, panel_img in enumerate(panels):
            inputs = processor(images=panel_img, return_tensors="pt").to(device)

            try:
                v_patch = model._encode_image(inputs["pixel_values"]).cpu().squeeze(0)
                v_cls = v_patch.mean(dim=0)
            except Exception as e:
                print(f" 特征提取出错，跳过该格: {e}")
                return None

            panel_dict = {
                "narrative_role": i,   # 0,1,2,3 对应 panel1,2,3,4
                "v_cls": v_cls,        # (768,)
                "v_patch": v_patch     # (Seq, 768)
            }
            manga_features.append(panel_dict)

    if len(manga_features) != 4:
        return None

    return manga_features


# =========================
# 5. 主逻辑：为每张图生成 mask3 / mask4 两套特征
# =========================
def extract_and_save_masked_features(image_dir, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    valid_extensions = (".jpg", ".jpeg", ".png")
    image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(valid_extensions)]

    print(f" 共发现 {len(image_files)} 张漫画，开始提取 masked 特征...")

    for filename in tqdm(image_files):
        manga_id = os.path.splitext(filename)[0]
        img_path = os.path.join(image_dir, filename)

        try:
            original_img = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f" 跳过图片 {filename}，读取失败: {e}")
            continue

        for mask_panel in [3, 4]:
            try:
                masked_img = apply_white_mask_to_panel(original_img, mask_panel)
                manga_features = extract_features_from_masked_image(masked_img)

                if manga_features is None:
                    print(f" 跳过 {filename} 的 mask{mask_panel}，特征提取失败")
                    continue

                save_path = os.path.join(save_dir, f"{manga_id}_mask{mask_panel}.pt")
                torch.save(manga_features, save_path)

            except Exception as e:
                print(f" 处理 {filename} 的 mask{mask_panel} 失败: {e}")
                continue


if __name__ == "__main__":
    # 原始无白块漫画图目录
    IMAGE_DIRECTORY = "en_images"

    # 输出 masked 特征目录
    SAVE_DIRECTORY = "en_manga_visual_features_masked"

    extract_and_save_masked_features(IMAGE_DIRECTORY, SAVE_DIRECTORY)
    print("\n Masked Florence-2 视觉特征提取完成")