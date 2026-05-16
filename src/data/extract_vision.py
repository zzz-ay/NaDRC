import os
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, AutoModelForCausalLM

# --- 1. 初始化设置 ---
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"正在使用设备: {device}")

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

model_id = "microsoft/Florence-2-base" 
print(f" 正在加载 Florence-2 基座模型 {model_id} ...")


processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True).to(device)
model.eval() 

# --- 2. Z字形 2x2 漫画切图函数 ---
def crop_2x2_manga(image_path):
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    mid_w, mid_h = w // 2, h // 2
    
    top_left = img.crop((0, 0, mid_w, mid_h))
    top_right = img.crop((mid_w, 0, w, mid_h))
    bottom_left = img.crop((0, mid_h, mid_w, h))
    bottom_right = img.crop((mid_w, mid_h, w, h))

    return [top_left, top_right, bottom_left, bottom_right]

# --- 3. 核心提取逻辑 ---
def extract_and_save_features(image_dir, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    
    valid_extensions = ('.jpg', '.jpeg', '.png')
    image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(valid_extensions)]
    
    print(f" 共发现 {len(image_files)} 张漫画，开始提取特征")
    
    for filename in tqdm(image_files):
        manga_id = os.path.splitext(filename)[0]
        img_path = os.path.join(image_dir, filename)
        
        try:
            panels = crop_2x2_manga(img_path)
        except Exception as e:
            print(f" 跳过图片 {filename}，切图失败: {e}")
            continue
            
        manga_features = []
        
        with torch.no_grad():
            for i, panel_img in enumerate(panels):
                inputs = processor(images=panel_img, return_tensors="pt").to(device)
                
                try:
                    v_patch = model._encode_image(inputs["pixel_values"]).cpu().squeeze(0)
                    v_cls = v_patch.mean(dim=0) 
                    
                except Exception as e:
                    print(f"特征提取出错，跳过该格: {e}")
                    continue
                
                panel_dict = {
                    'narrative_role': i,  # 0:起(左上), 1:承(右上), 2:转(左下), 3:合(右下)
                    'v_cls': v_cls,       # 维度 (768,)
                    'v_patch': v_patch    # 维度 (Sequence_Length, 768)
                }
                manga_features.append(panel_dict)
                
        # 保存特征
        if len(manga_features) == 4:
            save_path = os.path.join(save_dir, f"{manga_id}.pt")
            torch.save(manga_features, save_path)

if __name__ == "__main__":
    # 请确保路径正确
    IMAGE_DIRECTORY = "en_images"
    SAVE_DIRECTORY = "en_manga_visual_features"
    
    extract_and_save_features(IMAGE_DIRECTORY, SAVE_DIRECTORY)
    print("\n Florence-2 视觉特征提取完成")