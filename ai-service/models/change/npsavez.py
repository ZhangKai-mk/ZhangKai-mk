import os
import cv2
import numpy as np

# ===== 配置区 =====
IMG_DIR = "/home/eden/ShiXun/project1-1/output3"  # 你的 400+ 张图片目录
OUTPUT_NPZ = "calib.npz"                                # 输出文件
INPUT_NAME = "images"                                   # ONNX 模型输入名，YOLOv8 通常是 "images"
IMGSZ = 640                                             # 与导出 ONNX 时一致
MAX_IMAGES = 100                                        # 最多用多少张（全部也行）
# =================

def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    """YOLO 官方 letterbox 预处理：保持长宽比，填充到目标尺寸"""
    shape = img.shape[:2]  # h, w
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw = new_shape[1] - new_unpad[0]
    dh = new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2
    img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right,
                             cv2.BORDER_CONSTANT, value=color)
    return img

def preprocess(img_path, imgsz=640):
    img = cv2.imread(img_path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)   # BGR -> RGB
    img = letterbox(img, (imgsz, imgsz))          # letterbox 到 640x640
    img = img.astype(np.float32) / 255.0          # 归一化到 [0,1]
    img = np.transpose(img, (2, 0, 1))            # HWC -> CHW
    img = np.expand_dims(img, axis=0)             # 加 batch 维度 -> (1,3,640,640)
    return img

# 收集图片
exts = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
files = [f for f in os.listdir(IMG_DIR) if f.lower().endswith(exts)]
files = sorted(files)[:MAX_IMAGES]
print(f"找到 {len(files)} 张图片，开始预处理...")

batches = []
for i, f in enumerate(files):
    arr = preprocess(os.path.join(IMG_DIR, f), IMGSZ)
    if arr is not None:
        batches.append(arr)
    if (i + 1) % 50 == 0:
        print(f"  已处理 {i+1}/{len(files)}")

# 堆叠成 (N, 3, 640, 640)
calib_array = np.concatenate(batches, axis=0)
print(f"校准数据形状: {calib_array.shape}, 大小约 {calib_array.nbytes / 1024**3:.2f} GB")

# 保存为 npz，键名必须与 ONNX 输入名一致
np.savez(OUTPUT_NPZ, **{INPUT_NAME: calib_array})
print(f"已保存到 {OUTPUT_NPZ}")