import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
from torchvision import transforms
from fastervit import create_model
from PIL import Image
import gradio as gr

# ==========================================
# 1. Định nghĩa lại Kiến trúc
# ==========================================
class DenseCapacityBlock(nn.Module):
    def __init__(self, dim, drop_prob=0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        self.norm1 = nn.BatchNorm2d(dim)
        self.act1 = nn.GELU()
        
        self.conv2 = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        self.norm2 = nn.BatchNorm2d(dim)
        self.act2 = nn.GELU()
        
        self.conv3 = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        self.norm3 = nn.BatchNorm2d(dim)
        self.act3 = nn.GELU()
        
        self.drop = nn.Dropout(p=drop_prob)

    def forward(self, x, global_feature=None):
        identity = x
        out1 = self.act1(self.norm1(self.conv1(x)))
        out2 = self.act2(self.norm2(self.conv2(out1)))
        out3_input = out1 + self.drop(out2)
        out3 = self.act3(self.norm3(self.conv3(out3_input)))
        return self.drop(out3) + identity, global_feature

class FasterViT0Dense(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.backbone = create_model('faster_vit_0_224', pretrained=False, num_classes=num_classes)
        
        dummy = torch.zeros(1, 3, 224, 224)
        with torch.no_grad():
            x = self.backbone.patch_embed(dummy)
            c1 = x.shape[1]
            x = self.backbone.levels[0](x)
            c2 = x.shape[1]

        num_blocks_l0 = len(self.backbone.levels[0].blocks)
        self.backbone.levels[0].blocks = nn.ModuleList([DenseCapacityBlock(dim=c1) for _ in range(num_blocks_l0)])

        num_blocks_l1 = len(self.backbone.levels[1].blocks)
        self.backbone.levels[1].blocks = nn.ModuleList([DenseCapacityBlock(dim=c2) for _ in range(num_blocks_l1)])

    def forward(self, x):
        return self.backbone(x)

# ==========================================
# 2. Cấu hình Model & Dataset
# ==========================================
CLASS_NAMES = [
    '1. Bệnh đốm rong (Tea algal leaf spot)', 
    '2. Bệnh cháy nâu (Brown Blight)', 
    '3. Bệnh đốm xám (Gray Blight)', 
    '4. Bọ xít muỗi (Helopeltis)', 
    '5. Nhện đỏ (Red spider)', 
    '6. Bọ xít mù xanh (Green mirid bug)', 
    '7. Lá chè khỏe mạnh'
]
NUM_CLASSES = len(CLASS_NAMES)

# ĐƯỜNG DẪN TƯƠNG ĐỐI TRÊN HUGGING FACE
MODEL_PATH = "model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 3. Khởi tạo & Load Trọng số
# ==========================================
model = FasterViT0Dense(num_classes=NUM_CLASSES)
# Load weights với strict=False và ưu tiên CPU vì Hugging Face free tier chỉ cấp CPU
model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')), strict=False)
model.to(DEVICE)
model.eval()

# ==========================================
# 4. Tiền xử lý Ảnh
# ==========================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def predict(image):
    if image is None:
        return None
    
    img_t = transform(image).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        outputs = model(img_t)
        probs = torch.nn.functional.softmax(outputs[0], dim=0)
        
    return {CLASS_NAMES[i]: float(probs[i]) for i in range(NUM_CLASSES)}

# ==========================================
# 5. Giao diện Web (Tối ưu cho Điện thoại)
# ==========================================
# Thêm CSS tùy chỉnh để làm to các nút bấm (nhất là nút Chụp và Submit)
custom_css = """
button {
    min-height: 60px !important;
    font-size: 18px !important;
    border-radius: 12px !important;
}
"""

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", sources=["upload", "webcam"], label="Chọn ảnh hoặc Chụp từ Camera"),
    outputs=gr.Label(num_top_classes=3, label="Kết quả dự đoán (Top 3)"),
    title="🌿 Ứng Dụng Nhận Diện Bệnh Lá Chè",
    description="Chụp ảnh lá chè bằng điện thoại để hệ thống chẩn đoán.",
    css=custom_css
)

if __name__ == "__main__":
    # Hugging Face Spaces mặc định sẽ tự quản lý host và port
    demo.launch()