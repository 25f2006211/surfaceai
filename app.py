import cv2
import gradio as gr
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import os
import torch.nn as nn

IMG_HEIGHT, IMG_WIDTH = 128, 832
MIN_COMPONENT_AREA = 16
CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
COLORS = [
    (255, 50, 50),    # defect_a: Red
    (50, 220, 50),    # defect_b: Green
    (50, 130, 255),   # defect_c: Blue
    (255, 210, 40),   # defect_d: Yellow
]
MODEL_WEIGHTS = {
    "CustomUNetScratch": 0.20,
    "UnetPlusPlus_EfficientNetB0": 0.40,
    "FPN_ResNet34": 0.40,
}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load tuned thresholds
tuning_df = pd.read_csv("class_threshold_tuning.csv")
THRESHOLDS = dict(zip(tuning_df["defect_type"], tuning_df["optimal_threshold"]))


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class CustomUNetScratch(nn.Module):
    def __init__(self, in_channels=3, out_channels=4, base_ch=32):
        super().__init__()
        self.enc1 = ConvBlock(in_channels, base_ch)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(base_ch, base_ch * 2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = ConvBlock(base_ch * 2, base_ch * 4)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = ConvBlock(base_ch * 4, base_ch * 8)
        self.pool4 = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(base_ch * 8, base_ch * 16)
        self.up4 = nn.ConvTranspose2d(base_ch * 16, base_ch * 8, 2, stride=2)
        self.dec4 = ConvBlock(base_ch * 16, base_ch * 8)
        self.up3 = nn.ConvTranspose2d(base_ch * 8, base_ch * 4, 2, stride=2)
        self.dec3 = ConvBlock(base_ch * 8, base_ch * 4)
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 2, stride=2)
        self.dec2 = ConvBlock(base_ch * 4, base_ch * 2)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, 2, stride=2)
        self.dec1 = ConvBlock(base_ch * 2, base_ch)
        self.head = nn.Conv2d(base_ch, out_channels, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        b = self.bottleneck(self.pool4(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


def build_and_load(name):
    if name == "CustomUNetScratch":
        m = CustomUNetScratch(3, 4, 32)
    elif name == "UnetPlusPlus_EfficientNetB0":
        m = smp.UnetPlusPlus("efficientnet-b0", encoder_weights=None, in_channels=3, classes=4)
    else:
        m = smp.FPN("resnet34", encoder_weights=None, in_channels=3, classes=4)
    ckpt = torch.load(f"{name}_best.pth", map_location="cpu")
    m.load_state_dict(ckpt["state_dict"])
    return m.to(DEVICE).eval()


MODELS = {name: build_and_load(name) for name in MODEL_WEIGHTS}


def remove_small_components(mask, min_area=MIN_COMPONENT_AREA):
    if mask.sum() == 0:
        return mask
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned = np.zeros_like(mask, dtype=np.uint8)
    for cid in range(1, num_labels):
        if stats[cid, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == cid] = 1
    return cleaned


def predict(image_rgb):
    orig_h, orig_w = image_rgb.shape[:2]
    resized = cv2.resize(image_rgb, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_LINEAR)
    norm = (resized.astype(np.float32) / 255.0 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    tensor = torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0).float().to(DEVICE)

    img_h = torch.flip(tensor, dims=[3])
    img_v = torch.flip(tensor, dims=[2])

    with torch.no_grad():
        ens_probs = None
        for name, model in MODELS.items():
            p0 = torch.sigmoid(model(tensor))
            ph = torch.flip(torch.sigmoid(model(img_h)), dims=[3])
            pv = torch.flip(torch.sigmoid(model(img_v)), dims=[2])
            p_tta = (p0 + ph + pv) / 3.0
            w = MODEL_WEIGHTS[name]
            ens_probs = p_tta * w if ens_probs is None else ens_probs + p_tta * w

    probs_np = ens_probs[0].cpu().numpy()
    overlay = image_rgb.copy()
    summary = {}

    for idx, cname in enumerate(CLASSES):
        mask = (probs_np[idx] > THRESHOLDS[cname]).astype(np.uint8)
        mask = cv2.resize(mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        mask = remove_small_components(mask)
        area_px = int(mask.sum())
        summary[cname] = f"{area_px} px (thresh={THRESHOLDS[cname]})" if area_px > 0 else "None"
        if area_px > 0:
            overlay[mask == 1] = COLORS[idx]

    blended = cv2.addWeighted(image_rgb, 0.6, overlay, 0.4, 0)
    return blended, summary


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="numpy", label="Upload Industrial Surface Strip"),
    outputs=[
        gr.Image(type="numpy", label="Segmented Defect Overlay (A=Red, B=Green, C=Blue, D=Yellow)"),
        gr.JSON(label="Detected Defect Pixel Areas"),
    ],
    title="SurfaceGuard AI — Multi-Class Industrial Surface Anomaly Segmentation",
    description="3-Model Ensemble (CustomUNetScratch + UNet++ EfficientNet-B0 + FPN ResNet34) with 3-Way TTA & Per-Class Thresholding.",
)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port)
