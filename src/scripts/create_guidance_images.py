#!/usr/bin/env python3
"""
Image preprocessing script for SightKeeper method.
Creates gradient-processed guidance images with partial background preservation.
"""

import argparse
import os
from tqdm import tqdm

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForImageSegmentation
from torchvision.transforms.functional import normalize


model = AutoModelForImageSegmentation.from_pretrained(
    "briaai/RMBG-1.4", trust_remote_code=True
)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model.to(device).eval()


def preprocess_image(im: np.ndarray, model_input_size: list) -> torch.Tensor:
    """np.uint8 HxWxC -> torch float32 1xCxHxW (normalized)"""
    if len(im.shape) < 3:
        im = im[:, :, np.newaxis]
    im_tensor = torch.tensor(im, dtype=torch.float32).permute(2, 0, 1)
    im_tensor = F.interpolate(
        im_tensor.unsqueeze(0), size=model_input_size, mode="bilinear", align_corners=False
    )
    image = im_tensor / 255.0
    image = normalize(image, [0.5, 0.5, 0.5], [1.0, 1.0, 1.0])
    return image


def postprocess_image(result: torch.Tensor, im_size: list) -> np.ndarray:
    """result(any shape) -> uint8 mask (H,W) in [0,255]"""
    if torch.is_tensor(result) is False:
        raise TypeError(f"postprocess_image expected Tensor, got {type(result)}")
    if result.dim() == 2:
        result = result.unsqueeze(0).unsqueeze(0)
    elif result.dim() == 3:
        result = result.unsqueeze(0)
    elif result.dim() >= 5:
        result = result.view(result.shape[0], result.shape[1], result.shape[-2], result.shape[-1])
    
    result = F.interpolate(result, size=im_size, mode="bilinear", align_corners=False)
    result = result.squeeze(0)
    
    ma = torch.max(result)
    mi = torch.min(result)
    result = (result - mi) / (ma - mi + 1e-6)
    
    im_array = (result * 255).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
    im_array = np.squeeze(im_array)
    return im_array


def _unwrap_to_tensor(x):
    """Robustly extract a torch.Tensor from various model output shapes."""
    if torch.is_tensor(x):
        return x
    if isinstance(x, (list, tuple)):
        for xi in x:
            t = _unwrap_to_tensor(xi)
            if t is not None:
                return t
        return None
    if hasattr(x, "logits") and torch.is_tensor(x.logits):
        return x.logits
    if isinstance(x, dict):
        for k in ("logits", "pred", "preds", "mask", "masks", "output"):
            if k in x:
                t = _unwrap_to_tensor(x[k])
                if t is not None:
                    return t
    return None


def create_partial_background_mask(mask_uint8, method="gradient", bg_preserve_ratio=0.3):
    """
    Create partial background preservation mask.
    
    Args:
        mask_uint8: Original mask (H,W) in [0,255]
        method: "gradient", "zone", or "threshold"
        bg_preserve_ratio: Background preservation ratio (0.0~1.0)
    
    Returns:
        partial_mask: Partial mask (H,W) in [0.0,1.0]
    """
    mask_norm = mask_uint8.astype(np.float32) / 255.0
    
    if method == "gradient":
        partial_mask = np.where(
            mask_norm > 0.8, 
            1.0,
            np.where(
                mask_norm > 0.2,
                bg_preserve_ratio + (1.0 - bg_preserve_ratio) * ((mask_norm - 0.2) / 0.6),
                bg_preserve_ratio
            )
        )
        
    elif method == "zone":
        partial_mask = np.where(
            mask_norm > 0.7,
            1.0,
            np.where(
                mask_norm > 0.3,
                0.7,
                bg_preserve_ratio
            )
        )
        
    elif method == "threshold":
        threshold = 0.5
        partial_mask = np.where(
            mask_norm > threshold,
            1.0,
            bg_preserve_ratio
        )
    
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return partial_mask


def apply_partial_background_preservation(orig_np, mask_uint8, method="gradient", bg_preserve_ratio=0.3):
    """
    Apply partial background preservation.
    
    Args:
        orig_np: Original image (H,W,3)
        mask_uint8: Mask (H,W) in [0,255]
        method: Preservation method
        bg_preserve_ratio: Background preservation ratio
    
    Returns:
        result_image: Processed image (H,W,3)
    """
    partial_mask = create_partial_background_mask(mask_uint8, method, bg_preserve_ratio)
    
    CLIP_MEAN_RGB_255 = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32) * 255.0
    bg = np.broadcast_to(CLIP_MEAN_RGB_255, orig_np.shape)
    
    m = partial_mask[..., None]
    result = (m * orig_np.astype(np.float32) + (1.0 - m) * bg).clip(0, 255).astype(np.uint8)
    
    return result


def main():
    parser = argparse.ArgumentParser(description="Preprocess images for SightKeeper guidance")
    parser.add_argument("--input-dir", type=str, required=True,
                       help="Input directory containing images")
    parser.add_argument("--output-dir", type=str, required=True,
                       help="Output directory for processed images")
    parser.add_argument("--method", type=str, choices=["gradient", "zone", "threshold"], 
                       default="gradient", help="Background preservation method")
    parser.add_argument("--bg-preserve-ratio", type=float, default=0.3,
                       help="Background preservation ratio (0.0~1.0)")
    args = parser.parse_args()

    INPUT_DIR = args.input_dir
    OUTPUT_DIR = args.output_dir
    METHOD = args.method
    BG_PRESERVE_RATIO = args.bg_preserve_ratio
    
    OUTPUT_DIR = f"{OUTPUT_DIR}_{METHOD}_{int(BG_PRESERVE_RATIO*100)}"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(f"Input directory: {INPUT_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Method: {METHOD}")
    print(f"Background preserve ratio: {BG_PRESERVE_RATIO}")
    print("-" * 50)

    image_files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    MODEL_INPUT_SIZE = [1024, 1024]

    for fname in tqdm(sorted(image_files), desc=f"Processing with {METHOD} method"):
        path = os.path.join(INPUT_DIR, fname)
        try:
            orig_pil = Image.open(path).convert("RGB")
        except Exception:
            continue

        orig_np = np.asarray(orig_pil)
        H, W = orig_np.shape[:2]

        image = preprocess_image(orig_np, MODEL_INPUT_SIZE).to(device)
        with torch.inference_mode():
            out = model(image)

        pred = _unwrap_to_tensor(out)
        if pred is None:
            raise RuntimeError(f"Unsupported model output type: {type(out)}")

        mask_uint8 = postprocess_image(pred, [H, W])

        result_image = apply_partial_background_preservation(
            orig_np, mask_uint8, METHOD, BG_PRESERVE_RATIO
        )

        base = os.path.splitext(fname)[0]
        output_path = os.path.join(OUTPUT_DIR, f"{base}_partial_bg_{METHOD}.jpg")
        Image.fromarray(result_image).save(output_path, quality=95)

    print(f"\nCompleted! Results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
