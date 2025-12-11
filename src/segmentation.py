#!/usr/bin/env python

import os
import argparse
import numpy as np
import torch
import rasterio
from PIL import Image
import cv2
import matplotlib.pyplot as plt

# Import our custom U-Net (patch inference) and config
from .unet import UNet
from .config import FILENAMES

# Import segmentation models pytorch (SMP)
import segmentation_models_pytorch as smp

# Optional SAM2 imports are resolved lazily inside the SAM2 helper to allow
# environments without SAM2 to continue working.


def _load_rgb_image(path):
    """Load an image as RGB using OpenCV, with a GeoTIFF fallback.

    This normalizes handling of GeoTIFF/JP2-derived imagery for SAM/SAM2 paths.
    """
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if image is not None:
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image

    # Fallback for formats OpenCV cannot read (e.g., some GeoTIFF profiles)
    with rasterio.open(path) as src:
        arr = src.read()
        if arr.shape[0] >= 3:
            rgb = arr[:3]
        else:
            rgb = np.repeat(arr[0:1], 3, axis=0)
        rgb = np.transpose(rgb, (1, 2, 0))
        # Normalize to uint8 range
        rgb = rgb.astype(np.float32)
        rgb -= rgb.min()
        if rgb.max() > 0:
            rgb /= rgb.max()
        rgb = (rgb * 255).astype(np.uint8)
        return rgb

#########################
# U-Net Patch Inference #
#########################

def load_satellite_image(path):
    """
    Load the satellite image using rasterio.
    Returns a 2D NumPy array (first band).
    """
    with rasterio.open(path) as src:
        image = src.read(1)
    return image

def patch_segmentation(model, image, patch_size=512, stride=512, device="cpu"):
    """
    Perform segmentation on an image by processing patches.
    Returns a full-size binary segmentation mask.
    """
    H, W = image.shape
    seg_mask = np.zeros((H, W), dtype=np.float32)
    weight_matrix = np.zeros((H, W), dtype=np.float32)
    
    for y in range(0, H, stride):
        for x in range(0, W, stride):
            y_end = min(y + patch_size, H)
            x_end = min(x + patch_size, W)
            patch = image[y:y_end, x:x_end]
            
            # If patch is smaller than patch_size, pad it
            ph, pw = patch.shape
            if ph < patch_size or pw < patch_size:
                pad_h = patch_size - ph
                pad_w = patch_size - pw
                patch = np.pad(patch, ((0, pad_h), (0, pad_w)), mode="reflect")
            
            # Normalize and convert patch to tensor
            patch_tensor = torch.from_numpy(patch).float().unsqueeze(0).unsqueeze(0) / 255.0
            patch_tensor = patch_tensor.to(device)
            
            with torch.no_grad():
                output = model(patch_tensor)
                patch_pred = torch.sigmoid(output)
                patch_pred = (patch_pred > 0.5).float().cpu().numpy().squeeze()
            
            # Remove any padding from the output
            patch_pred = patch_pred[:ph, :pw]
            
            seg_mask[y:y_end, x:x_end] += patch_pred
            weight_matrix[y:y_end, x:x_end] += 1
    
    seg_mask = seg_mask / weight_matrix
    seg_mask = (seg_mask > 0.5).astype(np.float32)
    return seg_mask

def unet_patch_inference_segmentation(satellite_path, output_path, patch_size=512, stride=512):
    """
    Run segmentation using our custom U-Net with patch-based inference.
    """
    device = torch.device("cpu")  # Change to "cuda" if available.
    model = UNet(in_channels=1, out_channels=1)
    model.to(device)
    
    if os.path.exists("unet_weights.pth"):
        model.load_state_dict(torch.load("unet_weights.pth", map_location=device))
        print("Loaded pre-trained U-Net model weights.")
    else:
        print("Warning: Pre-trained weights not found. Running inference with untrained U-Net model.")
    
    model.eval()
    image = load_satellite_image(satellite_path)
    print(f"Satellite image loaded with shape: {image.shape}")
    
    seg_mask = patch_segmentation(model, image, patch_size=patch_size, stride=stride, device=device)
    
    plt.imsave(output_path, seg_mask, cmap="gray")
    print(f"U-Net patch-based segmentation output saved to {output_path}")

#########################
# SMP-based U-Net Inference #
#########################

def smp_inference_segmentation(satellite_path, output_path, patch_size=512, stride=512):
    """
    Run segmentation using a U-Net from segmentation_models_pytorch with pre-trained encoder weights.
    This function performs patch-based inference similar to our custom U-Net.
    """
    device = torch.device("cpu")  # Change to "cuda" if available.
    # Create a U-Net model with a ResNet34 encoder pre-trained on ImageNet
    model = smp.Unet(encoder_name="resnet34", encoder_weights="imagenet", in_channels=1, classes=1)
    model.to(device)
    model.eval()
    
    image = load_satellite_image(satellite_path)
    print(f"Satellite image loaded with shape: {image.shape}")
    
    seg_mask = patch_segmentation(model, image, patch_size=patch_size, stride=stride, device=device)
    
    plt.imsave(output_path, seg_mask, cmap="gray")
    print(f"SMP U-Net segmentation output saved to {output_path}")

def sam2_inference_segmentation(
    satellite_path,
    output_path,
    model_cfg="configs/sam2.1/sam2.1_hiera_s.yaml",
    checkpoint="sam2.1_hiera_small.pt",
    points_per_side: int = 32,
    pred_iou_thresh: float = 0.8,
    stability_score_thresh: float = 0.95,
    min_mask_region_area: int = 0,
    multimask_output: bool = True,
    device=None,
):
    """
    Run segmentation using SAM2 (Segment Anything v2).

    Notes:
    - Requires the SAM2 package. Install with:
      pip install "git+https://github.com/facebookresearch/sam2.git"
    - Uses a simple automatic mask generation approach; masks are OR-combined
      into a single binary mask consistent with the SAMv1 path.
    """

    try:
        from sam2.build_sam import build_sam2
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    except ImportError as e:  # pragma: no cover - dependency guard
        raise ImportError(
            "SAM2 not installed. Install via "
            "`pip install \"git+https://github.com/facebookresearch/sam2.git\"`"
        ) from e

    image = _load_rgb_image(satellite_path)
    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = checkpoint
    # PyTorch >=2.6 defaults weights_only=True which breaks older SAM2 checkpoints;
    # force weights_only=False while loading the checkpoint.
    orig_torch_load = torch.load

    def _torch_load(path, *args, **kwargs):
        if kwargs.get("weights_only", False):
            kwargs["weights_only"] = False
        return orig_torch_load(path, *args, **kwargs)

    torch.load = _torch_load
    try:
        sam2_model = build_sam2(model_cfg, ckpt_path, device=target_device)
    finally:
        torch.load = orig_torch_load
    mask_generator = SAM2AutomaticMaskGenerator(
        sam2_model,
        points_per_side=points_per_side,
        pred_iou_thresh=pred_iou_thresh,
        stability_score_thresh=stability_score_thresh,
        min_mask_region_area=min_mask_region_area,
        multimask_output=multimask_output,
    )

    # Tile large images to avoid OOM (SAM2 is memory-intensive)
    h, w = image.shape[:2]
    tile_size = 1024
    overlap = 128
    combined_mask = np.zeros((h, w), dtype=np.uint8)

    if max(h, w) <= tile_size:
        # Small image: process directly
        masks = mask_generator.generate(image)
        for mask in masks:
            seg = mask.get("segmentation") if isinstance(mask, dict) else mask
            if seg is not None:
                combined_mask = np.logical_or(combined_mask, seg).astype(np.uint8)
    else:
        # Large image: tile with overlap
        step = tile_size - overlap
        for y0 in range(0, h, step):
            for x0 in range(0, w, step):
                y1 = min(y0 + tile_size, h)
                x1 = min(x0 + tile_size, w)
                tile = image[y0:y1, x0:x1]
                
                # Skip very small edge tiles
                if tile.shape[0] < 256 or tile.shape[1] < 256:
                    continue
                
                masks = mask_generator.generate(tile)
                for mask in masks:
                    seg = mask.get("segmentation") if isinstance(mask, dict) else mask
                    if seg is not None:
                        combined_mask[y0:y0+seg.shape[0], x0:x0+seg.shape[1]] = np.logical_or(
                            combined_mask[y0:y0+seg.shape[0], x0:x0+seg.shape[1]], seg
                        ).astype(np.uint8)
                
                # Free memory between tiles
                del masks
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    plt.imsave(output_path, combined_mask, cmap="gray")
    print(f"SAM2 segmentation output saved to {output_path}")

#########################
# Command-Line Interface#
#########################

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Segmentation script supporting multiple methods: 'unet' (patch "
            "inference), 'smp' (pre-trained SMP U-Net), or 'sam2' (Segment "
            "Anything v2)."
        )
    )
    parser.add_argument("--input", required=True, help="Path to the input satellite image.")
    parser.add_argument("--output", required=True, help="Path to save the segmentation output.")
    # For backward compatibility with earlier docs / commands that used
    # a '--mode' flag (e.g., '--mode inference'). Only inference is
    # supported in this script; training is not implemented.
    parser.add_argument("--mode", type=str, choices=["inference"], default="inference",
                        help="Execution mode (only 'inference' is supported; kept for compatibility).")
    parser.add_argument(
        "--method",
        type=str,
        choices=["unet", "smp", "sam2"],
        default="unet",
        help=(
            "Segmentation method to use: 'unet' (custom U-Net), 'smp' (SMP pre-trained "
            "U-Net), or 'sam2' (Segment Anything v2)."
        ),
    )
    parser.add_argument("--patch_size", type=int, default=512, help="Patch size for U-Net segmentation.")
    parser.add_argument("--stride", type=int, default=512, help="Stride for patch segmentation.")
    parser.add_argument(
        "--sam2_cfg",
        type=str,
        default="configs/sam2.1/sam2.1_hiera_s.yaml",
        help="Path to SAM2 model config (YAML).",
    )
    parser.add_argument(
        "--sam2_checkpoint",
        type=str,
        default="sam2.1_hiera_small.pt",
        help="Path to the SAM2 model checkpoint.",
    )
    parser.add_argument("--sam2_points_per_side", type=int, default=32, help="Points per side for the automatic mask generator.")
    parser.add_argument("--sam2_pred_iou_thresh", type=float, default=0.8, help="IoU threshold for mask filtering.")
    parser.add_argument("--sam2_stability_score_thresh", type=float, default=0.95, help="Stability score threshold for mask filtering.")
    parser.add_argument("--sam2_min_mask_region_area", type=int, default=0, help="Minimum mask area in pixels.")
    parser.add_argument(
        "--sam2_multimask_output",
        action="store_true",
        default=True,
        help="Enable multi-mask output (default true).",
    )
    parser.add_argument(
        "--sam2_single_mask",
        dest="sam2_multimask_output",
        action="store_false",
        help="Force single-mask output.",
    )
    args = parser.parse_args()
    
    # Only inference is implemented; '--mode' is accepted for
    # compatibility but does not change behavior.
    if args.method == "sam2":
        sam2_inference_segmentation(
            args.input,
            args.output,
            model_cfg=args.sam2_cfg,
            checkpoint=args.sam2_checkpoint,
            points_per_side=args.sam2_points_per_side,
            pred_iou_thresh=args.sam2_pred_iou_thresh,
            stability_score_thresh=args.sam2_stability_score_thresh,
            min_mask_region_area=args.sam2_min_mask_region_area,
            multimask_output=args.sam2_multimask_output,
        )
    elif args.method == "smp":
        smp_inference_segmentation(
            args.input,
            args.output,
            patch_size=args.patch_size,
            stride=args.stride,
        )
    else:
        unet_patch_inference_segmentation(
            args.input,
            args.output,
            patch_size=args.patch_size,
            stride=args.stride,
        )

if __name__ == "__main__":
    main()
