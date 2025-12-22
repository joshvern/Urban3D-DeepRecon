#!/usr/bin/env python

import os
import argparse
from typing import Optional
import numpy as np
import torch
import rasterio
from PIL import Image
import cv2
import matplotlib.pyplot as plt

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(MODULE_DIR)

def _resolve_project_path(path: str) -> str:
    """Resolve relative paths against project root so scripts work from any CWD."""
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def _gpu_available() -> bool:
    """Return True only if CUDA is available and not explicitly disabled.

    Set CITYLENS_DISABLE_GPU=1 to force CPU-only behavior (useful for Cloud Run parity).
    """
    disable_gpu_env = str(os.environ.get("CITYLENS_DISABLE_GPU", "")).strip().lower() in ("1", "true", "yes")
    return bool(torch.cuda.is_available()) and not disable_gpu_env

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
    tile_size=None,
    overlap=None,
    min_mask_area_px: int = 200,
    max_mask_area_frac: float = 0.20,
    prompt_baseline_mask: Optional[np.ndarray] = None,
    prompt_boxes: Optional[np.ndarray] = None,
    prompt_score_thresh: float = 0.50,
    prompt_max_components: int = 200,
    prompt_box_pad_px: int = 12,
    prompt_refine_steps: int = 2,
    prompt_min_overlap_with_baseline: float = 0.25,
):
    """
    Run segmentation using SAM2 (Segment Anything v2) with adaptive memory/speed tuning.

    Args:
        tile_size: Tile size for processing (default: auto-tune based on available VRAM).
                   Larger = faster but more memory. Set to 2048 for speed, 1024 for balance.
        overlap: Overlap between tiles (default: auto). Reduce to 64 for speed (minor quality loss).

    Notes:
    - Requires the SAM2 package. Install with:
      pip install "git+https://github.com/facebookresearch/sam2.git"
    - Uses a simple automatic mask generation approach; masks are OR-combined
      into a single binary mask consistent with the SAMv1 path.
    - Memory is carefully managed to avoid RAM/VRAM leaks on large images.
    """

    try:
        from sam2.build_sam import build_sam2
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except ImportError as e:  # pragma: no cover - dependency guard
        raise ImportError(
            "SAM2 not installed. Install via "
            "`pip install \"git+https://github.com/facebookresearch/sam2.git\"`"
        ) from e

    image = _load_rgb_image(satellite_path)
    h, w = image.shape[:2]
    target_device = device or ("cuda" if _gpu_available() else "cpu")

    def _mask_area_px(mask_obj) -> int:
        if isinstance(mask_obj, dict) and "area" in mask_obj:
            try:
                return int(mask_obj["area"])
            except Exception:
                pass
        seg = mask_obj.get("segmentation") if isinstance(mask_obj, dict) else mask_obj
        if seg is None:
            return 0
        try:
            return int(np.asarray(seg, dtype=bool).sum())
        except Exception:
            return 0

    def _should_keep_mask(mask_obj, *, tile_h: int, tile_w: int) -> bool:
        area_px = _mask_area_px(mask_obj)
        if area_px < int(min_mask_area_px):
            return False
        max_area = int(float(max_mask_area_frac) * float(tile_h) * float(tile_w))
        if max_area > 0 and area_px > max_area:
            return False
        return True

    # Auto-tune tile_size and overlap based on available VRAM
    if tile_size is None:
        if _gpu_available():
            try:
                vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
                if vram_gb >= 8:
                    tile_size = 2048
                    if overlap is None:
                        overlap = 64
                    points_per_side = min(points_per_side, 40)
                elif vram_gb >= 6:
                    tile_size = 1536
                    if overlap is None:
                        overlap = 96
                else:
                    tile_size = 1024
                    if overlap is None:
                        overlap = 128
                print(f"Auto-tuned for {vram_gb:.1f}GB VRAM: tile_size={tile_size}, overlap={overlap}")
            except Exception:
                tile_size = 1024
                if overlap is None:
                    overlap = 128
        else:
            tile_size = 1024
            if overlap is None:
                overlap = 128

    # Checkpoint must be an absolute path for torch.load; resolve if relative
    ckpt_path = _resolve_project_path(checkpoint)
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"SAM2 checkpoint not found at {ckpt_path}. Set checkpoint arg to an absolute path if stored elsewhere."
        )
    
    # model_cfg can be either a Hydra config name (e.g. "sam2.1_hiera_s") 
    # or a path relative to SAM2's config dir; don't resolve to absolute path
    # as Hydra expects relative paths in its search directories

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

    mask_generator = None
    predictor = None
    try:
        combined_mask = np.zeros((h, w), dtype=np.uint8)

        # ------------------------------------------------------------------
        # Baseline-prompted predictor path (higher precision; less junk)
        # ------------------------------------------------------------------
        if prompt_baseline_mask is not None:
            predictor = SAM2ImagePredictor(sam2_model)

            baseline = np.asarray(prompt_baseline_mask, dtype=np.uint8)
            if baseline.shape != (h, w):
                baseline = cv2.resize(baseline, (w, h), interpolation=cv2.INTER_NEAREST)
            baseline = (baseline > 0).astype(np.uint8)
            if int(baseline.sum()) == 0:
                plt.imsave(output_path, combined_mask, cmap="gray")
                print(f"SAM2 (baseline prompted) saved empty mask to {output_path}")
                return

            pad = int(prompt_box_pad_px)

            print(
                f"Processing {h}x{w} image (baseline prompted) with tile_size={tile_size}, overlap={overlap}, max_components={prompt_max_components}"
            )

            prompt_boxes_arr = None
            if prompt_boxes is not None:
                try:
                    prompt_boxes_arr = np.asarray(prompt_boxes, dtype=np.float32)
                    if prompt_boxes_arr.ndim != 2 or prompt_boxes_arr.shape[1] != 4:
                        prompt_boxes_arr = None
                except Exception:
                    prompt_boxes_arr = None

            if max(h, w) <= tile_size:
                y_starts = [0]
                x_starts = [0]
                step = tile_size
            else:
                step = tile_size - overlap
                y_starts = list(range(0, h, step))
                x_starts = list(range(0, w, step))

            import gc

            tile_count = 0
            for y0 in y_starts:
                for x0 in x_starts:
                    y1 = min(y0 + tile_size, h)
                    x1 = min(x0 + tile_size, w)

                    tile_b = baseline[y0:y1, x0:x1]
                    if int(tile_b.sum()) == 0:
                        continue
                    tile = image[y0:y1, x0:x1]
                    if tile.shape[0] < 256 or tile.shape[1] < 256:
                        continue

                    tile_count += 1
                    print(f"  Tile {tile_count}: [{y0}:{y1}, {x0}:{x1}]")

                    predictor.set_image(tile)

                    # Prefer vector-derived footprint boxes (more precise than connected components).
                    # Boxes are expected in global pixel XYXY coords.
                    tile_boxes = None
                    if prompt_boxes_arr is not None and len(prompt_boxes_arr) > 0:
                        bx0_all = prompt_boxes_arr[:, 0]
                        by0_all = prompt_boxes_arr[:, 1]
                        bx1_all = prompt_boxes_arr[:, 2]
                        by1_all = prompt_boxes_arr[:, 3]
                        sel = (bx0_all < float(x1)) & (bx1_all > float(x0)) & (by0_all < float(y1)) & (by1_all > float(y0))
                        if bool(np.any(sel)):
                            tile_boxes = prompt_boxes_arr[sel]
                            if len(tile_boxes) > int(prompt_max_components):
                                tile_boxes = tile_boxes[: int(prompt_max_components)]

                    labels = None
                    stats = None
                    comps = None
                    if tile_boxes is None:
                        n_labels, labels, stats, _centroids = cv2.connectedComponentsWithStats(
                            tile_b, connectivity=8
                        )

                        comps = []  # (area, label_id)
                        for comp_id in range(1, int(n_labels)):
                            area_px = int(stats[comp_id, cv2.CC_STAT_AREA])
                            if area_px < int(min_mask_area_px):
                                continue
                            comps.append((area_px, comp_id))
                        comps.sort(reverse=True, key=lambda t: t[0])
                        if len(comps) > int(prompt_max_components):
                            comps = comps[: int(prompt_max_components)]

                    tile_out = combined_mask[y0:y1, x0:x1]

                    def _predict_one_box(
                        *,
                        box_xyxy: np.ndarray,
                        baseline_roi: np.ndarray,
                        baseline_roi_bbox: tuple[int, int, int, int],
                    ) -> Optional[np.ndarray]:
                        # baseline_roi_bbox: (bx0, by0, bx1, by1) in tile coords
                        bx0i, by0i, bx1i, by1i = baseline_roi_bbox
                        if bx1i - bx0i < 2 or by1i - by0i < 2:
                            return None

                        # Build 256x256 prompt from baseline ROI
                        mask_input = cv2.resize(
                            baseline_roi.astype(np.float32),
                            (256, 256),
                            interpolation=cv2.INTER_NEAREST,
                        )[None, :, :]

                        # Pass 1: box + mask prompt
                        masks, scores, lowres_logits = predictor.predict(
                            box=box_xyxy,
                            mask_input=mask_input,
                            multimask_output=True,
                        )

                        def _overlap_iou_with_baseline(candidate_mask: np.ndarray) -> float:
                            try:
                                roi_pred = np.asarray(candidate_mask, dtype=bool)[by0i:by1i, bx0i:bx1i]
                                roi_base = baseline_roi.astype(bool)
                                inter = float(np.logical_and(roi_pred, roi_base).sum())
                                union = float(np.logical_or(roi_pred, roi_base).sum())
                                if union <= 0.0:
                                    return 0.0
                                return inter / union
                            except Exception:
                                return 0.0

                        def _pick_best(m, s, lr):
                            if m is None or len(m) == 0:
                                return None, 0.0, None

                            best_idx = 0
                            best_iou = -1.0
                            best_score_ = 0.0
                            for i in range(int(len(m))):
                                iou = _overlap_iou_with_baseline(m[i])
                                score_i = float(s[i]) if (s is not None and len(s) > i) else 0.0
                                if iou > best_iou or (abs(iou - best_iou) < 1e-9 and score_i > best_score_):
                                    best_iou = iou
                                    best_idx = i
                                    best_score_ = score_i

                            best_mask_ = np.asarray(m[best_idx], dtype=bool)
                            best_lr_ = None
                            try:
                                if lr is not None and len(lr) > best_idx:
                                    best_lr_ = np.asarray(lr[best_idx], dtype=np.float32)
                            except Exception:
                                best_lr_ = None
                            return best_mask_, best_score_, best_lr_

                        best_mask, best_score, best_lr = _pick_best(masks, scores, lowres_logits)

                        # Optional refinement steps using low-res logits
                        steps = int(max(1, prompt_refine_steps))
                        if best_lr is not None and steps >= 2:
                            try:
                                refined_masks, refined_scores, refined_lr = predictor.predict(
                                    box=box_xyxy,
                                    mask_input=best_lr[None, :, :],
                                    multimask_output=False,
                                )
                                if refined_masks is not None and len(refined_masks) > 0:
                                    rm = np.asarray(refined_masks[0], dtype=bool)
                                    rs = float(refined_scores[0]) if refined_scores is not None and len(refined_scores) else best_score
                                    if rm.shape == tile.shape[:2]:
                                        prev_iou = _overlap_iou_with_baseline(best_mask) if best_mask is not None else 0.0
                                        new_iou = _overlap_iou_with_baseline(rm)
                                        if new_iou > prev_iou or (abs(new_iou - prev_iou) < 1e-9 and rs > best_score):
                                            best_mask = rm
                                            best_score = rs
                                            try:
                                                if refined_lr is not None and len(refined_lr) > 0:
                                                    best_lr = np.asarray(refined_lr[0], dtype=np.float32)
                                            except Exception:
                                                pass
                            except Exception:
                                pass

                        # If still weak/empty, fallback: box-only (helps when mask prompt is imperfect)
                        if best_mask is None or best_mask.sum() == 0 or best_score < float(prompt_score_thresh):
                            try:
                                m2, s2, _lr2 = predictor.predict(
                                    box=box_xyxy,
                                    mask_input=None,
                                    multimask_output=True,
                                )
                                m2_best = None
                                s2_best = 0.0
                                if m2 is not None and len(m2) > 0:
                                    bi = 0
                                    best_iou = -1.0
                                    best_score_box = 0.0
                                    for i in range(int(len(m2))):
                                        iou = _overlap_iou_with_baseline(m2[i])
                                        score_i = float(s2[i]) if (s2 is not None and len(s2) > i) else 0.0
                                        if iou > best_iou or (abs(iou - best_iou) < 1e-9 and score_i > best_score_box):
                                            best_iou = iou
                                            bi = i
                                            best_score_box = score_i
                                    s2_best = best_score_box
                                    m2_best = np.asarray(m2[bi], dtype=bool)
                                if m2_best is not None and m2_best.shape == tile.shape[:2]:
                                    best_mask = m2_best
                                    best_score = max(best_score, s2_best)
                            except Exception:
                                pass

                        if best_mask is None or best_mask.shape != tile.shape[:2]:
                            return None

                        # Guard against false removals: accept low-score masks if they explain baseline.
                        roi_pred = best_mask[by0i:by1i, bx0i:bx1i]
                        denom = float(max(1, int(baseline_roi.sum())))
                        overlap = float(np.logical_and(roi_pred, baseline_roi.astype(bool)).sum()) / denom
                        if best_score < float(prompt_score_thresh) and overlap < float(prompt_min_overlap_with_baseline):
                            return None
                        return best_mask

                    if tile_boxes is not None:
                        for b in tile_boxes:
                            # Convert global box -> tile box and pad
                            gbx0, gby0, gbx1, gby1 = [float(v) for v in b]
                            bx0 = int(max(0, min(tile.shape[1], np.floor(gbx0 - float(x0) - pad))))
                            by0 = int(max(0, min(tile.shape[0], np.floor(gby0 - float(y0) - pad))))
                            bx1 = int(max(0, min(tile.shape[1], np.ceil(gbx1 - float(x0) + pad))))
                            by1 = int(max(0, min(tile.shape[0], np.ceil(gby1 - float(y0) + pad))))
                            if bx1 - bx0 < 2 or by1 - by0 < 2:
                                continue

                            baseline_roi = tile_b[by0:by1, bx0:bx1]
                            if int(baseline_roi.sum()) == 0:
                                continue

                            pred = _predict_one_box(
                                box_xyxy=np.array([bx0, by0, bx1, by1], dtype=np.float32),
                                baseline_roi=baseline_roi,
                                baseline_roi_bbox=(bx0, by0, bx1, by1),
                            )
                            if pred is None:
                                continue
                            tile_out |= pred.astype(np.uint8)
                    else:
                        for _area_px, comp_id in comps:
                            left = int(stats[comp_id, cv2.CC_STAT_LEFT])
                            top = int(stats[comp_id, cv2.CC_STAT_TOP])
                            width = int(stats[comp_id, cv2.CC_STAT_WIDTH])
                            height = int(stats[comp_id, cv2.CC_STAT_HEIGHT])

                            bx0 = max(left - pad, 0)
                            by0 = max(top - pad, 0)
                            bx1 = min(left + width + pad, tile.shape[1])
                            by1 = min(top + height + pad, tile.shape[0])
                            if bx1 - bx0 < 2 or by1 - by0 < 2:
                                continue

                            comp_mask = (labels == comp_id).astype(np.uint8)
                            baseline_roi = comp_mask[by0:by1, bx0:bx1]
                            if int(baseline_roi.sum()) == 0:
                                continue

                            pred = _predict_one_box(
                                box_xyxy=np.array([bx0, by0, bx1, by1], dtype=np.float32),
                                baseline_roi=baseline_roi,
                                baseline_roi_bbox=(bx0, by0, bx1, by1),
                            )
                            if pred is None:
                                continue
                            tile_out |= pred.astype(np.uint8)

                    combined_mask[y0:y1, x0:x1] = tile_out

                    if _gpu_available():
                        torch.cuda.empty_cache()
                    gc.collect()

            plt.imsave(output_path, combined_mask, cmap="gray")
            print(f"SAM2 (baseline prompted) segmentation output saved to {output_path}")
            return

        # ------------------------------------------------------------------
        # Automatic mask generator path (default)
        # ------------------------------------------------------------------
        mask_generator = SAM2AutomaticMaskGenerator(
            sam2_model,
            points_per_side=points_per_side,
            pred_iou_thresh=pred_iou_thresh,
            stability_score_thresh=stability_score_thresh,
            min_mask_region_area=min_mask_region_area,
            multimask_output=multimask_output,
        )

        print(f"Processing {h}x{w} image with tile_size={tile_size}, overlap={overlap}, points_per_side={points_per_side}")

        if max(h, w) <= tile_size:
            print("Image fits in single tile, processing directly...")
            masks = mask_generator.generate(image)
            for mask in masks:
                if not _should_keep_mask(mask, tile_h=h, tile_w=w):
                    continue
                seg = mask.get("segmentation") if isinstance(mask, dict) else mask
                if seg is not None:
                    combined_mask = np.logical_or(combined_mask, seg).astype(np.uint8)
            del masks
        else:
            step = tile_size - overlap
            total_tiles = ((h - tile_size) // step + 2) * ((w - tile_size) // step + 2)
            tile_count = 0
            print(f"Processing ~{total_tiles} tiles...")
            for y0 in range(0, h, step):
                for x0 in range(0, w, step):
                    y1 = min(y0 + tile_size, h)
                    x1 = min(x0 + tile_size, w)
                    tile = image[y0:y1, x0:x1]

                    if tile.shape[0] < 256 or tile.shape[1] < 256:
                        continue

                    tile_count += 1
                    print(f"  Tile {tile_count}: [{y0}:{y1}, {x0}:{x1}]")

                    masks = mask_generator.generate(tile)
                    for mask in masks:
                        if not _should_keep_mask(mask, tile_h=tile.shape[0], tile_w=tile.shape[1]):
                            continue
                        seg = mask.get("segmentation") if isinstance(mask, dict) else mask
                        if seg is not None:
                            combined_mask[y0 : y0 + seg.shape[0], x0 : x0 + seg.shape[1]] = np.logical_or(
                                combined_mask[y0 : y0 + seg.shape[0], x0 : x0 + seg.shape[1]],
                                seg,
                            ).astype(np.uint8)

                    del masks
                    if _gpu_available():
                        torch.cuda.empty_cache()

                import gc
                gc.collect()

        plt.imsave(output_path, combined_mask, cmap="gray")
        print(f"SAM2 segmentation output saved to {output_path}")

    finally:
        if hasattr(sam2_model, "image_encoder"):
            try:
                sam2_model.image_encoder = sam2_model.image_encoder.cpu()
            except Exception:
                pass

        try:
            if predictor is not None:
                del predictor
        except Exception:
            pass
        try:
            if mask_generator is not None:
                del mask_generator
        except Exception:
            pass

        del sam2_model

        import gc
        gc.collect()
        if _gpu_available():
            torch.cuda.empty_cache()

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
