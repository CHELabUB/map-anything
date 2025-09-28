# mapanything_infer_save_npz.py
# Runs MapAnything on a folder, saves per-view NPZ with world-frame points.

import os, sys, glob, argparse, numpy as np, torch
from pathlib import Path
from mapanything.models import MapAnything
from mapanything.utils.image import load_images

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

def to_np(x, dtype=None):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu()
        if dtype is not None:
            x = x.to(dtype)
        return x.numpy()
    return np.asarray(x, dtype=dtype)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", help="Folder of images or a single image file")
    ap.add_argument("--outdir", default="outputs_npz", help="Where to save NPZs")
    ap.add_argument("--model", default="facebook/map-anything-apache",
                    help='HF model repo (e.g., "facebook/map-anything" or "facebook/map-anything-apache")')
    ap.add_argument("--mem_efficient", action="store_true",
                    help="Use memory_efficient_inference=True")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MapAnything.from_pretrained(args.model).to(device)

    # Accept a dir or a single file
    images_arg = args.images
    if os.path.isdir(images_arg):
        images_arg = images_arg  # folder
    else:
        images_arg = [args.images]  # list with one file

    views = load_images(images_arg)
    preds = model.infer(
        views,
        memory_efficient_inference=args.mem_efficient,
        use_amp=True, amp_dtype="bf16",
        apply_mask=True, mask_edges=True,
        apply_confidence_mask=False, confidence_percentile=10,
    )

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    for i, pred in enumerate(preds):
        # Expect batch dim B=1 for each pred; squeeze safely
        pts3d = to_np(pred["pts3d"], dtype=torch.float32)          # (B,H,W,3)
        img = to_np(pred["img_no_norm"])                            # (B,H,W,3) in [0,1] (denormalized for viz)
        mask = to_np(pred["mask"]).astype(bool)                     # (B,H,W,1) bool

        if pts3d.ndim == 4 and pts3d.shape[0] == 1: pts3d = pts3d[0]
        if img.ndim   == 4 and img.shape[0]   == 1: img   = img[0]
        if mask.ndim  == 4 and mask.shape[0]  == 1: mask  = mask[0, ..., 0]
        elif mask.ndim == 3: mask = mask[..., 0]

        # Camera goodies (optional but useful to keep)
        intr = to_np(pred["intrinsics"])        # (B,3,3)
        pose = to_np(pred["camera_poses"])      # (B,4,4)
        quats = to_np(pred["cam_quats"])        # (B,4)
        trans = to_np(pred["cam_trans"])        # (B,3)

        if intr.ndim == 3 and intr.shape[0] == 1: intr = intr[0]
        if pose.ndim == 3 and pose.shape[0] == 1: pose = pose[0]
        if quats.ndim == 2 and quats.shape[0] == 1: quats = quats[0]
        if trans.ndim == 2 and trans.shape[0] == 1: trans = trans[0]

        # RGB uint8 for coloring (robust clamp)
        img_u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)

        # Save compressed NPZ (world points + mask + rgb + intrinsics/pose)
        out_npz = outdir / f"view_{i:03d}.npz"
        np.savez_compressed(
            out_npz,
            pts3d=pts3d,          # (H,W,3) world coords
            mask=mask,            # (H,W) boolean
            rgb=img_u8,           # (H,W,3) uint8
            intrinsics=intr,      # (3,3)
            camera_pose=pose,     # (4,4) cam2world, OpenCV convention
            cam_quat=quats,       # (4,)  w,x,y,z
            cam_trans=trans,      # (3,)
        )
        print(f"[save] wrote {out_npz}")

if __name__ == "__main__":
    main()
