# mapanything_infer_save_npz.py
import os, argparse, numpy as np, torch
from pathlib import Path
from mapanything.models import MapAnything
from mapanything.utils.image import load_images

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

def to_np(x):
    import torch, numpy as np
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().to(torch.float32).numpy()
    return np.asarray(x, dtype=np.float32)

def rmat_to_euler_zyx(R: np.ndarray):
    """
    ZYX Euler from rotation matrix (world <- cam).
    yaw   ψ = atan2(R[1,0], R[0,0])
    pitch θ = asin(-R[2,0])
    roll  φ = atan2(R[2,1], R[2,2])
    Returns angles in radians.
    """
    # clamp for numerical stability
    r20 = np.clip(-R[2, 0], -1.0, 1.0)
    pitch = np.arcsin(r20)
    yaw   = np.arctan2(R[1, 0], R[0, 0])
    roll  = np.arctan2(R[2, 1], R[2, 2])
    return yaw, pitch, roll


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", help="Folder with images or a single image file")
    ap.add_argument("--out", default="outputs_npz/sequence.npz", help="Output NPZ path")
    ap.add_argument("--model", default="facebook/map-anything-apache")
    ap.add_argument("--mem_efficient", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MapAnything.from_pretrained(args.model).to(device)

    # Accept directory or file/list
    images_arg = args.images if os.path.isdir(args.images) else [args.images]
    views = load_images(images_arg)

    preds = model.infer(
        views,
        memory_efficient_inference=args.mem_efficient,
        use_amp=True, amp_dtype="bf16",
        apply_mask=True, mask_edges=True,
        apply_confidence_mask=False, confidence_percentile=10,
    )

    # Collect per-view data (keep shapes as-is)
    pts3d_list, mask_list, rgb_list = [], [], []
    intr_list, pose_list, quat_list, trans_list = [], [], [], []
    img_paths = []

    for i, (view, pred) in enumerate(zip(views, preds)):
        pts3d = to_np(pred["pts3d"][0])          # (H,W,3)
        mask  = to_np(pred["mask"][0, ..., 0])   # (H,W)
        rgb   = np.clip(to_np(pred["img_no_norm"][0]) * 255, 0, 255).astype(np.uint8)  # (H,W,3)

        intr  = to_np(pred["intrinsics"][0])     # (3,3)
        pose  = to_np(pred["camera_poses"][0])   # (4,4)
        quat  = to_np(pred["cam_quats"][0])      # (4,)
        trans = to_np(pred["cam_trans"][0])      # (3,)

        pts3d_list.append(pts3d); mask_list.append(mask); rgb_list.append(rgb)
        intr_list.append(intr); pose_list.append(pose); quat_list.append(quat); trans_list.append(trans)
        img_paths.append(view.get("path", f"view_{i:03d}"))

    # Wrap lists as object arrays (to allow per-view different sizes)
    outdir = Path(args.out).parent; outdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        n_views=len(pts3d_list),
        image_paths=np.array(img_paths, dtype=object),
        pts3d=np.array(pts3d_list, dtype=object),
        mask=np.array(mask_list, dtype=object),
        rgb=np.array(rgb_list, dtype=object),
        intrinsics=np.array(intr_list, dtype=object),
        camera_pose=np.array(pose_list, dtype=object),
        cam_quat=np.array(quat_list, dtype=object),
        cam_trans=np.array(trans_list, dtype=object),
        model_repo=args.model,
    )
    print(f"[save] wrote {args.out} with {len(pts3d_list)} view(s)")

    # write intrinsics & extrinsics (poses) to a human-readable txt ---
    intr_extr_txt = os.path.join(args.out, "..", "intrinsics_extrinsics.txt")
    with open(intr_extr_txt, "w") as f:
        f.write(f"model_repo: {args.model}\n")
        f.write(f"n_views  : {len(pts3d_list)}\n\n")
        for i, (path_i, K, Tcw) in enumerate(zip(img_paths, intr_list, pose_list)):
            f.write(f"=== view {i} ===\n")
            f.write(f"image_path: {path_i}\n")
            f.write("intrinsics K (3x3):\n")
            for r in range(3):
                f.write("  " + " ".join(f"{K[r,c]:.6f}" for c in range(3)) + "\n")
            f.write("cam2world pose (4x4):\n")
            for r in range(4):
                f.write("  " + " ".join(f"{Tcw[r,c]:.6f}" for c in range(4)) + "\n")
            f.write("\n")
    print(f"[save] wrote {intr_extr_txt}")

    # write yaw/pitch/roll (deg) + camera xyz to a txt ---
    euler_txt = os.path.join(args.out, "..", "euler_xyz.txt")
    with open(euler_txt, "w") as f:
        f.write("# yaw,pitch,roll are ZYX Euler angles in DEGREES derived from cam2world rotation\n")
        f.write("# yaw: about world Z, pitch: about world Y, roll: about world X\n")
        f.write("view_index\timage_path\tyaw_deg\tpitch_deg\troll_deg\tx\ty\tz\n")
        for i, (path_i, Tcw) in enumerate(zip(img_paths, pose_list)):
            R = Tcw[:3, :3]
            t = Tcw[:3, 3]
            yaw, pitch, roll = rmat_to_euler_zyx(R)
            yaw_d, pitch_d, roll_d = np.degrees([yaw, pitch, roll])
            f.write(f"{i}\t{path_i}\t{yaw_d:.6f}\t{pitch_d:.6f}\t{roll_d:.6f}\t{t[0]:.6f}\t{t[1]:.6f}\t{t[2]:.6f}\n")
    print(f"[save] wrote {euler_txt}")


if __name__ == "__main__":
    main()
