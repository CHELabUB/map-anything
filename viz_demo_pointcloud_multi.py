# viz_npz_pointcloud.py
import argparse, numpy as np
from pathlib import Path

def write_ply(path, xyz, rgb=None):
    N = xyz.shape[0]; hc = rgb is not None
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {N}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        if hc:
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        if hc:
            for (x,y,z),(r,g,b) in zip(xyz, rgb):
                f.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")
        else:
            for x,y,z in xyz:
                f.write(f"{x:.6f} {y:.6f} {z:.6f}\n")

def save_plotly_html(path, xyz, rgb=None, max_points=1_000_000):
    import plotly.graph_objects as go
    N = xyz.shape[0]
    if N > max_points:
        idx = np.random.choice(N, max_points, replace=False)
        xyz = xyz[idx]
        rgb = rgb[idx] if rgb is not None else None
    marker = dict(size=1.5)
    if rgb is not None:
        cols = ["#%02x%02x%02x" % (r, g, b) for r, g, b in rgb.astype(np.uint8)]
        marker.update(color=cols)
    fig = go.Figure([go.Scatter3d(x=xyz[:,0], y=xyz[:,1], z=xyz[:,2], mode="markers", marker=marker)])
    fig.update_layout(scene_aspectmode="data", margin=dict(l=0,r=0,t=0,b=0))
    fig.write_html(path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz_path", help="Sequence NPZ from mapanything_infer_save_npz.py")
    ap.add_argument("--outdir", default="outputs_viz")
    ap.add_argument("--max_points", type=int, default=1_000_000)
    args = ap.parse_args()

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    data = np.load(args.npz_path, allow_pickle=True)

    n_views = int(data["n_views"])
    print(f"[viz] n_views = {n_views}")

    pts3d_all, rgb_all = [], []
    per_view_counts = []
    for i in range(n_views):
        # Coerce to concrete dtypes to avoid object/bfloat16 issues
        pts3d = np.asarray(data["pts3d"][i], dtype=np.float32)   # (H,W,3)
        mask  = np.asarray(data["mask"][i],  dtype=bool)         # (H,W)
        rgb   = np.asarray(data["rgb"][i],   dtype=np.uint8)     # (H,W,3)

        # Safety: ensure shapes align
        H, W, C = pts3d.shape
        if mask.shape != (H, W):
            # try to squeeze or resize mask channel-wise if needed
            mask = mask.reshape(H, W)
        if rgb.shape[:2] != (H, W):
            # if images were resized elsewhere, skip colors for this view
            rgb = None

        valid = np.isfinite(pts3d).all(axis=-1) & mask
        xyz = pts3d[valid].reshape(-1, 3)
        cols = (rgb[valid].reshape(-1, 3) if rgb is not None else None)

        per_view_counts.append(xyz.shape[0])
        if xyz.size:
            pts3d_all.append(xyz)
            rgb_all.append(cols if cols is not None else np.empty((xyz.shape[0], 3), dtype=np.uint8))


    xyz_cat = np.concatenate(pts3d_all, axis=0) if pts3d_all else np.empty((0,3), np.float32)
    rgb_cat = np.concatenate(rgb_all, axis=0) if rgb_all else None

    for i, c in enumerate(per_view_counts):
        print(f"[viz] view {i}: {c} points")
    print(f"[viz] total points: {xyz_cat.shape[0]}")

    ply_path = outdir / "pointcloud_multi.ply"
    write_ply(str(ply_path), xyz_cat, rgb_cat)
    print(f"[viz] wrote {ply_path}")

    html_path = outdir / "pointcloud_multi.html"
    save_plotly_html(str(html_path), xyz_cat, rgb_cat, max_points=args.max_points)
    print(f"[viz] wrote {html_path}")

if __name__ == "__main__":
    main()
