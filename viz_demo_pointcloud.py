# viz_npz_pointcloud.py
# Loads NPZ from mapanything_infer_save_npz.py and writes PLY + interactive HTML.

import argparse, numpy as np
from pathlib import Path

def write_ply(path, xyz, rgb=None):
    N = xyz.shape[0]
    has_color = rgb is not None
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {N}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        if has_color:
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        if has_color:
            for (x,y,z),(r,g,b) in zip(xyz, rgb):
                f.write(f"{x:.6f} {y:.6f} {z:.6f} {int(r)} {int(g)} {int(b)}\n")
        else:
            for x,y,z in xyz:
                f.write(f"{x:.6f} {y:.6f} {z:.6f}\n")

def save_plotly_html(path, xyz, rgb=None, max_points=500_000):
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

    fig = go.Figure([go.Scatter3d(
        x=xyz[:,0], y=xyz[:,1], z=xyz[:,2],
        mode="markers", marker=marker
    )])
    fig.update_layout(scene_aspectmode="data", margin=dict(l=0,r=0,t=0,b=0))
    fig.write_html(path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz_path", help="NPZ file produced by mapanything_infer_save_npz.py")
    ap.add_argument("--outdir", default="outputs_viz", help="Output directory")
    ap.add_argument("--max_points", type=int, default=500_000)
    args = ap.parse_args()

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    data = np.load(args.npz_path)

    pts3d = data["pts3d"]            # (H,W,3) world-frame xyz
    mask  = data["mask"]             # (H,W) bool
    rgb   = data.get("rgb", None)    # (H,W,3) uint8

    # Validity: finite pts & mask
    valid = np.isfinite(pts3d).all(axis=-1)
    if mask is not None:
        valid &= mask.astype(bool)

    xyz = pts3d[valid].reshape(-1, 3)
    colors = rgb[valid].reshape(-1, 3) if rgb is not None else None

    # Export
    ply_path = outdir / "pointcloud.ply"
    write_ply(str(ply_path), xyz, colors)
    print(f"[viz] wrote {ply_path}")

    html_path = outdir / "pointcloud.html"
    save_plotly_html(str(html_path), xyz, colors, max_points=args.max_points)
    print(f"[viz] wrote {html_path}")

if __name__ == "__main__":
    main()
