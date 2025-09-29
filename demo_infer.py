# demo_infer.py
import os, glob, torch
from mapanything.models import MapAnything
from mapanything.utils.image import load_images
from pathlib import Path
model_name = os.environ.get("MAPANYTHING_MODEL", "facebook/map-anything-apache")
device = "cuda" if torch.cuda.is_available() else "cpu"

images_dir = os.environ.get("IMAGES_DIR", "image_examples")
out_path = Path(os.environ.get("OUT_PATH", "/outputs/quickdump.npz"))
out_path.parent.mkdir(parents=True, exist_ok=True)

# If user provided a folder, great; else exit gracefully
imgs = sorted(glob.glob(os.path.join(images_dir, "*.jpg")) + glob.glob(os.path.join(images_dir, "*.png")))
if not imgs:
    print(f"[demo] No images found in {images_dir}. Mount a folder with JPG/PNG files.")
    raise SystemExit(0)

print(f"[demo] Loading model: {model_name} on {device}")
model = MapAnything.from_pretrained(model_name).to(device)

views = load_images(imgs)
preds = model.infer(views, use_amp=True, amp_dtype="bf16", apply_mask=True, mask_edges=True)

# Save some representative outputs from first view
p0 = preds[0]
import numpy as np
np.savez_compressed(out_path,
    depth_z=p0["depth_z"].cpu().numpy(),
    intrinsics=p0["intrinsics"].cpu().numpy(),
    cam_quats=p0["cam_quats"].cpu().numpy(),
    cam_trans=p0["cam_trans"].cpu().numpy(),
)
print(f"[demo] Wrote {out_path}")
