"""Standard degree-zero 3DGS PLY, not merely a colored point cloud."""
from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def export_ply(model, path):
    # Common 3DGS viewers expect SH DC, log scales, opacity logits and wxyz.
    fields = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2",
              "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    data = np.zeros(len(model), dtype=[(name, "<f4") for name in fields])
    xyz = model.means.cpu().numpy()
    dc = (model.color_logits.sigmoid().cpu().numpy() - 0.5) / 0.28209479177387814
    quats = torch.nn.functional.normalize(model.quats, dim=-1).cpu().numpy()
    scales = model.log_scales.cpu().numpy()
    for axis in range(3):
        data[fields[axis]] = xyz[:, axis]
        data[f"f_dc_{axis}"] = dc[:, axis]
        data[f"scale_{axis}"] = scales[:, axis]
    data["opacity"] = model.opacity_logits.cpu().numpy()
    for axis in range(4):
        data[f"rot_{axis}"] = quats[:, axis]
    header = ["ply", "format binary_little_endian 1.0",
              "comment SegmentGaussian offline prototype; normalized world coordinates",
              f"element vertex {len(model)}"]
    header.extend(f"property float {field}" for field in fields)
    header.append("end_header")
    with open(path, "wb") as stream:
        stream.write(("\n".join(header) + "\n").encode("ascii"))
        stream.write(data.tobytes())
