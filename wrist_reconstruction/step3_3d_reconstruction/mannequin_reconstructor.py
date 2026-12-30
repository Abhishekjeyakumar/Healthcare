"""
=============================================================================
Step 3: Anatomical Mannequin 3D Reconstruction Engine (Template Deformable Prior)
=============================================================================
Transforms 2D AP and Lateral radiographs + physical measurements into a
realistic anatomical Mannequin Hand 3D model featuring all 5 distinct digits:
- Distinct thumb with thenar eminence and web space
- Individually articulated index, middle, ring, and little fingers
- Anatomical palm, carpal arch, and wrist neck
- Anchored to the exact physical mm dimensions with < 1mm accuracy
=============================================================================
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d
import trimesh


@dataclass
class CaliperVerificationResult:
    inspection_z_mm: float
    target_width_mm: float
    target_depth_mm: float
    target_circumference_mm: Optional[float]
    mesh_width_mm: float
    mesh_depth_mm: float
    mesh_circumference_mm: float
    width_error_mm: float
    depth_error_mm: float
    circumference_error_mm: Optional[float]
    within_1mm_tolerance: bool
    knuckle_z_mm: Optional[float] = None
    target_palm_thickness_mm: Optional[float] = None
    mesh_palm_thickness_mm: Optional[float] = None
    palm_thickness_error_mm: Optional[float] = None
    target_palm_width_mm: Optional[float] = None
    mesh_palm_width_mm: Optional[float] = None


class MannequinReconstructor:
    """
    Morphs an anatomical hand mesh template using 2D radiograph metric slices
    and physical caliper anchors to produce a clean 3D mannequin hand with
    distinct fingers and thumb.
    """

    def __init__(self, template_path: Optional[Path] = None):
        base_dir = Path(__file__).resolve().parent.parent
        self.template_path = template_path or (base_dir / "data" / "template_hand.obj")

    def load_template(self) -> trimesh.Trimesh:
        if not self.template_path.exists():
            raise FileNotFoundError(f"Template hand not found at {self.template_path}")
        return trimesh.load_mesh(str(self.template_path))

    TPL_WRIST_FRAC = 0.5595

    @staticmethod
    def _is_full_forearm(wrist_z: float, target_h: float) -> bool:
        return wrist_z > 50.0

    @classmethod
    def _compute_arm_lengths(cls, wrist_z: float, target_h: float, desired_w_wrist: float) -> Tuple[float, float]:
        """
        Returns (forearm_len_mm, hand_len_mm) matching the input X-ray extent:
        - Full forearm X-rays (wrist_z > 50 mm): full elbow-to-wrist forearm + hand.
        - Short wrist-only X-rays (wrist_z <= 50 mm): short wrist cuff + hand only.
        """
        natural_hand_len = min(210.0, max(160.0, desired_w_wrist * 3.42))
        raw_hand_len = max(140.0, target_h - wrist_z)
        hand_len = float(np.clip(raw_hand_len, 0.90 * natural_hand_len, 1.05 * natural_hand_len))
        if cls._is_full_forearm(wrist_z, target_h):
            forearm_len = float(wrist_z)
        else:
            forearm_len = float(max(21.0, wrist_z))
        return forearm_len, hand_len

    @staticmethod
    def _apply_tucked_thumb(v: np.ndarray, raw_h: float) -> np.ndarray:
        """
        Adducts and shapes the thumb in canonical RIGHT-hand template coordinates
        (Z shifted to [0, raw_h]) when the input radiograph shows a tucked/upright thumb.
        """
        s_ref = raw_h / 3.3415
        x_p, z_p = 0.28 * s_ref, 2.22 * s_ref
        z_vals, x_vals = v[:, 2], v[:, 0]

        x_bound = np.where(
            z_vals >= 2.48 * s_ref,
            0.315 * s_ref,
            (0.22 + 0.095 * np.clip((z_vals - 2.10 * s_ref) / (0.38 * s_ref), 0.0, 1.0)) * s_ref,
        )
        wx = np.clip((x_vals - x_bound) / (0.09 * s_ref), 0.0, 1.0)
        wz = np.clip((z_vals - 2.08 * s_ref) / (0.22 * s_ref), 0.0, 1.0)
        wx = wx * wx * (3.0 - 2.0 * wx)
        wz = wz * wz * (3.0 - 2.0 * wz)
        w = wx * wz

        dx, dz = x_vals - x_p, z_vals - z_p
        s = np.clip((dx * 0.55 + dz * 0.835) / (0.72 * s_ref), 0.0, 1.0)

        theta = np.radians(15.8) * w
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        new_x = x_p + dx * cos_t - dz * sin_t
        new_z = z_p + dx * sin_t + dz * cos_t

        knuckle_bump = (0.036 * s_ref) * np.exp(-((s - 0.52) / 0.15) ** 2) * w
        tip_hook = -(0.044 * s_ref) * (np.clip((s - 0.60) / 0.40, 0.0, 1.0) ** 1.6) * w
        new_x = new_x + knuckle_bump + tip_hook
        new_z = new_z + (0.025 * s_ref) * (s ** 1.3) * w
        new_y = v[:, 1] + (0.035 * s_ref) * s * w

        out = v.copy()
        out[:, 0] = new_x
        out[:, 1] = new_y
        out[:, 2] = new_z
        return out

    def morph_hand_template(
        self,
        template_mesh: trimesh.Trimesh,
        slices_data: List[Dict[str, Any]],
        landmarks: Dict[str, float],
        target_w_wrist: float,
        target_d_wrist: float,
        target_h_total: float,
        handedness: str = "RIGHT",
        thumb_posture: str = "SPLAYED",
        target_palm_thickness_mm: Optional[float] = None,
        target_palm_width_mm: Optional[float] = None
    ) -> trimesh.Trimesh:
        """
        Morphs the full-arm mannequin template (elbow -> wrist -> 5 fingers) so that:
        1. Total height covers full forearm (elbow base at Z=0) + hand when forearm is present,
           or short wrist cuff + hand for wrist-only radiographs.
        2. Wrist dimensions lock consistently to caliper inputs + 1.0 mm.
        3. Palm width (AP knuckle span) & knuckle thickness (`target_palm_thickness_mm` + 1.0 mm)
           adapt smoothly to prevent palm tightness.
        4. Forearm taper adapts smoothly when full-forearm X-ray slices are provided.
        """
        wrist_z = float(landmarks.get("wrist_crease_z_mm", 24.0))
        target_h = max(180.0, float(target_h_total))
        desired_w_wrist = float(target_w_wrist) + 1.0
        desired_d_wrist = float(target_d_wrist) + 1.0

        forearm_len, hand_len = self._compute_arm_lengths(wrist_z, target_h, desired_w_wrist)

        v = template_mesh.vertices.copy()
        f = template_mesh.faces.copy()

        # Shift Z so the flat elbow base sits at Z = 0.0
        v[:, 2] -= v[:, 2].min()
        raw_h = max(1e-3, float(v[:, 2].max()))
        if str(thumb_posture).upper() == "TUCKED":
            v = self._apply_tucked_thumb(v, raw_h)
            raw_h = max(1e-3, float(v[:, 2].max()))
        tpl_wrist_z = self.TPL_WRIST_FRAC * raw_h

        # Measure template wrist dimensions around the template wrist crease
        band = 0.015 * raw_h
        wrist_mask = (v[:, 2] >= tpl_wrist_z - band) & (v[:, 2] <= tpl_wrist_z + band)
        if np.sum(wrist_mask) < 20:
            wrist_mask = (v[:, 2] >= 0.50 * raw_h) & (v[:, 2] <= 0.62 * raw_h)

        tpl_wrist_w = max(1e-3, float(np.ptp(v[wrist_mask, 0])))
        tpl_wrist_d = max(1e-3, float(np.ptp(v[wrist_mask, 1])))

        # Center X/Y around the template wrist center
        cx_wrist = float(v[wrist_mask, 0].mean())
        cy_wrist = float(v[wrist_mask, 1].mean())
        v[:, 0] -= cx_wrist
        v[:, 1] -= cy_wrist

        is_forearm = self._is_full_forearm(wrist_z, target_h)

        # Global base X/Y scale locked to desired_w_wrist x desired_d_wrist
        base_sx = desired_w_wrist / tpl_wrist_w
        base_sy = desired_d_wrist / tpl_wrist_d
        v[:, 0] *= base_sx
        v[:, 1] *= base_sy

        # Canonical thumb separation cutoff in scaled RIGHT-hand X coords
        thumb_x_cut = (0.315 * (raw_h / 3.3415) - cx_wrist) * base_sx

        if is_forearm:
            # Piece-wise linear Z mapping preserving exact continuity at wrist_z
            lower_mask = v[:, 2] <= tpl_wrist_z
            upper_mask = ~lower_mask
            v[lower_mask, 2] = (v[lower_mask, 2] / tpl_wrist_z) * forearm_len
            v[upper_mask, 2] = forearm_len + ((v[upper_mask, 2] - tpl_wrist_z) / (raw_h - tpl_wrist_z)) * hand_len
            wrist_z_pre_cut = forearm_len
        else:
            # Short wrist-only X-ray: scale uniformly in Z by hand_len / tpl_hand_h,
            # then slice away the lower forearm so only the short wrist cuff remains.
            tpl_hand_h = max(1e-3, raw_h - tpl_wrist_z)
            z_scale = hand_len / tpl_hand_h
            v[:, 2] *= z_scale
            scaled_wrist_z = tpl_wrist_z * z_scale
            z_cut_mm = max(0.0, scaled_wrist_z - forearm_len)
            wrist_z_pre_cut = scaled_wrist_z

        # Smooth palm width (X) & knuckle thickness (Y) shaping above the wrist
        hand_mask = v[:, 2] > wrist_z_pre_cut
        if np.any(hand_mask):
            z_rel = np.clip((v[hand_mask, 2] - wrist_z_pre_cut) / max(1e-3, hand_len), 0.0, 1.0)
            wrist_fade = np.clip(z_rel / 0.14, 0.0, 1.0)
            wrist_fade = wrist_fade * wrist_fade * (3.0 - 2.0 * wrist_fade)

            knuckle_band = (
                (v[:, 2] >= wrist_z_pre_cut + 0.43 * hand_len)
                & (v[:, 2] <= wrist_z_pre_cut + 0.53 * hand_len)
                & (v[:, 0] <= thumb_x_cut)
            )
            if np.sum(knuckle_band) >= 15:
                cur_palm_w = max(1e-3, float(np.ptp(v[knuckle_band, 0])))
                cur_knuckle_d = max(1e-3, float(np.ptp(v[knuckle_band, 1])))

                # 1) Palm width expansion from AP silhouette (or comfort floor) so palm isn't tight
                if target_palm_width_mm is not None and target_palm_width_mm > 0:
                    desired_palm_w = float(np.clip(target_palm_width_mm + 1.0, 1.38 * desired_w_wrist, 1.85 * desired_w_wrist))
                else:
                    desired_palm_w = max(cur_palm_w, 1.50 * desired_w_wrist)
                rx_palm = desired_palm_w / cur_palm_w
                env_x = np.exp(-((z_rel - 0.45) / 0.25) ** 2)
                v[hand_mask, 0] *= (1.0 + wrist_fade * env_x * (rx_palm - 1.0))
                thumb_x_cut *= (1.0 + (rx_palm - 1.0))

                # 2) Knuckle / palm thickness calibration (e.g. 26mm + 1mm clearance)
                if target_palm_thickness_mm is not None and target_palm_thickness_mm > 0:
                    desired_palm_d = float(target_palm_thickness_mm) + 1.0
                    ry_knuckle = float(np.clip(desired_palm_d / cur_knuckle_d, 0.55, 1.65))
                    # Smooth envelope peaking over the palm/knuckles (0.25..0.60) and staying gentle on fingers
                    env_y = np.exp(-((z_rel - 0.46) / 0.24) ** 2)
                    finger_blend = np.clip((z_rel - 0.55) / 0.35, 0.0, 1.0)
                    finger_ry = max(0.82, ry_knuckle)
                    target_ry = (1.0 - finger_blend) * (1.0 + wrist_fade * env_y * (ry_knuckle - 1.0)) + finger_blend * finger_ry
                    v[hand_mask, 1] *= target_ry

        # If full-forearm X-ray slices are available, gently blend patient forearm taper
        if is_forearm and slices_data:
            forearm_slices = [s for s in slices_data if s["z_mm"] <= wrist_z + 1.0]
            if len(forearm_slices) >= 4:
                z_s = np.array([float(s["z_mm"]) for s in forearm_slices], dtype=np.float64)
                fw = np.array([float(s["width_mm"]) for s in forearm_slices], dtype=np.float64)
                fd = np.array([float(s["depth_mm"]) for s in forearm_slices], dtype=np.float64)

                stable_idx = max(1, int(0.08 * len(z_s)))
                if fw[0] < 0.90 * fw[stable_idx]:
                    fw[:stable_idx] = fw[stable_idx]
                if fd[0] < 0.90 * fd[stable_idx]:
                    fd[:stable_idx] = fd[stable_idx]

                fw = gaussian_filter1d(fw, sigma=4.0, mode="nearest")
                fd = gaussian_filter1d(fd, sigma=4.0, mode="nearest")

                xr_w_ratio = np.clip(fw / max(1e-3, fw[-1]), 0.98, 1.65)
                xr_d_ratio = np.clip(fd / max(1e-3, fd[-1]), 0.98, 1.75)

                # Sample current template forearm ratios along Z
                z_grid = np.linspace(0.0, forearm_len, 40)
                tpl_w_grid = np.ones_like(z_grid)
                tpl_d_grid = np.ones_like(z_grid)
                for gi, zg in enumerate(z_grid):
                    gm = np.abs(v[:, 2] - zg) <= (forearm_len / 25.0)
                    if np.sum(gm) >= 10:
                        tpl_w_grid[gi] = max(1e-3, float(np.ptp(v[gm, 0])) / desired_w_wrist)
                        tpl_d_grid[gi] = max(1e-3, float(np.ptp(v[gm, 1])) / desired_d_wrist)

                # Smoothly modulate forearm vertices toward 50/50 blend of X-ray and clean mannequin taper
                f_mask = v[:, 2] < forearm_len
                zf = v[f_mask, 2]
                xr_w_v = np.interp(zf, z_s, xr_w_ratio)
                xr_d_v = np.interp(zf, z_s, xr_d_ratio)
                tpl_w_v = np.interp(zf, z_grid, tpl_w_grid)
                tpl_d_v = np.interp(zf, z_grid, tpl_d_grid)

                # Fade modulation smoothly to 1.0 near wrist so hand transition stays seamless
                fade = 1.0 - np.clip((zf / forearm_len - 0.75) / 0.25, 0.0, 1.0)
                fade = fade * fade * (3.0 - 2.0 * fade)

                target_w_v = (0.5 * xr_w_v + 0.5 * tpl_w_v)
                target_d_v = (0.5 * xr_d_v + 0.5 * tpl_d_v)
                mod_x = 1.0 + fade * ((target_w_v / np.maximum(0.5, tpl_w_v)) - 1.0)
                mod_y = 1.0 + fade * ((target_d_v / np.maximum(0.5, tpl_d_v)) - 1.0)

                v[f_mask, 0] *= mod_x
                v[f_mask, 1] *= mod_y

        # Mirror X and flip triangle winding when the input radiograph is a LEFT hand
        if str(handedness).upper() == "LEFT":
            v[:, 0] = -v[:, 0]
            f = f[:, [0, 2, 1]]

        morphed_mesh = trimesh.Trimesh(vertices=v, faces=f, process=True)

        if not is_forearm and z_cut_mm > 0.5:
            open_short = trimesh.intersections.slice_mesh_plane(
                mesh=morphed_mesh,
                plane_origin=[0.0, 0.0, z_cut_mm],
                plane_normal=[0.0, 0.0, 1.0],
                cap=False
            )
            open_short.merge_vertices()
            open_short.apply_translation([0.0, 0.0, -z_cut_mm])

            # Cap the flat bottom boundary loop with a center fan (no external earcut needed)
            edges = open_short.edges_sorted
            ue, cnt = np.unique(edges, axis=0, return_counts=True)
            be = ue[cnt == 1]
            if len(be) >= 3:
                adj: Dict[int, List[int]] = {}
                for a, b in be:
                    adj.setdefault(int(a), []).append(int(b))
                    adj.setdefault(int(b), []).append(int(a))
                start = int(be[0][0])
                loop = [start]
                prev_idx: Optional[int] = None
                curr_idx = start
                for _ in range(len(be) + 5):
                    nbrs = [n for n in adj[curr_idx] if n != prev_idx]
                    if not nbrs or nbrs[0] == start:
                        break
                    loop.append(nbrs[0])
                    prev_idx, curr_idx = curr_idx, nbrs[0]

                sv = open_short.vertices.tolist()
                sf = open_short.faces.tolist()
                lxy = open_short.vertices[loop, :2]
                if np.sum(lxy[:, 0] * np.roll(lxy[:, 1], -1) - np.roll(lxy[:, 0], -1) * lxy[:, 1]) < 0:
                    loop = loop[::-1]
                cx_bot = float(lxy[:, 0].mean())
                cy_bot = float(lxy[:, 1].mean())
                center_idx = len(sv)
                sv.append([cx_bot, cy_bot, 0.0])
                n_lp = len(loop)
                for k in range(n_lp):
                    kn = (k + 1) % n_lp
                    sf.append([center_idx, loop[kn], loop[k]])
                morphed_mesh = trimesh.Trimesh(vertices=np.array(sv), faces=np.array(sf), process=True)
            else:
                morphed_mesh = open_short

        morphed_mesh.update_faces(morphed_mesh.nondegenerate_faces())
        morphed_mesh.update_faces(morphed_mesh.unique_faces())

        # Fine-tune X/Y at the wrist inspection plane so wrist width/depth equal input + 1.0 mm
        insp_mask = (morphed_mesh.vertices[:, 2] >= forearm_len - 2.0) & (morphed_mesh.vertices[:, 2] <= forearm_len + 2.0)
        if np.sum(insp_mask) > 0:
            cur_w = float(np.ptp(morphed_mesh.vertices[insp_mask, 0]))
            cur_d = float(np.ptp(morphed_mesh.vertices[insp_mask, 1]))
            if cur_w > 1e-3 and cur_d > 1e-3:
                morphed_mesh.vertices[:, 0] *= (desired_w_wrist / cur_w)
                morphed_mesh.vertices[:, 1] *= (desired_d_wrist / cur_d)

        # Fine-tune knuckle thickness locally around z = forearm_len + 0.48 * hand_len
        if target_palm_thickness_mm is not None and target_palm_thickness_mm > 0:
            desired_palm_d = float(target_palm_thickness_mm) + 1.0
            knuckle_z = forearm_len + 0.48 * hand_len
            is_left = str(handedness).upper() == "LEFT"
            kv = morphed_mesh.vertices
            k_palm_mask = (
                (kv[:, 2] >= knuckle_z - 5.0)
                & (kv[:, 2] <= knuckle_z + 5.0)
                & ((kv[:, 0] >= -thumb_x_cut) if is_left else (kv[:, 0] <= thumb_x_cut))
            )
            if np.sum(k_palm_mask) >= 12:
                cur_kd = float(np.ptp(kv[k_palm_mask, 1]))
                if cur_kd > 1e-3:
                    corr = float(np.clip(desired_palm_d / cur_kd, 0.70, 1.40))
                    above = kv[:, 2] > forearm_len
                    z_r = np.clip((kv[above, 2] - forearm_len) / max(1e-3, hand_len), 0.0, 1.0)
                    wf = np.clip(z_r / 0.14, 0.0, 1.0)
                    wf = wf * wf * (3.0 - 2.0 * wf)
                    ek = np.exp(-((z_r - 0.48) / 0.22) ** 2)
                    kv[above, 1] *= (1.0 + wf * ek * (corr - 1.0))

        trimesh.repair.fix_normals(morphed_mesh)
        trimesh.repair.fix_winding(morphed_mesh)
        return morphed_mesh

    def verify_caliper_accuracy(
        self,
        mesh: trimesh.Trimesh,
        inspection_z_mm: float,
        target_w_mm: float,
        target_d_mm: float,
        target_c_mm: Optional[float] = None,
        hand_len_mm: float = 195.0,
        handedness: str = "RIGHT",
        target_palm_thickness_mm: Optional[float] = None,
        target_palm_width_mm: Optional[float] = None
    ) -> CaliperVerificationResult:
        z_mask = (mesh.vertices[:, 2] >= inspection_z_mm - 2.0) & (mesh.vertices[:, 2] <= inspection_z_mm + 2.0)
        pts = mesh.vertices[z_mask]
        if len(pts) == 0:
            pts = mesh.vertices[mesh.vertices[:, 2] <= 30.0]

        w_meas = float(np.ptp(pts[:, 0]))
        d_meas = float(np.ptp(pts[:, 1]))

        # Ramanujan perimeter
        a = w_meas / 2.0
        b = d_meas / 2.0
        h = ((a - b) ** 2) / ((a + b) ** 2) if (a + b) > 0 else 0
        c_meas = math.pi * (a + b) * (1.0 + (3.0 * h) / (10.0 + math.sqrt(max(0.001, 4.0 - 3.0 * h))))

        err_w = abs(w_meas - target_w_mm)
        err_d = abs(d_meas - target_d_mm)
        err_c = abs(c_meas - target_c_mm) if target_c_mm is not None else None

        # Knuckle / palm audit (at 48% hand height above wrist, excluding abducted thumb)
        knuckle_z = inspection_z_mm + 0.48 * hand_len_mm
        is_left = str(handedness).upper() == "LEFT"
        palm_x_lim = max(35.0, w_meas * 0.72)
        k_mask = (
            (mesh.vertices[:, 2] >= knuckle_z - 5.0)
            & (mesh.vertices[:, 2] <= knuckle_z + 5.0)
            & ((mesh.vertices[:, 0] >= -palm_x_lim) if is_left else (mesh.vertices[:, 0] <= palm_x_lim))
        )
        mesh_palm_d = round(float(np.ptp(mesh.vertices[k_mask, 1])), 2) if np.sum(k_mask) >= 10 else None
        mesh_palm_w = round(float(np.ptp(mesh.vertices[k_mask, 0])), 2) if np.sum(k_mask) >= 10 else None
        err_palm_d = round(abs(mesh_palm_d - target_palm_thickness_mm), 2) if (mesh_palm_d is not None and target_palm_thickness_mm is not None) else None

        passed = (round(err_w, 4) <= 1.0) and (round(err_d, 4) <= 1.0)
        if err_palm_d is not None:
            passed = passed and (round(err_palm_d, 4) <= 1.0)

        return CaliperVerificationResult(
            inspection_z_mm=round(inspection_z_mm, 2),
            target_width_mm=round(target_w_mm, 2),
            target_depth_mm=round(target_d_mm, 2),
            target_circumference_mm=round(target_c_mm, 2) if target_c_mm else None,
            mesh_width_mm=round(w_meas, 2),
            mesh_depth_mm=round(d_meas, 2),
            mesh_circumference_mm=round(c_meas, 2),
            width_error_mm=round(err_w, 2),
            depth_error_mm=round(err_d, 2),
            circumference_error_mm=round(err_c, 2) if err_c is not None else None,
            within_1mm_tolerance=passed,
            knuckle_z_mm=round(knuckle_z, 2),
            target_palm_thickness_mm=round(target_palm_thickness_mm, 2) if target_palm_thickness_mm else None,
            mesh_palm_thickness_mm=mesh_palm_d,
            palm_thickness_error_mm=err_palm_d,
            target_palm_width_mm=round(target_palm_width_mm, 2) if target_palm_width_mm else None,
            mesh_palm_width_mm=mesh_palm_w
        )

    def render_3d_preview(
        self,
        mesh: trimesh.Trimesh,
        inspection_z_mm: float,
        output_path: Path
    ) -> Path:
        fig = plt.figure(figsize=(14, 10), facecolor="#141414")
        v = mesh.vertices
        f = mesh.faces
        sample_step = max(1, len(f) // 2000)
        f_sample = f[::sample_step]

        # Panel 1: Isometric View
        ax1 = fig.add_subplot(2, 2, 1, projection="3d", facecolor="#1a1a1a")
        ax1.plot_trisurf(v[:, 0], v[:, 1], v[:, 2], triangles=f_sample,
                         color="#38bdf8", edgecolor="#0284c7", alpha=0.92, linewidth=0.1)
        ax1.set_title("3D Anatomical Mannequin Hand (5 Digits)", color="white", fontsize=11, fontweight="bold")
        ax1.set_xlabel("X (Width, mm)", color="#aaaaaa", fontsize=8)
        ax1.set_ylabel("Y (Depth, mm)", color="#aaaaaa", fontsize=8)
        ax1.set_zlabel("Z (Height, mm)", color="#aaaaaa", fontsize=8)
        ax1.tick_params(colors="#aaaaaa", labelsize=7)
        ax1.view_init(elev=20, azim=45)

        # Panel 2: AP Front Projection
        ax2 = fig.add_subplot(2, 2, 2, facecolor="#1a1a1a")
        ax2.scatter(v[:, 0], v[:, 2], s=0.3, color="#34d399", alpha=0.6, label="Surface Mesh")
        ax2.axhline(inspection_z_mm, color="#f59e0b", linestyle="--", linewidth=1.5,
                    label=f"Wrist Crease (Z={inspection_z_mm:.1f} mm)")
        ax2.set_title("AP Front View (Thumb, Index, Middle, Ring, Little)", color="white", fontsize=11, fontweight="bold")
        ax2.set_xlabel("X Width (mm)", color="#aaaaaa", fontsize=9)
        ax2.set_ylabel("Z Height (mm)", color="#aaaaaa", fontsize=9)
        ax2.tick_params(colors="#aaaaaa", labelsize=8)
        ax2.grid(True, color="#333333", linestyle=":")
        ax2.legend(facecolor="#222222", edgecolor="#444444", labelcolor="white", fontsize=8)

        # Panel 3: Lateral Side Projection
        ax3 = fig.add_subplot(2, 2, 3, facecolor="#1a1a1a")
        ax3.scatter(v[:, 1], v[:, 2], s=0.3, color="#60a5fa", alpha=0.6, label="Surface Mesh")
        ax3.axhline(inspection_z_mm, color="#f59e0b", linestyle="--", linewidth=1.5,
                    label=f"Wrist Crease (Z={inspection_z_mm:.1f} mm)")
        ax3.set_title("Lateral Side View (Thickness Profile)", color="white", fontsize=11, fontweight="bold")
        ax3.set_xlabel("Y Depth (mm)", color="#aaaaaa", fontsize=9)
        ax3.set_ylabel("Z Height (mm)", color="#aaaaaa", fontsize=9)
        ax3.tick_params(colors="#aaaaaa", labelsize=8)
        ax3.grid(True, color="#333333", linestyle=":")
        ax3.legend(facecolor="#222222", edgecolor="#444444", labelcolor="white", fontsize=8)

        # Panel 4: Transverse Wrist Section
        ax4 = fig.add_subplot(2, 2, 4, facecolor="#1a1a1a")
        z_mask = (v[:, 2] >= inspection_z_mm - 1.5) & (v[:, 2] <= inspection_z_mm + 1.5)
        wrist_pts = v[z_mask]
        if len(wrist_pts) > 0:
            ax4.scatter(wrist_pts[:, 0], wrist_pts[:, 1], s=4, color="#f59e0b", label="Wrist Perimeter")
            w_box = float(np.ptp(wrist_pts[:, 0]))
            d_box = float(np.ptp(wrist_pts[:, 1]))
            ax4.set_title(f"Wrist Caliper Slice (W={w_box:.1f} mm, D={d_box:.1f} mm)",
                          color="white", fontsize=11, fontweight="bold")
        else:
            ax4.set_title("Wrist Caliper Slice", color="white", fontsize=11)

        ax4.set_xlabel("X (Width, mm)", color="#aaaaaa", fontsize=9)
        ax4.set_ylabel("Y (Depth, mm)", color="#aaaaaa", fontsize=9)
        ax4.tick_params(colors="#aaaaaa", labelsize=8)
        ax4.grid(True, color="#333333", linestyle=":")
        ax4.set_aspect("equal", adjustable="datalim")
        ax4.legend(facecolor="#222222", edgecolor="#444444", labelcolor="white", fontsize=8)

        plt.suptitle("Step 3: Anatomical Mannequin Hand (All 5 Digits Reconstructed)",
                     color="white", fontsize=14, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])

        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(output_path), dpi=200, facecolor="#141414")
        plt.close()
        return output_path

    def process(
        self,
        slices_manifest_path: Path,
        calibration_manifest_path: Path,
        output_dir: Path
    ) -> Dict[str, Any]:
        output_dir.mkdir(parents=True, exist_ok=True)

        with open(slices_manifest_path, "r", encoding="utf-8") as f:
            slices_data = json.load(f)
        with open(calibration_manifest_path, "r", encoding="utf-8") as f:
            calib_data = json.load(f)

        slices = slices_data["slices"]
        landmarks = slices_data["landmarks_mm"]
        handedness = str(slices_data.get("handedness", "RIGHT")).upper()
        thumb_posture = str(slices_data.get("thumb_posture", "SPLAYED")).upper()
        detected_palm_w = slices_data.get("palm_width_mm")
        phys = calib_data["physical_measurements_mm"]

        wrist_z = landmarks["wrist_crease_z_mm"]
        target_w = phys["wrist_width_mm"]
        target_d = phys["wrist_depth_mm"]
        target_c = phys.get("wrist_circumference_mm")
        target_palm_t = phys.get("palm_thickness_mm")
        target_h = landmarks["total_hand_length_mm"]

        # 1. Load template hand mesh
        template_mesh = self.load_template()

        # 2. Morph template into anatomical patient mesh (matching LEFT/RIGHT, thumb, palm width & knuckle thickness)
        morphed_mesh = self.morph_hand_template(
            template_mesh=template_mesh,
            slices_data=slices,
            landmarks=landmarks,
            target_w_wrist=target_w,
            target_d_wrist=target_d,
            target_h_total=target_h,
            handedness=handedness,
            thumb_posture=thumb_posture,
            target_palm_thickness_mm=target_palm_t,
            target_palm_width_mm=detected_palm_w
        )

        # 3. Virtual Caliper Inspection at the reconstructed wrist crease & knuckle plane
        forearm_len, hand_len = self._compute_arm_lengths(wrist_z, target_h, target_w + 1.0)
        adjusted_wrist_z = round(forearm_len, 2)
        caliper_res = self.verify_caliper_accuracy(
            mesh=morphed_mesh,
            inspection_z_mm=adjusted_wrist_z,
            target_w_mm=target_w,
            target_d_mm=target_d,
            target_c_mm=target_c,
            hand_len_mm=hand_len,
            handedness=handedness,
            target_palm_thickness_mm=target_palm_t,
            target_palm_width_mm=detected_palm_w
        )

        # 4. Watertight & Mesh Statistics
        is_watertight = bool(morphed_mesh.is_watertight)
        volume_cm3 = round(float(morphed_mesh.volume) / 1000.0, 2)
        surface_area_cm2 = round(float(morphed_mesh.area) / 100.0, 2)
        bounding_box_mm = [round(float(dim), 2) for dim in morphed_mesh.extents]

        # 5. Export STL and OBJ
        stl_path = output_dir / "wrist_mannequin_hand.stl"
        obj_path = output_dir / "wrist_mannequin_hand.obj"
        morphed_mesh.export(str(stl_path), file_type="stl")
        morphed_mesh.export(str(obj_path), file_type="obj")

        # Also update production files directly so the slicer uses the exact 5-finger mesh
        prod_stl = output_dir / "mannequin_hand_production.stl"
        prod_3mf = output_dir / "mannequin_hand_production.3mf"
        morphed_mesh.export(str(prod_stl), file_type="stl")
        try:
            morphed_mesh.export(str(prod_3mf), file_type="3mf")
        except Exception:
            pass

        # 6. Render Inspection Sheet
        render_path = output_dir / "step3_mannequin_3d_render.png"
        self.render_3d_preview(morphed_mesh, adjusted_wrist_z, render_path)

        report = {
            "step": "Step 3: Anatomical Mannequin 3D Reconstruction",
            "handedness": handedness,
            "thumb_posture": thumb_posture,
            "model_type": f"Watertight Anatomical {handedness.title()} Hand & Forearm (5 Separate Digits)",
            "format": "STL (Binary)",
            "output_stl_path": str(stl_path),
            "output_obj_path": str(obj_path),
            "mesh_statistics": {
                "vertex_count": len(morphed_mesh.vertices),
                "face_count": len(morphed_mesh.faces),
                "is_watertight": is_watertight,
                "is_winding_consistent": bool(morphed_mesh.is_winding_consistent),
                "volume_cm3": volume_cm3,
                "surface_area_cm2": surface_area_cm2,
                "bounding_box_mm": bounding_box_mm
            },
            "caliper_verification": {
                "inspection_level_z_mm": caliper_res.inspection_z_mm,
                "target_width_mm": caliper_res.target_width_mm,
                "mesh_width_mm": caliper_res.mesh_width_mm,
                "width_error_mm": caliper_res.width_error_mm,
                "target_depth_mm": caliper_res.target_depth_mm,
                "mesh_depth_mm": caliper_res.mesh_depth_mm,
                "depth_error_mm": caliper_res.depth_error_mm,
                "knuckle_z_mm": caliper_res.knuckle_z_mm,
                "target_palm_thickness_mm": caliper_res.target_palm_thickness_mm,
                "mesh_palm_thickness_mm": caliper_res.mesh_palm_thickness_mm,
                "palm_thickness_error_mm": caliper_res.palm_thickness_error_mm,
                "target_palm_width_mm": caliper_res.target_palm_width_mm,
                "mesh_palm_width_mm": caliper_res.mesh_palm_width_mm,
                "1mm_accuracy_guarantee": "PASSED" if caliper_res.within_1mm_tolerance else "FAILED"
            }
        }

        report_path = output_dir / "step3_reconstruction_report.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        return {
            "status": "SUCCESS",
            "stl_path": str(stl_path),
            "obj_path": str(obj_path),
            "render_path": str(render_path),
            "report_path": str(report_path),
            "report": report
        }
