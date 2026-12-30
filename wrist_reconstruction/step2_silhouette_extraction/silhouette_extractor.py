"""
=============================================================================
Step 2: 2D Silhouette & Contour Extraction Engine
=============================================================================
Extracts high-precision outer silhouettes from clinical AP and Lateral images,
eliminates radio-opaque artifacts/labels, bridges joint spaces into solid
anatomical contours, computes continuous metric cross-section profiles (ribs),
and maps patient-specific contours into physical millimeter space.
=============================================================================
"""

import json
import math
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import cv2
import matplotlib.pyplot as plt
import numpy as np

try:
    from measurement_anchor import segment_arm_mask, deskew_image_and_mask, find_wrist_crease_row
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parent.parent / "step1_measurement_anchoring"))
    from measurement_anchor import segment_arm_mask, deskew_image_and_mask, find_wrist_crease_row


@dataclass
class MetricSlice:
    """
    Cross-sectional anatomical slice at a given physical height Z (in mm).
    """
    z_mm: float                 # Height from forearm base (0.0 to Z_max)
    width_mm: float             # Physical width from AP silhouette (X-axis)
    depth_mm: float             # Physical depth from Lateral silhouette (Y-axis)
    ap_center_offset_mm: float  # Centroid X offset relative to base axis
    lat_center_offset_mm: float # Centroid Y offset relative to base axis
    perimeter_est_mm: float     # Ramanujan elliptical perimeter estimate
    area_est_mm2: float         # Elliptical cross-section area in mm^2


@dataclass
class AnatomicalLandmarks:
    """
    Key longitudinal landmark levels along the hand/wrist axis (in mm from base).
    """
    forearm_base_z_mm: float
    wrist_crease_z_mm: float
    palm_max_z_mm: float
    fingertip_apex_z_mm: float
    total_hand_length_mm: float


class SilhouetteExtractor:
    """
    Extracts, cleans, and converts 2D AP and Lateral images into calibrated
    metric silhouettes and anatomical cross-sectional slice profiles.
    """

    def __init__(self, slice_step_mm: float = 2.0):
        """
        :param slice_step_mm: Vertical interval (in mm) between cross-sectional slices.
        """
        self.slice_step_mm = slice_step_mm

    def segment_hand(self, image_path: Path, view_name: str) -> np.ndarray:
        """
        Performs artifact-resistant segmentation of the hand/forearm envelope
        using the shared segmentation engine.
        """
        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Cannot load image at {image_path}")
        return segment_arm_mask(img, view_name=view_name)

    @staticmethod
    def detect_handedness(ap_mask: np.ndarray) -> str:
        """
        Determines whether the AP/PA hand radiograph is 'LEFT' or 'RIGHT'
        by measuring which side of the wrist-to-fingers axis has the thumb protrusion.
        In standard dorsal/PA hand radiographs:
          - Thumb on left  -> RIGHT hand
          - Thumb on right -> LEFT hand
        """
        ys_fg = np.where(np.any(ap_mask > 0, axis=1))[0]
        if len(ys_fg) == 0:
            return "RIGHT"

        y_top = int(ys_fg[0])
        wrist_y, wx1, wx2 = find_wrist_crease_row(ap_mask)
        wrist_cx = (wx1 + wx2) / 2.0
        hand_h = max(1, wrist_y - y_top)

        y_top_lo = max(y_top, int(wrist_y - 0.94 * hand_h))
        y_top_hi = max(y_top + 1, int(wrist_y - 0.76 * hand_h))
        top_ys, top_xs = np.where(ap_mask[y_top_lo:y_top_hi, :] > 0)
        top_cx = float(np.mean(top_xs)) if len(top_xs) > 0 else wrist_cx
        top_cy = float(np.mean(top_ys + y_top_lo)) if len(top_ys) > 0 else (wrist_y - 0.85 * hand_h)

        dx_axis = top_cx - wrist_cx
        dy_axis = top_cy - wrist_y
        norm_len = max(1e-3, float(np.hypot(dx_axis, dy_axis)))
        nx = -(dy_axis / norm_len)
        ny = dx_axis / norm_len

        y_mid_lo = max(y_top, int(wrist_y - 0.62 * hand_h))
        y_mid_hi = max(y_top + 1, int(wrist_y - 0.22 * hand_h))
        mid_ys, mid_xs = np.where(ap_mask[y_mid_lo:y_mid_hi, :] > 0)
        if len(mid_xs) == 0:
            return "RIGHT"

        signed_lat = (mid_xs - wrist_cx) * nx + ((mid_ys + y_mid_lo) - wrist_y) * ny
        right_extent = float(np.percentile(signed_lat, 99.5))
        left_extent = float(-np.percentile(signed_lat, 0.5))
        return "LEFT" if right_extent > left_extent else "RIGHT"

    @staticmethod
    def detect_thumb_posture(ap_mask: np.ndarray, handedness: str) -> str:
        """
        Detects whether the AP radiograph shows a tucked/adducted thumb
        (curving inward close to the index finger) vs a splayed/open thumb.
        """
        ys_fg = np.where(np.any(ap_mask > 0, axis=1))[0]
        if len(ys_fg) == 0:
            return "SPLAYED"

        y_top = int(ys_fg[0])
        wy, wx1, wx2 = find_wrist_crease_row(ap_mask)
        w_px = max(1.0, float(wx2 - wx1))
        w_cx = (wx1 + wx2) / 2.0
        hand_h = max(1.0, float(wy - y_top))

        reaches: Dict[float, float] = {}
        for f in (0.42, 0.48, 0.54, 0.60, 0.65):
            y = max(y_top, min(wy - 1, int(round(wy - f * hand_h))))
            cols = np.where(ap_mask[y, :] > 0)[0]
            if len(cols) == 0:
                reaches[f] = 0.0
                continue
            outer = float(cols[-1] if handedness == "LEFT" else cols[0])
            reaches[f] = ((outer - w_cx) if handedness == "LEFT" else (w_cx - outer)) / w_px

        peak_reach = max(reaches.values())
        inward_hook = (reaches[0.65] > 1.15) and (reaches[0.65] < reaches[0.54]) and (peak_reach <= 1.60)
        tight_adduct = (peak_reach <= 1.48) and (reaches[0.60] >= 1.15)
        return "TUCKED" if (inward_hook or tight_adduct) else "SPLAYED"

    @staticmethod
    def detect_palm_width_mm(ap_mask: np.ndarray, ap_scale: float, handedness: str) -> Optional[float]:
        """
        Measures the patient's palm/knuckle width (excluding the abducted thumb)
        from the AP silhouette in physical millimeters.
        """
        ys_fg = np.where(np.any(ap_mask > 0, axis=1))[0]
        if len(ys_fg) == 0:
            return None

        y_top = int(ys_fg[0])
        wy, wx1, wx2 = find_wrist_crease_row(ap_mask)
        hand_h = max(1.0, float(wy - y_top))

        palm_widths = []
        for f in np.linspace(0.42, 0.56, 8):
            y = max(y_top, min(wy - 1, int(round(wy - f * hand_h))))
            cols = np.where(ap_mask[y, :] > 0)[0]
            if len(cols) < 5:
                continue
            diffs = np.diff(cols)
            gaps = np.where(diffs > 2)[0]
            if len(gaps) > 0:
                if handedness == "LEFT":
                    pw = float(cols[gaps[-1]] - cols[0])
                else:
                    pw = float(cols[-1] - cols[gaps[0] + 1])
            else:
                pw = float(cols[-1] - cols[0])
            palm_widths.append(pw)

        if not palm_widths:
            return None
        med_pw_px = float(np.percentile(palm_widths, 40))
        return round(med_pw_px * ap_scale, 2)

    def extract_smooth_contour(self, mask: np.ndarray, epsilon: float = 1.2) -> np.ndarray:
        """
        Extracts the external boundary polygon and applies Douglas-Peucker
        simplification to eliminate single-pixel stairstepping.
        """
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            raise ValueError("No contour found in mask.")
        largest_c = max(contours, key=cv2.contourArea)
        smoothed = cv2.approxPolyDP(largest_c, epsilon, closed=True)
        return smoothed

    @staticmethod
    def get_row_bounds(mask: np.ndarray, y: int) -> Optional[Tuple[int, int, float]]:
        """
        Returns (min_x, max_x, center_x) of foreground pixels at row y.
        """
        if y < 0 or y >= mask.shape[0]:
            return None
        row = mask[y, :]
        cols = np.where(row > 0)[0]
        if len(cols) == 0:
            return None
        return int(cols[0]), int(cols[-1]), float(cols[0] + cols[-1]) / 2.0

    def compute_metric_slices(
        self,
        ap_mask: np.ndarray,
        lat_mask: np.ndarray,
        ap_scale: float,
        lat_scale: float
    ) -> Tuple[List[MetricSlice], AnatomicalLandmarks]:
        """
        Computes metric cross-sectional slices along the arm/hand from forearm base
        to fingertips, aligning both views at the detected wrist crease landmark.
        """
        ap_y_fg = np.where(np.any(ap_mask > 0, axis=1))[0]
        lat_y_fg = np.where(np.any(lat_mask > 0, axis=1))[0]

        ap_y_top, ap_y_bot = int(ap_y_fg[0]), int(ap_y_fg[-1])
        lat_y_top, lat_y_bot = int(lat_y_fg[0]), int(lat_y_fg[-1])

        ap_wrist_y, _, _ = find_wrist_crease_row(ap_mask)
        lat_wrist_y, _, _ = find_wrist_crease_row(lat_mask)

        ap_forearm_mm = max(2.0, (ap_y_bot - ap_wrist_y) * ap_scale)
        lat_forearm_mm = max(2.0, (lat_y_bot - lat_wrist_y) * lat_scale)
        wrist_crease_z = (ap_forearm_mm + lat_forearm_mm) / 2.0

        ap_hand_mm = max(20.0, (ap_wrist_y - ap_y_top) * ap_scale)
        lat_hand_mm = max(20.0, (lat_wrist_y - lat_y_top) * lat_scale)
        hand_length_mm = (ap_hand_mm + lat_hand_mm) / 2.0

        total_length_mm = wrist_crease_z + hand_length_mm

        slices: List[MetricSlice] = []
        z_values = np.arange(0.0, total_length_mm, self.slice_step_mm)

        # Baseline centroids at the wrist crease so forearm curvature stays centered at the wrist
        ap_wrist_bounds = self.get_row_bounds(ap_mask, ap_wrist_y)
        lat_wrist_bounds = self.get_row_bounds(lat_mask, lat_wrist_y)
        base_ap_cx = ap_wrist_bounds[2] if ap_wrist_bounds else (ap_mask.shape[1] / 2.0)
        base_lat_cx = lat_wrist_bounds[2] if lat_wrist_bounds else (lat_mask.shape[1] / 2.0)

        max_palm_mm = 0.0
        palm_max_z = wrist_crease_z + 0.35 * hand_length_mm

        for z in z_values:
            if z <= wrist_crease_z:
                t = z / max(1e-3, wrist_crease_z)
                ap_y = int(round(ap_y_bot - t * (ap_y_bot - ap_wrist_y)))
                lat_y = int(round(lat_y_bot - t * (lat_y_bot - lat_wrist_y)))
            else:
                t = (z - wrist_crease_z) / max(1e-3, hand_length_mm)
                ap_y = int(round(ap_wrist_y - t * (ap_wrist_y - ap_y_top)))
                lat_y = int(round(lat_wrist_y - t * (lat_wrist_y - lat_y_top)))

            ap_bounds = self.get_row_bounds(ap_mask, ap_y)
            lat_bounds = self.get_row_bounds(lat_mask, lat_y)

            if ap_bounds is not None and lat_bounds is not None:
                w_px = max(1.0, ap_bounds[1] - ap_bounds[0])
                d_px = max(1.0, lat_bounds[1] - lat_bounds[0])

                w_mm = w_px * ap_scale
                d_mm = d_px * lat_scale

                offset_x_mm = (ap_bounds[2] - base_ap_cx) * ap_scale
                offset_y_mm = (lat_bounds[2] - base_lat_cx) * lat_scale

                a = w_mm / 2.0
                b = d_mm / 2.0
                h = ((a - b) ** 2) / ((a + b) ** 2) if (a + b) > 0 else 0
                perimeter_mm = math.pi * (a + b) * (1.0 + (3.0 * h) / (10.0 + math.sqrt(max(0.001, 4.0 - 3.0 * h))))
                area_mm2 = math.pi * a * b

                slices.append(MetricSlice(
                    z_mm=round(float(z), 2),
                    width_mm=round(float(w_mm), 2),
                    depth_mm=round(float(d_mm), 2),
                    ap_center_offset_mm=round(float(offset_x_mm), 2),
                    lat_center_offset_mm=round(float(offset_y_mm), 2),
                    perimeter_est_mm=round(float(perimeter_mm), 2),
                    area_est_mm2=round(float(area_mm2), 2)
                ))

                # Track palm maximum in the palm region above the wrist
                if wrist_crease_z < z <= wrist_crease_z + 0.55 * hand_length_mm:
                    if w_mm > max_palm_mm:
                        max_palm_mm = w_mm
                        palm_max_z = float(z)

        landmarks = AnatomicalLandmarks(
            forearm_base_z_mm=0.0,
            wrist_crease_z_mm=round(wrist_crease_z, 2),
            palm_max_z_mm=round(palm_max_z, 2),
            fingertip_apex_z_mm=round(total_length_mm, 2),
            total_hand_length_mm=round(total_length_mm, 2)
        )

        return slices, landmarks

    def draw_contour_overlay(
        self,
        img_path: Path,
        mask: np.ndarray,
        contour: np.ndarray,
        view_name: str,
        scale_mm_per_px: float,
        output_path: Path
    ) -> Path:
        """
        Renders a high-contrast clinical overlay with smooth neon boundary contours
        and key anatomical markers.
        """
        img = cv2.imread(str(img_path))
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        # Neon color palette
        COLOR_CONTOUR = (50, 255, 100)      # Neon green
        COLOR_PANEL = (25, 25, 25)
        COLOR_TEXT = (255, 255, 255)
        COLOR_ACCENT = (0, 220, 255)

        # Draw smooth boundary
        cv2.polylines(img, [contour], True, COLOR_CONTOUR, 2, cv2.LINE_AA)

        # Draw HUD Panel
        h_img, w_img = img.shape[:2]
        hud_w, hud_h = min(280, w_img - 20), 80
        cv2.rectangle(img, (10, 10), (10 + hud_w, 10 + hud_h), COLOR_PANEL, -1)
        cv2.rectangle(img, (10, 10), (10 + hud_w, 10 + hud_h), COLOR_CONTOUR, 1)

        cv2.putText(img, f"STEP 2: {view_name} SILHOUETTE", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT, 1, cv2.LINE_AA)
        cv2.putText(img, f"Scale: {scale_mm_per_px:.4f} mm/px", (20, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.40, COLOR_ACCENT, 1, cv2.LINE_AA)
        cv2.putText(img, "Artifacts Removed | Continuous", (20, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 255, 180), 1, cv2.LINE_AA)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), img)
        return output_path

    def plot_metric_profiles(
        self,
        slices: List[MetricSlice],
        landmarks: AnatomicalLandmarks,
        output_path: Path
    ) -> Path:
        """
        Generates a metric profile chart of Width and Depth along the hand's
        vertical height (in millimeters).
        """
        z_vals = [s.z_mm for s in slices]
        w_vals = [s.width_mm for s in slices]
        d_vals = [s.depth_mm for s in slices]

        plt.figure(figsize=(9, 5), facecolor="#1e1e1e")
        ax = plt.gca()
        ax.set_facecolor("#282828")

        plt.plot(z_vals, w_vals, color="#34d399", linewidth=2.5, label="AP Width (X-axis, mm)")
        plt.plot(z_vals, d_vals, color="#38bdf8", linewidth=2.5, label="Lateral Depth (Y-axis, mm)")

        # Landmark indicator lines
        plt.axvline(landmarks.wrist_crease_z_mm, color="#f59e0b", linestyle="--", alpha=0.8,
                    label=f"Wrist Crease ({landmarks.wrist_crease_z_mm:.1f} mm)")
        plt.axvline(landmarks.palm_max_z_mm, color="#ec4899", linestyle="--", alpha=0.8,
                    label=f"Palm Arch Max ({landmarks.palm_max_z_mm:.1f} mm)")

        plt.title("Anatomical Cross-Section Metric Profile (Forearm Base to Fingertips)",
                  color="white", fontsize=12, fontweight="bold", pad=12)
        plt.xlabel("Height Z from Forearm Base (mm)", color="white", fontsize=10)
        plt.ylabel("Physical Dimension (mm)", color="white", fontsize=10)

        plt.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_color("#555555")

        plt.grid(True, color="#404040", linestyle=":", alpha=0.6)
        plt.legend(facecolor="#1e1e1e", edgecolor="#555555", labelcolor="white", fontsize=9)
        plt.tight_layout()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(output_path), dpi=200, facecolor="#1e1e1e")
        plt.close()
        return output_path

    def process(
        self,
        ap_image_path: Path,
        lat_image_path: Path,
        calibration_manifest_path: Path,
        output_dir: Path
    ) -> Dict[str, Any]:
        """
        Executes Step 2:
        1. Loads calibration scales from Step 1
        2. Segments solid silhouettes for AP and Lateral views
        3. Extracts vector polygons
        4. Slices cross-sections in physical millimeters
        5. Generates high-contrast overlays & metric plot
        6. Exports JSON manifest for Step 3
        """
        output_dir.mkdir(parents=True, exist_ok=True)

        # 1. Load Step 1 calibration
        with open(calibration_manifest_path, "r", encoding="utf-8") as f:
            calib_data = json.load(f)

        ap_scale = calib_data["calibrations"]["AP"]["scale_mm_per_pixel"]
        lat_scale = calib_data["calibrations"]["Lateral"]["scale_mm_per_pixel"]

        # Use Step 1 aligned images if available (from auto-deskewing tilted scans)
        out_files = calib_data.get("output_files", {})
        eff_ap_path = Path(out_files.get("ap_effective_image", ap_image_path))
        eff_lat_path = Path(out_files.get("lat_effective_image", lat_image_path))
        if not eff_ap_path.exists():
            eff_ap_path = ap_image_path
        if not eff_lat_path.exists():
            eff_lat_path = lat_image_path

        # 2. Segment silhouettes (reuse Step 1 aligned masks when available for rotated scans)
        ap_mask_override = out_files.get("ap_aligned_mask")
        lat_mask_override = out_files.get("lat_aligned_mask")
        if ap_mask_override and Path(ap_mask_override).exists():
            ap_mask = cv2.imread(str(ap_mask_override), cv2.IMREAD_GRAYSCALE)
        else:
            ap_mask = self.segment_hand(eff_ap_path, "AP")

        if lat_mask_override and Path(lat_mask_override).exists():
            lat_mask = cv2.imread(str(lat_mask_override), cv2.IMREAD_GRAYSCALE)
        else:
            lat_mask = self.segment_hand(eff_lat_path, "Lateral")

        # Save masks
        ap_mask_path = output_dir / "step2_ap_mask.png"
        lat_mask_path = output_dir / "step2_lat_mask.png"
        cv2.imwrite(str(ap_mask_path), ap_mask)
        cv2.imwrite(str(lat_mask_path), lat_mask)

        # 3. Extract smooth contour polygons
        ap_contour = self.extract_smooth_contour(ap_mask)
        lat_contour = self.extract_smooth_contour(lat_mask)

        # 4. Compute metric slices, landmarks, handedness, thumb posture, and knuckle palm width
        handedness = self.detect_handedness(ap_mask)
        thumb_posture = self.detect_thumb_posture(ap_mask, handedness)
        palm_width_mm = self.detect_palm_width_mm(ap_mask, ap_scale, handedness)
        slices, landmarks = self.compute_metric_slices(
            ap_mask=ap_mask,
            lat_mask=lat_mask,
            ap_scale=ap_scale,
            lat_scale=lat_scale
        )

        # 5. Overlays & plots
        ap_overlay_path = output_dir / "step2_ap_contour_overlay.png"
        lat_overlay_path = output_dir / "step2_lat_contour_overlay.png"
        profile_plot_path = output_dir / "step2_metric_profiles.png"

        self.draw_contour_overlay(eff_ap_path, ap_mask, ap_contour, "AP", ap_scale, ap_overlay_path)
        self.draw_contour_overlay(eff_lat_path, lat_mask, lat_contour, "Lateral", lat_scale, lat_overlay_path)
        self.plot_metric_profiles(slices, landmarks, profile_plot_path)

        # 6. Export metric slices manifest
        slices_manifest = {
            "step": "Step 2: 2D Silhouette & Metric Contour Extraction",
            "handedness": handedness,
            "thumb_posture": thumb_posture,
            "palm_width_mm": palm_width_mm,
            "landmarks_mm": asdict(landmarks),
            "slice_step_mm": self.slice_step_mm,
            "total_slices": len(slices),
            "slices": [asdict(s) for s in slices],
            "artifacts": {
                "ap_mask": str(ap_mask_path),
                "lat_mask": str(lat_mask_path),
                "ap_overlay": str(ap_overlay_path),
                "lat_overlay": str(lat_overlay_path),
                "profile_plot": str(profile_plot_path)
            }
        }

        manifest_path = output_dir / "step2_metric_slices.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(slices_manifest, f, indent=2)

        return {
            "status": "SUCCESS",
            "manifest_path": str(manifest_path),
            "landmarks": landmarks,
            "num_slices": len(slices),
            "artifacts": slices_manifest["artifacts"]
        }

