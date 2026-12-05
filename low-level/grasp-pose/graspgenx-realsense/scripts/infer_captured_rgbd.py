#!/usr/bin/env python3
"""Saved RGB-D -> GraspGen-X diffusion.
Output is T_camera_grasp_base, NOT PiPER TCP.
No robot motion.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "local_client"))

from pointcloud import FilterConfig, segment, downsample
from grasp_client import GraspClient, load_sweep_params


def main():
    folder = Path(sys.argv[1])

    info = json.loads(
        (folder / "camera_info.json").read_text()
    )
    roi_data = json.loads(
        (folder / "roi.json").read_text()
    )

    color = cv2.imread(
        str(folder / "color.png"),
        cv2.IMREAD_COLOR,
    )
    depth = cv2.imread(
        str(folder / "depth.png"),
        cv2.IMREAD_UNCHANGED,
    )

    if color is None or depth is None:
        raise RuntimeError("RGB-D 파일 로딩 실패")

    if depth.dtype != np.uint16:
        raise RuntimeError("Depth는 uint16이어야 합니다.")

    if color.shape[:2] != depth.shape:
        raise RuntimeError("RGB/Depth 해상도 불일치")

    if info["depth_aligned_to"] != "color":
        raise RuntimeError("Color-aligned Depth가 아닙니다.")

    if info["frame_id"] != "wrist_d435i_color_optical_frame":
        raise RuntimeError("Camera Frame 불일치")

    depth_m = depth.astype(np.float32) * float(
        info["depth_scale_m_per_unit"]
    )

    K = np.asarray(
        info["camera_matrix"], dtype=np.float64
    )

    coeffs = np.asarray(
        info["distortion_coefficients"],
        dtype=np.float64,
    )

    model = str(
        info.get("distortion_model", "")
    ).lower()

    roi = (
        int(roi_data["x"]),
        int(roi_data["y"]),
        int(roi_data["width"]),
        int(roi_data["height"]),
    )

    cfg = FilterConfig(
        near_m=0.1,
        far_m=2.0,
        foreground_band_m=0.08,
        voxel_m=0.003,
        max_points=12000,
    )

    mask = segment(depth_m, roi, cfg)

    v, u = np.where(mask)
    z = depth_m[v, u]

    if len(z) < 100:
        raise RuntimeError("ROI에 유효 Depth가 부족합니다.")

    # 왜곡 없는 pinhole 모델 또는 OpenCV Brown-Conrady 보정
    if np.any(np.abs(coeffs) > 1e-12):
        if "inverse_brown_conrady" in model:
            raise RuntimeError(
                "Inverse Brown-Conrady 모델은 "
                "RealSense SDK deprojection이 필요합니다."
            )

        if "brown_conrady" not in model:
            raise RuntimeError(
                f"지원하지 않는 왜곡 모델: {model}"
            )

        pixels = np.column_stack((u, v)).astype(
            np.float64
        )

        xy = cv2.undistortPoints(
            pixels.reshape(-1, 1, 2),
            K,
            coeffs,
        ).reshape(-1, 2)

        x = xy[:, 0] * z
        y = xy[:, 1] * z

    else:
        x = (u - K[0, 2]) * z / K[0, 0]
        y = (v - K[1, 2]) * z / K[1, 1]

    points = np.column_stack((x, y, z)).astype(
        np.float32
    )

    # 기존 코드의 downsample() 재사용
    colors = color[v, u, ::-1].copy()

    points, colors = downsample(
        points,
        colors,
        voxel_m=cfg.voxel_m,
        max_points=cfg.max_points,
    )

    if len(points) < 100:
        raise RuntimeError(
            f"다운샘플링 후 포인트 부족: {len(points)}"
        )

    print("=== INPUT ===", flush=True)
    print("ROI:", roi, flush=True)
    print("Points:", len(points), flush=True)
    print(
        "Depth range:",
        float(points[:, 2].min()),
        float(points[:, 2].max()),
        flush=True,
    )

    np.savez_compressed(
        folder / "grasp_input_cloud.npz",
        points=points,
        colors=colors,
    )

    cv2.imwrite(
        str(folder / "grasp_mask.png"),
        mask.astype(np.uint8) * 255,
    )

    client = GraspClient(
        host="127.0.0.1",
        port=5556,
        timeout_ms=120000,
    )

    try:
        print("\n=== SERVER HEALTH ===", flush=True)
        print(client.health(), flush=True)

        print("\n=== DIFFUSION INFERENCE ===", flush=True)

        result = client.infer(
            points,
            gripper_name="franka_umi",
            num_grasps=200,
            topk_num_grasps=100,
            grasp_threshold=-1,
            api="params",
            planner="diffusion",
            sweep_params=load_sweep_params(),
        )
    finally:
        client.close()

    grasps = result["grasps"]
    scores = result["confidences"]

    if len(grasps) == 0:
        raise RuntimeError("Grasp 후보 없음")

    # GraspClient가 confidence 내림차순 정렬
    output = {
        "source": "GraspGen-X diffusion",
        "pose_convention": "T_camera_grasp_base",
        "camera_frame": info["frame_id"],
        "gripper_frame": "franka_umi_gripper_base",
        "units": "meter",
        "ranking": "confidence",
        "roi": roi_data,
        "candidates": [
            {
                "rank": i + 1,
                "confidence": float(scores[i]),
                "T_camera_grasp_base": grasps[i].tolist(),
            }
            for i in range(len(grasps))
        ],
    }

    path = folder / "grasp_result.json"
    path.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )

    print("\n=== RESULT ===")
    print("Grasp candidates:", len(grasps))
    print("Top-1 confidence:", float(scores[0]))
    print("\nT_camera_grasp_base:")
    print(grasps[0])
    print("\nSaved:", path)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(
            "Usage: infer_captured_rgbd.py DATA_DIRECTORY"
        )
    main()
