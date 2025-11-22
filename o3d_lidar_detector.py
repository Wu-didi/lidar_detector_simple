#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
o3d_lidar_detector.py
更稳健的 Open3D 点云目标检测（无 ROS）：
- 体素降采样
- ROI 裁剪（前向/侧向/高度）
- 去地面（RANSAC 平面 + 法向约束，失败回退高度阈值）
- 离群点去除（半径滤波）
- 自适应欧式聚类（DBSCAN eps 随距离线性放大）
- OBB + 朝向(yaw)估计
- 可视化（保留全点/仅前景; 逐帧/自动播放）
- 导出 CSV/JSON/前景点云

依赖：open3d>=0.17, numpy, tqdm(可选)
"""

import os
import sys
import time
import glob
import json
import math
import argparse
from typing import List, Tuple, Dict

import numpy as np
import open3d as o3d

try:
    from tqdm import tqdm
    HAS_TQDM = True
except Exception:
    HAS_TQDM = False


# =============================== I/O ===============================

def load_point_cloud(path: str) -> o3d.geometry.PointCloud:
    ext = os.path.splitext(path)[1].lower()
    if ext in [".pcd", ".ply", ".xyz", ".xyzn", ".xyzrgb", ".pts"]:
        pc = o3d.io.read_point_cloud(path)
        if pc.is_empty():
            raise RuntimeError(f"空点云: {path}")
        return pc
    elif ext == ".bin":  # KITTI velodyne: float32, [x,y,z,intensity]...
        arr = np.fromfile(path, dtype=np.float32)
        if arr.size % 4 == 0:
            arr = arr.reshape(-1, 4)
        else:
            # 退而求其次：只取前三列
            arr = arr.reshape(-1, max(3, arr.size // (arr.size // 3)))
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(arr[:, :3])
        # 如果有强度，可用作颜色
        if arr.shape[1] >= 4:
            inten = arr[:, 3]
            inten = (inten - inten.min()) / (inten.ptp() + 1e-9)
            colors = np.stack([inten, inten, inten], axis=1)
            pc.colors = o3d.utility.Vector3dVector(colors)
        return pc
    elif ext == ".npy":
        arr = np.load(path)
        if arr.ndim != 2 or arr.shape[1] < 3:
            raise RuntimeError(f"npy 格式需 (N,>=3): {path}")
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(arr[:, :3])
        return pc
    else:
        raise RuntimeError(f"不支持格式: {ext}")


def list_point_cloud_files(input_path: str) -> List[str]:
    if os.path.isdir(input_path):
        exts = [".pcd", ".ply", ".xyz", ".xyzn", ".xyzrgb", ".pts", ".bin", ".npy"]
        files = sum([glob.glob(os.path.join(input_path, f"*{e}")) for e in exts], [])
        files.sort()
        return files
    elif os.path.isfile(input_path):
        return [input_path]
    else:
        raise FileNotFoundError(f"输入不存在: {input_path}")


# =============================== 算法模块 ===============================

def crop_roi(pc: o3d.geometry.PointCloud,
             x_forward:(float, float),
             y_side:(float, float),
             z_height:(float, float)) -> o3d.geometry.PointCloud:
    """轴向包围盒裁剪，丢弃离得太远/太高/太低/太侧的噪声。"""
    if pc.is_empty():
        return pc
    pts = np.asarray(pc.points)
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    m = (x >= x_forward[0]) & (x <= x_forward[1]) & \
        (y >= y_side[0]) & (y <= y_side[1]) & \
        (z >= z_height[0]) & (z <= z_height[1])
    idx = np.where(m)[0]
    return pc.select_by_index(idx)


def remove_ground_plane(pc: o3d.geometry.PointCloud,
                        ransac_dist: float = 0.15,
                        angle_deg_thresh: float = 12.0,
                        max_iter: int = 150,
                        fallback_height: float = -1.6) -> o3d.geometry.PointCloud:
    """
    RANSAC 平面 + 法向约束去地面；失败回退到高度阈值。
    - angle_deg_thresh：平面法向与世界 z 轴夹角容忍（水平面 ~ z 轴对齐）
    """
    if pc.is_empty():
        return pc

    # RANSAC
    plane_model, inliers = pc.segment_plane(distance_threshold=ransac_dist,
                                            ransac_n=3, num_iterations=max_iter)
    a, b, c, d = plane_model
    normal = np.array([a, b, c], dtype=float)
    normal /= (np.linalg.norm(normal) + 1e-12)
    # 与 z 轴夹角
    angle = np.arccos(np.clip(abs(normal[2]), 0, 1.0)) * 180.0 / math.pi

    if angle <= angle_deg_thresh and len(inliers) > 0.05 * len(pc.points):
        # 内点视为地面，取反
        return pc.select_by_index(inliers, invert=True)
    else:
        # 回退：高度阈值
        pts = np.asarray(pc.points)
        keep = np.where(pts[:, 2] > fallback_height)[0]
        return pc.select_by_index(keep)


def radius_outlier_removal(pc: o3d.geometry.PointCloud,
                           nb_points: int = 8,
                           radius: float = 0.4) -> o3d.geometry.PointCloud:
    """半径离群点滤除：每点邻居数量不足则剔除。"""
    if pc.is_empty():
        return pc
    kept_idx = pc.remove_radius_outlier(nb_points=nb_points, radius=radius)[1]
    return pc.select_by_index(kept_idx)


def adaptive_dbscan_indices(pc: o3d.geometry.PointCloud,
                            base_eps: float = 0.35,
                            far_eps: float = 0.8,
                            far_dist: float = 40.0,
                            min_points: int = 15) -> List[np.ndarray]:
    """
    自适应 DBSCAN：近处用小 eps，远处用大 eps。
    实现方法：按距离分桶，每桶用不同 eps 做 DBSCAN，再合并簇索引。
    """
    if pc.is_empty():
        return []

    pts = np.asarray(pc.points)
    d = np.linalg.norm(pts[:, :2], axis=1)

    # 分三段：近(0~15m)、中(15~far_dist)、远(far_dist+)
    bins = [
        (0.0, 15.0),
        (15.0, far_dist),
        (far_dist, 1e6),
    ]
    epses = [
        base_eps,                                   # 近
        (base_eps + far_eps) * 0.5,                 # 中
        far_eps                                     # 远
    ]

    labels_global = -np.ones(len(pts), dtype=int)
    next_label = 0
    clusters = []

    for (l, r), eps in zip(bins, epses):
        sel = np.where((d >= l) & (d < r))[0]
        if sel.size == 0:
            continue
        sub = pc.select_by_index(sel)
        sub_labels = np.array(
            sub.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False)
        )
        if sub_labels.size == 0 or sub_labels.max() < 0:
            continue
        for k in range(sub_labels.max() + 1):
            idx_sub = sel[np.where(sub_labels == k)[0]]
            if idx_sub.size == 0:
                continue
            clusters.append(idx_sub)
            labels_global[idx_sub] = next_label
            next_label += 1

    return clusters


def compute_obb_and_yaw(cluster: o3d.geometry.PointCloud) -> Tuple[o3d.geometry.OrientedBoundingBox, float]:
    """
    OBB + 航向角 yaw（绕 z 轴，范围 [-pi, pi)；x 轴朝前，y 左）。
    """
    obb = cluster.get_oriented_bounding_box()
    R = np.asarray(obb.R)
    yaw = math.atan2(R[1, 0], R[0, 0])
    return obb, float(yaw)


# =============================== 主处理器 ===============================

class Detector:
    def __init__(self, args: argparse.Namespace):
        self.a = args

        # 可视化器
        self.vis = None
        self._running = True
        self._advance = False
        self._auto = (args.viewer == "auto")
        self._paused = (args.viewer == "step")

        if args.visualize:
            self.vis = o3d.visualization.VisualizerWithKeyCallback()
            self.vis.create_window("Open3D LiDAR Detector", 1280, 720)
            self.vis.register_key_callback(ord('N'), self._cb_next)
            self.vis.register_key_callback(ord('A'), self._cb_auto)
            self.vis.register_key_callback(ord('P'), self._cb_pause)
            self.vis.register_key_callback(ord('Q'), self._cb_quit)
            self.vis.register_key_callback(256,     self._cb_quit)  # ESC

    # ---- 键盘回调 ----
    def _cb_next(self, vis):
        self._advance = True;  return False
    def _cb_auto(self, vis):
        self._auto = not self._auto
        if self._auto: self._paused = False
        print(f"[Viewer] 自动播放: {self._auto}"); return False
    def _cb_pause(self, vis):
        self._paused = not self._paused
        print(f"[Viewer] 暂停: {self._paused}"); return False
    def _cb_quit(self, vis):
        self._running = False; return False

    # ---- 单帧处理 ----
    def process_one(self, pc: o3d.geometry.PointCloud):
        a = self.a
        # 1) ROI 裁剪（避免后续误检/加速）
        pc = crop_roi(pc,
                      x_forward=(a.xmin, a.xmax),
                      y_side=(a.ymin, a.ymax),
                      z_height=(a.zmin, a.zmax))

        # 2) 体素降采样
        if a.voxel > 1e-6:
            pc = pc.voxel_down_sample(a.voxel)

        # 3) 去地面（RANSAC + 回退）
        pc_fg = remove_ground_plane(pc,
                                    ransac_dist=a.ransac_dist,
                                    angle_deg_thresh=a.ground_angle_deg,
                                    max_iter=a.ransac_iter,
                                    fallback_height=a.ground_fallback_z)

        # 4) 离群点去除
        if a.ro_nb > 0:
            pc_fg = radius_outlier_removal(pc_fg, nb_points=a.ro_nb, radius=a.ro_radius)

        if pc_fg.is_empty():
            return o3d.geometry.PointCloud(), [], [], pc if a.keep_unselected else pc_fg

        # 5) 自适应聚类
        clusters_idx = adaptive_dbscan_indices(pc_fg,
                                               base_eps=a.base_eps,
                                               far_eps=a.far_eps,
                                               far_dist=a.far_dist,
                                               min_points=a.min_pts)

        boxes, infos, merged = [], [], []
        for cid, idx in enumerate(clusters_idx):
            if idx.size < a.min_pts:
                continue
            sub = pc_fg.select_by_index(idx)

            # (可选) 按尺寸过滤（以 OBB 尺寸为准）
            obb, yaw = compute_obb_and_yaw(sub)
            sx, sy, sz = obb.extent  # 长宽高（OBB 本地轴）
            # 过滤极小/极大
            if not (a.min_size_x <= sx <= a.max_size_x and
                    a.min_size_y <= sy <= a.max_size_y and
                    a.min_size_z <= sz <= a.max_size_z):
                continue

            # 与原点距离过滤（避免远处噪声）
            center = np.asarray(obb.center)
            dist = np.linalg.norm(center[:2])
            if not (a.min_dist <= dist <= a.max_dist):
                continue

            obb.color = (1.0, 0.0, 0.0)
            boxes.append(obb)
            infos.append({
                "id": len(infos),
                "center": center.tolist(),
                "size": [float(sx), float(sy), float(sz)],
                "yaw": float(yaw)
            })
            merged.append(sub)

        # 合并前景
        if merged:
            fg_all = merged[0]
            for m in merged[1:]:
                fg_all += m
        else:
            fg_all = o3d.geometry.PointCloud()

        # 可视化用点云
        vis_cloud = pc if a.keep_unselected else fg_all
        return fg_all, boxes, infos, vis_cloud

    # ---- 可视化一帧并等待 ----
    def _show_and_wait(self, cloud: o3d.geometry.PointCloud, boxes: List[o3d.geometry.OrientedBoundingBox]):
        if self.vis is None:
            o3d.visualization.draw_geometries([cloud] + boxes)
            return
        self.vis.clear_geometries()
        self.vis.add_geometry(cloud)
        for b in boxes: self.vis.add_geometry(b)

        self._advance = False
        t0 = time.time()
        while self._running:
            self.vis.poll_events(); self.vis.update_renderer()
            if not self._auto:
                if self._advance: break
            else:
                if self._paused:
                    time.sleep(0.01); continue
                if self.a.delay_ms <= 0: break
                if (time.time() - t0) * 1000.0 >= self.a.delay_ms: break
            time.sleep(0.01)

    # ---- 主循环 ----
    def run(self, files: List[str]):
        results: Dict[str, List[Dict]] = {}
        it = tqdm(files, desc="Processing") if HAS_TQDM else files
        if self.vis is not None:
            print("[Viewer] N=下一帧  A=自动播放  P=暂停/继续  Q/ESC=退出")
            print(f"[Viewer] keep_unselected={self.a.keep_unselected}")

        for i, path in enumerate(it):
            if self.vis is not None and not self._running:
                break

            name = os.path.basename(path)
            try:
                pc = load_point_cloud(path)
            except Exception as e:
                print(f"[WARN] 读取失败: {path} | {e}")
                continue

            t0 = time.time()
            fg_all, boxes, infos, vis_cloud = self.process_one(pc)
            dt = (time.time() - t0) * 1000.0

            # 终端输出
            det_str = ";".join([
                f"{info['center'][0]-self.a.x_offset:.3f},{info['center'][1]:.3f},{info['center'][2]:.3f},"
                f"{info['size'][0]:.3f},{info['size'][1]:.3f},{info['size'][2]:.3f},{info['yaw']:.3f}"
                for info in infos
            ])
            print(f"[{i:05d}] {name} | {len(infos)} objs | {dt:.1f} ms | {det_str}")

            # 累计结果
            results[name] = [{
                "id": int(info["id"]),
                "center": [float(c) for c in info["center"]],
                "size": [float(s) for s in info["size"]],
                "yaw": float(info["yaw"])
            } for info in infos]

            # 保存前景点云
            if self.a.save_fg and self.a.out_cloud_dir:
                os.makedirs(self.a.out_cloud_dir, exist_ok=True)
                out_pcd = os.path.join(self.a.out_cloud_dir, f"{os.path.splitext(name)[0]}_fg.pcd")
                if not fg_all.is_empty():
                    o3d.io.write_point_cloud(out_pcd, fg_all)

            # 可视化
            if self.vis is not None:
                self._show_and_wait(vis_cloud, boxes)

        # 导出
        if self.a.save_json:
            d = os.path.dirname(self.a.save_json)
            os.makedirs(d, exist_ok=True) if d else None
            with open(self.a.save_json, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"[OK] JSON: {self.a.save_json}")

        if self.a.save_csv:
            d = os.path.dirname(self.a.save_csv)
            os.makedirs(d, exist_ok=True) if d else None
            import csv
            with open(self.a.save_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["frame", "id", "x", "y", "z", "sx", "sy", "sz", "yaw"])
                for frame, items in results.items():
                    for it in items:
                        x, y, z = it["center"]
                        sx, sy, sz = it["size"]
                        w.writerow([frame, it["id"],
                                    f"{x - self.a.x_offset:.6f}",
                                    f"{y:.6f}", f"{z:.6f}",
                                    f"{sx:.6f}", f"{sy:.6f}", f"{sz:.6f}",
                                    f"{it['yaw']:.6f}"])
            print(f"[OK] CSV: {self.a.save_csv}")

        if self.vis is not None and not self.a.keep_window:
            self.vis.destroy_window()


# =============================== CLI ===============================

def build_args():
    p = argparse.ArgumentParser("Open3D LiDAR Detector (robust)")
    p.add_argument("--input", required=False, default=r"D:\temp\0723-WhiteCar\yuyuyu\lidar_ws\src\lidar_processor\lidar_processor\1724726935637000000.pcd",
                   help="输入文件或目录（支持 .pcd/.ply/.npy/.bin 等）")

    # ROI（强烈建议使用这些默认值）
    p.add_argument("--xmin", type=float, default=0.0, help="前向最小 x（米）")
    p.add_argument("--xmax", type=float, default=60.0, help="前向最大 x（米）")
    p.add_argument("--ymin", type=float, default=-12.0, help="侧向最小 y（米，左为+）")
    p.add_argument("--ymax", type=float, default=12.0, help="侧向最大 y（米）")
    p.add_argument("--zmin", type=float, default=-2.0, help="最低 z（米）")
    p.add_argument("--zmax", type=float, default=4.0, help="最高 z（米）")

    # 预处理
    p.add_argument("--voxel", type=float, default=0.08, help="体素降采样（米）")
    p.add_argument("--ro_nb", type=int, default=8, help="离群点最少邻居数（Radius Outlier）")
    p.add_argument("--ro_radius", type=float, default=0.45, help="离群点半径（米）")

    # 去地面
    p.add_argument("--ransac_dist", type=float, default=0.15, help="RANSAC 内点阈值（米）")
    p.add_argument("--ground_angle_deg", type=float, default=12.0, help="平面法向与 z 轴夹角容忍（度）")
    p.add_argument("--ransac_iter", type=int, default=150, help="RANSAC 迭代次数")
    p.add_argument("--ground_fallback_z", type=float, default=-1.6, help="RANSAC 失败时的高度回退阈值（米）")

    # 聚类（自适应）
    p.add_argument("--base_eps", type=float, default=0.35, help="近距离 eps（米）")
    p.add_argument("--far_eps", type=float, default=0.8, help="远距离 eps（米）")
    p.add_argument("--far_dist", type=float, default=40.0, help="远距离分界（米）")
    p.add_argument("--min_pts", type=int, default=15, help="最小簇点数")

    # 尺寸/距离约束（用于过滤假阳性）
    p.add_argument("--min_size_x", type=float, default=0.3)
    p.add_argument("--max_size_x", type=float, default=6.0)
    p.add_argument("--min_size_y", type=float, default=0.2)
    p.add_argument("--max_size_y", type=float, default=3.0)
    p.add_argument("--min_size_z", type=float, default=0.2)
    p.add_argument("--max_size_z", type=float, default=3.0)
    p.add_argument("--min_dist", type=float, default=1.0)
    p.add_argument("--max_dist", type=float, default=60.0)

    # 可视化与导出
    p.add_argument("--visualize", default=True, help="打开窗口可视化")
    p.add_argument("--viewer", choices=["step", "auto"], default="step")
    p.add_argument("--delay_ms", type=int, default=400)
    p.add_argument("--keep_unselected", default=True,
                   help="保留全点（只画框），默认仅显示前景")
    p.add_argument("--keep_window", action="store_true", help="处理完保持窗口不关闭")
    p.add_argument("--x_offset", type=float, default=0.0, help="输出时 x 减去该偏移（与旧系统对齐）")

    p.add_argument("--save_fg", action="store_true", help="保存前景点云（聚类合并后）")
    p.add_argument("--out_cloud_dir", type=str, default="out_clouds")
    p.add_argument("--save_json", type=str, default="", help="检测结果保存 JSON 路径")
    p.add_argument("--save_csv", type=str, default="", help="检测结果保存 CSV 路径")
    return p.parse_args()


def main():
    args = build_args()
    files = list_point_cloud_files(args.input)
    if not files:
        print("[ERR] 未找到点云文件")
        sys.exit(1)

    det = Detector(args)
    det.run(files)


if __name__ == "__main__":
    main()
