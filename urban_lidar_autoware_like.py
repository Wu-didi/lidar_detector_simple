#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
urban_lidar_autoware_like.py

城区智驾场景点云检测（无 ROS）
- 预处理：ROI裁剪 + 体素降采样 + 半径离群点去除
- 去地面：射线/扇区 Ray-Ground Filter（与 Autoware 方法一致的思路）
- 聚  类：距离自适应 DBSCAN（近小远大）
- 拟  合：PCA OBB（yaw 为 XY 平面朝向）
- 筛  选：距离/尺寸约束 + 简易类别启发式（vehicle / pedestrian / cyclist）
- 可视化：保留全点可选；逐帧/自动播放；彩色 OBB
- 导  出：CSV/JSON/前景点云（聚类合并）

依赖：open3d>=0.17, numpy, tqdm(可选)
"""

import os, sys, glob, time, math, json, argparse
from typing import List, Tuple, Dict
import numpy as np
import open3d as o3d

try:
    from tqdm import tqdm
    TQDM = True
except Exception:
    TQDM = False


# ============================== I/O ==============================

def load_point_cloud(path: str) -> o3d.geometry.PointCloud:
    ext = os.path.splitext(path)[1].lower()
    if ext in [".pcd", ".ply", ".xyz", ".xyzn", ".xyzrgb", ".pts"]:
        pc = o3d.io.read_point_cloud(path)
        if pc.is_empty():
            raise RuntimeError(f"空点云: {path}")
        return pc
    elif ext == ".bin":  # KITTI: float32, [x,y,z,intensity]
        arr = np.fromfile(path, dtype=np.float32)
        if arr.size % 4 == 0:
            arr = arr.reshape(-1, 4)
        else:
            arr = arr.reshape(-1, 3)
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(arr[:, :3])
        if arr.shape[1] >= 4:
            inten = arr[:, 3]
            inten = (inten - inten.min()) / (inten.ptp() + 1e-9)
            pc.colors = o3d.utility.Vector3dVector(np.stack([inten]*3, 1))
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


# ============================ 工具函数 ============================

def crop_roi(pc: o3d.geometry.PointCloud,
             x_lim: Tuple[float, float],
             y_lim: Tuple[float, float],
             z_lim: Tuple[float, float]) -> o3d.geometry.PointCloud:
    if pc.is_empty(): return pc
    pts = np.asarray(pc.points)
    x, y, z = pts[:,0], pts[:,1], pts[:,2]
    m = (x >= x_lim[0]) & (x <= x_lim[1]) & \
        (y >= y_lim[0]) & (y <= y_lim[1]) & \
        (z >= z_lim[0]) & (z <= z_lim[1])
    idx = np.where(m)[0]
    return pc.select_by_index(idx)


def radius_outlier(pc: o3d.geometry.PointCloud, nb_points=8, radius=0.45):
    if pc.is_empty(): return pc
    idx = pc.remove_radius_outlier(nb_points=nb_points, radius=radius)[1]
    return pc.select_by_index(idx)


def atan2_yaw_from_R(Rm: np.ndarray) -> float:
    return float(math.atan2(Rm[1,0], Rm[0,0]))


def reorder_lw(sx, sy):
    # 使 length >= width（便于筛选）
    if sx >= sy:
        return sx, sy
    else:
        return sy, sx


# ======================== Ray-Ground Filter =======================

def ray_ground_filter(pc: o3d.geometry.PointCloud,
                      n_sectors: int = 180,
                      min_range: float = 1.5,
                      max_range: float = 80.0,
                      max_slope_deg: float = 18.0,
                      seed_dist: float = 3.0,
                      height_thresh: float = 0.2,
                      seed_percentile: float = 10.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    与 Autoware 思路一致的射线/扇区地面滤除：
    - 将点按方位角划分为扇区，按距离升序遍历
    - 就近若干米（seed_dist）取低分位数作为初始地面高度
    - 若当前点 z <= ground_z + tan(max_slope)*Δr + height_thresh -> 地面；否则非地面
    返回：ground_mask, nonground_mask（bool）
    """
    if pc.is_empty():
        n = 0
        return np.zeros((n,), dtype=bool), np.zeros((n,), dtype=bool)

    pts = np.asarray(pc.points)
    x, y, z = pts[:,0], pts[:,1], pts[:,2]
    r = np.sqrt(x*x + y*y)
    theta = np.arctan2(y, x)
    # [0, n_sectors-1]
    sector = ((theta + np.pi) / (2*np.pi) * n_sectors).astype(int)
    sector = np.clip(sector, 0, n_sectors-1)

    # 仅用合理距离内点
    valid = (r >= min_range) & (r <= max_range)
    ground = np.zeros(len(pts), dtype=bool)
    non_ground = np.zeros(len(pts), dtype=bool)
    slope_tan = math.tan(math.radians(max_slope_deg))

    for s in range(n_sectors):
        idx = np.where(valid & (sector == s))[0]
        if idx.size == 0:
            continue
        # 按距离排序
        si = idx[np.argsort(r[idx])]
        rs = r[si]; zs = z[si]

        # 初始地面高度：近处若干米的低分位数
        near_mask = rs - rs[0] <= seed_dist
        if np.any(near_mask):
            seed_z = np.percentile(zs[near_mask], seed_percentile)
        else:
            # 少点时退化为最小值
            seed_z = float(np.min(zs))
        ground_z = seed_z
        prev_r = rs[0]

        for j, pj in enumerate(si):
            dr = rs[j] - prev_r
            thresh = slope_tan * dr + height_thresh
            if z[pj] <= ground_z + thresh:
                ground[pj] = True
                # 缓慢更新地面高度，抑制抖动
                ground_z = 0.9 * ground_z + 0.1 * z[pj]
                prev_r = rs[j]
            else:
                non_ground[pj] = True
                # 遇到明显凸起时，继续更新 prev_r 但不更新 ground_z
                prev_r = rs[j]

    # 没被判定的点（如很近/很远/稀疏），按 z vs seed_z 再兜底一次
    undecided = ~(ground | non_ground)
    if np.any(undecided):
        # 简单兜底：低于分位数+阈值视为地面
        g2 = z < (np.percentile(z[valid], 10.0) + height_thresh)
        ground[undecided & g2] = True
        non_ground[undecided & (~g2)] = True

    return ground, non_ground


# ======================= 自适应聚类（DBSCAN） =======================

def adaptive_dbscan(pc: o3d.geometry.PointCloud,
                    r_bins: List[Tuple[float, float]],
                    eps_list: List[float],
                    min_points: int = 12) -> List[np.ndarray]:
    """
    将点按距离分段，每段使用不同 eps 做 DBSCAN，合并簇。
    """
    if pc.is_empty(): return []
    pts = np.asarray(pc.points)
    d = np.linalg.norm(pts[:, :2], axis=1)

    clusters = []
    for (l, r), eps in zip(r_bins, eps_list):
        sel = np.where((d >= l) & (d < r))[0]
        if sel.size == 0:
            continue
        sub = pc.select_by_index(sel)
        labels = np.array(sub.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False))
        if labels.size == 0 or labels.max() < 0:
            continue
        for k in range(labels.max() + 1):
            sub_idx = sel[np.where(labels == k)[0]]
            if sub_idx.size >= min_points:
                clusters.append(sub_idx)
    return clusters


# ========================== 目标构型 & 分类 ==========================

def obb_xy_and_info(cluster: o3d.geometry.PointCloud) -> Tuple[o3d.geometry.OrientedBoundingBox, Dict]:
    obb = cluster.get_oriented_bounding_box()
    yaw = atan2_yaw_from_R(np.asarray(obb.R))
    sx, sy, sz = obb.extent
    L, W = reorder_lw(sx, sy)
    info = {
        "center": np.asarray(obb.center).tolist(),
        "size": [float(L), float(W), float(sz)],
        "yaw": float(yaw)
    }
    return obb, info


def heuristic_classify(L, W, H) -> str:
    # 极简启发式：仅用于着色与快速筛查
    # vehicle
    if (2.0 <= L <= 6.0) and (1.2 <= W <= 2.8) and (1.2 <= H <= 3.2):
        return "vehicle"
    # cyclist（含摩托/自行车+人）
    if (1.0 <= L <= 2.5) and (0.4 <= W <= 1.2) and (1.2 <= H <= 2.2):
        return "cyclist"
    # pedestrian
    if (0.2 <= L <= 1.2) and (0.2 <= W <= 1.0) and (1.2 <= H <= 2.2):
        return "pedestrian"
    return "unknown"


def color_for_class(name: str):
    mp = {
        "vehicle":   (1.0, 0.0, 0.0),   # 红
        "cyclist":   (1.0, 0.6, 0.0),   # 橙
        "pedestrian":(0.0, 0.7, 0.0),   # 绿
        "unknown":   (0.0, 0.5, 1.0)    # 蓝
    }
    return mp.get(name, (0.0, 0.5, 1.0))


# ============================== 主流程 ==============================

class UrbanDetector:
    def __init__(self, a: argparse.Namespace):
        self.a = a

        # 可视化器与状态
        self.vis = None
        self._running = True
        self._advance = False
        self._auto = (a.viewer == "auto")
        self._paused = (a.viewer == "step")

        if a.visualize:
            self.vis = o3d.visualization.VisualizerWithKeyCallback()
            self.vis.create_window("Urban LiDAR (Autoware-like)", 1280, 720)
            self.vis.register_key_callback(ord('N'), self._cb_next)
            self.vis.register_key_callback(ord('A'), self._cb_auto)
            self.vis.register_key_callback(ord('P'), self._cb_pause)
            self.vis.register_key_callback(ord('Q'), self._cb_quit)
            self.vis.register_key_callback(256,     self._cb_quit)  # ESC

    # ---- 键盘 ----
    def _cb_next(self, vis): self._advance = True; return False
    def _cb_auto(self, vis): self._auto = not self._auto; 
    def _cb_pause(self, vis): self._paused = not self._paused; return False
    def _cb_quit(self, vis): self._running = False; return False

    # ---- 单帧 ----
    def process_one(self, pc_in: o3d.geometry.PointCloud):
        a = self.a

        # 0) ROI 裁剪
        # pc = pc_in
        pc = crop_roi(pc_in, (a.xmin, a.xmax), (a.ymin, a.ymax), (a.zmin, a.zmax))

        # 1) 体素
        if a.voxel > 1e-6:
            pc = pc.voxel_down_sample(a.voxel)

        # 2) 半径离群
        if a.ro_nb > 0:
            pc = radius_outlier(pc, nb_points=a.ro_nb, radius=a.ro_radius)

        if pc.is_empty():
            return o3d.geometry.PointCloud(), [], [], pc if a.keep_unselected else pc

        # 3) Ray-Ground Filter
        gmask, nmask = ray_ground_filter(
            pc,
            n_sectors=a.sectors,
            min_range=a.min_range,
            max_range=a.max_range,
            max_slope_deg=a.max_slope_deg,
            seed_dist=a.seed_dist,
            height_thresh=a.height_thresh,
            seed_percentile=a.seed_pct
        )

        # 前景：非地面点
        fg = pc.select_by_index(np.where(nmask)[0])
        if fg.is_empty():
            vis_cloud = pc if a.keep_unselected else fg
            return fg, [], [], vis_cloud

        # 4) 距离自适应聚类
        bins = [(0, a.mid_dist), (a.mid_dist, a.far_dist), (a.far_dist, 1e6)]
        epses = [a.eps_near, a.eps_mid, a.eps_far]
        clusters_idx = adaptive_dbscan(fg, bins, epses, min_points=a.min_pts)

        boxes, infos, merged = [], [], []
        pts_fg = np.asarray(fg.points)
        d_fg = np.linalg.norm(pts_fg[:, :2], axis=1)

        for idx in clusters_idx:
            sub = fg.select_by_index(idx)
            obb, inf = obb_xy_and_info(sub)
            L, W, H = inf["size"]

            # 距离过滤
            center = np.asarray(obb.center)
            dist = float(np.linalg.norm(center[:2]))
            if not (a.min_det_dist <= dist <= a.max_det_dist):
                continue

            # 尺寸过滤（宽松，但过滤井盖/杆件）
            if not (a.min_L <= L <= a.max_L and a.min_W <= W <= a.max_W and a.min_H <= H <= a.max_H):
                continue

            # 启发式类别
            label = heuristic_classify(L, W, H)
            obb.color = color_for_class(label)
            inf.update({"id": len(infos), "label": label})
            boxes.append(obb); infos.append(inf); merged.append(sub)

        # 合并前景点
        if merged:
            fg_all = merged[0]
            for m in merged[1:]:
                fg_all += m
        else:
            fg_all = o3d.geometry.PointCloud()

        # 可视化点云
        vis_cloud = pc if a.keep_unselected else fg_all
        return fg_all, boxes, infos, vis_cloud

    # ---- 显示并等待 ----
    def _show_and_wait(self, cloud, boxes):
        if self.vis is None:
            o3d.visualization.draw_geometries([cloud] + boxes); return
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
                if self._paused: time.sleep(0.01); continue
                if self.a.delay_ms <= 0: break
                if (time.time() - t0) * 1000.0 >= self.a.delay_ms: break
            time.sleep(0.01)

    # ---- 主循环 ----
    def run(self, files: List[str]):
        out_all: Dict[str, List[Dict]] = {}
        it = tqdm(files, desc="Processing") if TQDM else files
        if self.vis is not None:
            print("[Viewer] N=下一帧  A=自动播放  P=暂停/继续  Q/ESC=退出")
            print(f"[Viewer] keep_unselected={self.a.keep_unselected}")

        for i, p in enumerate(it):
            if self.vis is not None and not self._running: break
            name = os.path.basename(p)
            try:
                pc = load_point_cloud(p)
            except Exception as e:
                print(f"[WARN] 读取失败: {p} | {e}"); continue

            t0 = time.time()
            fg_all, boxes, infos, vis_cloud = self.process_one(pc)
            dt = (time.time() - t0) * 1000.0

            det_str = ";".join([
                f"{inf['center'][0]-self.a.x_offset:.3f},{inf['center'][1]:.3f},{inf['center'][2]:.3f},"
                f"{inf['size'][0]:.3f},{inf['size'][1]:.3f},{inf['size'][2]:.3f},{inf['yaw']:.3f}"
                for inf in infos
            ])
            print(f"[{i:05d}] {name} | {len(infos)} objs | {dt:.1f} ms | {det_str}")

            out_all[name] = [{
                "id": int(inf["id"]),
                "label": inf["label"],
                "center": [float(x) for x in inf["center"]],
                "size": [float(x) for x in inf["size"]],
                "yaw": float(inf["yaw"])
            } for inf in infos]

            # 保存前景点
            if self.a.save_fg and self.a.out_cloud_dir:
                os.makedirs(self.a.out_cloud_dir, exist_ok=True)
                out_pcd = os.path.join(self.a.out_cloud_dir, f"{os.path.splitext(name)[0]}_fg.pcd")
                if not fg_all.is_empty():
                    o3d.io.write_point_cloud(out_pcd, fg_all)

            if self.vis is not None:
                self._show_and_wait(vis_cloud, boxes)

        # 导出
        if self.a.save_json:
            d = os.path.dirname(self.a.save_json); os.makedirs(d, exist_ok=True) if d else None
            with open(self.a.save_json, "w", encoding="utf-8") as f:
                json.dump(out_all, f, ensure_ascii=False, indent=2)
            print(f"[OK] JSON: {self.a.save_json}")

        if self.a.save_csv:
            d = os.path.dirname(self.a.save_csv); os.makedirs(d, exist_ok=True) if d else None
            import csv
            with open(self.a.save_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["frame","id","label","x","y","z","L","W","H","yaw"])
                for frame, items in out_all.items():
                    for it in items:
                        x,y,z = it["center"]; L,W,H = it["size"]
                        w.writerow([frame, it["id"], it["label"],
                                    f"{x-self.a.x_offset:.6f}", f"{y:.6f}", f"{z:.6f}",
                                    f"{L:.6f}", f"{W:.6f}", f"{H:.6f}", f"{it['yaw']:.6f}"])
            print(f"[OK] CSV: {self.a.save_csv}")

        if self.vis is not None and not self.a.keep_window:
            self.vis.destroy_window()


# ============================== CLI ==============================

def build_args():
    p = argparse.ArgumentParser("Urban LiDAR Detector (Autoware-like)")
    p.add_argument("--input", required=False, default=r'D:\东南\项目\彭老师自动驾驶实操课\lidar_processor\lidar_processor\data\1724726935637000000.pcd',
                   help="输入文件或目录（支持 .pcd/.ply/.npy/.bin 等）")

    # —— 城区 ROI（默认靠前向视野）——
    p.add_argument("--xmin", type=float, default=0.0)
    p.add_argument("--xmax", type=float, default=70.0)
    p.add_argument("--ymin", type=float, default=-15.0)
    p.add_argument("--ymax", type=float, default=15.0)
    p.add_argument("--zmin", type=float, default=-3.0)
    p.add_argument("--zmax", type=float, default=3.0)

    # 预处理
    p.add_argument("--voxel", type=float, default=0.08, help="体素降采样（米）")
    p.add_argument("--ro_nb", type=int, default=8, help="半径滤波最少邻居数")
    p.add_argument("--ro_radius", type=float, default=0.45, help="半径滤波半径（米）")

    # Ray-Ground（Autoware 思路）
    p.add_argument("--sectors", type=int, default=180, help="扇区数量（1~360）")
    p.add_argument("--min_range", type=float, default=1.5)
    p.add_argument("--max_range", type=float, default=80.0)
    p.add_argument("--max_slope_deg", type=float, default=18.0, help="允许的最大坡度（度）")
    p.add_argument("--seed_dist", type=float, default=3.0, help="初始地面种子距离（米）")
    p.add_argument("--height_thresh", type=float, default=0.2, help="高度冗余阈值（米）")
    p.add_argument("--seed_pct", type=float, default=10.0, help="初始种子分位数（%）")

    # 自适应聚类（近/中/远）
    p.add_argument("--mid_dist", type=float, default=25.0)
    p.add_argument("--far_dist", type=float, default=45.0)
    p.add_argument("--eps_near", type=float, default=0.35)
    p.add_argument("--eps_mid", type=float, default=0.6)
    p.add_argument("--eps_far", type=float, default=0.9)
    p.add_argument("--min_pts", type=int, default=12)

    # 尺寸/距离约束（宽松过滤）
    p.add_argument("--min_det_dist", type=float, default=1.0)
    p.add_argument("--max_det_dist", type=float, default=70.0)
    p.add_argument("--min_L", type=float, default=0.3)
    p.add_argument("--max_L", type=float, default=7.0)
    p.add_argument("--min_W", type=float, default=0.2)
    p.add_argument("--max_W", type=float, default=3.5)
    p.add_argument("--min_H", type=float, default=0.2)
    p.add_argument("--max_H", type=float, default=3.5)

    # 可视化/导出
    p.add_argument("--visualize", default=True)
    p.add_argument("--viewer", choices=["step","auto"], default="step")
    p.add_argument("--delay_ms", type=int, default=350)
    p.add_argument("--keep_unselected",default=True, help="保留全点，只在目标画框")
    p.add_argument("--keep_window", action="store_true")
    p.add_argument("--x_offset", type=float, default=0.0)

    p.add_argument("--save_fg", action="store_true")
    p.add_argument("--out_cloud_dir", type=str, default="out_clouds")
    p.add_argument("--save_json", type=str, default="")
    p.add_argument("--save_csv", type=str, default="")
    return p.parse_args()


def main():
    a = build_args()
    files = list_point_cloud_files(a.input)
    if not files:
        print("[ERR] 未找到点云文件"); sys.exit(1)
    det = UrbanDetector(a)
    det.run(files)


if __name__ == "__main__":
    main()
