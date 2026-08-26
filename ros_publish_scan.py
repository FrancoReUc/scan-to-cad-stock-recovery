#!/usr/bin/env python3
"""Publish Isaac scan point cloud to ROS2 for RViz — cloud only, sparse viz."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header

ROOT = Path("/home/highendpc/Franco/3dscanner/poc_stock_recovery/out/isaac_scan")
PLY = ROOT / "worn_isaac_scan.ply"


def load_ply(path: Path) -> np.ndarray:
    pts = []
    with path.open() as f:
        header = True
        for line in f:
            if header:
                if line.strip() == "end_header":
                    header = False
                continue
            parts = line.split()
            if len(parts) >= 3:
                pts.append([float(parts[0]), float(parts[1]), float(parts[2])])
    return np.asarray(pts, dtype=np.float32)


def subsample_for_viz(pts: np.ndarray, stride: int, max_pts: int, seed: int = 0) -> np.ndarray:
    """Thin cloud so RViz shows gaps — full PLY stays on disk for alignment."""
    if stride > 1:
        pts = pts[::stride]
    if len(pts) > max_pts:
        rng = np.random.default_rng(seed)
        pts = pts[rng.choice(len(pts), max_pts, replace=False)]
    return pts


def cloud_msg(pts: np.ndarray, frame_id: str = "map") -> PointCloud2:
    pts_m = np.asarray(pts, dtype=np.float32) * np.float32(0.001)
    msg = PointCloud2()
    msg.header = Header(frame_id=frame_id)
    msg.height = 1
    msg.width = len(pts_m)
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = msg.point_step * msg.width
    msg.is_dense = True
    msg.data = pts_m.reshape(-1).astype("<f4", copy=False).tobytes()
    return msg


class ScanPublisher(Node):
    def __init__(self, stride: int, max_pts: int):
        super().__init__("isaac_scan_publisher")
        self.pub_cloud = self.create_publisher(PointCloud2, "/isaac_scan/points", 1)
        full = load_ply(PLY)
        viz = subsample_for_viz(full, stride=stride, max_pts=max_pts)
        self._cloud = cloud_msg(viz)
        self.get_logger().info(
            f"RViz viz: {len(viz)} pts (from {len(full)} in PLY, stride={stride}) — solo nube, no mesh"
        )
        self.timer = self.create_timer(0.5, self.tick)

    def tick(self):
        self._cloud.header.stamp = self.get_clock().now().to_msg()
        self.pub_cloud.publish(self._cloud)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=3, help="Keep every Nth point for RViz")
    ap.add_argument("--max-pts", type=int, default=45000, help="Cap viz points so gaps stay visible")
    args, _ = ap.parse_known_args()

    rclpy.init()
    node = ScanPublisher(stride=args.stride, max_pts=args.max_pts)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
