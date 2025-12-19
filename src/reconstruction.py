#!/usr/bin/env python

import argparse
import logging
import time
from typing import Any, Callable, Dict, Optional

import numpy as np
import open3d as o3d

from .config import FILENAMES, OUTPUT_MESH
from .postprocess import robust_height_mask

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_point_cloud(lidar_path: str) -> Optional[o3d.geometry.PointCloud]:
    """Load LiDAR LAS/LAZ and convert to an Open3D point cloud.

    Prefers `laspy` (already used elsewhere in the repo), falling back to `pylas`.
    """
    logging.info("Loading point cloud from %s", lidar_path)

    las = None
    try:
        import laspy  # type: ignore

        las = laspy.read(lidar_path)
    except Exception:
        try:
            import pylas  # type: ignore

            las = pylas.read(lidar_path)
        except Exception as e:
            logging.error("Error loading LAS/LAZ: %s", e)
            return None

    try:
        points = np.vstack((las.x, las.y, las.z)).transpose()
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        if pcd.is_empty():
            logging.error("Loaded point cloud is empty.")
            return None

        logging.info("Point cloud loaded successfully with %d points.", points.shape[0])

        # Colors: grayscale intensity if available, otherwise constant gray
        intensities = None
        try:
            intensities = getattr(las, "intensity", None)
        except Exception:
            intensities = None

        if intensities is not None:
            intensities = np.asarray(intensities)
            denom = float(np.nanmax(intensities)) if intensities.size else 0.0
            if denom > 0:
                norm = (intensities / denom).astype(np.float32)
            else:
                norm = np.zeros((points.shape[0],), dtype=np.float32)
            colors = np.stack([norm, norm, norm], axis=-1)
        else:
            colors = np.ones((points.shape[0], 3), dtype=np.float32) * 0.6

        pcd.colors = o3d.utility.Vector3dVector(colors)
        return pcd
    except Exception as e:
        logging.error("Error converting point cloud: %s", e)
        return None

def filter_point_cloud(
    pcd: o3d.geometry.PointCloud,
    voxel_size: float = 0.5,
    nb_neighbors: int = 20,
    std_ratio: float = 2.0,
) -> o3d.geometry.PointCloud:
    """Downsample the point cloud and remove outliers."""
    if not pcd.is_empty():
        z = np.asarray(pcd.points)[:, 2]
        mask = robust_height_mask(z)
        if np.any(mask):
            pts = np.asarray(pcd.points)[mask]
            cols = np.asarray(pcd.colors)
            cols = cols[mask] if cols.shape[0] == len(z) else cols
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(pts)
            if cols.shape[0] == pts.shape[0]:
                pcd.colors = o3d.utility.Vector3dVector(cols)

    logging.info("Downsampling point cloud with voxel size: %f", voxel_size)
    pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
    
    logging.info("Removing statistical outliers (nb_neighbors=%d, std_ratio=%f)", nb_neighbors, std_ratio)
    pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=nb_neighbors, std_ratio=std_ratio)
    return pcd

def reconstruct_poisson(
    pcd: o3d.geometry.PointCloud,
    depth: int = 11,
    normal_radius: float = 1.0,
    normal_max_nn: int = 30,
    density_keep_percentile: float = 10.0,
) -> o3d.geometry.TriangleMesh:
    """Perform Poisson surface reconstruction on the point cloud."""
    logging.info("Estimating normals for point cloud.")
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=float(normal_radius), max_nn=int(normal_max_nn))
    )
    
    logging.info("Performing Poisson reconstruction with depth %d", depth)
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth)
    
    # Remove low-density vertices to improve mesh quality
    densities = np.asarray(densities)
    keep = float(np.clip(density_keep_percentile, 0.0, 100.0))
    threshold = np.percentile(densities, keep)
    logging.info("Removing vertices with density below %.1fth percentile (threshold=%f)", keep, threshold)
    mesh.remove_vertices_by_mask(densities < threshold)
    
    return mesh

def reconstruct_ball_pivoting(
    pcd: o3d.geometry.PointCloud,
    normal_radius: float = 1.0,
    normal_max_nn: int = 30,
    radii_multiplier: float = 3.0,
) -> o3d.geometry.TriangleMesh:
    """Perform mesh reconstruction using the Ball Pivoting Algorithm (BPA)."""
    logging.info("Estimating normals for BPA.")
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=float(normal_radius), max_nn=int(normal_max_nn))
    )
    
    distances = pcd.compute_nearest_neighbor_distance()
    avg_dist = np.mean(distances)
    base = float(radii_multiplier) * float(avg_dist)
    radii = [base, base * 2.0]
    logging.info("Performing Ball Pivoting reconstruction with radii: %s", radii)
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
        pcd, o3d.utility.DoubleVector(radii)
    )
    return mesh

def save_mesh(mesh: o3d.geometry.TriangleMesh, output_path: str) -> None:
    try:
        o3d.io.write_triangle_mesh(output_path, mesh)
        logging.info("Mesh saved to %s", output_path)
    except Exception as e:
        logging.error("Error saving mesh to %s: %s", output_path, e)

def visualize_mesh(mesh: o3d.geometry.TriangleMesh) -> None:
    """
    Visualize the mesh in Open3D with a white background and uniform color (if desired).
    """
    # If you want to paint the entire mesh a uniform color (e.g., light gray):
    # mesh.paint_uniform_color([0.6, 0.6, 0.6])
    
    # Compute normals for shading if not already computed
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    
    # Create a custom Visualizer to set background color to white
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name='Open3D', width=1280, height=720, visible=True)
    
    opt = vis.get_render_option()
    opt.background_color = np.array([1.0, 1.0, 1.0])  # White background
    opt.show_coordinate_frame = False
    
    vis.add_geometry(mesh)
    vis.run()
    vis.destroy_window()

def run_reconstruction(
    lidar_path: str,
    output_path: str,
    method: str = "poisson",
    depth: int = 9,
    voxel_size: float = 0.5,
    nb_neighbors: int = 20,
    std_ratio: float = 2.0,
    normal_radius: Optional[float] = None,
    normal_max_nn: int = 30,
    density_keep_percentile: float = 10.0,
    bpa_radii_multiplier: float = 3.0,
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> Optional[Dict[str, Any]]:
    """Run reconstruction and save mesh.

    Returns a stats dict (or None on failure). `progress_cb`, if provided, is
    called as `progress_cb(step_name, progress_0_to_1)`.
    """
    t0 = time.time()
    if progress_cb:
        progress_cb("load", 0.05)

    pcd = load_point_cloud(lidar_path)
    if pcd is None:
        logging.error("No valid point cloud loaded. Exiting reconstruction.")
        return None

    n_points_raw = len(pcd.points)

    if progress_cb:
        progress_cb("filter", 0.20)
    pcd = filter_point_cloud(
        pcd,
        voxel_size=float(voxel_size),
        nb_neighbors=int(nb_neighbors),
        std_ratio=float(std_ratio),
    )
    n_points_filtered = len(pcd.points)

    if normal_radius is None:
        # Heuristic: tie normal search radius to voxel size.
        normal_radius = max(float(voxel_size) * 2.0, 1.0)

    if progress_cb:
        progress_cb("reconstruct", 0.55)
    method = (method or "poisson").lower()
    if method == "poisson":
        mesh = reconstruct_poisson(
            pcd,
            depth=int(depth),
            normal_radius=float(normal_radius),
            normal_max_nn=int(normal_max_nn),
            density_keep_percentile=float(density_keep_percentile),
        )
    elif method in {"bpa", "ball_pivoting", "ball-pivoting"}:
        mesh = reconstruct_ball_pivoting(
            pcd,
            normal_radius=float(normal_radius),
            normal_max_nn=int(normal_max_nn),
            radii_multiplier=float(bpa_radii_multiplier),
        )
        method = "bpa"
    else:
        logging.error("Unknown reconstruction method: %s", method)
        return None

    if progress_cb:
        progress_cb("save", 0.90)
    save_mesh(mesh, output_path)

    n_triangles = len(mesh.triangles) if mesh is not None else 0
    duration_s = time.time() - t0
    stats: Dict[str, Any] = {
        "method": method,
        "output_path": output_path,
        "n_points_raw": int(n_points_raw),
        "n_points_filtered": int(n_points_filtered),
        "n_triangles": int(n_triangles),
        "duration_s": float(duration_s),
        "params": {
            "depth": int(depth),
            "voxel_size": float(voxel_size),
            "nb_neighbors": int(nb_neighbors),
            "std_ratio": float(std_ratio),
            "normal_radius": float(normal_radius),
            "normal_max_nn": int(normal_max_nn),
            "density_keep_percentile": float(density_keep_percentile),
            "bpa_radii_multiplier": float(bpa_radii_multiplier),
        },
    }

    if progress_cb:
        progress_cb("done", 1.0)
    return stats

def main():
    parser = argparse.ArgumentParser(description="LiDAR 3D Reconstruction Pipeline with colored visualization.")
    parser.add_argument('--input', type=str, default=FILENAMES["lidar"],
                        help="Path to the input LiDAR LAS file.")
    parser.add_argument('--output', type=str, default=OUTPUT_MESH,
                        help="Path to save the output 3D mesh.")
    parser.add_argument('--method', type=str, choices=["poisson", "bpa"], default="poisson",
                        help="Reconstruction method to use: 'poisson' or 'bpa'.")
    parser.add_argument('--depth', type=int, default=9,
                        help="Depth parameter for Poisson reconstruction (controls mesh resolution).")
    parser.add_argument('--voxel_size', type=float, default=0.1,
                        help="Voxel size for downsampling the point cloud.")
    parser.add_argument('--nb_neighbors', type=int, default=20,
                        help="Number of neighbors for statistical outlier removal.")
    parser.add_argument('--std_ratio', type=float, default=2.0,
                        help="Standard deviation ratio for outlier removal.")
    args = parser.parse_args()
    
    run_reconstruction(
        lidar_path=args.input,
        output_path=args.output,
        method=args.method,
        depth=args.depth,
        voxel_size=args.voxel_size,
        nb_neighbors=args.nb_neighbors,
        std_ratio=args.std_ratio
    )

if __name__ == "__main__":
    main()
