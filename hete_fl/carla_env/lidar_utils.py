"""
LiDAR point cloud → BEV (Bird's Eye View) conversion.

Converts CARLA's raw LiDAR point cloud into a height-encoded
BEV image for models that need LiDAR input (TransFuser, InterFuser, etc.).
"""

import numpy as np


def point_cloud_to_bev(points: np.ndarray,
                       x_range: tuple = (-25.0, 25.0),
                       y_range: tuple = (-25.0, 25.0),
                       z_range: tuple = (-2.0, 4.0),
                       bev_size: int = 128) -> np.ndarray:
    """
    Convert CARLA LiDAR point cloud to BEV height map.

    CARLA LiDAR format: [N, 4] with (x, y, z, intensity)
    in sensor-local coordinates (x=forward, y=right, z=up).

    Args:
        points: [N, 4] float32 point cloud
        x_range: forward/backward range in meters
        y_range: left/right range in meters
        z_range: height range for filtering
        bev_size: output resolution (bev_size × bev_size)

    Returns:
        bev: [bev_size, bev_size] float32, normalized [0, 1]
             Max-height pooling per cell.
    """
    if points is None or len(points) == 0:
        return np.zeros((bev_size, bev_size), dtype=np.float32)

    x, y, z = points[:, 0], points[:, 1], points[:, 2]

    # Filter points within range
    mask = (
        (x >= x_range[0]) & (x < x_range[1]) &
        (y >= y_range[0]) & (y < y_range[1]) &
        (z >= z_range[0]) & (z < z_range[1])
    )
    x, y, z = x[mask], y[mask], z[mask]

    if len(x) == 0:
        return np.zeros((bev_size, bev_size), dtype=np.float32)

    # Discretize to grid indices
    res_x = (x_range[1] - x_range[0]) / bev_size
    res_y = (y_range[1] - y_range[0]) / bev_size

    xi = ((x - x_range[0]) / res_x).astype(np.int32)
    yi = ((y - y_range[0]) / res_y).astype(np.int32)

    # Clamp to valid range
    xi = np.clip(xi, 0, bev_size - 1)
    yi = np.clip(yi, 0, bev_size - 1)

    # Max-height pooling: store the maximum z value per cell
    bev = np.full((bev_size, bev_size), z_range[0], dtype=np.float32)
    np.maximum.at(bev, (xi, yi), z)

    # Normalize to [0, 1]
    z_span = z_range[1] - z_range[0]
    bev = (bev - z_range[0]) / z_span
    bev = np.clip(bev, 0.0, 1.0)

    return bev
