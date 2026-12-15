"""
Warp-accelerated depth camera rendering via GPU ray casting.

Replaces Isaac Gym's per-env camera API with a single batched Warp kernel
that ray-casts all environments in parallel against a shared terrain mesh.
Output matches Isaac Gym's IMAGE_DEPTH convention (negative values, more distant surfaces have more negative depth).
"""

import warp as wp
import torch
import numpy as np
import math

wp.init()

NO_HIT_DEPTH = wp.constant(-100.0)


@wp.kernel
def _depth_raycast_kernel(
    mesh_id: wp.uint64,
    cam_pos: wp.array(dtype=wp.vec3),
    cam_quat: wp.array(dtype=wp.quat),
    K_inv: wp.mat44,
    far_plane: float,
    pixels: wp.array(dtype=float, ndim=3),
):
    env_id, u, v = wp.tid()

    pos = cam_pos[env_id]
    quat = cam_quat[env_id]

    # Pixel → camera-space ray direction (CV convention: X-right, Y-down, Z-forward)
    cam_coords = wp.vec3(float(u), float(v), 1.0)
    ray_dir_cam = wp.normalize(wp.transform_vector(K_inv, cam_coords))

    ro = pos
    rd = wp.normalize(wp.quat_rotate(quat, ray_dir_cam))

    t = float(0.0)
    bary_u = float(0.0)
    bary_v = float(0.0)
    sign = float(0.0)
    n = wp.vec3()
    f = int(0)

    depth = NO_HIT_DEPTH
    if wp.mesh_query_ray(mesh_id, ro, rd, far_plane, t, bary_u, bary_v, sign, n, f):
        # Project ray distance onto camera Z-axis to get z-buffer depth (matches Isaac Gym)
        cos_angle = ray_dir_cam[2]
        depth = -t * cos_angle

    pixels[env_id, v, u] = depth


def _rotation_matrix_cam_to_body(pitch_rad: float) -> np.ndarray:
    """
    Build the 3x3 rotation from the Warp camera frame (X-right, Y-down, Z-forward)
    to the robot body frame (X-forward, Y-left, Z-up), with a pitch-down angle.

    Columns are the camera basis vectors expressed in the body frame:
      cam_X  (right)   → body -Y  = [0, -1, 0]
      cam_Y  (down)    → [-sin θ, 0, -cos θ]
      cam_Z  (forward) → [cos θ, 0, -sin θ]
    """
    c, s = np.cos(pitch_rad), np.sin(pitch_rad)
    return np.array(
        [[0.0, -s, c], [-1.0, 0.0, 0.0], [0.0, -c, -s]],
        dtype=np.float64,
    )


def compute_camera_local_quats(
    pitch_angles_deg: np.ndarray,
) -> torch.Tensor:
    """
    Compute per-env local quaternions (body → Warp-camera) for an array of pitch angles.

    Returns: torch float32 tensor of shape (N, 4) in (x, y, z, w) order.
    """
    from scipy.spatial.transform import Rotation as Rot

    n = len(pitch_angles_deg)
    quats = np.zeros((n, 4), dtype=np.float64)
    for i in range(n):
        R_mat = _rotation_matrix_cam_to_body(np.radians(pitch_angles_deg[i]))
        quats[i] = Rot.from_matrix(R_mat).as_quat()  # (x, y, z, w)
    return torch.tensor(quats, dtype=torch.float32)


class WarpDepthCamera:
    """
    GPU-accelerated depth camera that ray-casts all environments in parallel
    against a single shared triangle mesh (terrain).
    """

    def __init__(
        self,
        terrain_vertices: np.ndarray,
        terrain_triangles: np.ndarray,
        width: int,
        height: int,
        horizontal_fov_deg: float,
        ray_cast_max_range: float,
        num_envs: int,
        device: str = "cuda:0",
    ):
        self.device = device
        self.num_envs = num_envs
        self.width = width
        self.height = height
        self.hfov = math.radians(horizontal_fov_deg)
        self.far_plane = ray_cast_max_range

        self._init_intrinsics()
        self._init_mesh(terrain_vertices, terrain_triangles)

        self.depth_tensor = torch.zeros(
            (num_envs, height, width),
            dtype=torch.float32,
            device=device,
        )
        self.pixels_wp = wp.from_torch(self.depth_tensor, dtype=wp.float32)

        self.cam_pos_tensor = torch.zeros((num_envs, 3), dtype=torch.float32, device=device)
        self.cam_quat_tensor = torch.zeros((num_envs, 4), dtype=torch.float32, device=device)
        self.cam_pos_wp = wp.from_torch(self.cam_pos_tensor, dtype=wp.vec3)
        self.cam_quat_wp = wp.from_torch(self.cam_quat_tensor, dtype=wp.quat)

        self.graph = None

    # ------------------------------------------------------------------
    def _init_intrinsics(self):
        W, H = self.width, self.height
        u0, v0 = W / 2.0, H / 2.0
        f = (W / 2.0) / math.tan(self.hfov / 2.0)
        vfov = 2.0 * math.atan(H / (2.0 * f))
        alpha_u = u0 / math.tan(self.hfov / 2.0)
        alpha_v = v0 / math.tan(vfov / 2.0)

        self.K_inv = wp.inverse(
            wp.mat44(
                alpha_u,
                0.0,
                u0,
                0.0,
                0.0,
                alpha_v,
                v0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
            )
        )

    def _init_mesh(self, vertices: np.ndarray, triangles: np.ndarray):
        verts_torch = torch.tensor(vertices.astype(np.float32), device=self.device)
        tris_torch = torch.tensor(triangles.astype(np.int32).flatten(), device=self.device)

        self._mesh_verts = wp.from_torch(verts_torch, dtype=wp.vec3)
        self._mesh_indices = wp.from_torch(tris_torch, dtype=wp.int32)

        self.mesh = wp.Mesh(
            points=self._mesh_verts,
            indices=self._mesh_indices,
        )

    # ------------------------------------------------------------------
    def render(
        self,
        cam_positions: torch.Tensor,
        cam_quaternions: torch.Tensor,
    ) -> torch.Tensor:
        """
        Render depth images for all environments in one batched kernel launch.

        Args:
            cam_positions:   (num_envs, 3)  world-frame camera positions
            cam_quaternions: (num_envs, 4)  world-frame camera orientations (x,y,z,w)

        Returns:
            (num_envs, H, W) float tensor with *negative* depth values
            (matches Isaac Gym IMAGE_DEPTH convention).
        """
        self.cam_pos_tensor[:] = cam_positions
        self.cam_quat_tensor[:] = cam_quaternions

        if self.graph is None:
            wp.capture_begin(device=self.device)
            wp.launch(
                kernel=_depth_raycast_kernel,
                dim=(self.num_envs, self.width, self.height),
                inputs=[
                    self.mesh.id,
                    self.cam_pos_wp,
                    self.cam_quat_wp,
                    self.K_inv,
                    self.far_plane,
                    self.pixels_wp,
                ],
                device=self.device,
            )
            self.graph = wp.capture_end(device=self.device)

        wp.capture_launch(self.graph)
        return self.depth_tensor
