# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

import numpy as np
import random
from isaacgym import terrain_utils
from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg
from pydelatin import Delatin
import pyfqmr
from scipy.ndimage import binary_dilation


def _sample_edge_biased(lo, hi, edge_frac=0.2, prefer_high=None):
    lo = float(lo)
    hi = float(hi)
    if hi <= lo:
        return lo
    span = hi - lo
    edge = max(0.0, min(float(edge_frac), 0.5)) * span
    use_high = (np.random.rand() >= 0.5) if prefer_high is None else bool(prefer_high)
    if use_high:
        return np.random.uniform(hi - edge, hi)
    return np.random.uniform(lo, lo + edge)


def _sample_edge_biased_int(lo, hi, edge_frac=0.2, prefer_high=None):
    lo = int(lo)
    hi = int(hi)
    if hi <= lo:
        return lo
    return int(round(_sample_edge_biased(lo, hi, edge_frac=edge_frac, prefer_high=prefer_high)))


def _normalize_y_range_pair(pair):
    """Coerce a length-2 sequence to [float, float] for lateral offset [m]."""
    if pair is None or len(pair) < 2:
        return [-0.2, 0.2]
    return [float(pair[0]), float(pair[1])]


def parse_y_range_by_terrain(cfg):
    """Parse per-terrain y_range overrides from config.

    - ``cfg.y_range``: global default [min, max] for any terrain not listed.
    - ``cfg.y_range_by_terrain`` (optional):
        * dict: terrain name (same keys as ``terrain_dict``) -> [min, max].
          Special key ``"default"`` or ``"__default__"`` overrides the global default.
        * list/tuple of entries ``["terrain_name", [min, max]]`` or
          ``("terrain_name", [min, max])`` — same effect as dict items.

    Returns
    -------
    (default_pair, lookup_dict)
    """
    default = _normalize_y_range_pair(getattr(cfg, "y_range", [-0.4, 0.4]))
    lookup = {}
    raw = getattr(cfg, "y_range_by_terrain", None)
    if raw is None:
        return default, lookup
    if isinstance(raw, dict):
        for k, v in raw.items():
            ks = str(k)
            if ks in ("default", "__default__"):
                default = _normalize_y_range_pair(v)
            else:
                lookup[ks] = _normalize_y_range_pair(v)
        return default, lookup
    if isinstance(raw, (list, tuple)):
        for item in raw:
            if item is None:
                continue
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            name = str(item[0])
            span = item[1]
            if name in ("default", "__default__"):
                default = _normalize_y_range_pair(span)
            else:
                lookup[name] = _normalize_y_range_pair(span)
        return default, lookup
    return default, lookup


# ``terrain.idx`` set in Terrain.make_terrain (SubTerrain.idx).
TERRAIN_IDX_TO_NAME = {
    0: "smooth slope",
    1: "smooth slope down",
    2: "rough slope up",
    3: "rough slope down",
    4: "rough stairs up",
    5: "rough stairs down",
    6: "discrete",
    7: "stepping stones",
    8: "gaps",
    9: "smooth flat",
    10: "pit",
    11: "wall",
    12: "platform",
    13: "large stairs up",
    14: "large stairs down",
    15: "parkour",
    16: "parkour_hurdle",
    17: "parkour_flat",
    18: "parkour_step",
    19: "parkour_gap",
    21: "parkour_staircase",
    22: "parkour_crawl",
    23: "parkour_wave",
}


def build_col_terrain_names(terrain, num_cols):
    """Map each terrain column index to a human-readable sub-terrain name."""
    names = []
    for j in range(num_cols):
        idx = int(terrain.terrain_type[0, j])
        names.append(TERRAIN_IDX_TO_NAME.get(idx, f"unknown_{idx}"))
    return names


def terrain_dict_types_for_logging(cfg):
    """Terrain type names with non-zero proportion in ``terrain_dict`` (stable order)."""
    terrain_dict = getattr(cfg, "terrain_dict", {})
    return [name for name, prop in terrain_dict.items() if prop > 0]


class Terrain:
    def __init__(self, cfg: LeggedRobotCfg.terrain, num_robots) -> None:
        self.cfg = cfg
        self.num_robots = num_robots
        self.type = cfg.mesh_type
        if self.type in ["none", "plane"]:
            return
        self.env_length = cfg.terrain_length
        self.env_width = cfg.terrain_width

        cfg.terrain_proportions = np.array(cfg.terrain_proportions) / np.sum(cfg.terrain_proportions)
        self.proportions = [
            np.sum(cfg.terrain_proportions[: i + 1]) for i in range(len(cfg.terrain_proportions))
        ]
        self.cfg.num_sub_terrains = cfg.num_rows * cfg.num_cols
        self.env_origins = np.zeros((cfg.num_rows, cfg.num_cols, 3))
        self.terrain_type = np.zeros((cfg.num_rows, cfg.num_cols))
        self.goal_counts = np.zeros((cfg.num_rows, cfg.num_cols), dtype=np.int32)
        # self.env_slope_vec = np.zeros((cfg.num_rows, cfg.num_cols, 3))
        # Per-terrain lateral offset [m] for parkour_* (see y_range_by_terrain); before num_goals.
        self._y_range_default, self._y_range_table = parse_y_range_by_terrain(cfg)
        self.num_goals = self._auto_num_goals()
        self.cfg.num_goals = self.num_goals
        self.waypoint_min_distance = float(getattr(cfg, "waypoint_min_distance", 0.25))
        self.waypoint_edge_margin = float(getattr(cfg, "waypoint_edge_margin", 0.2))
        self.goals = np.zeros((cfg.num_rows, cfg.num_cols, self.num_goals, 3))

        self.width_per_env_pixels = int(self.env_width / cfg.horizontal_scale)
        self.length_per_env_pixels = int(self.env_length / cfg.horizontal_scale)

        self.border = int(cfg.border_size / self.cfg.horizontal_scale)
        self.tot_cols = int(cfg.num_cols * self.width_per_env_pixels) + 2 * self.border
        self.tot_rows = int(cfg.num_rows * self.length_per_env_pixels) + 2 * self.border

        self.height_field_raw = np.zeros((self.tot_rows, self.tot_cols), dtype=np.int16)
        # Optional extra trimesh geometry that sits ABOVE the heightfield (e.g. crawl bars).
        # Sub-terrain functions append per-env boxes via terrain.added_boxes, and
        # add_terrain_to_map translates them into trimesh-local coords here.
        self.added_trimesh = None  # tuple (vertices, triangles) or None
        if cfg.curriculum:
            self.curiculum()
        elif cfg.selected:
            self.selected_terrain()
        else:
            if getattr(cfg, "fixed_difficulty", None) is not None:
                self.curiculum(random=False, fixed_difficulty=cfg.fixed_difficulty)
            elif hasattr(cfg, "max_difficulty"):
                self.curiculum(random=True, max_difficulty=cfg.max_difficulty)
            else:
                self.curiculum(random=True)
            # self.randomized_terrain()

        self.heightsamples = self.height_field_raw
        if self.type == "trimesh":
            print("Converting heightmap to trimesh...")
            if cfg.hf2mesh_method == "grid":
                self.vertices, self.triangles, raw_x_edge_mask = convert_heightfield_to_trimesh(
                    self.height_field_raw,
                    self.cfg.horizontal_scale,
                    self.cfg.vertical_scale,
                    self.cfg.slope_treshold,
                )
                half_edge_width = int(self.cfg.edge_width_thresh / self.cfg.horizontal_scale)
                structure = np.ones((half_edge_width * 2 + 1, 1))
                self.x_edge_mask = binary_dilation(raw_x_edge_mask, structure=structure)

                # Dedicated base-position guard for parkour_step commands.
                # Keep this separate from x_edge_mask so the feet-edge reward
                # retains its original, narrow contact-edge semantics.
                guard_distance = float(getattr(self.cfg, "step_edge_guard_distance", 0.0))
                guard_half_width = int(np.ceil(guard_distance / self.cfg.horizontal_scale))
                guard_structure = np.ones((guard_half_width * 2 + 1, 1), dtype=bool)
                self.step_edge_guard_mask = binary_dilation(raw_x_edge_mask, structure=guard_structure)
                if self.cfg.simplify_grid:
                    mesh_simplifier = pyfqmr.Simplify()
                    mesh_simplifier.setMesh(self.vertices, self.triangles)
                    mesh_simplifier.simplify_mesh(
                        target_count=int(0.05 * self.triangles.shape[0]),
                        aggressiveness=7,
                        preserve_border=True,
                        verbose=10,
                    )

                    self.vertices, self.triangles, normals = mesh_simplifier.getMesh()
                    self.vertices = self.vertices.astype(np.float32)
                    self.triangles = self.triangles.astype(np.uint32)
            else:
                assert cfg.hf2mesh_method == "fast", "Height field to mesh method must be grid or fast"
                self.vertices, self.triangles = convert_heightfield_to_trimesh_delatin(
                    self.height_field_raw,
                    self.cfg.horizontal_scale,
                    self.cfg.vertical_scale,
                    max_error=cfg.max_error,
                )

            if self.added_trimesh is not None:
                add_v, add_t = self.added_trimesh
                self.vertices, self.triangles = combine_trimeshes(
                    (self.vertices, self.triangles),
                    (add_v.astype(np.float32), add_t.astype(np.uint32)),
                )
            print("Created {} vertices".format(self.vertices.shape[0]))
            print("Created {} triangles".format(self.triangles.shape[0]))

    def _y_range_for(self, terrain_name: str):
        """Lateral offset range for named parkour sub-terrain (must match terrain_dict keys)."""
        pair = self._y_range_table.get(str(terrain_name), self._y_range_default)
        return list(pair)

    def _auto_num_goals(self):
        """Infer waypoint count from terrain geometry, independent of config constants."""
        usable_len = max(self.env_length - 3.0, 1.0)
        # Dense staircase is usually the most waypoint-hungry among step/gap/staircase.
        stair_group_len = 0.22 * 4.0  # step_width * steps_per_group
        stair_goals = int(np.ceil(usable_len / max(stair_group_len, 1e-3))) + 2
        # Keep a practical bound for training stability while still denser than old default.
        return int(np.clip(stair_goals, 10, 24))

    def randomized_terrain(self):
        for k in range(self.cfg.num_sub_terrains):
            # Env coordinates in the world
            (i, j) = np.unravel_index(k, (self.cfg.num_rows, self.cfg.num_cols))

            choice = np.random.uniform(0, 1)
            # difficulty = np.random.choice([0.5, 0.75, 0.9])
            difficulty = np.random.uniform(-0.2, 1.2)
            terrain = self.make_terrain(choice, difficulty)
            self.add_terrain_to_map(terrain, i, j)

    def curiculum(self, random=False, max_difficulty=False, fixed_difficulty=None):
        row_denom = max(self.cfg.num_rows - 1, 1)
        for j in range(self.cfg.num_cols):
            for i in range(self.cfg.num_rows):
                difficulty = i / row_denom
                choice = j / self.cfg.num_cols + 0.001
                if fixed_difficulty is not None:
                    terrain = self.make_terrain(choice, fixed_difficulty)
                elif random:
                    if max_difficulty:
                        terrain = self.make_terrain(choice, np.random.uniform(0.7, 1))
                    else:
                        terrain = self.make_terrain(choice, np.random.uniform(0, 1))
                else:
                    terrain = self.make_terrain(choice, difficulty)

                self.add_terrain_to_map(terrain, i, j)

    def selected_terrain(self):
        raise ValueError("Use a configured training terrain.")

    def add_roughness(self, terrain, difficulty=1):
        max_height = (self.cfg.height[1] - self.cfg.height[0]) * difficulty + self.cfg.height[0]
        height = random.uniform(self.cfg.height[0], max_height)
        terrain_utils.random_uniform_terrain(
            terrain,
            min_height=-height,
            max_height=height,
            step=0.005,
            downsampled_scale=self.cfg.downsampled_scale,
        )

    def make_terrain(self, choice, difficulty):
        terrain = terrain_utils.SubTerrain(
            "terrain",
            width=self.length_per_env_pixels,
            length=self.width_per_env_pixels,
            vertical_scale=self.cfg.vertical_scale,
            horizontal_scale=self.cfg.horizontal_scale,
        )

        slope = difficulty * 0.4
        step_height = 0.02 + 0.14 * difficulty
        discrete_obstacles_height = 0.03 + difficulty * 0.15
        1.5 * (1.05 - difficulty)
        1.0 * difficulty
        pit_depth = 1.0 * difficulty
        if choice < self.proportions[0]:
            idx = 0
            if choice < self.proportions[0] / 2:
                idx = 1
                slope *= -1
            terrain_utils.pyramid_sloped_terrain(terrain, slope=slope, platform_size=3.0)
            # self.add_roughness(terrain)
        elif choice < self.proportions[2]:
            idx = 2
            if choice < self.proportions[1]:
                idx = 3
                slope *= -1
            terrain_utils.pyramid_sloped_terrain(terrain, slope=slope, platform_size=3.0)
            self.add_roughness(terrain)
        elif choice < self.proportions[4]:
            idx = 4
            if choice < self.proportions[3]:
                idx = 5
                step_height *= -1
            terrain_utils.pyramid_stairs_terrain(
                terrain, step_width=0.31, step_height=step_height, platform_size=3.0
            )
            self.add_roughness(terrain)
        elif choice < self.proportions[5]:
            idx = 6
            num_rectangles = 20
            rectangle_min_size = 0.5
            rectangle_max_size = 2.0
            terrain_utils.discrete_obstacles_terrain(
                terrain,
                discrete_obstacles_height,
                rectangle_min_size,
                rectangle_max_size,
                num_rectangles,
                platform_size=3.0,
            )
            self.add_roughness(terrain)
        elif choice < self.proportions[6]:
            idx = 7
            1.5 - 1.2 * difficulty
            # terrain_utils.stepping_stones_terrain(terrain, stone_size=stones_size, stone_distance=0.1, stone_distance_rand=0, max_height=0.04*difficulty, platform_size=2.)
            half_sloped_terrain(terrain, wall_width=4, start2center=0.5, max_height=0.00)
            stepping_stones_terrain(
                terrain,
                stone_size=1.5 - 0.2 * difficulty,
                stone_distance=0.0 + 0.4 * difficulty,
                max_height=0.2 * difficulty,
                platform_size=1.2,
            )
            self.add_roughness(terrain)
        elif choice < self.proportions[7]:
            idx = 8
            # gap_size = random.uniform(self.cfg.gap_size[0], self.cfg.gap_size[1])
            gap_parkour_terrain(terrain, difficulty, platform_size=4)
            self.add_roughness(terrain)
        elif choice < self.proportions[8]:
            idx = 9
            self.add_roughness(terrain)
            # pass
        elif choice < self.proportions[9]:
            idx = 10
            pit_terrain(terrain, depth=pit_depth, platform_size=4.0)
        elif choice < self.proportions[10]:
            idx = 11
            if self.cfg.all_vertical:
                half_slope_difficulty = 1.0
            else:
                difficulty *= 1.3
                if not self.cfg.no_flat:
                    difficulty -= 0.1
                if difficulty > 1:
                    half_slope_difficulty = 1.0
                elif difficulty < 0:
                    self.add_roughness(terrain)
                    terrain.slope_vector = np.array([1, 0.0, 0]).astype(np.float32)
                    return terrain
                else:
                    half_slope_difficulty = difficulty
            wall_width = 4 - half_slope_difficulty * 4
            # terrain_utils.wall_terrain(terrain, height=1, start2center=0.7)
            # terrain_utils.tanh_terrain(terrain, height=1.0, start2center=0.7)
            if self.cfg.flat_wall:
                half_sloped_terrain(terrain, wall_width=4, start2center=0.5, max_height=0.00)
            else:
                half_sloped_terrain(terrain, wall_width=wall_width, start2center=0.5, max_height=1.5)
            max_height = terrain.height_field_raw.max()
            top_mask = terrain.height_field_raw > max_height - 0.05
            self.add_roughness(terrain, difficulty=1)
            terrain.height_field_raw[top_mask] = max_height
        elif choice < self.proportions[11]:
            idx = 12
            # half platform terrain
            half_platform_terrain(terrain, max_height=0.1 + 0.4 * difficulty)
            self.add_roughness(terrain, difficulty=1)
        elif choice < self.proportions[13]:
            idx = 13
            height = 0.1 + 0.3 * difficulty
            if choice < self.proportions[12]:
                idx = 14
                height *= -1
            terrain_utils.pyramid_stairs_terrain(
                terrain, step_width=1.0, step_height=height, platform_size=3.0
            )
            self.add_roughness(terrain)
        elif choice < self.proportions[14]:
            x_range = [-0.1, 0.1 + 0.5 * difficulty]
            y_range = [0.2, 0.3 + 0.1 * difficulty]
            stone_len = [
                1.8 - 0.3 * difficulty,
                2 - 0.2 * difficulty,
            ]
            incline_height = 0.25 * difficulty
            last_incline_height = incline_height + 0.1 - 0.1 * difficulty
            parkour_terrain(
                terrain,
                num_stones=self.num_goals - 2,
                x_range=x_range,
                y_range=y_range,
                incline_height=incline_height,
                stone_len=stone_len,
                stone_width=1.0,
                last_incline_height=last_incline_height,
                pad_height=0,
                pit_depth=[0.2, 1],
            )
            idx = 15
            # terrain.height_field_raw[:] = 0
            self.add_roughness(terrain)
        elif choice < self.proportions[15]:
            parkour_hurdle_terrain(
                terrain,
                num_stones=self.num_goals - 2,
                stone_len=0.1 + 0.2 * difficulty,
                hurdle_height_range=[
                    0.1 + 0.2 * difficulty,
                    0.15 + 0.25 * difficulty,
                ],
                pad_height=0,
                x_range=[2.1, 3.7],
                y_range=self._y_range_for("parkour_hurdle"),
                half_valid_width=[0.8, 1.2],
            )
            idx = 16
            self.add_roughness(terrain)
        elif choice < self.proportions[16]:
            parkour_hurdle_terrain(
                terrain,
                num_stones=self.num_goals - 2,
                stone_len=0.1 + 0.3 * difficulty,
                hurdle_height_range=[0.1 + 0.1 * difficulty, 0.15 + 0.15 * difficulty],
                pad_height=0,
                y_range=self._y_range_for("parkour_flat"),
                half_valid_width=[0.8, 1.2],
                flat=True,
            )
            idx = 17
            self.add_roughness(terrain)
        elif choice < self.proportions[17]:
            step_x_min, step_x_max = 1.4, 4.0
            step_platform_len = _sample_edge_biased(3.0, 5.0)
            parkour_step_terrain(
                terrain,
                num_stones=self.num_goals - 2,
                platform_len=step_platform_len,
                step_height=0.03 + 0.77 * difficulty,
                x_range=[step_x_min, step_x_max],
                y_range=self._y_range_for("parkour_step"),
                half_valid_width=[0.7, 0.9],
                pad_height=0,
            )
            idx = 18
            self.add_roughness(terrain)
        elif choice < self.proportions[18]:
            gap_x_min, gap_x_max = 1.4, 1.8
            parkour_gap_terrain(
                terrain,
                num_gaps=self.num_goals - 2,
                gap_size=0.1 + 0.8 * difficulty,
                gap_depth=[0.5, 1.0],
                pad_height=0,
                x_range=[gap_x_min, gap_x_max],
                y_range=self._y_range_for("parkour_gap"),
                half_valid_width=[0.5, 0.7],
            )
            idx = 19
            self.add_roughness(terrain)
        elif choice < self.proportions[19]:
            idx = 21
            stair_step_width = np.random.uniform(0.26, 0.34)
            stair_platform_len = _sample_edge_biased(3.0, 5.0)
            parkour_staircase_terrain(
                terrain,
                num_stones=self.num_goals - 2,
                platform_len=stair_platform_len,
                steps_per_group=3,
                step_height=0.04 + 0.16 * difficulty,
                step_width=stair_step_width,
                y_range=self._y_range_for("parkour_staircase"),
                half_valid_width=[1.1, 1.4],
                group_gap_range=[0.0, 1.0],
                pad_height=0,
            )
            self.add_roughness(terrain)
        elif choice < self.proportions[20]:
            idx = 22
            crawl_clearance_min = 0.30 - 0.06 * difficulty
            crawl_clearance_max = 0.40 - 0.06 * difficulty
            parkour_crawl_terrain(
                terrain,
                num_stones=self.num_goals - 2,
                bar_thickness=0.15 + 0.15 * difficulty,
                bar_z_size=0.5,
                crawl_clearance_range=[crawl_clearance_min, crawl_clearance_max],
                x_range=[2.0, 3.0],
                y_range=self._y_range_for("parkour_crawl"),
                pad_height=0,
            )
            self.add_roughness(terrain)
        elif choice < self.proportions[21]:
            idx = 23
            wave_amp_lo = 0.04 + 0.26 * difficulty  # d=0: 0.04, d=1: 0.30
            wave_amp_hi = 0.06 + 0.44 * difficulty  # d=0: 0.06, d=1: 0.50
            parkour_wave_terrain(
                terrain,
                num_stones=self.num_goals - 2,
                num_waves=5,
                amplitude_range=[wave_amp_lo, wave_amp_hi],
                x_range=[1.5, 2.5],
                y_range=self._y_range_for("parkour_wave"),
                pad_height=0,
            )
            self.add_roughness(terrain)
        # np.set_printoptions(precision=2)
        # print(np.array(self.proportions), choice)
        terrain.idx = idx
        return terrain

    def add_terrain_to_map(self, terrain, row, col):
        i = row
        j = col
        # map coordinate system
        start_x = self.border + i * self.length_per_env_pixels
        end_x = start_x + self.length_per_env_pixels
        start_y = self.border + j * self.width_per_env_pixels
        end_y = start_y + self.width_per_env_pixels
        self.height_field_raw[start_x:end_x, start_y:end_y] = terrain.height_field_raw

        # env_origin_x = (i + 0.5) * self.env_length
        env_origin_x = i * self.env_length + 1.0
        env_origin_y = (j + 0.5) * self.env_width
        x1 = int((self.env_length / 2.0 - 0.5) / terrain.horizontal_scale)  # within 1 meter square range
        x2 = int((self.env_length / 2.0 + 0.5) / terrain.horizontal_scale)
        y1 = int((self.env_width / 2.0 - 0.5) / terrain.horizontal_scale)
        y2 = int((self.env_width / 2.0 + 0.5) / terrain.horizontal_scale)
        if self.cfg.origin_zero_z:
            env_origin_z = 0
        else:
            env_origin_z = np.max(terrain.height_field_raw[x1:x2, y1:y2]) * terrain.vertical_scale
        self.env_origins[i, j] = [env_origin_x, env_origin_y, env_origin_z]
        self.terrain_type[i, j] = terrain.idx
        goals_xy = self._filter_below_ground_waypoints(
            terrain.goals[:, :2],
            terrain.height_field_raw,
            terrain.horizontal_scale,
            terrain.vertical_scale,
        )
        goals_xy = self._prune_close_waypoints(
            goals_xy,
            self.waypoint_min_distance,
            self.waypoint_edge_margin,
            self.env_length,
            self.env_width,
        )
        valid_count = int(goals_xy.shape[0])
        self.goal_counts[i, j] = max(1, min(valid_count, self.num_goals))
        if goals_xy.shape[0] < self.num_goals:
            pad = np.repeat(goals_xy[-1:, :], self.num_goals - goals_xy.shape[0], axis=0)
            goals_xy = np.concatenate([goals_xy, pad], axis=0)
        elif goals_xy.shape[0] > self.num_goals:
            goals_xy = goals_xy[: self.num_goals]
        self.goals[i, j, :, :2] = goals_xy + [i * self.env_length, j * self.env_width]
        # self.env_slope_vec[i, j] = terrain.slope_vector

        # Collect any extra trimesh boxes the sub-terrain wants to add (e.g. crawl bars).
        # Boxes are stored in sub-terrain-local meters (x=0 at the start of this sub-env),
        # we translate them into trimesh-local coords (which the gym shifts by -border_size).
        added_boxes = getattr(terrain, "added_boxes", None)
        if added_boxes:
            border_m = self.border * self.cfg.horizontal_scale
            origin_x = border_m + i * self.env_length
            origin_y = border_m + j * self.env_width
            for size_xyz, center_local in added_boxes:
                center_world = np.array(
                    [
                        origin_x + float(center_local[0]),
                        origin_y + float(center_local[1]),
                        float(center_local[2]),
                    ],
                    dtype=np.float32,
                )
                v, t = box_trimesh(np.asarray(size_xyz, dtype=np.float32), center_world)
                if self.added_trimesh is None:
                    self.added_trimesh = (v, t)
                else:
                    self.added_trimesh = combine_trimeshes(self.added_trimesh, (v, t))

    @staticmethod
    def _filter_below_ground_waypoints(
        goals_xy, height_field_raw, horizontal_scale, vertical_scale, min_height_m=-0.05
    ):
        """Drop waypoints whose sampled terrain height is below walkable ground (e.g. gap pits)."""
        pts = np.asarray(goals_xy, dtype=np.float32)
        if pts.shape[0] == 0:
            return pts

        hf = np.asarray(height_field_raw)
        hs = float(horizontal_scale)
        vs = float(vertical_scale)
        nx, ny = hf.shape[0], hf.shape[1]

        keep = []
        best_pt = None
        best_z = -np.inf
        for p in pts:
            px = int(np.clip(round(p[0] / hs), 0, nx - 1))
            py = int(np.clip(round(p[1] / hs), 0, ny - 1))
            z = float(hf[px, py]) * vs
            if z >= min_height_m:
                keep.append(p)
            if z > best_z:
                best_z = z
                best_pt = p

        if len(keep) > 0:
            return np.asarray(keep, dtype=np.float32)
        if best_pt is not None:
            return np.asarray([best_pt], dtype=np.float32)
        return pts[:1]

    @staticmethod
    def _prune_close_waypoints(goals_xy, min_distance, edge_margin, env_length, env_width):
        """Remove edge-near points first, then drop points too close to previous waypoint."""
        pts = np.asarray(goals_xy, dtype=np.float32)
        if pts.shape[0] == 0:
            return np.zeros((1, 2), dtype=np.float32)
        if pts.shape[0] == 1:
            return pts

        x_min = edge_margin
        x_max = max(env_length - edge_margin, x_min + 1e-3)
        y_min = edge_margin
        y_max = max(env_width - edge_margin, y_min + 1e-3)

        inside_mask = (
            (pts[:, 0] >= x_min) & (pts[:, 0] <= x_max) & (pts[:, 1] >= y_min) & (pts[:, 1] <= y_max)
        )
        filtered = pts[inside_mask]
        if filtered.shape[0] == 0:
            # Keep one safe fallback waypoint in the field center.
            return np.array([[env_length * 0.5, env_width * 0.5]], dtype=np.float32)
        if filtered.shape[0] == 1:
            return filtered

        keep = [filtered[0]]
        for p in filtered[1:-1]:
            if np.linalg.norm(p - keep[-1]) >= min_distance:
                keep.append(p)
        last = filtered[-1]
        if np.linalg.norm(last - keep[-1]) < min_distance:
            keep[-1] = last
        else:
            keep.append(last)
        return np.asarray(keep, dtype=np.float32)


def gap_terrain(terrain, gap_size, platform_size=1.0):
    gap_size = int(gap_size / terrain.horizontal_scale)
    platform_size = int(platform_size / terrain.horizontal_scale)

    center_x = terrain.length // 2
    center_y = terrain.width // 2
    x1 = (terrain.length - platform_size) // 2
    x2 = x1 + gap_size
    y1 = (terrain.width - platform_size) // 2
    y2 = y1 + gap_size

    terrain.height_field_raw[center_x - x2 : center_x + x2, center_y - y2 : center_y + y2] = -1000
    terrain.height_field_raw[center_x - x1 : center_x + x1, center_y - y1 : center_y + y1] = 0


def gap_parkour_terrain(terrain, difficulty, platform_size=2.0):
    gap_size = 0.1 + 0.3 * difficulty
    gap_size = int(gap_size / terrain.horizontal_scale)
    platform_size = int(platform_size / terrain.horizontal_scale)

    center_x = terrain.length // 2
    center_y = terrain.width // 2
    x1 = (terrain.length - platform_size) // 2
    x2 = x1 + gap_size
    y1 = (terrain.width - platform_size) // 2
    y2 = y1 + gap_size

    terrain.height_field_raw[center_x - x2 : center_x + x2, center_y - y2 : center_y + y2] = -400
    terrain.height_field_raw[center_x - x1 : center_x + x1, center_y - y1 : center_y + y1] = 0

    0.1 + difficulty * 1
    1 + 9 * difficulty  # 10
    [center_x - x1, center_x, center_x + x1]
    [center_y - y1, center_y, center_y + y1]

    # for i in range(center_y + y1, center_y + y2):
    #     for j in range(center_x-x1, center_x + x1):
    #         for w in wall_center_x:
    #             height = scale * (-(slope_angle * np.abs(j - w)) + offset)
    #             if terrain.height_field_raw[j, i] < height:
    #                 terrain.height_field_raw[j, i] = int(height)

    # for i in range(center_y - y2, center_y - y1):
    #     for j in range(center_x-x1, center_x + x1):
    #         for w in wall_center_x:
    #             height = scale * (-(slope_angle * np.abs(j - w)) + offset)
    #             if terrain.height_field_raw[j, i] < height:
    #                 terrain.height_field_raw[j, i] = int(height)

    # for i in range(center_x + x1, center_x + x2):
    #     for j in range(center_y-y1, center_y + y1):
    #         for w in wall_center_y:
    #             height = scale * (-(slope_angle * np.abs(j - w)) + offset)
    #             if terrain.height_field_raw[i, j] < height:
    #                 terrain.height_field_raw[i, j] = int(height)

    # for i in range(center_x - x2, center_x - x1):
    #     for j in range(center_y-y1, center_y + y1):
    #         for w in wall_center_y:
    #             height = scale * (-(slope_angle * np.abs(j - w)) + offset)
    #             if terrain.height_field_raw[i, j] < height:
    #                 terrain.height_field_raw[i, j] = int(height)


def parkour_terrain(
    terrain,
    platform_len=2.5,
    platform_height=0.0,
    num_stones=8,
    x_range=[1.8, 1.9],
    y_range=[0.0, 0.1],
    z_range=[-0.2, 0.2],
    stone_len=1.0,
    stone_width=0.6,
    pad_width=0.1,
    pad_height=0.5,
    incline_height=0.1,
    last_incline_height=0.6,
    last_stone_len=1.6,
    pit_depth=[0.5, 1.0],
):
    # 1st dimension: x, 2nd dimension: y
    goals = np.zeros((num_stones + 2, 2))
    terrain.height_field_raw[:] = -round(
        np.random.uniform(pit_depth[0], pit_depth[1]) / terrain.vertical_scale
    )

    mid_y = terrain.length // 2  # length is actually y width
    stone_len = np.random.uniform(*stone_len)
    stone_len = 2 * round(stone_len / 2.0, 1)
    stone_len = round(stone_len / terrain.horizontal_scale)
    dis_x_min = stone_len + round(x_range[0] / terrain.horizontal_scale)
    dis_x_max = stone_len + round(x_range[1] / terrain.horizontal_scale)
    dis_y_min = round(y_range[0] / terrain.horizontal_scale)
    dis_y_max = round(y_range[1] / terrain.horizontal_scale)
    round(z_range[0] / terrain.vertical_scale)
    round(z_range[1] / terrain.vertical_scale)

    platform_len = round(platform_len / terrain.horizontal_scale)
    platform_height = round(platform_height / terrain.vertical_scale)
    terrain.height_field_raw[0:platform_len, :] = platform_height

    stone_width = round(stone_width / terrain.horizontal_scale)
    last_stone_len = round(last_stone_len / terrain.horizontal_scale)

    incline_height = round(incline_height / terrain.vertical_scale)
    last_incline_height = round(last_incline_height / terrain.vertical_scale)

    dis_x = platform_len - np.random.randint(dis_x_min, dis_x_max) + stone_len // 2
    goals[0] = [platform_len - stone_len // 2, mid_y]
    left_right_flag = np.random.randint(0, 2)
    # dis_z = np.random.randint(dis_z_min, dis_z_max)
    dis_z = 0

    for i in range(num_stones):
        dis_x += np.random.randint(dis_x_min, dis_x_max)
        pos_neg = round(2 * (left_right_flag - 0.5))
        dis_y = mid_y + pos_neg * np.random.randint(dis_y_min, dis_y_max)
        if i == num_stones - 1:
            dis_x += last_stone_len // 4
            heights = (
                np.tile(
                    np.linspace(-last_incline_height, last_incline_height, stone_width), (last_stone_len, 1)
                )
                * pos_neg
            )
            terrain.height_field_raw[
                dis_x - last_stone_len // 2 : dis_x + last_stone_len // 2,
                dis_y - stone_width // 2 : dis_y + stone_width // 2,
            ] = heights.astype(int) + dis_z
        else:
            heights = (
                np.tile(np.linspace(-incline_height, incline_height, stone_width), (stone_len, 1)) * pos_neg
            )
            terrain.height_field_raw[
                dis_x - stone_len // 2 : dis_x + stone_len // 2,
                dis_y - stone_width // 2 : dis_y + stone_width // 2,
            ] = heights.astype(int) + dis_z

        goals[i + 1] = [dis_x, dis_y]

        left_right_flag = 1 - left_right_flag
    final_dis_x = dis_x + 2 * np.random.randint(dis_x_min, dis_x_max)
    final_platform_start = dis_x + last_stone_len // 2 + round(0.05 // terrain.horizontal_scale)
    terrain.height_field_raw[final_platform_start:, :] = platform_height
    goals[-1] = [final_dis_x, mid_y]

    terrain.goals = goals * terrain.horizontal_scale

    # pad edges
    pad_width = int(pad_width // terrain.horizontal_scale)
    pad_height = int(pad_height // terrain.vertical_scale)
    terrain.height_field_raw[:, :pad_width] = pad_height
    terrain.height_field_raw[:, -pad_width:] = pad_height
    terrain.height_field_raw[:pad_width, :] = pad_height
    terrain.height_field_raw[-pad_width:, :] = pad_height


def parkour_gap_terrain(
    terrain,
    platform_len=2.5,
    platform_height=0.0,
    num_gaps=8,
    gap_size=0.3,
    x_range=[1.6, 2.4],
    y_range=[-1.2, 1.2],
    half_valid_width=[0.6, 1.2],
    gap_depth=-200,
    pad_width=0.1,
    pad_height=0.5,
    flat=False,
):
    """Gap parkour: waypoints only on start platform and corridor bridges between gaps.

    Gap count is inferred from usable forward length and (max x spacing + gap width).
    ``num_gaps`` is kept for API compatibility but not used to size the goal list.
    """
    mid_y = terrain.length // 2  # length is actually y width
    hs = terrain.horizontal_scale

    gap_size_m = float(gap_size)
    dis_y_min = round(y_range[0] / hs)
    dis_y_max = round(y_range[1] / hs)

    platform_len_px = round(float(platform_len) / hs)
    platform_height = round(platform_height / terrain.vertical_scale)
    gap_depth = -round(np.random.uniform(gap_depth[0], gap_depth[1]) / terrain.vertical_scale)

    half_valid_width = round(np.random.uniform(half_valid_width[0], half_valid_width[1]) / hs)

    terrain.height_field_raw[0:platform_len_px, :] = platform_height

    gap_size_px = round(gap_size_m / hs)
    dis_x_min = round(float(x_range[0]) / hs) + gap_size_px
    dis_x_max = round(float(x_range[1]) / hs) + gap_size_px

    max_end = terrain.width - round(0.6 / hs)
    usable_px = max(0, int(max_end - platform_len_px))
    usable_m = usable_px * hs
    max_step_m = float(x_range[1]) + gap_size_m
    num_actual_gaps = int(usable_m // max_step_m) if max_step_m > 1e-9 else 0
    num_actual_gaps = max(0, num_actual_gaps)

    goal_rows = [[platform_len_px - 1, mid_y]]
    dis_x = platform_len_px
    last_dis_x = dis_x
    for _ in range(num_actual_gaps):
        rand_x = np.random.randint(dis_x_min, dis_x_max + 1)
        next_x = min(dis_x + rand_x, max_end)
        if next_x <= dis_x:
            next_x = min(dis_x + 1, max_end)
        rand_y = np.random.randint(dis_y_min, dis_y_max + 1) if dis_y_min < dis_y_max else dis_y_min

        if not flat:
            terrain.height_field_raw[next_x - gap_size_px // 2 : next_x + gap_size_px // 2, :] = gap_depth

        left = max(0, mid_y + rand_y - half_valid_width)
        right = min(terrain.length, mid_y + rand_y + half_valid_width)
        terrain.height_field_raw[last_dis_x:next_x, :left] = gap_depth
        terrain.height_field_raw[last_dis_x:next_x, right:] = gap_depth

        goal_rows.append([(last_dis_x + next_x) // 2, mid_y + rand_y])
        last_dis_x = next_x
        dis_x = next_x
        if dis_x >= max_end:
            break

    # Final runout after the last gap: flat ground, no waypoint.
    if dis_x < max_end:
        terrain.height_field_raw[dis_x:max_end, :] = platform_height

    terrain.goals = np.asarray(goal_rows, dtype=np.float32) * hs

    # terrain.height_field_raw[:, :] = 0
    # pad edges
    pad_width = int(pad_width // terrain.horizontal_scale)
    pad_height = int(pad_height // terrain.vertical_scale)
    terrain.height_field_raw[:, :pad_width] = pad_height
    terrain.height_field_raw[:, -pad_width:] = pad_height
    terrain.height_field_raw[:pad_width, :] = pad_height
    terrain.height_field_raw[-pad_width:, :] = pad_height


def parkour_hurdle_terrain(
    terrain,
    platform_len=2.5,
    platform_height=0.0,
    num_stones=8,
    stone_len=0.3,
    x_range=[1.5, 2.4],
    y_range=[-0.4, 0.4],
    half_valid_width=[0.4, 0.8],
    hurdle_height_range=[0.2, 0.3],
    pad_width=0.1,
    pad_height=0.5,
    flat=False,
):
    goals = np.zeros((num_stones + 2, 2))
    # terrain.height_field_raw[:] = -200

    mid_y = terrain.length // 2  # length is actually y width

    dis_x_min = round(x_range[0] / terrain.horizontal_scale)
    dis_x_max = round(x_range[1] / terrain.horizontal_scale)
    dis_y_min = round(y_range[0] / terrain.horizontal_scale)
    dis_y_max = round(y_range[1] / terrain.horizontal_scale)

    # half_valid_width = round(np.random.uniform(y_range[1]+0.2, y_range[1]+1) / terrain.horizontal_scale)
    half_valid_width = round(
        np.random.uniform(half_valid_width[0], half_valid_width[1]) / terrain.horizontal_scale
    )
    hurdle_height_max = round(hurdle_height_range[1] / terrain.vertical_scale)
    hurdle_height_min = round(hurdle_height_range[0] / terrain.vertical_scale)

    platform_len = round(platform_len / terrain.horizontal_scale)
    platform_height = round(platform_height / terrain.vertical_scale)
    terrain.height_field_raw[0:platform_len, :] = platform_height

    stone_len = round(stone_len / terrain.horizontal_scale)
    # stone_width = round(stone_width / terrain.horizontal_scale)

    # incline_height = round(incline_height / terrain.vertical_scale)
    # last_incline_height = round(last_incline_height / terrain.vertical_scale)

    dis_x = platform_len
    goals[0] = [platform_len - 1, mid_y]
    for i in range(num_stones):
        rand_x = np.random.randint(dis_x_min, dis_x_max)
        if dis_y_min < dis_y_max:
            rand_y = int(np.random.randint(dis_y_min, dis_y_max + 1))
        else:
            rand_y = int(dis_y_min)
        dis_x += rand_x
        if not flat:
            terrain.height_field_raw[dis_x - stone_len // 2 : dis_x + stone_len // 2,] = np.random.randint(
                hurdle_height_min, hurdle_height_max
            )
            terrain.height_field_raw[
                dis_x - stone_len // 2 : dis_x + stone_len // 2, : mid_y + rand_y - half_valid_width
            ] = 0
            terrain.height_field_raw[
                dis_x - stone_len // 2 : dis_x + stone_len // 2, mid_y + rand_y + half_valid_width :
            ] = 0
        goals[i + 1] = [dis_x - rand_x // 2, mid_y + rand_y]
    final_dis_x = dis_x + np.random.randint(dis_x_min, dis_x_max)
    if final_dis_x > terrain.width:
        final_dis_x = terrain.width - 0.5 // terrain.horizontal_scale
    goals[-1] = [final_dis_x, mid_y]

    terrain.goals = goals * terrain.horizontal_scale

    # terrain.height_field_raw[:, :max(mid_y-half_valid_width, 0)] = 0
    # terrain.height_field_raw[:, min(mid_y+half_valid_width, terrain.height_field_raw.shape[1]):] = 0
    # terrain.height_field_raw[:, :] = 0
    # pad edges
    pad_width = int(pad_width // terrain.horizontal_scale)
    pad_height = int(pad_height // terrain.vertical_scale)
    terrain.height_field_raw[:, :pad_width] = pad_height
    terrain.height_field_raw[:, -pad_width:] = pad_height
    terrain.height_field_raw[:pad_width, :] = pad_height
    terrain.height_field_raw[-pad_width:, :] = pad_height


def parkour_step_terrain(
    terrain,
    platform_len=3.0,
    platform_height=0.0,
    num_stones=8,
    #    x_range=[1.5, 2.4],
    x_range=[0.2, 0.4],
    y_range=[-0.15, 0.15],
    half_valid_width=[0.45, 0.5],
    step_height=0.2,
    pad_width=0.1,
    pad_height=0.5,
):
    goals = np.zeros((num_stones + 2, 2))
    mid_y = terrain.length // 2  # length is actually y width

    step_height_m = float(step_height)
    dis_x_min = round((x_range[0] + step_height_m) / terrain.horizontal_scale)
    dis_y_min = round(y_range[0] / terrain.horizontal_scale)
    dis_y_max = round(y_range[1] / terrain.horizontal_scale)

    step_height = round(step_height_m / terrain.vertical_scale)

    half_valid_width = round(
        np.random.uniform(half_valid_width[0], half_valid_width[1]) / terrain.horizontal_scale
    )

    platform_len = round(platform_len / terrain.horizontal_scale)
    platform_height = round(platform_height / terrain.vertical_scale)
    terrain.height_field_raw[0:platform_len, :] = platform_height

    dis_x = platform_len
    max_end = terrain.width - round(0.6 / terrain.horizontal_scale)
    stair_height = platform_height
    goals[0] = [platform_len - round(1 / terrain.horizontal_scale), mid_y]
    max_stair_height = platform_height + 10 * step_height
    goal_idx = 1

    def _apply_corridor(x_start, x_end, center_y):
        left = max(0, center_y - half_valid_width)
        right = min(terrain.length, center_y + half_valid_width)
        terrain.height_field_raw[x_start:x_end, :left] = 0
        terrain.height_field_raw[x_start:x_end, right:] = 0

    # Randomize plateau lengths while preserving an ascent half and a descent half.
    # The last remainder may be merged into the previous segment so all generated
    # segments stay paired for the up/down structure.
    place_len_px = max(0, int(max_end - platform_len))
    seg_min_px = max(1, round(float(x_range[0]) / terrain.horizontal_scale))
    seg_max_px = max(seg_min_px, round(float(x_range[1]) / terrain.horizontal_scale))
    seg_lengths_px = []
    remaining_px = place_len_px
    prefer_high = np.random.rand() < 0.5
    while remaining_px >= 2 * seg_min_px:
        first_upper = min(seg_max_px, remaining_px - seg_min_px)
        first_len_px = (
            _sample_edge_biased_int(seg_min_px, first_upper, prefer_high=prefer_high)
            if first_upper > seg_min_px
            else seg_min_px
        )
        remaining_px -= first_len_px

        second_upper = min(seg_max_px, remaining_px)
        second_len_px = (
            _sample_edge_biased_int(seg_min_px, second_upper, prefer_high=not prefer_high)
            if second_upper > seg_min_px
            else seg_min_px
        )
        remaining_px -= second_len_px

        seg_lengths_px.extend([first_len_px, second_len_px])
    if remaining_px > 0 and seg_lengths_px:
        seg_lengths_px[-1] += remaining_px
    elif remaining_px > 0:
        seg_lengths_px.append(remaining_px)
    if len(seg_lengths_px) % 2 == 1:
        if len(seg_lengths_px) > 1:
            seg_lengths_px[-2] += seg_lengths_px[-1]
            seg_lengths_px = seg_lengths_px[:-1]
        else:
            seg_lengths_px = []
    n_half = len(seg_lengths_px) // 2

    for i in range(n_half):
        seg_len_px = seg_lengths_px[i]
        next_x = min(dis_x + seg_len_px, max_end)
        if next_x <= dis_x:
            break
        rand_y = np.random.randint(dis_y_min, dis_y_max + 1) if dis_y_min < dis_y_max else dis_y_min
        center_y = mid_y + rand_y
        stair_height = min(stair_height + step_height, max_stair_height)
        terrain.height_field_raw[dis_x:next_x, :] = stair_height
        _apply_corridor(dis_x, next_x, center_y)
        if goal_idx <= num_stones:
            goals[goal_idx] = [(dis_x + next_x) // 2, center_y]
            goal_idx += 1
        dis_x = next_x

    for j in range(n_half):
        seg_len_px = seg_lengths_px[n_half + j]
        next_x = min(dis_x + seg_len_px, max_end)
        if next_x <= dis_x:
            break
        rand_y = np.random.randint(dis_y_min, dis_y_max + 1) if dis_y_min < dis_y_max else dis_y_min
        center_y = mid_y + rand_y
        stair_height = max(stair_height - step_height, platform_height)
        terrain.height_field_raw[dis_x:next_x, :] = stair_height
        _apply_corridor(dis_x, next_x, center_y)
        if goal_idx <= num_stones:
            goals[goal_idx] = [(dis_x + next_x) // 2, center_y]
            goal_idx += 1
        dis_x = next_x

    if goal_idx <= num_stones:
        goals[goal_idx : num_stones + 1] = [dis_x, mid_y]

    final_dis_x = dis_x + max(dis_x_min, round(0.4 / terrain.horizontal_scale))
    if final_dis_x > terrain.width:
        final_dis_x = terrain.width - 0.5 // terrain.horizontal_scale
    goals[-1] = [final_dis_x, mid_y]

    terrain.goals = goals * terrain.horizontal_scale

    # terrain.height_field_raw[:, :max(mid_y-half_valid_width, 0)] = 0
    # terrain.height_field_raw[:, min(mid_y+half_valid_width, terrain.height_field_raw.shape[1]):] = 0
    # terrain.height_field_raw[:, :] = 0
    # pad edges
    pad_width = int(pad_width // terrain.horizontal_scale)
    pad_height = int(pad_height // terrain.vertical_scale)
    terrain.height_field_raw[:, :pad_width] = pad_height
    terrain.height_field_raw[:, -pad_width:] = pad_height
    terrain.height_field_raw[:pad_width, :] = pad_height
    terrain.height_field_raw[-pad_width:, :] = pad_height


def parkour_staircase_terrain(
    terrain,
    platform_len=2.5,
    platform_height=0.0,
    num_stones=8,
    steps_per_group=4,
    step_width=0.26,
    mid_platform_len=1.0,
    y_range=[-0.15, 0.15],
    half_valid_width=[0.45, 0.5],
    group_gap_range=[0.0, 0.0],
    step_height=0.15,
    pad_width=0.1,
    pad_height=0.5,
):
    goals = np.zeros((num_stones + 2, 2))
    mid_y = terrain.length // 2

    step_width_px = round(step_width / terrain.horizontal_scale)
    group_width_px = step_width_px * steps_per_group
    max_end = terrain.width - round(0.6 / terrain.horizontal_scale)
    dis_y_min = round(y_range[0] / terrain.horizontal_scale)
    dis_y_max = round(y_range[1] / terrain.horizontal_scale)
    gap_min_px = max(0, round(group_gap_range[0] / terrain.horizontal_scale))
    gap_max_px = max(gap_min_px, round(group_gap_range[1] / terrain.horizontal_scale))

    step_height_px = round(step_height / terrain.vertical_scale)

    half_valid_width = round(
        np.random.uniform(half_valid_width[0], half_valid_width[1]) / terrain.horizontal_scale
    )

    platform_len = round(platform_len / terrain.horizontal_scale)
    platform_height = round(platform_height / terrain.vertical_scale)
    terrain.height_field_raw[0:platform_len, :] = platform_height

    dis_x = platform_len
    stair_height = 0
    goals[0] = [platform_len - round(1 / terrain.horizontal_scale), mid_y]
    # Build staircase in three phases:
    # front half ascending groups -> enlarged middle platform -> back half descending groups.
    up_groups_target = max(1, num_stones // 2)
    down_groups_target = up_groups_target
    # "Slightly larger than Go2W": keep at least 0.9 m.
    mid_platform_len_px = max(
        round(0.9 / terrain.horizontal_scale), round(mid_platform_len / terrain.horizontal_scale)
    )
    mid_start_x = int(np.clip(terrain.width * 0.5 - mid_platform_len_px * 0.5, platform_len, max_end - 1))
    mid_end_x = int(min(mid_start_x + mid_platform_len_px, max_end))

    goal_idx = 1

    def _apply_corridor(x_start, x_end, center_y):
        left = max(0, center_y - half_valid_width)
        right = min(terrain.length, center_y + half_valid_width)
        terrain.height_field_raw[x_start:x_end, :left] = 0
        terrain.height_field_raw[x_start:x_end, right:] = 0
        return left, right

    # Front half: ascending groups.
    up_groups_done = 0
    for _ in range(up_groups_target):
        if dis_x >= mid_start_x or dis_x >= max_end:
            break
        rand_y = np.random.randint(dis_y_min, dis_y_max + 1) if dis_y_min < dis_y_max else dis_y_min
        center_y = mid_y + rand_y
        group_start_x = dis_x
        for _ in range(steps_per_group):
            if dis_x >= mid_start_x or dis_x >= max_end:
                break
            stair_height += step_height_px
            step_end = min(dis_x + step_width_px, mid_start_x, max_end)
            terrain.height_field_raw[dis_x:step_end, :] = stair_height
            dis_x = step_end
        left, right = _apply_corridor(group_start_x, dis_x, center_y)
        if goal_idx <= num_stones:
            goals[goal_idx] = [group_start_x + (dis_x - group_start_x) // 2, center_y]
            goal_idx += 1
        if dis_x < mid_start_x and gap_max_px > 0:
            rand_gap = _sample_edge_biased_int(gap_min_px, gap_max_px)
            gap_end_x = min(dis_x + rand_gap, mid_start_x)
            terrain.height_field_raw[dis_x:gap_end_x, :] = stair_height
            terrain.height_field_raw[dis_x:gap_end_x, :left] = 0
            terrain.height_field_raw[dis_x:gap_end_x, right:] = 0
            dis_x = gap_end_x
        up_groups_done += 1

    # Middle platform.
    if dis_x < mid_start_x:
        terrain.height_field_raw[dis_x:mid_start_x, :] = stair_height
        _apply_corridor(dis_x, mid_start_x, mid_y)
        dis_x = mid_start_x
    if dis_x < mid_end_x:
        terrain.height_field_raw[dis_x:mid_end_x, :] = stair_height
        _apply_corridor(dis_x, mid_end_x, mid_y)
        dis_x = mid_end_x

    # Back half: descending groups.
    # Enforce equal number of descending groups with ascending groups.
    down_groups_target = min(down_groups_target, up_groups_done)
    min_stair_height = platform_height  # do not allow stairs to go below ground platform.
    for _ in range(down_groups_target):
        if dis_x >= max_end:
            break
        rand_y = np.random.randint(dis_y_min, dis_y_max + 1) if dis_y_min < dis_y_max else dis_y_min
        center_y = mid_y + rand_y
        group_start_x = dis_x
        for _ in range(steps_per_group):
            if dis_x >= max_end:
                break
            stair_height = max(stair_height - step_height_px, min_stair_height)
            step_end = min(dis_x + step_width_px, max_end)
            terrain.height_field_raw[dis_x:step_end, :] = stair_height
            dis_x = step_end
        left, right = _apply_corridor(group_start_x, dis_x, center_y)
        if goal_idx <= num_stones:
            goals[goal_idx] = [group_start_x + (dis_x - group_start_x) // 2, center_y]
            goal_idx += 1
        if dis_x < max_end and gap_max_px > 0:
            rand_gap = _sample_edge_biased_int(gap_min_px, gap_max_px)
            gap_end_x = min(dis_x + rand_gap, max_end)
            terrain.height_field_raw[dis_x:gap_end_x, :] = stair_height
            terrain.height_field_raw[dis_x:gap_end_x, :left] = 0
            terrain.height_field_raw[dis_x:gap_end_x, right:] = 0
            dis_x = gap_end_x

    if goal_idx <= num_stones:
        goals[goal_idx : num_stones + 1] = [dis_x, mid_y]

    # Landing platform near the end.
    final_dis_x = dis_x + max(group_width_px // 2, round(mid_platform_len / terrain.horizontal_scale))
    if final_dis_x > terrain.width:
        final_dis_x = terrain.width - 0.5 // terrain.horizontal_scale
    goals[-1] = [final_dis_x, mid_y]

    terrain.goals = goals * terrain.horizontal_scale

    pad_width = int(pad_width // terrain.horizontal_scale)
    pad_height = int(pad_height // terrain.vertical_scale)
    terrain.height_field_raw[:, :pad_width] = pad_height
    terrain.height_field_raw[:, -pad_width:] = pad_height
    terrain.height_field_raw[:pad_width, :] = pad_height
    terrain.height_field_raw[-pad_width:, :] = pad_height


def parkour_wave_terrain(
    terrain,
    platform_len=2.5,
    platform_height=0.0,
    num_stones=8,
    num_waves=5,
    amplitude_range=[0.05, 0.20],
    x_range=[1.5, 2.5],
    y_range=[-0.15, 0.15],
    pad_width=0.1,
    pad_height=0.5,
):
    goals = np.zeros((num_stones + 2, 2))
    mid_y = terrain.length // 2  # length is actually y width

    dis_x_min = round(x_range[0] / terrain.horizontal_scale)
    dis_x_max = round(x_range[1] / terrain.horizontal_scale)
    dis_y_min = round(y_range[0] / terrain.horizontal_scale)
    dis_y_max = round(y_range[1] / terrain.horizontal_scale)

    platform_len_px = round(platform_len / terrain.horizontal_scale)
    platform_height_px = round(platform_height / terrain.vertical_scale)
    terrain.height_field_raw[0:platform_len_px, :] = platform_height_px

    # Apply wave only along the forward (x) direction; lateral (y) stays uniform.
    # Use += through int32 so add_roughness can stack on top without int16 overflow.
    amplitude = float(np.random.uniform(amplitude_range[0], amplitude_range[1]))
    wave_region_len = terrain.width - platform_len_px
    if wave_region_len > 4 and amplitude > 0 and num_waves > 0:
        amplitude_int = int(round(amplitude / terrain.vertical_scale))
        div_x = max(1.0, wave_region_len / (num_waves * np.pi * 2))
        xs = np.arange(0, wave_region_len, dtype=np.float32)
        wave_x = (amplitude_int * np.sin(xs / div_x)).astype(np.int16)  # shape: (wave_region_len,)
        terrain.height_field_raw[platform_len_px:, :] = (
            terrain.height_field_raw[platform_len_px:, :].astype(np.int32) + wave_x[:, None].astype(np.int32)
        ).astype(np.int16)

    dis_x = platform_len_px
    goals[0] = [platform_len_px - 1, mid_y]
    for i in range(num_stones):
        rand_x = np.random.randint(dis_x_min, dis_x_max + 1)
        rand_y = np.random.randint(dis_y_min, dis_y_max + 1) if dis_y_min < dis_y_max else dis_y_min
        dis_x += rand_x
        if dis_x >= terrain.width:
            dis_x = terrain.width - 1
        goals[i + 1] = [dis_x, mid_y + rand_y]

    final_dis_x = dis_x + np.random.randint(dis_x_min, dis_x_max)
    if final_dis_x > terrain.width:
        final_dis_x = terrain.width - 0.5 // terrain.horizontal_scale
    goals[-1] = [final_dis_x, mid_y]

    terrain.goals = goals * terrain.horizontal_scale

    # pad edges
    pad_width = int(pad_width // terrain.horizontal_scale)
    pad_height = int(pad_height // terrain.vertical_scale)
    terrain.height_field_raw[:, :pad_width] = pad_height
    terrain.height_field_raw[:, -pad_width:] = pad_height
    terrain.height_field_raw[:pad_width, :] = pad_height
    terrain.height_field_raw[-pad_width:, :] = pad_height


def parkour_crawl_terrain(
    terrain,
    platform_len=2.5,
    platform_height=0.0,
    num_stones=8,
    bar_thickness=0.2,
    bar_z_size=0.5,
    crawl_clearance_range=[0.20, 0.35],
    x_range=[1.5, 2.5],
    y_range=[-0.15, 0.15],
    bar_y_size=None,
    pad_width=0.1,
    pad_height=0.5,
):
    goals = np.zeros((num_stones + 2, 2))

    mid_y = terrain.length // 2  # length is actually y width

    dis_x_min = round(x_range[0] / terrain.horizontal_scale)
    dis_x_max = round(x_range[1] / terrain.horizontal_scale)
    dis_y_min = round(y_range[0] / terrain.horizontal_scale)
    dis_y_max = round(y_range[1] / terrain.horizontal_scale)

    platform_len = round(platform_len / terrain.horizontal_scale)
    platform_height_px = round(platform_height / terrain.vertical_scale)
    terrain.height_field_raw[0:platform_len, :] = platform_height_px

    bar_thickness_m = float(bar_thickness)
    bar_z_size_m = float(bar_z_size)
    if bar_y_size is None:
        bar_y_size_m = float(terrain.length * terrain.horizontal_scale)
    else:
        bar_y_size_m = float(bar_y_size)

    boxes = []  # list of (size_xyz_m, center_local_xyz_m); center is in sub-terrain-local meters
    dis_x = platform_len
    goals[0] = [platform_len - 1, mid_y]
    for i in range(num_stones):
        rand_x = np.random.randint(dis_x_min, dis_x_max + 1)
        rand_y = np.random.randint(dis_y_min, dis_y_max + 1) if dis_y_min < dis_y_max else dis_y_min
        dis_x += rand_x
        if dis_x >= terrain.width:
            break
        clearance = float(np.random.uniform(crawl_clearance_range[0], crawl_clearance_range[1]))
        center_x_m = dis_x * terrain.horizontal_scale
        center_y_m = (mid_y + rand_y) * terrain.horizontal_scale
        center_z_m = clearance + bar_z_size_m / 2.0
        boxes.append(
            (
                np.array([bar_thickness_m, bar_y_size_m, bar_z_size_m], dtype=np.float32),
                np.array([center_x_m, center_y_m, center_z_m], dtype=np.float32),
            )
        )
        goals[i + 1] = [dis_x, mid_y + rand_y]
    final_dis_x = dis_x + np.random.randint(dis_x_min, dis_x_max)
    if final_dis_x > terrain.width:
        final_dis_x = terrain.width - 0.5 // terrain.horizontal_scale
    goals[-1] = [final_dis_x, mid_y]

    terrain.goals = goals * terrain.horizontal_scale
    terrain.added_boxes = boxes  # consumed by Terrain.add_terrain_to_map

    # pad edges
    pad_width = int(pad_width // terrain.horizontal_scale)
    pad_height = int(pad_height // terrain.vertical_scale)
    terrain.height_field_raw[:, :pad_width] = pad_height
    terrain.height_field_raw[:, -pad_width:] = pad_height
    terrain.height_field_raw[:pad_width, :] = pad_height
    terrain.height_field_raw[-pad_width:, :] = pad_height


def pit_terrain(terrain, depth, platform_size=1.0):
    depth = int(depth / terrain.vertical_scale)
    platform_size = int(platform_size / terrain.horizontal_scale / 2)
    x1 = terrain.length // 2 - platform_size
    x2 = terrain.length // 2 + platform_size
    y1 = terrain.width // 2 - platform_size
    y2 = terrain.width // 2 + platform_size
    terrain.height_field_raw[x1:x2, y1:y2] = -depth


def half_sloped_terrain(terrain, wall_width=4, start2center=0.7, max_height=1):
    wall_width_int = max(int(wall_width / terrain.horizontal_scale), 1)
    max_height_int = int(max_height / terrain.vertical_scale)
    slope_start = int(start2center / terrain.horizontal_scale + terrain.length // 2)
    terrain_length = terrain.length
    height2width_ratio = max_height_int / wall_width_int
    xs = np.arange(slope_start, terrain_length)
    heights = (height2width_ratio * (xs - slope_start)).clip(max=max_height_int).astype(np.int16)
    terrain.height_field_raw[slope_start:terrain_length, :] = heights[:, None]
    terrain.slope_vector = np.array([wall_width_int * terrain.horizontal_scale, 0.0, max_height]).astype(
        np.float32
    )
    terrain.slope_vector /= np.linalg.norm(terrain.slope_vector)
    # print(terrain.slope_vector, wall_width)
    # import matplotlib.pyplot as plt
    # plt.imsave('test.png', terrain.height_field_raw, cmap='gray')


def half_platform_terrain(terrain, start2center=2, max_height=1):
    max_height_int = int(max_height / terrain.vertical_scale)
    slope_start = int(start2center / terrain.horizontal_scale + terrain.length // 2)
    terrain.height_field_raw[:, :] = max_height_int
    terrain.height_field_raw[-slope_start:slope_start, -slope_start:slope_start] = 0
    # print(terrain.slope_vector, wall_width)
    # import matplotlib.pyplot as plt
    # plt.imsave('test.png', terrain.height_field_raw, cmap='gray')


def stepping_stones_terrain(terrain, stone_size, stone_distance, max_height, platform_size=1.0, depth=-1):
    """
    Generate a stepping stones terrain

    Parameters:
        terrain (terrain): the terrain
        stone_size (float): horizontal size of the stepping stones [meters]
        stone_distance (float): distance between stones (i.e size of the holes) [meters]
        max_height (float): maximum height of the stones (positive and negative) [meters]
        platform_size (float): size of the flat platform at the center of the terrain [meters]
        depth (float): depth of the holes (default=-10.) [meters]
    Returns:
        terrain (SubTerrain): update terrain
    """

    def get_rand_dis_int(scale):
        return np.random.randint(
            int(-scale / terrain.horizontal_scale + 1), int(scale / terrain.horizontal_scale)
        )

    # switch parameters to discrete units
    stone_size = int(stone_size / terrain.horizontal_scale)
    stone_distance = int(stone_distance / terrain.horizontal_scale)
    max_height = int(max_height / terrain.vertical_scale)
    platform_size = int(platform_size / terrain.horizontal_scale)
    height_range = np.arange(-max_height - 1, max_height, step=1)

    start_x = 0
    start_y = 0
    terrain.height_field_raw[:, :] = int(depth / terrain.vertical_scale)
    if terrain.length >= terrain.width:
        while start_y < terrain.length:
            stop_y = min(terrain.length, start_y + stone_size)
            start_x = np.random.randint(0, stone_size)
            # fill first hole
            stop_x = max(0, start_x - stone_distance - get_rand_dis_int(0.2))
            terrain.height_field_raw[0:stop_x, start_y:stop_y] = np.random.choice(height_range)
            # fill row
            while start_x < terrain.width:
                stop_x = min(terrain.width, start_x + stone_size)
                terrain.height_field_raw[start_x:stop_x, start_y:stop_y] = np.random.choice(height_range)
                start_x += stone_size + stone_distance + get_rand_dis_int(0.2)
            start_y += stone_size + stone_distance + get_rand_dis_int(0.2)
    elif terrain.width > terrain.length:
        while start_x < terrain.width:
            stop_x = min(terrain.width, start_x + stone_size)
            start_y = np.random.randint(0, stone_size)
            # fill first hole
            stop_y = max(0, start_y - stone_distance)
            terrain.height_field_raw[start_x:stop_x, 0:stop_y] = np.random.choice(height_range)
            # fill column
            while start_y < terrain.length:
                stop_y = min(terrain.length, start_y + stone_size)
                terrain.height_field_raw[start_x:stop_x, start_y:stop_y] = np.random.choice(height_range)
                start_y += stone_size + stone_distance
            start_x += stone_size + stone_distance

    x1 = (terrain.width - platform_size) // 2
    x2 = (terrain.width + platform_size) // 2
    y1 = (terrain.length - platform_size) // 2
    y2 = (terrain.length + platform_size) // 2
    terrain.height_field_raw[x1:x2, y1:y2] = 0
    return terrain


def box_trimesh(size, center_position, rpy=np.zeros(3)):
    """Axis-aligned box represented as (vertices, triangles).
    size: float[3] xyz lengths in meters under box frame.
    center_position: float[3] xyz center position in trimesh-local frame (meters).
    """
    if not (rpy == 0).all():
        raise NotImplementedError("Only axis-aligned box trimesh is supported")

    vertices = np.empty((8, 3), dtype=np.float32)
    vertices[:] = center_position
    vertices[[0, 4, 2, 6], 0] -= size[0] / 2
    vertices[[1, 5, 3, 7], 0] += size[0] / 2
    vertices[[0, 1, 2, 3], 1] -= size[1] / 2
    vertices[[4, 5, 6, 7], 1] += size[1] / 2
    vertices[[2, 3, 6, 7], 2] -= size[2] / 2
    vertices[[0, 1, 4, 5], 2] += size[2] / 2

    triangles = -np.ones((12, 3), dtype=np.uint32)
    triangles[0] = [0, 2, 1]
    triangles[1] = [1, 2, 3]
    triangles[2] = [0, 4, 2]
    triangles[3] = [2, 4, 6]
    triangles[4] = [4, 5, 6]
    triangles[5] = [5, 7, 6]
    triangles[6] = [1, 3, 5]
    triangles[7] = [3, 7, 5]
    triangles[8] = [0, 1, 4]
    triangles[9] = [1, 5, 4]
    triangles[10] = [2, 6, 3]
    triangles[11] = [3, 6, 7]
    return vertices, triangles


def combine_trimeshes(trimesh_a, trimesh_b):
    """Concatenate two (vertices, triangles) meshes into one."""
    va, ta = trimesh_a
    vb, tb = trimesh_b
    tb_shifted = tb + va.shape[0]
    vertices = np.concatenate((va, vb), axis=0).astype(np.float32)
    triangles = np.concatenate((ta, tb_shifted), axis=0).astype(np.uint32)
    return vertices, triangles


def convert_heightfield_to_trimesh_delatin(
    height_field_raw, horizontal_scale, vertical_scale, max_error=0.01
):
    mesh = Delatin(np.flip(height_field_raw, axis=1).T, z_scale=vertical_scale, max_error=max_error)
    vertices = np.zeros_like(mesh.vertices)
    vertices[:, :2] = mesh.vertices[:, :2] * horizontal_scale
    vertices[:, 2] = mesh.vertices[:, 2]
    return vertices, mesh.triangles


def convert_heightfield_to_trimesh(height_field_raw, horizontal_scale, vertical_scale, slope_threshold=None):
    """
    Convert a heightfield array to a triangle mesh represented by vertices and triangles.
    Optionally, corrects vertical surfaces above the provide slope threshold:

        If (y2-y1)/(x2-x1) > slope_threshold -> Move A to A' (set x1 = x2). Do this for all directions.
                   B(x2,y2)
                  /|
                 / |
                /  |
        (x1,y1)A---A'(x2',y1)

    Parameters:
        height_field_raw (np.array): input heightfield
        horizontal_scale (float): horizontal scale of the heightfield [meters]
        vertical_scale (float): vertical scale of the heightfield [meters]
        slope_threshold (float): the slope threshold above which surfaces are made vertical. If None no correction is applied (default: None)
    Returns:
        vertices (np.array(float)): array of shape (num_vertices, 3). Each row represents the location of each vertex [meters]
        triangles (np.array(int)): array of shape (num_triangles, 3). Each row represents the indices of the 3 vertices connected by this triangle.
    """
    hf = height_field_raw
    num_rows = hf.shape[0]
    num_cols = hf.shape[1]

    y = np.linspace(0, (num_cols - 1) * horizontal_scale, num_cols)
    x = np.linspace(0, (num_rows - 1) * horizontal_scale, num_rows)
    yy, xx = np.meshgrid(y, x)

    if slope_threshold is not None:
        slope_threshold *= horizontal_scale / vertical_scale
        move_x = np.zeros((num_rows, num_cols))
        move_y = np.zeros((num_rows, num_cols))
        move_corners = np.zeros((num_rows, num_cols))
        move_x[: num_rows - 1, :] += hf[1:num_rows, :] - hf[: num_rows - 1, :] > slope_threshold
        move_x[1:num_rows, :] -= hf[: num_rows - 1, :] - hf[1:num_rows, :] > slope_threshold
        move_y[:, : num_cols - 1] += hf[:, 1:num_cols] - hf[:, : num_cols - 1] > slope_threshold
        move_y[:, 1:num_cols] -= hf[:, : num_cols - 1] - hf[:, 1:num_cols] > slope_threshold
        move_corners[: num_rows - 1, : num_cols - 1] += (
            hf[1:num_rows, 1:num_cols] - hf[: num_rows - 1, : num_cols - 1] > slope_threshold
        )
        move_corners[1:num_rows, 1:num_cols] -= (
            hf[: num_rows - 1, : num_cols - 1] - hf[1:num_rows, 1:num_cols] > slope_threshold
        )
        xx += (move_x + move_corners * (move_x == 0)) * horizontal_scale
        yy += (move_y + move_corners * (move_y == 0)) * horizontal_scale

    # create triangle mesh vertices and triangles from the heightfield grid
    vertices = np.zeros((num_rows * num_cols, 3), dtype=np.float32)
    vertices[:, 0] = xx.flatten()
    vertices[:, 1] = yy.flatten()
    vertices[:, 2] = hf.flatten() * vertical_scale
    triangles = -np.ones((2 * (num_rows - 1) * (num_cols - 1), 3), dtype=np.uint32)
    for i in range(num_rows - 1):
        ind0 = np.arange(0, num_cols - 1) + i * num_cols
        ind1 = ind0 + 1
        ind2 = ind0 + num_cols
        ind3 = ind2 + 1
        start = 2 * i * (num_cols - 1)
        stop = start + 2 * (num_cols - 1)
        triangles[start:stop:2, 0] = ind0
        triangles[start:stop:2, 1] = ind3
        triangles[start:stop:2, 2] = ind1
        triangles[start + 1 : stop : 2, 0] = ind0
        triangles[start + 1 : stop : 2, 1] = ind2
        triangles[start + 1 : stop : 2, 2] = ind3

    return vertices, triangles, move_x != 0
