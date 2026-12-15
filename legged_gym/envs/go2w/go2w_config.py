from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO

# Go2W has 12 leg joints and four independently driven wheels.


class Go2WParkourCfg(LeggedRobotCfg):
    class env(LeggedRobotCfg.env):
        num_envs = 4096
        num_actions = 16

        # Proprioception includes 9 body, command and terrain signals plus 16 positions,
        # 16 velocities and 16 previous actions.
        #           = 3 + 2 + 1 + 3 + 16 + 16 + 16 = 57
        n_proprio = 57

        # Privileged training scan with 16 longitudinal and 11 lateral samples.
        n_scan = 176

        # The velocity estimator predicts the three base velocity components.
        n_priv = 3

        # Latent targets include mass, friction, motor strengths and foot contacts.
        n_priv_latent = 4 + 1 + 16 + 16 + 4

        history_len = 10

        # = 57 + 176 + 3 + 41 + 10*57 = 847
        num_observations = n_proprio + n_scan + n_priv + n_priv_latent + history_len * n_proprio

        num_privileged_obs = None
        env_spacing = 3.0
        send_timeouts = True
        episode_length_s = 20

        history_encoding = True
        include_foot_contacts = True
        # Keep these two proprio slots for checkpoint compatibility, but zero
        # them by default to avoid terrain-ID shortcut overfitting.
        use_terrain_obs_flags = True

        randomize_start_pos = False
        randomize_start_yaw = False
        rand_yaw_range = 0.2
        randomize_start_y = False
        rand_y_range = 0.3

        randomize_start_pitch = False
        rand_pitch_range = 1.6

        contact_buf_len = 100

        next_goal_threshold = 0.2
        reach_goal_delay = 0.1
        num_future_goal_obs = 2

        # Log curriculum progress / move_up|down / termination cause (per terrain in runner).
        log_curriculum_diag = True

    class cts:
        enabled = False
        # Full STS default: every env is a depth-student env. Before the ramp,
        # all actors still interact through scan_encoder latent; teacher is the
        # latent target, not a separate env block.
        teacher_env_ratio = 0.0
        student_depth_enabled = True
        distill_loss_coef = 1.0
        depth_distill_loss_coef = 1.0
        store_depth_in_rollout = False
        # Four-stage scan-to-depth schedule for resume-from-scan training:
        # 1) [0, sts_student_start_iter): all envs use scan_encoder latent for actor/env interaction;
        #    depth_encoder only learns the scan latent target.
        # 2) [sts_student_start_iter, + sts_student_ramp_iters): STS ramps the fraction of envs whose
        #    actor receives depth_encoder latent up to sts_student_final_ratio.
        # 3) [full_depth_actor_after_iter, depth.mask.curriculum_switch_iter): all envs use depth_encoder
        #    latent, scan_encoder is frozen and only provides the distillation target.
        # 4) [depth.mask.curriculum_switch_iter, ...): depth mask curriculum starts.
        default_num_envs = 4096
        max_student_envs_with_depth = default_num_envs
        depth_clear_fraction = 1.0  # no fixed fullmask split before curriculum switch
        use_depth_mask_curriculum = True
        depth_ae_enabled = True
        depth_ae_learning_rate = 1e-4
        depth_ae_loss_coef = 1.0
        depth_ae_latent_dim = 32
        depth_ae_minibatch = 512  # AE backward chunk size (full batch OOM at 4096 envs)
        fullmask_terrain_dict = {
            "parkour_flat": 0.4,
            "parkour_staircase": 0.3,
            "parkour_step": 0.3,
        }
        # Teacher/scan path: refresh scan_encoder latent at depth.update_interval (10Hz), hold between.
        # Critic still uses full 50Hz obs (raw 176-d scan unchanged).
        teacher_scan_latent_hold = True
        # Scan-to-depth STS: student envs ramp from scan latent to depth latent.
        sts_enabled = True
        sts_student_start_iter = 3000
        sts_student_ramp_iters = 2000
        sts_student_final_ratio = 1.0
        full_depth_actor_after_iter = sts_student_start_iter + sts_student_ramp_iters
        scan_encoder_freeze_from_start = False
        scan_encoder_freeze_after_iter = full_depth_actor_after_iter

    class init_state(LeggedRobotCfg.init_state):
        pos = [0.0, 0.0, 0.5]

        default_joint_angles = {  # = target angles [rad] when action = 0.0
            "FL_hip_joint": 0.0,  # [rad]
            "FR_hip_joint": 0.0,  # [rad]
            "RL_hip_joint": 0.0,  # [rad]
            "RR_hip_joint": 0.0,  # [rad]
            "FL_thigh_joint": 0.8,  # [rad]
            "FR_thigh_joint": 0.8,  # [rad]
            "RL_thigh_joint": 0.8,  # [rad]
            "RR_thigh_joint": 0.8,  # [rad]
            "FL_calf_joint": -1.5,  # [rad]
            "FR_calf_joint": -1.5,  # [rad]
            "RL_calf_joint": -1.5,  # [rad]
            "RR_calf_joint": -1.5,  # [rad]
            "FL_foot_joint": 0.0,  # [rad]
            "FR_foot_joint": 0.0,  # [rad]
            "RL_foot_joint": 0.0,  # [rad]
            "RR_foot_joint": 0.0,  # [rad]
        }

    class control(LeggedRobotCfg.control):
        # Use position targets on legs and velocity targets on wheels.
        control_type = "P"
        urdf_limit_scale = 1.0

        # Wheel stiffness is zero. Wheel damping controls the response to velocity targets.
        stiffness = {
            "hip_joint": 40.0,
            "thigh_joint": 40.0,
            "calf_joint": 40.0,
            "foot_joint": 0.0,
        }
        damping = {
            "hip_joint": 1.0,
            "thigh_joint": 1.0,
            "calf_joint": 1.0,
            "foot_joint": 0.5,
        }

        action_scale = 0.25
        vel_scale = 10.0

        # Four simulation steps of 5 ms give a policy update rate of 50 Hz.
        decimation = 4

    class asset(LeggedRobotCfg.asset):
        file = "{LEGGED_GYM_ROOT_DIR}/resources/robots/go2w_30_unitree/urdf/go2w.urdf"
        name = "go2w"
        foot_name = "foot"
        wheel_name = ["foot"]
        wheel_armature_add = 0.001
        penalize_contacts_on = ["thigh", "calf"]
        # terminate_after_contacts_on = ['base', 'cam_collision_block', 'Head_upper']
        terminate_after_contacts_on = ["base"]
        self_collisions = 0  # 1 to disable, 0 to enable...bitwise filter "base","calf","hip","thigh"

    class commands(LeggedRobotCfg.commands):
        curriculum = False
        max_curriculum = 1.0
        num_commands = 4  # lin_vel_x, lin_vel_y, ang_vel_yaw, heading
        resampling_time = 6.0
        heading_command = True

        lin_vel_clip = 0.2
        ang_vel_clip = 0.4

        class ranges:
            lin_vel_x = [0.0, 1.5]  # [m/s]
            lin_vel_y = [0.0, 0.0]  # [m/s]
            ang_vel_yaw = [0, 0]  # [rad/s]
            heading = [0, 0]

        class max_ranges:
            lin_vel_x = [0.0, 1.0]  # [m/s] includes zero-velocity from training start (lin_vel_clip deadzone)
            lin_vel_y = [-0.3, 0.3]  # [m/s]
            ang_vel_yaw = [-0, 0]  # [rad/s]
            heading = [-1.6, 1.6]

        # Zero-velocity sampling from iter 0 via max_ranges; set True to restore phased [0.3,1.0]->[0,1.0]
        zero_vel_curriculum = False
        zero_vel_switch_iter = 5000

        class phase1_ranges:
            lin_vel_x = [0.0, 1.0]

        class phase2_ranges:
            lin_vel_x = [0.0, 1.0]

        # parkour_gap (idx 19): keep the existing forward-command floor.
        # parkour_step uses the dedicated zero-command / edge-guard logic below.
        min_lin_vel_x_terrain = 0.5
        min_lin_vel_x_terrain_idxs = (19,)

        # parkour_step (idx 18): cap at 0.8 m/s, map sampled x < 0.3 to an
        # exact zero command, then override to >= 0.5 m/s inside the edge guard.
        step_terrain_idx = 18
        step_max_lin_vel_x = 0.8
        step_zero_command_threshold = 0.3
        step_edge_guard_min_lin_vel_x = 0.5

        # parkour_flat (idx 17): world-frame heading commands, independent of
        # waypoint guidance.  Heading zero is the forward (+x) track direction.
        flat_terrain_idx = 17
        flat_heading_range = [-1.2, 1.2]
        flat_command_resampling_time = 2.0
        flat_edge_margin = 1.0
        flat_success_progress = 0.90
        flat_curriculum_down_progress = 0.40
        # Terrain.add_terrain_to_map spawns each robot 1 m from the sub-terrain
        # start; progress is measured from this spawn line to the end line.
        flat_spawn_x_offset = 1.0

        waypoint_delta = 0.7

    class depth(LeggedRobotCfg.depth):
        use_camera = False
        use_warp = True

        position = [0.31, 0, 0.09]
        angle = [8, 12]

        horizontal_fov = 87
        near_clip = 0
        far_clip = 2
        original = (106, 60)
        resized = (85, 55)  # W, H — encoder input 55×85; 5×5 patch grid → 11×17 px per patch
        update_interval = 5
        buffer_len = 2

        randomize_camera_position = True
        camera_position_radius = 0.002

        class mask:
            d_fill = -1.0
            patch_grid = (5, 5)  # 5×5 spatial patches on 55×85 depth
            num_patches = 25
            patch_size = None  # derived from depth size / patch_grid when needed
            # Post-switch bucket ratios (sum to 1.0; gap terrain always overrides to clear).
            always_clear_fraction = 0.25
            always_fullmask_fraction = 0.25
            mask_fraction_min = 0.05  # random 50% bucket: masked patch count in [5%, 60%]
            mask_fraction_max = 0.60
            resample_interval_s = 3.0
            curriculum_switch_iter = 7000
            proprio_hist_len = 5
            # terrain difficulty >= threshold → never fullmask (partial mask still allowed).
            fullmask_exempt_terrains = {}

    class terrain:
        mesh_type = "trimesh"  # "heightfield" # none, plane, heightfield or trimesh
        hf2mesh_method = "grid"  # grid or fast
        max_error = 0.1  # for fast
        max_error_camera = 2

        y_range = [-0.2, 0.2]
        # Per-terrain lateral offsets in meters override y_range.
        y_range_by_terrain = {
            "parkour_gap": [-0.0, 0.0],
            "parkour_flat": [-0.2, 0.2],
            "parkour_step": [-0.0, 0.0],
            "parkour_staircase": [-0.1, 0.1],
        }

        edge_width_thresh = 0.05
        # Horizontal half-width of the parkour_step edge guard.  The terrain
        # builder pre-dilates its x-edge mask by this radius for GPU lookup.
        step_edge_guard_distance = 0.7
        horizontal_scale = 0.05  # [m] influence computation time by a lot
        horizontal_scale_camera = 0.1
        vertical_scale = 0.005  # [m]
        border_size = 5  # [m]
        height = [0.02, 0.06]
        simplify_grid = False  # False (~26M tris) segfaults in PhysX GPU add_triangle_mesh on 10x40 grid
        gap_size = [0.02, 0.1]
        stepping_stone_distance = [0.02, 0.08]
        downsampled_scale = 0.075
        curriculum = True

        all_vertical = False
        no_flat = True

        static_friction = 1.0
        dynamic_friction = 1.0
        restitution = 0.0
        measure_heights = True
        # This grid must yield exactly env.n_scan samples.
        measured_points_x = [
            -0.45,
            -0.3,
            -0.15,
            0,
            0.15,
            0.3,
            0.45,
            0.6,
            0.75,
            0.9,
            1.05,
            1.2,
            1.35,
            1.5,
            1.65,
            1.8,
        ]
        measured_points_y = [-0.75, -0.6, -0.45, -0.3, -0.15, 0.0, 0.15, 0.3, 0.45, 0.6, 0.75]
        measure_horizontal_noise = 0.0

        selected = False  # select a unique terrain type and pass all arguments
        terrain_kwargs = None  # Dict of arguments for selected terrain
        max_init_terrain_level = 5  # starting curriculum state
        terrain_length = 18.0
        terrain_width = 4
        num_rows = 10  # number of terrain rows (levels)  # spreaded is benifitiall !
        num_cols = 40  # number of terrain cols (types)

        terrain_dict = {
            "smooth slope": 0.0,
            "rough slope up": 0.0,
            "rough slope down": 0.0,
            "rough stairs up": 0.0,
            "rough stairs down": 0.0,
            "discrete": 0.0,
            "stepping stones": 0.0,
            "gaps": 0.0,
            "smooth flat": 0,
            "pit": 0.0,
            "wall": 0.0,
            "platform": 0.0,
            "large stairs up": 0.0,
            "large stairs down": 0.0,
            "parkour": 0.0,
            "parkour_hurdle": 0.0,
            "parkour_flat": 0.1,
            "parkour_step": 0.3,
            "parkour_gap": 0.4,
            "parkour_staircase": 0.2,
            "parkour_crawl": 0.0,
            "parkour_wave": 0.0,
        }
        terrain_proportions = list(terrain_dict.values())

        # trimesh only:
        slope_treshold = 1.5  # slopes above this threshold will be corrected to vertical surfaces
        origin_zero_z = True

        # num_goals is inferred from terrain geometry in Terrain._auto_num_goals().

    class domain_rand(LeggedRobotCfg.domain_rand):
        # Randomize control latency within one policy step.
        randomize_action_latency = True
        latency_range = [0.0, 0.02]  # seconds
        # PPO learning iteration index: latency is off for it < this, on for it >= this (training only).
        action_latency_start_iteration = 0

    class normalization:
        class obs_scales:
            lin_vel = 2.0
            ang_vel = 0.25
            dof_pos = 1.0
            dof_vel = 0.05
            height_measurements = 5.0

        clip_observations = 100.0
        # Legacy unified action clip (kept for backward compatibility fallback).
        clip_actions = 4.5
        # Separate clips:
        # - legged actions are clipped in post-action-scale domain (same semantics as legacy clip_actions)
        # - wheel actions are clipped directly in raw policy-action domain
        clip_legged_action = 20.0
        clip_wheel_action = 20.0

    class rewards:
        class scales:
            # tracking rewards
            termination = -1.0
            tracking_goal_vel = 2.0
            tracking_yaw = 1.0
            # regularization rewards
            lin_vel_z = -1.0
            ang_vel_xy = -0.05
            orientation = -1.0
            dof_acc = -2.5e-7
            wheel_acc = -2.5e-7
            collision = -5.0
            action_rate = -0.01
            delta_torques = -1.0e-7
            torques = -2.0e-4
            #  power = -1.e-5
            torque_limits = -0.7
            dof_vel_limits = -0.7
            dof_pos_limits = -3.0
            hip_pos = -0.31
            dof_error = -0.04
            feet_stumble = -1.0
            feet_edge = -0.5
            dof_vel = -1.0e-5
            # wheel_vel = -1.e-6

        only_positive_rewards = (
            False  # if true negative total rewards are clipped at zero (avoids early termination problems)
        )
        tracking_sigma = 0.25  # tracking reward = exp(-error^2/sigma)
        zero_vel_cmd_eps = 1e-3  # |cx| below this uses 1/(1+||v||) in tracking_goal_vel
        soft_dof_pos_limit = 0.98  # percentage of urdf limits, values above this limit are penalized
        soft_dof_vel_limit = 0.98
        soft_torque_limit = 0.98
        base_height_target = 0.42
        max_contact_force = 100.0  # forces above this value are penalized


class GO2WRoughCfgPPO(LeggedRobotCfgPPO):
    class policy(LeggedRobotCfgPPO.policy):
        # scan_encoder: Linear(n_scan=176, 128) -> 64 -> 32 (scan latent dim unchanged)
        scan_encoder_dims = [128, 64, 32]
        actor_hidden_dims = [512, 256, 128]
        critic_hidden_dims = [512, 256, 128]
        priv_encoder_dims = [64, 20]

    class cts:
        enabled = Go2WParkourCfg.cts.enabled
        default_num_envs = Go2WParkourCfg.cts.default_num_envs
        teacher_env_ratio = Go2WParkourCfg.cts.teacher_env_ratio
        student_depth_enabled = Go2WParkourCfg.cts.student_depth_enabled
        distill_loss_coef = Go2WParkourCfg.cts.distill_loss_coef
        depth_distill_loss_coef = Go2WParkourCfg.cts.depth_distill_loss_coef
        depth_ae_enabled = Go2WParkourCfg.cts.depth_ae_enabled
        depth_ae_learning_rate = Go2WParkourCfg.cts.depth_ae_learning_rate
        depth_ae_loss_coef = Go2WParkourCfg.cts.depth_ae_loss_coef
        depth_ae_latent_dim = Go2WParkourCfg.cts.depth_ae_latent_dim
        depth_ae_minibatch = Go2WParkourCfg.cts.depth_ae_minibatch
        fullmask_terrain_dict = Go2WParkourCfg.cts.fullmask_terrain_dict
        depth_clear_fraction = getattr(Go2WParkourCfg.cts, "depth_clear_fraction", 2.0 / 3.0)
        use_depth_mask_curriculum = Go2WParkourCfg.cts.use_depth_mask_curriculum
        max_student_envs_with_depth = Go2WParkourCfg.cts.max_student_envs_with_depth
        store_depth_in_rollout = Go2WParkourCfg.cts.store_depth_in_rollout
        teacher_scan_latent_hold = Go2WParkourCfg.cts.teacher_scan_latent_hold
        sts_enabled = Go2WParkourCfg.cts.sts_enabled
        sts_student_start_iter = Go2WParkourCfg.cts.sts_student_start_iter
        sts_student_ramp_iters = Go2WParkourCfg.cts.sts_student_ramp_iters
        sts_student_final_ratio = Go2WParkourCfg.cts.sts_student_final_ratio
        scan_encoder_freeze_from_start = Go2WParkourCfg.cts.scan_encoder_freeze_from_start
        scan_encoder_freeze_after_iter = Go2WParkourCfg.cts.scan_encoder_freeze_after_iter
        full_depth_actor_after_iter = Go2WParkourCfg.cts.full_depth_actor_after_iter
        # ACTS: adaptive CTS gates. These are used only when --acts selects ParkourACTS.
        acts_ema_alpha = 0.02
        acts_scan_level_min = 6.0
        acts_ready_consecutive = 100
        acts_student_min_ratio = 0.10
        acts_student_level_start = 4.5
        acts_student_level_full = 6.0
        acts_depth_level_for_mask = 6.0
        acts_student_episode_fraction = 0.8
        acts_student_ratio_warmup_iters = 200
        acts_student_ratio_max_delta_per_iter = 0.0005
        acts_mask_after_full_depth_delay_iters = 1000
        acts_disable_fixed_mask_switch = True

    class runner(LeggedRobotCfgPPO.runner):
        run_name = ""
        experiment_name = "parkour_go2w"
        resume = False
        load_run = -1
        checkpoint = -1
        reward_curriculum = []

    class estimator(LeggedRobotCfgPPO.estimator):
        train_with_estimated_states = True
        learning_rate = 1.0e-4
        hidden_dims = [128, 64]
        priv_states_dim = Go2WParkourCfg.env.n_priv
        num_prop = Go2WParkourCfg.env.n_proprio  # 57 (Go2W)
        num_scan = Go2WParkourCfg.env.n_scan  # 176

    class depth_encoder:
        if_depth = Go2WParkourCfg.depth.use_camera
        depth_shape = Go2WParkourCfg.depth.resized
        buffer_len = Go2WParkourCfg.depth.buffer_len
        hidden_dims = 128
        learning_rate = 1.0e-3
        num_steps_per_env = Go2WParkourCfg.depth.update_interval * 24
        # fusion_type = "Attention"  # "fuse_mlp" | "trust_mha" | "Attention"
        # fusion_type = "trust_mha"
        fusion_type = "trust_mha"
        d_model = 8
        n_heads = 4
        # cnn_token_grid = (4, 4)
        proprio_num_tokens = 8
        proprio_hidden_dim = 32
        query_hidden_dim = 32
        use_key_padding_mask = True
        num_patches = Go2WParkourCfg.depth.mask.num_patches
        patch_grid = Go2WParkourCfg.depth.mask.patch_grid

    class algorithm:
        # training params
        value_loss_coef = 1.0
        use_clipped_value_loss = True
        clip_param = 0.2
        entropy_coef = 0.01
        num_learning_epochs = 5
        num_mini_batches = 4  # mini batch size = num_envs*nsteps / nminibatches
        learning_rate = 2.0e-4
        schedule = "adaptive"  # could be adaptive, fixed
        gamma = 0.99
        lam = 0.95
        desired_kl = 0.01
        max_grad_norm = 1.0
        # dagger params
        dagger_update_freq = 20
        priv_reg_coef_schedual = [0, 0.1, 2000, 3000]
        priv_reg_coef_schedual_resume = [0, 0.1, 0, 1]
        teacher_env_ratio = Go2WParkourCfg.cts.teacher_env_ratio
        distill_loss_coef = Go2WParkourCfg.cts.distill_loss_coef
        depth_distill_loss_coef = Go2WParkourCfg.cts.depth_distill_loss_coef
        student_depth_enabled = Go2WParkourCfg.cts.student_depth_enabled
        max_student_envs_with_depth = Go2WParkourCfg.cts.max_student_envs_with_depth
        store_depth_in_rollout = Go2WParkourCfg.cts.store_depth_in_rollout
        depth_tbptt_len = 8
        depth_tbptt_minibatches = 16  # 4096 envs -> 256-env TBPTT slices (was 8/512, OOM on backward)
        depth_tbptt_epochs = 2
        depth_train_online = False
        depth_mask_num_patches = Go2WParkourCfg.depth.mask.num_patches
        depth_mask_patch_grid = Go2WParkourCfg.depth.mask.patch_grid
        teacher_scan_latent_hold = Go2WParkourCfg.cts.teacher_scan_latent_hold
        sts_enabled = Go2WParkourCfg.cts.sts_enabled
        sts_student_start_iter = Go2WParkourCfg.cts.sts_student_start_iter
        sts_student_ramp_iters = Go2WParkourCfg.cts.sts_student_ramp_iters
        sts_student_final_ratio = Go2WParkourCfg.cts.sts_student_final_ratio
        scan_encoder_freeze_from_start = Go2WParkourCfg.cts.scan_encoder_freeze_from_start
        scan_encoder_freeze_after_iter = Go2WParkourCfg.cts.scan_encoder_freeze_after_iter
        full_depth_actor_after_iter = Go2WParkourCfg.cts.full_depth_actor_after_iter
