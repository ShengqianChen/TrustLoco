"""TrustLoco training settings shared by the simulator and CPU checks."""

from copy import deepcopy

from legged_gym.envs.go2w.go2w_config import Go2WParkourCfg, GO2WRoughCfgPPO


def configuration(args):
    env = Go2WParkourCfg()
    cfg = GO2WRoughCfgPPO()
    # Avoid mutating the class-level terrain dictionary across calls.
    env.terrain.terrain_dict = deepcopy(env.terrain.terrain_dict)
    cfg.seed = env.seed = args.seed
    env.env.num_envs = args.num_envs
    env.depth.use_camera = env.depth.use_warp = True
    env.domain_rand.action_delay = False
    env.cts.enabled = cfg.cts.enabled = True
    env.cts.max_student_envs_with_depth = cfg.cts.max_student_envs_with_depth = args.num_envs
    cfg.algorithm.max_student_envs_with_depth = args.num_envs
    cfg.algorithm.student_depth_enabled = cfg.cts.student_depth_enabled = True
    cfg.depth_encoder.if_depth = True
    cfg.runner.algorithm_class_name = "ParkourCTS"
    cfg.runner.learn_mode = "cts"
    cfg.runner.max_iterations = getattr(args, "iterations", 0)
    return env, cfg
