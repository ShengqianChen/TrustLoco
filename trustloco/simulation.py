"""Go2W environment configuration, on-policy training and student inference."""

from isaacgym import gymapi, gymutil
import torch

from legged_gym.envs.go2w.go2w import Go2w
from .config import configuration
from legged_gym.utils.helpers import class_to_dict, set_seed
from rsl_rl.runners import OnPolicyRunner
from .io import file_hash, new_directory, write_json, record_metrics


def simulator(args, env_cfg):
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("The simulator requires a CUDA device.")
    torch.cuda.set_device(device.index or 0)
    set_seed(env_cfg.seed)
    params = gymapi.SimParams()
    params.physx.use_gpu = True
    params.physx.num_subscenes = 0
    params.use_gpu_pipeline = True
    gymutil.parse_sim_config(class_to_dict(env_cfg.sim), params)
    return Go2w(
        cfg=env_cfg,
        sim_params=params,
        physics_engine=gymapi.SIM_PHYSX,
        sim_device=f"cuda:{device.index or 0}",
        headless=True,
    )


def train(args):
    new_directory(args.out)
    env_cfg, train_cfg = configuration(args)
    if args.rows:
        env_cfg.terrain.num_rows = args.rows
        env_cfg.terrain.max_init_terrain_level = min(env_cfg.terrain.max_init_terrain_level, args.rows - 1)
    if args.cols:
        env_cfg.terrain.num_cols = args.cols
    run = None
    if args.wandb_project:
        import wandb

        run = wandb.init(
            project=args.wandb_project, name=args.out.name, dir=str(args.out.resolve()), config=vars(args)
        )
    try:
        env = simulator(args, env_cfg)
        cfg = class_to_dict(train_cfg)
        write_json(
            args.out / "config.json",
            {
                "arguments": vars(args),
                "environment": class_to_dict(env.cfg),
                "training": cfg,
                "torch": str(torch.__version__),
                "cuda": torch.version.cuda,
                "resume_sha256": file_hash(args.resume) if args.resume else None,
            },
        )

        def logger(values, step):
            record_metrics(args.out / "metrics.jsonl", values, step)
            if run is not None:
                run.log(values, step=step)

        runner = OnPolicyRunner(env, cfg, log_dir=str(args.out), metric_logger=logger, device=env.device)
        if args.resume:
            runner.load(str(args.resume))
        runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)
    finally:
        if run is not None:
            run.finish()


class Student:
    """Run the proprioceptive estimator and depth student without privileged terrain input."""

    def __init__(self, env, cfg, checkpoint):
        runner = OnPolicyRunner(env, class_to_dict(cfg), device=env.device)
        runner.load(str(checkpoint), load_optimizer=False)
        self.alg = runner.alg
        self.policy = runner.get_inference_policy()
        self.estimator = runner.get_estimator_inference_policy()
        self.encoder = runner.get_depth_encoder_inference_policy()
        self.alg.depth_ae.eval()
        self.cfg = env.cfg.env
        if self.alg.teacher_num_envs or self.alg.depth_env_idxs.numel() != env.num_envs:
            raise ValueError("Clean rollout collection needs depth for every environment.")

    def reset(self, dones):
        self.alg.notify_env_dones(dones)

    def __call__(self, obs, info):
        state = obs.clone()
        start = self.cfg.n_proprio + self.cfg.n_scan
        state[:, start : start + self.cfg.n_priv] = self.estimator(state[:, : self.cfg.n_proprio])
        latent = self.alg.depth_scan_latent_for_inference(state[self.alg.depth_env_idxs], info)
        return self.policy(state, hist_encoding=True, scandots_latent=latent)
