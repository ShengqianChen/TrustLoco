"""Command-line entry point. Import Isaac Gym before PyTorch for simulations."""

import argparse
from pathlib import Path


def positive(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def parser():
    cli = argparse.ArgumentParser(prog="python -m trustloco", description="TrustLoco for Go2W")
    commands = cli.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="train the policy and depth autoencoder")
    collect = commands.add_parser("collect", help="collect balanced clean trajectories for the patch bank")
    fit = commands.add_parser("calibrate", help="build the patch bank and fit local thresholds")
    for cmd, count in ((train, 4096), (collect, 16)):
        cmd.add_argument(
            "--num-envs", type=positive, default=count, help="parallel environments (default %(default)s)"
        )
        cmd.add_argument("--seed", type=int, default=0)
    for cmd in (train, collect, fit):
        cmd.add_argument("--device", default="cuda:0")
    for cmd in (collect, fit):
        cmd.add_argument(
            "--checkpoint", required=True, type=Path, help="path to a TrustLoco training checkpoint"
        )
    for cmd in (train, collect):
        cmd.add_argument("--out", type=Path, required=True, help="output directory")
    train.add_argument("--iterations", type=positive, default=50000, help="additional PPO iterations")
    train.add_argument("--resume", type=Path, help="checkpoint to restore into a new run")
    train.add_argument("--rows", type=positive, help="override training terrain rows")
    train.add_argument("--cols", type=positive, help="override training terrain columns")
    train.add_argument("--wandb-project", help="opt in to online W&B logging")
    collect.add_argument("--steps", type=positive, default=2000, help="per-stratum step limit")
    collect.add_argument(
        "--stratum", type=int, choices=range(80), metavar="0..79", help="collect just one job"
    )
    fit.add_argument("--clean", type=Path, required=True, help="directory produced by collect")
    fit.add_argument("--out", type=Path, required=True, help="new calibrated bank file (.pt)")
    fit.add_argument(
        "--global-thresholds",
        nargs=2,
        type=float,
        metavar=("MSE", "GRAD"),
        help="optionally attach two user-supplied thresholds for this autoencoder",
    )
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    if args.command == "calibrate":
        from .calibration import calibrate

        return calibrate(args)
    if args.command == "train" and args.num_envs < 4:
        cli.error("use at least four parallel environments for training")
    if not 0 <= args.seed <= 2**32 - 10041:
        cli.error("seed outside the supported range")
    for name in ("checkpoint", "resume"):
        path = getattr(args, name, None)
        if path is not None and not path.is_file():
            cli.error(f"missing {name} file {path}")
    if args.command == "collect" and args.stratum is None:
        from .collection import collect_all

        return collect_all(args)
    try:
        import isaacgym  # noqa: F401
    except ImportError as exc:
        cli.error(f"simulation requires Isaac Gym Preview 4. See README.md. {exc}")
    if args.command == "train":
        from .simulation import train

        train(args)
    elif args.command == "collect":
        from .collection import collect_one

        collect_one(args)


if __name__ == "__main__":
    main()
