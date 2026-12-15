"""Tests that run with PyTorch and NumPy alone, without loading the simulator."""

from types import SimpleNamespace
from xml.etree import ElementTree

import pytest
import torch

from legged_gym import LEGGED_GYM_ROOT_DIR
from rsl_rl.modules import DepthAutoEncoder
from trustloco.__main__ import parser
from trustloco.calibration import calibrate, coreset, read_job
from trustloco.collection import JOBS, job_name, seed_for
from trustloco.config import configuration
from trustloco.io import new_directory
from trustloco.vte import (
    FORMAT,
    PatchMemory,
    VisualTrustEstimator,
    check_depth,
    features,
    validate_global_thresholds,
)


def test_public_commands():
    cli = parser()
    train = cli.parse_args(["train", "--out", "runs/go2w", "--seed", "0"])
    assert train.command == "train" and train.num_envs == 4096
    collect = cli.parse_args(["collect", "--checkpoint", "weights.pt", "--out", "frames"])
    assert collect.command == "collect" and collect.num_envs == 16
    fit = cli.parse_args(["calibrate", "--checkpoint", "weights.pt", "--clean", "frames", "--out", "bank.pt"])
    assert fit.command == "calibrate"
    assert fit.global_thresholds is None
    assert train.device == collect.device == fit.device == "cuda:0"


def test_default_method_and_robot_asset():
    cfg, train = configuration(SimpleNamespace(seed=0, num_envs=4096, iterations=50000))
    assert (train.depth_encoder.fusion_type, train.depth_encoder.n_heads) == ("trust_mha", 4)
    assert train.depth_encoder.proprio_num_tokens == 8
    assert train.algorithm.sts_student_start_iter == 3000
    assert train.algorithm.sts_student_ramp_iters == 2000
    assert train.algorithm.scan_encoder_freeze_after_iter == 5000
    assert cfg.depth.mask.curriculum_switch_iter == 7000
    assert cfg.depth.update_interval == 5
    robot_path = cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)
    robot = ElementTree.parse(robot_path)
    movable = [joint for joint in robot.findall("./joint") if joint.get("type") != "fixed"]
    assert len(movable) == 16
    assert not robot.findall(".//mesh")
    assert len(robot.findall(".//collision")) == 31


def test_position_restricted_search_and_padding():
    # Position 1 has the best global match but position 0 cannot see it.
    vectors = torch.ones(26, 64)
    vectors[1].zero_()
    vectors[25].fill_(0.5)
    positions = torch.arange(26).clamp(max=24)
    bank = PatchMemory(vectors, positions)
    queries = torch.zeros(2, 25, 64)
    scores = bank.score(queries)
    assert scores.shape == (2, 25)
    assert scores[0, 0] == 8
    assert scores[0, 1] == 0
    assert scores[0, 24] == 4
    with pytest.raises(ValueError, match="Every patch"):
        PatchMemory(vectors[:24], positions[:24])


def test_global_gate_and_bank_identity(tmp_path):
    torch.manual_seed(5)
    ae = DepthAutoEncoder().eval()
    depth = torch.zeros(1, 55, 85)
    record = {
        "format": FORMAT,
        "checkpoint_sha256": "test",
        "depth_ae_state_dict": ae.state_dict(),
        "memory_features": features(ae, depth)[0].detach(),
        "position_tags": torch.arange(25),
        "patch_thresholds": torch.ones(25),
        "global_thresholds": torch.tensor([0.0, 1.0]),
    }
    torch.save(record, tmp_path / "bank.pt")
    detector = VisualTrustEstimator.load(tmp_path / "bank.pt", "test")
    for frame in range(1, 5):
        visible, full, _ = detector(depth)
        assert visible.all() and not full.any()
        assert detector.visual_probability.item() == pytest.approx(0.87**frame)
    visible, full, _ = detector(depth)
    assert full.all() and not visible.any()
    assert detector.visual_probability.item() == pytest.approx(0.87**5)
    record.pop("global_thresholds")
    with pytest.raises(ValueError, match="explicit global thresholds"):
        VisualTrustEstimator(record)
    with pytest.raises(ValueError, match="different checkpoint"):
        VisualTrustEstimator.load(tmp_path / "bank.pt", "another")


@pytest.fixture
def temporal_vte():
    ae = DepthAutoEncoder()
    return VisualTrustEstimator(
        {
            "format": FORMAT,
            "depth_ae_state_dict": ae.state_dict(),
            "memory_features": torch.zeros(25, 64),
            "position_tags": torch.arange(25),
            "patch_thresholds": torch.full((25,), 2.0),
            "global_thresholds": torch.tensor([1.0, 1.0]),
        }
    )


def test_temporal_gate_per_stream_and_recovery(temporal_vte):
    detector = temporal_vte
    errors = torch.tensor([[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    for _ in range(5):
        full = detector._global_mask(errors)
    assert full.tolist() == [True, True, False]
    detector.reset(torch.tensor([True, False, False]))
    assert detector.visual_probability.tolist() == pytest.approx([1.0, 0.87**5, 1.0])
    for _ in range(2):
        assert detector._global_mask(errors).tolist() == [False, True, False]
    assert detector._global_mask(torch.zeros_like(errors)).tolist() == [False, True, False]
    assert detector._global_mask(torch.zeros_like(errors)).tolist() == [False, False, False]
    detector.reset()
    assert detector.visual_probability is None
    assert not detector._global_mask(errors).any()


def test_local_rejections_do_not_override_global_gate(temporal_vte, monkeypatch):
    depth = torch.zeros(1, 55, 85)
    distances = torch.full((1, 25), 3.0)
    distances[0, 7] = 0.0
    monkeypatch.setattr(temporal_vte.memory, "score", lambda queries: distances)
    monkeypatch.setattr("trustloco.vte.errors", lambda ae, frames: torch.zeros(1, 2))
    decision = temporal_vte(depth)
    assert not decision.full.item()
    assert decision.visible.sum().item() == 1
    assert decision.visible[0, 7].item()


def test_temporal_gate_threshold_and_nonfinite_input(temporal_vte):
    assert temporal_vte.visual_probability_threshold == 0.5
    errors = torch.tensor([[float("nan"), 0.0], [0.0, float("inf")], [0.0, 0.0]])
    assert temporal_vte._global_mask(errors).tolist() == [True, True, False]
    assert torch.isfinite(temporal_vte.visual_probability).all()
    temporal_vte.reset()
    temporal_vte.filter_gamma = 0.5
    assert temporal_vte._global_mask(torch.tensor([[1.1, 0.0]])).item()
    assert temporal_vte.visual_probability.item() == 0.5


def test_clean_splits_and_fitting(tmp_path):
    assert len(set(job_name(job) for job in JOBS)) == 80
    assert len(set(seed_for(job, 0) for job in JOBS)) == 80
    checkpoint = "fixed"
    p = tmp_path / "cal.pt"
    torch.save(
        {
            "depth": torch.zeros(100, 55, 85),
            "clean_collection": True,
            "terrain": "parkour_step",
            "terrain_level": 2,
            "split": "cal",
            "completed_episodes": 8,
            "seed": 10012,
            "checkpoint_sha256": checkpoint,
        },
        p,
    )
    frames, seed = read_job(p, ("parkour_step", 2, "cal"), checkpoint)
    assert seed == 10012 and frames.shape[0] == 100
    with pytest.raises(ValueError, match="Incompatible"):
        read_job(p, ("parkour_step", 2, "bank"), checkpoint)
    check_depth(torch.full((1, 55, 85), 0.61))  # Bicubic overshoot.
    with pytest.raises(ValueError, match="normalized"):
        check_depth(torch.full((1, 55, 85), -1.0))
    full = torch.rand(500, 64)
    idx = coreset(full, "cpu", 200, 50)
    assert idx.unique().numel() == 50
    assert torch.equal(idx, coreset(full, "cpu", 200, 50))


@pytest.mark.parametrize("values", [[-1, 1], [float("nan"), 1], [1, float("inf")], [1]])
def test_invalid_manual_thresholds(values):
    with pytest.raises(ValueError):
        validate_global_thresholds(values)


def test_calibrate_only_attaches_explicit_thresholds(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    torch.save({"depth_ae_state_dict": DepthAutoEncoder().state_dict()}, checkpoint)
    monkeypatch.setattr("trustloco.calibration.JOBS", JOBS[:2])
    monkeypatch.setattr("trustloco.calibration.coreset", lambda vectors, device: torch.arange(25))
    monkeypatch.setattr(
        "trustloco.calibration.read_job",
        lambda path, job, digest: (torch.zeros(2, 55, 85), seed_for(job, 0)),
    )
    base = ["calibrate", "--checkpoint", str(checkpoint), "--clean", str(tmp_path)]
    for index, extra in enumerate(([], ["--global-thresholds", "0.25", "0.125"])):
        out = tmp_path / f"bank_{index}.pt"
        args = parser().parse_args(base + ["--device", "cpu", "--out", str(out)] + extra)
        calibrate(args)
        bundle = torch.load(out, map_location="cpu", weights_only=True)
        assert bundle["patch_thresholds"].shape == (25,)
        if extra:
            assert bundle["global_thresholds"].tolist() == args.global_thresholds
        else:
            assert "global_thresholds" not in bundle


def test_outputs_do_not_replace_existing_files(tmp_path):
    new_directory(tmp_path)
    (tmp_path / "model.pt").touch()
    with pytest.raises(FileExistsError):
        new_directory(tmp_path)
