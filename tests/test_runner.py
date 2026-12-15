"""Exercise the actual training runner without requiring a physics engine."""

from types import SimpleNamespace

import torch

from legged_gym.utils.helpers import class_to_dict
from rsl_rl.runners import OnPolicyRunner
from trustloco.config import configuration


def test_checkpoint_round_trip(tmp_path):
    cfg, train = configuration(SimpleNamespace(num_envs=8, seed=0, iterations=2))
    env = SimpleNamespace(
        cfg=cfg,
        num_envs=cfg.env.num_envs,
        num_obs=cfg.env.num_observations,
        num_actions=cfg.env.num_actions,
        num_privileged_obs=cfg.env.num_privileged_obs,
    )
    runner = OnPolicyRunner(env, class_to_dict(train), device="cpu")
    runner.alg.counter = 2
    path = tmp_path / "model_1.pt"
    runner.save(path)
    restored = OnPolicyRunner(env, class_to_dict(train), device="cpu")
    restored.load(path)
    assert restored.current_learning_iteration == restored.alg.counter == 2
    assert restored.tot_timesteps == 2 * env.num_envs * train.runner.num_steps_per_env
    for key in ("actor_critic", "depth_encoder", "depth_ae", "estimator"):
        expected = getattr(runner.alg, key).state_dict()
        actual = getattr(restored.alg, key).state_dict()
        assert expected.keys() == actual.keys()
        for name in expected:
            torch.testing.assert_close(expected[name], actual[name], rtol=0, atol=0)
