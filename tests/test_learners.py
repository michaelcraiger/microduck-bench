import torch

from duckbench.learners.policy import Policy, load_policy
from duckbench.learners.train import ALGORITHMS, train
from duckbench.tasks import get_task
from duckbench.tasks.kick.learning import KickWorld, features, fill_direction

OBS = dict(
    ball_visible=True, ball_forward_m=0.4, ball_left_m=-0.2, ball_age_s=0.6, ball_speed_mps=None, head_down=0.3, time_s=12.0
)


def test_direction_features_match():
    expected = torch.from_numpy(features(OBS, (0.1, 0.2)))[None]
    blank = expected.clone()
    blank[:, 4:7] = 0
    assert torch.allclose(fill_direction(blank), expected, atol=1e-6)


def test_action_density_integrates_to_one():
    torch.manual_seed(0)
    policy = Policy(13, 3, 3, fixed_std=False, log_std=0.0)
    with torch.no_grad():
        moves, log_density, _ = policy(torch.from_numpy(features(OBS, (0.1, 0.2))).expand(200_000, -1))
    inside = (moves.tanh().abs() < 0.5).all(-1)  # a cube of volume 1
    assert abs(float((inside / log_density.exp()).mean()) - 1) < 0.05


def test_world_model_recovers_a_made_up_world():
    """The ball moves by a tenth of the command; a kick connects when the ball is close."""
    torch.manual_seed(0)
    n = 20_000
    obs, moves, choice = torch.rand(n, 13), torch.rand(n, 3) * 2 - 1, torch.randint(3, (n,))
    obs[:, :2] = 1
    fill_direction(obs)
    following = obs.clone()
    following[:, 2:4] -= moves[:, :2] / 10
    fill_direction(following)
    ended = ((choice > 0) & (obs[:, 2] < 0.3)).float()
    reward = torch.where(ended > 0, 9.99, -moves[:, 0] / 10)
    data = obs, moves, choice, reward, following, ended
    world = KickWorld(5)
    world.fit_scale(data)
    optimiser = torch.optim.AdamW(world.parameters(), 1e-3)
    for _ in range(1200):
        rows = torch.randint(n, (5, 256))
        optimiser.zero_grad()
        world.loss(*(x[rows] for x in data)).backward()
        optimiser.step()
    rows, _, guess, guess_ended = world.imagine(obs[:5000], moves[:5000], choice[:5000])
    going = ended[:rows] < 0.5
    error, moved = (guess[:, 2:4] - following[:rows, 2:4])[going].abs().mean(), moves[:, :2].abs().mean() / 10
    assert error < 0.2 * moved
    assert guess_ended[~going].mean() > 0.8 and guess_ended[going].mean() < 0.06


def test_every_learner_trains_saves_and_loads(tmp_path):
    task = get_task("flip")
    small = {"ppo": dict(workers=1, rollout=32), "sac": dict(warmup=60), "sac-model": dict(warmup=60, imagine_every=30)}
    for algorithm in ALGORITHMS:
        out = tmp_path / algorithm
        train(task, algorithm, 1, 10, 1, overrides=small[algorithm], out=out)
        act = load_policy(out / "ep000010.pt", task.interface)
        obs = dict(time_s=0, rotation_deg=0, rate_dps=0, accel_g=1, hip=0, knee=0, ankle=0, neck=0, head=0)
        assert set(act(obs, {})) >= {"hip", "knee", "ankle", "neck", "head"}
