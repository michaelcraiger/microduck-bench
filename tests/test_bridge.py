"""The bridge must leave the duck stopped however a run ends."""

import threading
import time

import pytest

from duckbench.controllers import load_controller
from duckbench.results import Version
from duckbench.robot.bridge import Bridge
from duckbench.robot.fake_duck import FakeDuck
from duckbench.tasks.kick.sim import quiet


def walk(obs, memory):
    return dict(vx=0.3, wz=0.0, head_down=0.2, kick=None)


def crash(obs, memory):
    if obs["time_s"] > 1:
        raise ValueError("controller bug")
    return walk(obs, memory)


def fall(duck):
    state = duck.state
    duck.state = lambda: {**state(), "safety": dict(fallen=True, limp=False)}


def freeze(duck):
    duck.subs.clear()


def blind(duck):
    while duck.eyes:
        duck.eyes.pop().shutdown(2)


def drive(act, seconds, event=None, dry=False, held=False):
    with quiet():
        duck = FakeDuck(10_000)
    ended, finished, sent, handle, state = [], threading.Event(), [], duck._handle, duck.state
    if held:
        duck.state = lambda: {**state(), "policy": "held"}

    def spy(client, name, message):
        sent.append((message["method"], (message.get("params") or {}).get("vx")))
        handle(client, name, message)

    def run():
        try:
            bridge = Bridge(act, f"{duck.dir}/robotd.sock", f"{duck.dir}/media.sock", dry=dry, log=lambda *a: None)
            ended.append(bridge.run(seconds))
        except Exception as e:
            ended.append(repr(e))
        time.sleep(0.3)
        finished.set()

    def until(duck):
        nonlocal event
        if event and duck.sim.sim_time > 2:
            event(duck)
            event = None
        return finished.is_set() or duck.sim.score["success"]

    duck._handle = spy
    threading.Thread(target=run, daemon=True).start()
    with quiet():
        duck.run(1.0, until)
    return duck, ended[0] if ended else None, sent


@pytest.mark.parametrize(
    "act, event, seconds, ending",
    [
        (walk, None, 2, "time limit"),
        (walk, fall, 5, "fell"),
        (walk, freeze, 5, "lost the robot's state"),
        (walk, blind, 5, "lost the camera's ball detector"),
        (crash, None, 5, "ValueError('controller bug')"),
    ],
)
def test_every_ending_stops_the_duck(act, event, seconds, ending):
    _, ended, sent = drive(act, seconds, event)
    assert ended == ending
    assert [vx for method, vx in sent if method == "robot.move"][-1] == 0.0
    assert "robot.stop" in [method for method, _ in sent]


def test_dry_run_and_a_held_duck_send_nothing():
    for options in (dict(dry=True), dict(held=True)):
        _, ended, sent = drive(walk, 2, **options)
        assert not [vx for method, vx in sent if method == "robot.move" and vx]
        assert "time limit" in ended or "enable it first" in ended


@pytest.mark.xfail(reason="sightings arrive too old for the controller: see bridge.py", strict=False)
def test_claudes_controller_kicks_the_ball_through_the_bridge(kick):
    task, _ = kick
    act = load_controller(Version("kick", "claude-opus-5-6", 1, 15).path, task)
    duck, _, _ = drive(act, 60)
    assert duck.sim.score["success"] and not duck.errors
