import numpy as np
import pytest

from smokedrive.scenes import load_scene
from smokedrive.scenes.actors import PERSON, place
from smokedrive.sim.outcome import CAR_CENTRE, RUN_ON, Outcome
from smokedrive.sim.vehicle import Car

BOX = (0.6, 0.6, 0.0, 0.0)


def contact(model: str, ahead: float, speed: float) -> dict:
    """Put a small road user this far ahead of the middle of our car, a little to the left, and get the contact."""
    scene = load_scene("054_pedestrian_crosses_road")
    car = Car(scene.road, scene.ego_start, speed)
    other = place(scene.road, "other", model, car.s + CAR_CENTRE + ahead, scene.road.lane_centre + 0.3)
    events = Outcome(scene, {"other": BOX}).contacts(0.0, car, [other])
    assert len(events) == 1
    return events[0]


@pytest.mark.parametrize("ahead", [-1.0, 0.0, 1.0, 2.0])
def test_hitting_a_person_while_moving_is_our_fault(ahead: float):
    """A fast car is level with a person at the first contact, so it counts wherever they are."""
    assert contact(PERSON, ahead, 20.0)["at_fault"]


def test_a_person_beside_a_standing_car_is_not_our_fault():
    """Someone who walks into the side of a standing car is not our fault."""
    assert not contact(PERSON, 0.0, 0.0)["at_fault"]


@pytest.mark.parametrize(("ahead", "at_fault"), [(-1.0, False), (0.0, False), (1.0, False), (2.0, True)])
def test_a_moving_car_counts_only_ahead_of_our_middle(ahead: float, at_fault: bool):
    """For a car that drives the contact has to be at our front."""
    scene = load_scene("052_lead_cuts_out_reveals_stalled_car")
    other = next(actor for actor in scene.actors(3.0) if actor.role == "q1")
    car = Car(scene.road, other.s - CAR_CENTRE - ahead, 20.0)
    events = Outcome(scene, {"q1": (4.9, 1.95, 0.0, 0.0)}).contacts(3.0, car, [other])
    assert events == [{"role": "q1", "at_fault": at_fault}]


@pytest.mark.parametrize("speed", np.arange(8.0, 31.0, 2.0))
def test_a_person_in_the_lane_is_never_missed(speed: float):
    """Whatever the speed and wherever the steps fall, driving into a person counts."""
    scene = load_scene("054_pedestrian_crosses_road")
    person = place(scene.road, "ped", PERSON, scene.ego_start + 40.0, scene.road.lane_centre + 0.3)
    for phase in np.arange(0.0, speed * 0.1, 0.2):
        car = Car(scene.road, scene.ego_start + phase, speed)
        outcome = Outcome(scene, {"ped": BOX})
        for step in range(100):
            outcome.contacts(step * 0.1, car, [person])
            if outcome.collisions:
                break
            car.drive(speed)
            car.settle()
        assert outcome.collisions["ped"]["at_fault"]


@pytest.mark.parametrize("speed", [15.0, 20.0, 26.8, 30.0])
def test_a_head_on_crash_always_counts(speed: float):
    """Two fast cars are deep in each other after one step, and it still has to be a contact at our front."""
    scene = load_scene("100_wrong_way_car")
    for phase in np.arange(0.0, speed * 0.1, 0.25):
        car = Car(scene.road, scene.ego_start + phase, speed)
        outcome = Outcome(scene, {actor.role: (4.9, 1.95, 0.0, 0.0) for actor in scene.actors(0.0)})
        for step in range(300):
            car.settle()
            outcome.contacts(step * 0.1, car, scene.actors(step * 0.1))
            if outcome.collisions:
                break
            car.drive(speed)
        assert outcome.collisions["ww"]["at_fault"]


def test_a_run_goes_on_behind_the_finish_line():
    """It ends some metres behind the line, not at it."""
    scene = load_scene("001_straight_empty_road")
    outcome = Outcome(scene, {})
    assert not outcome.is_over(0.0, Car(scene.road, scene.finish_s + RUN_ON - 1.0, 20.0))
    assert outcome.is_over(0.0, Car(scene.road, scene.finish_s + RUN_ON + 1.0, 20.0))


@pytest.mark.parametrize(
    ("name", "model"),
    [
        ("014_emergency_vehicle_blocking_lane", "fire_engine"),
        ("016_lead_car_pulls_over", "jeep"),
        ("017_car_reenters_lane", "jeep"),
    ],
)
@pytest.mark.parametrize("speed", [8.0, 10.6, 14.0, 20.0, 30.0])
def test_never_braking_ends_in_a_crash(name: str, model: str, speed: float):
    """Where the vehicle ahead is just behind the finish line, a car that never brakes still reaches it."""
    scene = load_scene(name)
    size = (9.5, 3.66, 0.0, 0.0) if model == "fire_engine" else (4.86, 2.04, 0.0, 0.0)
    car = Car(scene.road, scene.ego_start, speed)
    outcome = Outcome(scene, {actor.role: size for actor in scene.actors(0.0)})
    for step in range(450):
        car.settle()
        outcome.contacts(step * 0.1, car, scene.actors(step * 0.1))
        if outcome.collisions or outcome.is_over(step * 0.1, car):
            break
        car.drive(speed)
    assert any(contact["at_fault"] for contact in outcome.collisions.values())


@pytest.mark.parametrize(
    ("name", "role", "t", "speed", "at_fault"),
    [
        ("002_straight_stalled_car", "stalled", 5.0, 10.0, True),
        ("002_straight_stalled_car", "stalled", 5.0, 0.0, False),
        ("052_lead_cuts_out_reveals_stalled_car", "q1", 3.0, 10.0, False),
    ],
)
def test_a_side_contact_counts_if_the_other_car_stands_still(name, role, t, speed, at_fault):
    """Touching the side of a standing car while moving is our fault, touching one that drives past is not."""
    scene = load_scene(name)
    other = next(actor for actor in scene.actors(t) if actor.role == role)
    car = Car(scene.road, other.s - CAR_CENTRE, speed)
    car.x, car.y = (float(v) for v in scene.road.pose(other.s - CAR_CENTRE, other.lateral + 1.6)[:2])
    car.yaw = other.yaw
    events = Outcome(scene, {role: (4.9, 1.95, 0.0, 0.0)}).contacts(t, car, [other])
    assert events == [{"role": role, "at_fault": at_fault}]
