# Testing your own model

You write a class with a `plan` method. It gets an `Observation` (images, speed, where the car has been). It returns a `Plan`
(where to go next). `smokedrive/drivers/policy.py` explains both.

## Add your model

1. Write the class:

   ```python
   import numpy as np

   from smokedrive.drivers.policy import Plan, Policy


   class MyModel(Policy):
       cameras = ["camera_front_wide_120fov"]  # which images it needs, see smokedrive/data/rigs
       image_history = 1  # how many images per camera

       def __init__(self):
           self.net = load_my_network()

       def plan(self, observation):
           timestamp, image = observation.images["camera_front_wide_120fov"][-1]  # 1920x1080 RGB
           path = self.net(image, observation.speed)  # (N, 2): x forward, y left
           return Plan(np.column_stack([path, np.zeros(len(path))]))  # one point every 0.1 s
   ```

2. Save it as `smokedrive/models/my_model/policy.py`.
3. Add it to `DRIVERS` in `smokedrive/drivers/registry.py`:

   ```python
   "my_model": DriverEntry("My model", "smokedrive.models.my_model.policy:MyModel", cameras=("camera_front_wide_120fov",)),
   ```

   You list the cameras twice because the simulator needs them before it loads your model.
4. Run your model:

   ```bash
   python run.py --scene 02 --condition clear smoke --driver my_model
   ```

For a complete example to start from, look at `ConstantSpeed` in `smokedrive/drivers/policy.py`.

## Things that often go wrong

- **Where is the origin?** Plans describe the middle of the rear axle on the ground. Many models predict the centre of the car
  or the position of a camera. `follow_path` in `drivers/trajectories.py` converts them.
- **Left or right?** y points to the left. In CARLA models it points to the right.
- **How far apart are the points?** They are 0.1 s apart. `resample` in `smokedrive/drivers/trajectories.py` turns waypoints
  (x, y, yaw), for example at 2 Hz, into a smooth plan.
- **Which way at a junction?** In the city, the car has to turn left or right. `observation.route` shows where to go.
  `navigation.py` turns it into a sentence for models that need one.
- **How long must a plan be?** It must cover at least 2 s, because the controller looks that far ahead.
- **The first 1.65 s.** The simulator drives the first 1.65 s of a run, so that models have a history of images and positions.
  A model with a longer `image_history` starts later, as soon as it has enough images.
- **Slippery roads.** On snow and ice the controller still follows your plan. But the car can only brake, accelerate and turn
  as hard as the road allows. `slid` in `sim_log.jsonl` shows the steps in which it wanted more. The model only sees the
  images, so it does not know this.

## A model with its own Python environment

Your model may need a different environment than AlpaSim. Then split it into two files, as we did for most of the models.
`worker.py` loads the network in its own environment, and `policy.py` calls it:

```python
# worker.py
class Model:
    def __init__(self):
        self.net = load_my_network()

    def plan(self, image, speed):
        return {"path": self.net(image, speed)}


# policy.py
from smokedrive.drivers.worker import ModelProcess

# in MyModel.__init__
self.model = ModelProcess(
    "smokedrive.models.my_model.worker", python="/path/to/its/python", paths=["/path/to/its/source/code"]
)
# in MyModel.plan
result = self.model.plan(image=image, speed=observation.speed)
```

You can pass numbers, text, lists, dictionaries and numpy arrays back and forth.

## Another camera

JSON files in `smokedrive/data/rigs/` describe the cameras.

1. Add your camera there:

   ```json
   {"MY_CAMERA": {
     "model": "pinhole", "resolution": [1920, 1080], "fx": 1000.0, "fy": 1000.0, "cx": 960.0, "cy": 540.0,
     "T_sensor_rig": [[0, 0, 1, 1.7], [-1, 0, 0, 0.0], [0, -1, 0, 1.4], [0, 0, 0, 1]]
   }}
   ```

2. Use its name in `cameras`.

`T_sensor_rig` is the pose of the camera on the car. The camera above looks straight ahead. It sits 1.7 m in front of the rear
axle and 1.4 m above the ground. `smokedrive/rig.py` describes the axes. `surround.json` has examples of wide lenses.
