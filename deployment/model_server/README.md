# Policy server

Serves a PointmapVLA checkpoint over a websocket. It runs in the `pointmapvla` environment;
the simulator or robot client runs in its own. The evaluation scripts under `scripts/eval/`
start and stop it for you.

```bash
conda activate pointmapvla
python deployment/model_server/server_policy.py \
    --ckpt DAVIAN-Robotics/PointmapVLA-RoboCasa --port 20000 --use_bf16
```

`--ckpt` takes a Hugging Face repo id, a run directory, or a weight file inside its
`checkpoints/`. Serve a fine-tuned checkpoint; the pretrained ones have to be fine-tuned first. The server accepts connections from the same machine only; `--host 0.0.0.0`
opens it to others, without authentication. `--seed` seeds the server once at start-up. The server exits after 30
idle minutes; `--idle_timeout -1` keeps it running.

## Request and response

In the client's environment, install `numpy "websockets>=15" msgpack typing_extensions` and set
`PYTHONPATH` to the repository root.

```python
import numpy as np
from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy

client = WebsocketClientPolicy(host="127.0.0.1", port=20000)
norm = client.get_server_metadata()["state_norm"]
mean, std = np.array(norm["mean"]), np.array(norm["std"])
std[std == 0] = 1                                           # constant dimensions
state = np.zeros(18, np.float32)                            # raw state, see the table

example = {   # dummy input; one dict per environment
    "image": [np.zeros((224, 224, 3), np.uint8)] * 3,
    "lang": "open the drawer",
    "state": ((state - mean) / std).astype(np.float32)[None],
    "pointmap": np.zeros((3, 256, 256, 3), np.float16),
    "pointmap_valid": np.ones((3, 256, 256), bool),
}
response = client.predict_action({"examples": [example], "noise_seed": 0})
actions = response["data"]["actions"][0]                    # (16, 12), columns below
```

| Field | RoboCasa | LIBERO |
|---|---|---|
| `image`: RGB uint8, 224 x 224 | left, right, wrist | agentview, wrist, both rotated 180° |
| `lang` | instruction | instruction |
| `state`: `(1, D)`, normalised | 18: base position 3, base quaternion 4 (`x, y, z, w`), EE position 3 (`robot0_base_to_eef_pos`), EE rotation r6 6, gripper 2 | 11: EE position 3 (`robot0_eef_pos`), EE rotation r6 6, gripper 2 |
| `pointmap`: `(V, 256, 256, 3)`, metres, robot-base frame | V = 3 | V = 2 |
| `pointmap_valid`: `(V, 256, 256)` bool, False where depth is missing | V = 3 | V = 2 |
| returned `actions` | `(16, 12)`: EE position 3, EE rotation 3, gripper 1 (1 = close), base motion 4, control mode 1 | `(8, 7)`: EE position 3, EE rotation 3, gripper 1 (1 = open) |

The server un-normalises the actions with the checkpoint's `dataset_statistics.json` and
converts the 6-D rotation (r6, the first two rows of the rotation matrix) to axis-angle in the
simulators' units: divided by 0.5 rad and clipped to [-1, 1]. LIBERO's `env.step` expects the
gripper as -1 = open, +1 = close, so its client converts it (above 0.5 becomes -1, otherwise
+1). LIBERO pointmaps are rotated by 180° like the images, and views have the same order in
`image` and `pointmap`.
`noise_seed` is optional and fixes the sampling noise of that call. If a request fails,
`predict_action` raises with the server's message. Complete clients:
`examples/simBenchmarks/Robocasa_kitchen/eval_files/model2robocasa_kitchen_interface.py` and
`examples/simBenchmarks/LIBERO/eval_files/model2libero_interface.py`.
