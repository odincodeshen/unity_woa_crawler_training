# Reference checkpoints

The two policies were trained locally on Windows on Arm using this project's custom PPO implementation. Both runs started from random weights with seed 241. Neither loaded the Unity Crawler ONNX policy. Each directory contains the initial and final PyTorch state dictionaries, the original training report (`summary.json`) and a paired evaluation (`test.json`).

| Directory | Hidden widths | Trainable parameters | Ended within two units |
| --- | --- | ---: | ---: |
| [small](small) | 96, 64 | 20,137 | 35/50 |
| [large](large) | 512, 512, 512 | 1,095,209 | 36/50 |

Each reference run used Python 3.13.17, PyTorch 2.15.0+cpu, one PyTorch intra-op thread and 150 updates of 640 transitions. The original Unity 6000.6.11f1 Arm64 Mono Player used separately compiled project scripts. The recorded times include Player startup, evaluations and checkpoint saves after Python imports.

Both policies were tested on the same goal seeds (71501–71505), ten arenas per seed. Goals start 12 units away within 10 degrees of straight ahead. The test measures final horizontal distance after 64 decisions. One training run per size cannot establish which network performs better in general.
