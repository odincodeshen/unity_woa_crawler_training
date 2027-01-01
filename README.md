# Train a Unity Crawler on Windows on Arm

Train a four-legged robot from random weights with PyTorch on an Arm CPU. Unity runs ten physics simulations on the same PC. Replay your initial and trained policies against the same green target, then test them on 50 target placements.

## Requirements

- Windows on Arm with graphics support for Unity
- Unity Hub, an active Unity license and Unity 6000.6.11f1 Arm64 with Windows Arm64 Mono Player support
- Python 3.13 Arm64 with `venv` and `pip`

## Build and train

Open this folder in Unity Hub. After import, choose **Tools > Crawler > Open Crawler**, then **Tools > Crawler > Build ARM64** with Play Mode off. Leave the Player closed. Launching it directly opens the pretrained demo.

Open PowerShell in the folder containing `train.py`. Keep this window open. If you already set up `.venv` in this project, skip to [Train a policy](#train-a-policy).

### First-time Python setup

Run this line on its own. At the prompt, paste the full path to your Python 3.13 Arm64 `python.exe` using **Copy as path** in File Explorer. This also works when the `python` command opens the Microsoft Store.

```powershell
$python = (Read-Host 'Python 3.13 Arm64 executable').Trim().Trim('"')
```

Check for `3.13.x win-arm64` before continuing.

```powershell
& $python -c "import sys, sysconfig; print(sys.version.split()[0], sysconfig.get_platform())"
```

Create the virtual environment and install the pinned packages.

```powershell
& $python -m venv .venv
if ($LASTEXITCODE -ne 0) { throw 'Could not create the virtual environment.' }
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --only-binary=:all: --require-hashes -r .\requirements-arm64.txt
```

### Train a policy

After installation succeeds, choose `'small'` or `'large'` for `$model` and run the following commands.

```powershell
$py = ".\.venv\Scripts\python.exe"
$player = ".\Build-Crawler-ARM64\CrawlerTutorial.exe"
$model = 'small'
$run = "$model-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
& $py -B -u .\train.py --player $player --model $model --updates 150 --run $run
```

During training Unity runs without a graphics window. Look for `Unity connected: 10 crawlers` and then `Complete`. Check `runs\<run>\summary.json` for `ARM64`, `cpu`, `emulated: false` and 96,000 transitions.

## Replay and evaluate

Run the replay first. The window closes automatically. Each evaluation uses a new folder so you can repeat the test without overwriting earlier results.

```powershell
$folder = ".\runs\$run"
$before = "$folder\initial.pt"
$after = "$folder\policy-150.pt"
& $py -B .\train.py --player $player --model $model --compare $before --eval $after --watch
$test = "test-$run-$([guid]::NewGuid().ToString('N'))"
& $py -B .\train.py --player $player --model $model --compare $before --eval $after --run $test
```

Compare the final distances in the two replays. The second Python command tests your checkpoints on 50 goals. A trial succeeds when the robot finishes within two Unity units of the goal after 64 decisions.

To evaluate the **supplied** small and large checkpoints independently of your training run, run `& $py -B .\compare.py --player $player`. The report combines fresh evaluation results with the original training times.

## Sources and licenses

This project uses a custom [PPO trainer](train.py) and a [Unity bridge](Assets/CrawlerDemo/PpoBridge.cs). The training path uses the Unity ML-Agents Crawler's joint controls. The bundled ONNX policy is for the standalone viewer. Training starts from random weights.

See the [MIT license](LICENSE) for original code and documentation, [third-party notices](THIRD_PARTY_NOTICES.md) for Unity assets and dependencies, and [checkpoint provenance](models/README.md) for the supplied PyTorch models.
