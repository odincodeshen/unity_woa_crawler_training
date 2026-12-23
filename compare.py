"""Compare the shipped checkpoints using the same goals in two fresh Players."""
import argparse
import json
from datetime import datetime
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--player', type=Path, default=root/'Build-Crawler-ARM64/CrawlerTutorial.exe')
args = parser.parse_args()
tag = 'compare-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f')
results = {}
seeds = None
for model in ('small','large'):
    folder = root/'models'/model
    run = tag + '-' + model
    subprocess.run([sys.executable, '-B', '-u', str(root/'train.py'), '--player', str(args.player.resolve()),
                    '--model',model,'--compare',str(folder/'initial.pt'),'--eval',str(folder/'policy-150.pt'),
                    '--run',run],check=True)
    test = json.loads((root/'runs'/run/'summary.json').read_text())
    prior = json.loads((folder/'summary.json').read_text())
    keys = [row['seed'] for row in test['pairs']]
    if (not test['clean_exit'] or test['baseline_actor'] != prior['initial_actor']
            or test['final_actor'] != prior['final_actor'] or test['trained']['n'] != 50
            or (seeds is not None and seeds != keys)):
        raise RuntimeError('Checkpoint, trial count or goal seed mismatch')
    seeds = keys
    results[model] = dict(parameters=test['training_parameters'], checkpoint_bytes=(folder/'policy-150.pt').stat().st_size,
                          recorded_training_seconds=prior['seconds'], mean_remaining=test['trained']['mean_remaining'],
                          within_two=test['trained']['within_two'], trials=test['trained']['n'],run=run)
print('\nModel       Parameters     Size (KiB)   Train (s)*   Distance   Within 2')
for model,row in results.items():
    print(f"{model:7} {row['parameters']:14,} {row['checkpoint_bytes']/1024:14.1f}"
          f" {row['recorded_training_seconds']:12.1f} {row['mean_remaining']:10.2f} {row['within_two']:7}/50")
print('* Training times are from the original runs. Distances were measured just now.')
report = root/'runs'/(tag+'.json')
report.write_text(json.dumps(dict(goal_seeds=seeds,models=results),indent=2))
print('Report:', report)
