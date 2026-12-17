import argparse
import time
from pathlib import Path

import pandas as pd

from train import loadData, trainOne

# Experiment 1: loss x corruption type x corruption rate
LOSSES = [("linear", None), ("mse", None), ("mae", None), ("huber", 50.0)]
CORRUPTION_KINDS = ["mixup", "noise_small", "noise_large"]
CORRUPTION_RATES = [0.05, 0.10, 0.20]

# Experiment 2: Huber threshold sweep at one corruption rate
HUBER_SWEEP_KG = [5.0, 15.0, 50.0, 150.0, 500.0]
SWEEP_KINDS = ["mixup", "noise_large"]
SWEEP_RATE = 0.10

SEEDS = [0, 1, 2, 3, 4]


def runId(config):
    
    if config["huber_kg"] is None:
        lossName = config["loss"]
    else:
        lossName = f"huber{config['huber_kg']:g}"
    return f"{lossName}|{config['kind']}|{config['rate']:g}|{config['seed']}"


def buildConfigs(quick):
    seeds = [0] if quick else SEEDS
    rates = [0.10] if quick else CORRUPTION_RATES
    sweepThresholds = [5.0, 500.0] if quick else HUBER_SWEEP_KG

    configs = []
    for seed in seeds:
        for lossName, huberKg in LOSSES:
            configs.append(dict(loss=lossName, huber_kg=huberKg, kind="none", rate=0.0, seed=seed))
            for kind in CORRUPTION_KINDS:
                for rate in rates:
                    configs.append(dict(loss=lossName, huber_kg=huberKg,
                                        kind=kind, rate=rate, seed=seed))
        for kind in SWEEP_KINDS:
            for huberKg in sweepThresholds:
                configs.append(dict(loss="huber", huber_kg=huberKg,
                                    kind=kind, rate=SWEEP_RATE, seed=seed))

    # Drop duplicates
    seenIds = set()
    uniqueConfigs = []
    for config in configs:
        if runId(config) not in seenIds:
            seenIds.add(runId(config))
            uniqueConfigs.append(config)
    return uniqueConfigs


def appendRows(path, rows):
    pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    outDir = Path(args.out)
    outDir.mkdir(exist_ok=True)
    resultsPath = outDir / "results.csv"
    curvesPath = outDir / "curves.csv"
    finishedIds = set(pd.read_csv(resultsPath)["run_id"]) if resultsPath.exists() else set()

    allConfigs = buildConfigs(args.quick)
    toRun = [config for config in allConfigs if runId(config) not in finishedIds]
    print(f"{len(allConfigs)} runs total, {len(allConfigs) - len(toRun)} already done, "
          f"{len(toRun)} to go")

    splits = loadData(args.data)
    startTime = time.time()
    for runNumber, config in enumerate(toRun, 1):
        thisRunId = runId(config)
        results, epochLog = trainOne(splits, **config)
        results["run_id"] = thisRunId
        appendRows(resultsPath, [results])
        if epochLog:
            appendRows(curvesPath, [{"run_id": thisRunId, **epochStats} for epochStats in epochLog])

        secondsPerRun = (time.time() - startTime) / runNumber
        minutesLeft = secondsPerRun * (len(toRun) - runNumber) / 60
        print(f"[{runNumber:3d}/{len(toRun)}] {thisRunId:<32} "
              f"test_mae {results['test_mae']:6.2f} kg  "
              f"bias {results['test_bias']:+7.2f}  ETA {minutesLeft:5.1f} min")

    print(f"\nDone. Results in {outDir.resolve()}")


if __name__ == "__main__":
    main()