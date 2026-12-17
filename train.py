"""
Trains one model under one condition and returns its metrics

Run " python train.py --loss mse --kind none --rate 0 --seed 0 " to check
the clean baseline before running everything

Every condition uses identical settings and are fixed once on clean data and never tuned
per condtition so the only stuff that changes between runs are the loss and the label corruption
"""
import argparse
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LinearRegression
from corrupt import corrupt

FEATURES = ["squat", "bench", "bodyweight", "age", "is_male"]
TARGET =  "deadlift"

#the goal is to predict deadlift / 100 kg, it is a constant on purpose 
#since scaling be the mean/std of the labels in training would let the corruption
#change the scaling and muddy the comparison

LABEL_SCALE_KG = 100.0
HIDDEN = 64
EPOCHS = 40
BATCH = 512
LR = 1e-3

def loadData(data_dir = "data"):
    dfs = {s: pd.read_csv(f"{data_dir}/{s}.csv") for s in ["train", "val", "test"]}

    mu = dfs["train"][FEATURES].mean()
    sd = dfs["train"][FEATURES].std()
    return {
        s: (((df[FEATURES] - mu) / sd).to_numpy(np.float32),
            df[TARGET].to_numpy(np.float64))
        for s, df in dfs.items()
    }


#loss functions

def makeLoss(name, huber_kg=None):
    if name == "mse":
        return lambda pred, target, r="mean": F.mse_loss(pred, target, reduction=r)
    elif name == "mae":
        return lambda pred, target, r="mean": F.l1_loss(pred, target, reduction=r)
    elif name == "huber":
        delta = huber_kg / LABEL_SCALE_KG #threshold given in kg converted to model units
        return lambda pred, target, r="mean": F.huber_loss(pred, target, reduction=r, delta=delta)
    raise ValueError(name)

def makeModel(seed):
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(len(FEATURES), HIDDEN),
        nn.ReLU(),
        nn.Linear(HIDDEN, HIDDEN),
        nn.ReLU(),
        nn.Linear(HIDDEN, 1)
    )
    return model

def testMetrics(pred_kg, y_kg):
    err = pred_kg - y_kg
    return {
        "test_mae": float(np.mean(np.abs(err))),
        "test_rmse": float(np.sqrt(np.mean(err ** 2))),
        "test_bias": float(np.mean(err)),  # > 0 means predictions drift too high
    }

def pullToWrong(predKG, truthKG, corruptedKG, corruptedMask):
    
    if not corruptedMask.any():
        return float("nan")

    predictionOffSet = predKG[corruptedMask] - truthKG[corruptedMask]
    corruptionOffSet = corruptedKG[corruptedMask] - truthKG[corruptedMask]
    
    return float(np.sum(predictionOffSet * corruptionOffSet) / np.sum(corruptionOffSet ** 2))

def gradShare(model, features, targets, corruptedMask, lossFn):
    
    if not corruptedMask.any():
        return float("nan")
    
    with torch.no_grad():
        predictions = model(features).squeeze(1)
    predictions = predictions.clone().requires_grad_(True)
    lossFn(predictions, targets, "sum").backward()
    gradientSizes = predictions.grad.abs()

    return float(gradientSizes[corruptedMask].sum() / gradientSizes.sum())

def trainOne(splits, loss, kind, rate, seed, huber_kg=None, verbose=False):
   
    trainFeatures, trainLabelsClean = splits["train"]
    valFeatures, valLabelsClean = splits["val"]
    testFeatures, testLabels = splits["test"]  # test labels are never corrupted

    # Same seed -> same corrupted rows for every loss
    randomGen = np.random.default_rng(seed)
    trainLabels, trainCorruptedMask = corrupt(
        trainLabelsClean, kind, rate, randomGen, y_train_for_sigma=trainLabelsClean)
    valLabels, _ = corrupt(
        valLabelsClean, kind, rate, randomGen, y_train_for_sigma=trainLabelsClean)

    runInfo = {"loss": loss, "huber_kg": huber_kg, "kind": kind, "rate": rate,
               "seed": seed, "n_corrupted": int(trainCorruptedMask.sum())}

    # Non-deep baseline: ordinary least squares which is the linear version of MSE
    if loss == "linear":
        linearModel = LinearRegression().fit(trainFeatures, trainLabels)
        results = {
            **runInfo,
            **testMetrics(linearModel.predict(testFeatures), testLabels),
            "pull_to_wrong": pullToWrong(linearModel.predict(trainFeatures),
                                         trainLabelsClean, trainLabels, trainCorruptedMask),
            "grad_share": float("nan"),
        }
        return results, []

    lossFn = makeLoss(loss, huber_kg)
    model = makeModel(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    trainX = torch.from_numpy(trainFeatures)
    valX = torch.from_numpy(valFeatures)
    testX = torch.from_numpy(testFeatures)
    trainY = torch.tensor(trainLabels / LABEL_SCALE_KG, dtype=torch.float32)
    corruptedMaskTensor = torch.from_numpy(trainCorruptedMask)
    shuffleGen = torch.Generator().manual_seed(seed)

    epochLog = []
    numTrain = len(trainX)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        shuffledOrder = torch.randperm(numTrain, generator=shuffleGen)
        lossSum = 0.0
        for batchStart in range(0, numTrain, BATCH):
            batchRows = shuffledOrder[batchStart:batchStart + BATCH]
            batchPredictions = model(trainX[batchRows]).squeeze(1)
            batchLoss = lossFn(batchPredictions, trainY[batchRows])
            optimizer.zero_grad()
            batchLoss.backward()
            optimizer.step()
            lossSum += batchLoss.item() * len(batchRows)

        model.eval()
        with torch.no_grad():
            valPredictionsKg = model(valX).squeeze(1).numpy() * LABEL_SCALE_KG
            testPredictionsKg = model(testX).squeeze(1).numpy() * LABEL_SCALE_KG
        epochStats = {
            "epoch": epoch,
            "train_loss": lossSum / numTrain,
            # val labels are corrupted too
            "val_mae": float(np.mean(np.abs(valPredictionsKg - valLabels))),
            # logged for the curves only and never used to choose anything
            "test_mae": float(np.mean(np.abs(testPredictionsKg - testLabels))),
            "grad_share": gradShare(model, trainX, trainY, corruptedMaskTensor, lossFn),
        }
        epochLog.append(epochStats)
        if verbose:
            print(f"  epoch {epoch:3d}  train_loss {epochStats['train_loss']:.4f}  "
                  f"val_mae {epochStats['val_mae']:6.2f} kg  "
                  f"test_mae {epochStats['test_mae']:6.2f} kg  "
                  f"grad_share {epochStats['grad_share']:.3f}")

    with torch.no_grad():
        trainPredictionsKg = model(trainX).squeeze(1).numpy() * LABEL_SCALE_KG
    results = {
        **runInfo,
        **testMetrics(testPredictionsKg, testLabels),
        "pull_to_wrong": pullToWrong(trainPredictionsKg, trainLabelsClean,
                                     trainLabels, trainCorruptedMask),
        "grad_share": epochLog[-1]["grad_share"],
    }
    return results, epochLog


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--loss", default="mse", choices=["mse", "mae", "huber", "linear"])
    parser.add_argument("--huber-kg", type=float, default=50.0)
    parser.add_argument("--kind", default="none",
                        choices=["none", "mixup", "noise_small", "noise_large"])
    parser.add_argument("--rate", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", default="data")
    args = parser.parse_args()

    splits = loadData(args.data)
    startTime = time.time()
    results, _ = trainOne(splits, args.loss, args.kind, args.rate, args.seed,
                          huber_kg=args.huber_kg if args.loss == "huber" else None,
                          verbose=True)
    print(f"\nFinished in {time.time() - startTime:.1f} s")
    for name, value in results.items():
        print(f"  {name:<14} {value:.3f}" if isinstance(value, float) else f"  {name:<14} {value}")


if __name__ == "__main__":
    main()