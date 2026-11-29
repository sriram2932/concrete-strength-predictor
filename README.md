# Concrete Strength Predictor

I am a quantity surveyor learning machine learning, and this is the third project in my ML track. The question is one I have asked on real sites: given a concrete mix, how strong will it be?

It learns from 1030 lab tested mixes in the UCI Concrete Compressive Strength dataset and predicts the compressive strength in MPa from the mix proportions and the age of the concrete. Four models compete, and the winner is picked on a validation set the models never trained on.

## Results

These are the real numbers from running `train` on the full dataset, seed 42. All errors are in MPa.

| Model | CV MAE | Validation MAE | Validation R2 |
| --- | --- | --- | --- |
| Ridge (alpha 10) | 5.34 | 5.83 | 0.825 |
| Random forest (300 trees) | 3.97 | 3.69 | 0.894 |
| Gradient boosting (lr 0.1) | 3.39 | 3.29 | 0.911 |
| PyTorch neural net (64, 32) | n/a | 4.55 | 0.885 |

The winner on validation was gradient boosting. After refitting it on train plus validation, it scored on the held out test set of 206 mixes: MAE 2.97 MPa, RMSE 4.10 MPa, R-squared 0.938, against a mean actual strength of 36.32 MPa. Predicting the training mean for every mix, the baseline, misses by 13.57 MPa on the same test set.

Read the test score with care. It is a little better than the validation score, which usually means the test set happened to be slightly easier, not that the model got better. The cross validated MAE of 3.39 MPa is the number I trust most. It says the model is typically within about 3 to 4 MPa of the true strength, which is useful for a first check on a mix and not good enough to sign off a design.

The honest headline is that gradient boosting won and the neural net came last. The net stopped after 125 epochs and still missed by 4.55 MPa on validation. On 618 training rows a small net has more freedom than data, so it memorises instead of learning. I kept it in the repo because the comparison is the point: on a dataset this size, the tree model wins, and saying so is better than hiding it.

## Sample data

The file `data/concrete.csv` holds the UCI Concrete Compressive Strength dataset, 1030 lab tested mixes with no missing values. See `data/DATA_SOURCE.md` for the source and citation. The eight inputs are cement, blast furnace slag, fly ash, water, superplasticizer, coarse aggregate and fine aggregate in kg per cubic metre, plus the age in days. The target is the lab measured compressive strength in MPa. This is real published data, not made up sample data.

## How to run it

You need Python 3.10 or newer.

Install the dependencies. PyTorch comes from the CPU index so the download stays small and does not pull in CUDA libraries:

```bash
pip install -r requirements.txt
```

Train all four models, compare them, and save the best:

```bash
python -m concrete_strength_predictor train data/concrete.csv
```

Predict the strength of one mix, in MPa:

```bash
python -m concrete_strength_predictor predict --cement 350 --slag 50 --fly-ash 0 --water 180 --superplasticizer 5 --coarse-aggregate 1000 --fine-aggregate 700 --age-days 28
```

Options for training: `--seed` sets the random seed (default 42), and `--output-dir` sets where the model and results go (default `models/`).

Run the tests:

```bash
python -m pytest tests/ -v
```

## How it works

The data is split before anything is trained: 60 percent train, 20 percent validation, 20 percent test, stratified by age band so every set holds a fair share of young, 28 day and old mixes. The split happens first so no model ever sees the test mixes while it is being built or picked.

Features come from the mix in two parts. The eight raw inputs go in as they are, plus six features a QS or site engineer would reach for by hand: the water to binder ratio, the total binder, the slag and fly ash shares of the binder, the coarse to fine aggregate ratio, and the log of the age, since strength grows fast in the first days and then flattens. Everything is standardised at the end.

Model selection follows the order a real project follows. Ridge, random forest and gradient boosting pick their settings by 5-fold cross-validation on the training set. The neural net is tuned by early stopping on the validation set, and the number of epochs it ran for is recorded. Each model is scored on the validation set, and the lowest validation MAE wins. The winner is refit on train plus validation, so the saved model has seen everything except the test mixes, and the test set is scored once at the end.

The neural net is a small feed-forward net, 64 then 32 hidden units with dropout, trained with Adam and early stopping on the validation set. When it wins, the final model is refit for the same number of epochs without early stopping, so the test set is never used to decide when to stop.

## Honest scope

This is a learning project, not a mix design tool. It works best on mixes that look like the ones in its training data, and it will be wrong on anything unusual, like very high strength mixes or ages past a year. The dataset is lab data, and real site concrete varies with curing, temperature, batching and testing, so a prediction here is a starting point for a human to check, not a number to put in a design. If you use your own lab data it will do better, but you should still check every prediction before it goes anywhere near a real structure.

This repo is part of my portfolio for the NUS BEng Infrastructure and Project Management application, for SUTD holistic admissions, and for the Mercor Machine Learning Engineer Talent Network. It is the third of seven ML track projects, after the BOQ rate predictor and the Tamil text classifier.
