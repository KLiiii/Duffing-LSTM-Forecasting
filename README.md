# Does Better One-Step Prediction Lead to Better Long-Term Forecasting?
### A Study on the Duffing Oscillator
**Kate Li & Christina Shan — ENM 5310 Final Project**

A model can predict the next observation accurately when given true histories, but accumulate errors when its predictions are fed back as inputs. This project studies that difference on the forced Duffing oscillator. The main question is whether short multi-step training improves the long-horizon forecasts of an LSTM, and how the training horizon affects accuracy and computation.

## Problem setup

The simulated system is

$$
\dot{x}=v, \qquad \dot{v}=0.3\cos(1.2t)-0.2v-x-x^3.
$$

We generate 120 trajectories with different initial conditions and split them into 72 training, 24 validation and 24 test trajectories. Each trajectory is simulated over 40 time units with a sampling interval of 0.1. Position is standardized using training statistics only.

Models receive the previous 20 positions and the known forcing phase. During recursive forecasting, predicted positions replace observations in the input window. Velocity is used only for diagnostics. This single-well parameter setting is not assumed to be chaotic.

![Duffing trajectories and phase plane](figures/duffing_data.png)

## Models and training

Persistence and Ridge regression provide simple baselines. The MLP has two 32-unit tanh layers. The LSTM has 32 hidden units and uses its final hidden state together with the forcing phase to predict the next position. Its hidden and cell states are reset for each input window.

The MLP is trained with horizons of 1 and 10 steps; the LSTM uses 1, 5 and 10 steps. For multi-step training, predictions are recursively fed back and gradients pass through the entire prediction chain. Comparing LSTM training horizons is the main ablation.

Each neural-network setting uses three seeds, Adam with a learning rate of 0.001, a batch size of 128 and 10,000 updates. Checkpoints are selected by 100-step validation NRMSE. Models share the data split and eligible training windows. The comparison uses equal update counts, so longer training horizons require more computation.

## Results

One-step NRMSE uses true histories. Recursive NRMSE averages squared errors over all steps up to the stated horizon before taking the square root. Both are normalized by the training-position standard deviation. Neural-network results are the mean ± sample standard deviation across three seeds.

| Model | Training horizon | One-step NRMSE | 100-step NRMSE | 200-step NRMSE |
|---|---:|---:|---:|---:|
| Persistence | — | 0.1198 | 1.4348 | 1.4680 |
| Ridge | 1 | 0.0013 | 0.3034 | 0.3343 |
| MLP | 1 | 0.0019 ± 0.0003 | 0.0211 ± 0.0032 | 0.0600 ± 0.0366 |
| MLP | 10 | 0.0154 ± 0.0181 | 0.0966 ± 0.1049 | 0.3256 ± 0.3508 |
| LSTM | 1 | 0.0017 ± 0.0003 | 0.0116 ± 0.0008 | 0.0119 ± 0.0020 |
| LSTM | 5 | 0.0016 ± 0.0003 | 0.0105 ± 0.0022 | **0.0101 ± 0.0021** |
| LSTM | 10 | 0.0022 ± 0.0003 | 0.0104 ± 0.0036 | 0.0103 ± 0.0040 |

![Forecast errors and LSTM training-horizon ablation](figures/forecast_errors.png)

Ridge has the lowest one-step error but much larger recursive errors than the LSTM. Thus, one-step accuracy alone does not give the same model ranking as long-horizon forecasting.

For the LSTM, five-step training reduces mean 200-step error by approximately 15% relative to single-step training. Increasing the training horizon to ten steps does not improve the mean further. Mean training-loop times increase from approximately 79 seconds for single-step training to 126 and 180 seconds for five- and ten-step training. These times include validation and exclude compilation.

Multi-step training also does not help every architecture. The ten-step MLP is worse on average and varies considerably across seeds. Its seed-0 run has a 200-step error of 0.7222 and selects its earliest recorded validation checkpoint, at update 500. Later validation errors are larger. This shows poor validation behavior in that run, although it does not identify its cause. All three seeds are included in the reported results.

![MLP validation behavior and per-seed test errors](figures/mlp_failure.png)

## Running the experiment

[Open the notebook in Google Colab](https://colab.research.google.com/github/KLiiii/Duffing-LSTM-Forecasting/blob/main/analysis.ipynb)

Select a GPU runtime and run the notebook cells in order. The notebook downloads missing Python files from this repository. If installation requires a session restart, restart and continue from the imports cell. The executed notebook includes the complete training logs, result tables and figures, so these can also be inspected without retraining.

The reported experiment used Python 3.13.16, JAX 0.11.1, Flax 0.12.12 and Optax 0.2.9 on a Colab GPU. Generated results and checkpoints are saved under `results/`, and figures under `figures/`. The final notebook cell downloads an output archive.

| File | Contents |
|---|---|
| [data.py](data.py) | Duffing simulation, trajectory splits, normalization and history windows |
| [models.py](models.py) | Persistence, Ridge, MLP and LSTM |
| [train.py](train.py) | Recursive prediction, training objectives and validation checkpoint selection |
| [analysis.ipynb](analysis.ipynb) | Full experiment, outputs and discussion |
| [figures/](figures/) | PNG and PDF versions of the result figures |

## Limitations

The experiment covers one parameter setting, one data split and three training seeds. The forcing phase is known, and forecasts start from the same initial history length. A periodic late-time response may make long-horizon prediction easier. The LSTM also has more parameters than the MLP, so architecture comparisons do not isolate recurrence alone. The results describe forecast accuracy rather than a mathematical guarantee of stability. Further experiments could vary the data split and forcing strength, or examine whether a smaller learning rate improves multi-step MLP training.

