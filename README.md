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

## Results

## Running the experiment

## Limitations

