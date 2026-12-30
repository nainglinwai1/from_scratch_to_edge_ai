# Case Study: Calibrating a Low-Cost Air-Quality Sensor with a Small Neural Network

**Week 4 — Neural Networks from Scratch** · **Illustrative composite**

> **Read this first.** Original illustrative composite built from public technical facts; not a report of a specific organization's deployment. Scenario numbers are illustrative unless marked as verified Week 4 course results. Sources: §7.

## 1. Scenario and constraints

A city environmental health team operates 60 low-cost air-quality nodes on schools and libraries. Each measures PM2.5 (fine particles up to 2.5 µm) with an inexpensive optical sensor, plus temperature and humidity. Nearby regulatory stations use reference instruments. The team wants low-cost readings that track the reference closely enough to guide public advisories.

Low-cost optical sensors are not reference instruments: readings drift with humidity, temperature, particle composition, and sensor age. A humid morning can make a raw sensor read several times the reference value. The team has paired data from 8 co-located nodes over six weeks — about 12,000 paired readings, a subsample of the minute-level stream, of raw sensor, temperature, humidity, and reference PM2.5 (illustrative). The task is **calibration**: learn a function mapping raw features to reference PM2.5. A small model (a few dozen parameters) must run on a microcontroller or gateway and update every minute.

## 2. Why a neuron and a hidden layer?

A single neuron with a linear output is linear regression:

```text
predicted PM2.5 = w1 × raw_sensor + w2 × humidity + b
```

This baseline is already useful because humidity explains much of the error. But residuals show curvature: at low concentrations the sensor over-reads in humid air, and at high concentrations it under-reads. A straight plane cannot capture that.

Add a hidden layer of eight sigmoid neurons, each computing a weighted sum plus bias and applying a non-linearity. The eight hidden values become new features that respond differently across the input space, and the output layer combines them:

```text
hidden: 2 inputs -> 8 neurons    2×8 + 8 = 24 parameters
output: 8 hidden -> 1 output     8×1 + 1 = 9 parameters
total                            33 parameters
```

The count matches the 2–8–1 two-moons network in Session 2, but the output activation is **linear**, not sigmoid. PM2.5 is a concentration in µg/m³, not a probability; sigmoid would squash predictions into `(0, 1)` and could never represent 35 µg/m³. The hidden layer supplies non-linearity, the output stays linear, and the loss is **mean squared error**, not binary cross-entropy. Matching output activation and loss to the target is a design decision, not an afterthought.

Thirty-three parameters against roughly 8,000 training readings (four of six weeks; illustrative) is a sensible ratio. 

## 3. Training and honest evaluation

**Split by time, not at random.** A random split puts readings from the same afternoon in both training and test sets, so the model can memorise that day's weather. The team trains on weeks 1–4 from all nodes, validates on week 5, and holds out week 6 as test. It also checks per-node errors to see whether the model transfers to an unseen node. Standardisation statistics are fitted on training data only.

**Train, verify, then evaluate.** The network uses full-batch gradient descent on MSE. Before training, a finite-difference gradient check compares analytic and numerical gradients on a few readings; the maximum relative error must be below `1e-6`. The learning rate is chosen on validation loss. The test week is opened once, after all choices.

| Model / task | Inputs | Parameters | Held-out result |
|---|---|---:|---|
| Raw sensor, no calibration | PM2.5 counts | 0 | RMSE 11.2 µg/m³ (illustrative) |
| Linear calibration | raw sensor, humidity | 3 | RMSE 6.8 µg/m³ (illustrative) |
| Small neural network | raw sensor, humidity, temperature | 33 | RMSE 4.1 µg/m³ (illustrative) |
| **Week 4 two-moons demo (verified)** | 2 features | 33 | **99.00% test accuracy** (99/100) |

The illustrative network still under-read high-concentration events above 50 µg/m³, where training data were sparse; the team treated this as a data-coverage problem. The verified course run — 2–8–1 sigmoid network, 2,000 full-batch epochs, `lr = 2.0`, seed 42 — reaches 98.33% training, 95.00% validation, and 99.00% test accuracy (99/100); see `demos/artifacts/metrics.json`.

## 4. What went wrong, and what the team learned

**(a) The first split was too optimistic.** A random 80/20 split gave RMSE 3.2 µg/m³ (illustrative). Splitting by time exposed the real gap (4.1): the earlier model had learned the weather of specific days.

**(b) A neural network must beat a linear baseline.** With humidity included, the linear baseline was strong; the network's advantage was modest but persistent, especially at the extremes. Published calibration studies report strong results from tree ensembles and nearest-neighbour methods; the team would not assume a neural network wins without comparing.

**(c) Capacity and validation.** With 64 hidden units and no validation monitoring, training loss kept falling while validation loss rose — the same pattern as Session 2's `lr = 4.0` run, which had the lowest training loss (`0.0349`) but worse validation loss (`0.1566`) than `lr = 2.0` (`0.1383`). The team reduced the hidden layer to 8 units.

**(d) Drift is a maintenance problem.** Sensor response changes as dust collects on the optics; a model calibrated in spring may be biased by autumn. Recent field-calibration work uses temporal covariates such as deployment age and time of day. The practical answer is periodic re-calibration with fresh co-located data and a drift monitor.

## 5. Lessons for Week 4

- **Neuron, layer, network:** the same weighted-sum arithmetic calibrates a sensor and classifies two moons; only the output activation, loss, and data change.
- **Non-linearity buys curvature,** but validate it beats a linear baseline; **loss follows the target** (MSE for concentration, BCE for probability).
- **Splits carry meaning:** random splits leak time and weather.
- **Backprop computes gradients; gradient descent updates weights.** Verify gradients with finite differences and choose the learning rate on validation.
- **Report honestly:** baseline, units, test size, and caveats.

## 6. Discussion questions and instructor notes

**Q1. The team sees RMSE 3.2 with a random split and 4.1 with a time-based split. Which should it report, and why?**  
*Suggested answer:* 4.1. Deployment is on future days; the random split leaks same-day weather into training and test, making the estimate optimistic.

**Q2. Why linear output plus MSE here, when Session 2 uses sigmoid plus BCE?**  
*Suggested answer:* The target is a concentration, not a probability. Sigmoid restricts outputs to `(0, 1)`; BCE assumes binary labels. A linear output with MSE matches a real-valued target; the hidden layer still supplies non-linearity.

**Q3. A colleague wants 128 hidden units because training loss is lower. What do you check?**  
*Suggested answer:* Validation loss and the validation curve. Lower training loss with higher validation loss signals overfitting. Compare with the 8-unit model on the same split and seed, and check per-node and high-concentration errors.

**Q4. Why run a gradient check before trusting the calibration?**  
*Suggested answer:* A silent backward-pass bug can still let the loss fall slightly while producing wrong weights. Central differences on a few samples confirm the analytic gradients; relative error below `1e-6` is the passing bar.

**Q5. Error grows after three months as the sensor ages. Is that a network problem or a data problem?**  
*Suggested answer:* Distribution shift (drift): the model learned the old sensor response. Collect fresh co-located data, re-calibrate, and monitor drift; temporal features such as deployment age or time of day can help.

## 7. Sources consulted

All links were opened on 2026-12-30; domain sources support the context and methods, not the illustrative numbers.

1. Esposito, E., De Vito, S., Salvato, M., Bright, V., et al. “Dynamic neural network architectures for on field stochastic calibration of indicative low cost air quality sensing systems.” *Sensors and Actuators B: Chemical*, 231 (2016), 701–713. https://doi.org/10.1016/j.snb.2016.03.038. Accessed 2026-12-30.
2. Taştan, M. “Machine Learning–Based Calibration and Performance Evaluation of Low-Cost Internet of Things Air Quality Sensors.” *Sensors*, 25(10) (2025), 3183. https://doi.org/10.3390/s25103183. Accessed 2026-12-30.
3. Ali, S., Alam, F., Potgieter, J., & Arif, K. “Leveraging Temporal Information to Improve Machine Learning-Based Calibration Techniques for Low-Cost Air Quality Sensors.” *Sensors*, 24(9) (2024), 2930. https://doi.org/10.3390/s24092930. Accessed 2026-12-30.
4. U.S. Environmental Protection Agency. “Air Sensor Toolbox.” https://www.epa.gov/air-sensor-toolbox. Accessed 2026-12-30.
5. U.S. Environmental Protection Agency. “Air Sensor Performance Targets and Testing Protocols.” https://www.epa.gov/air-sensor-toolbox/air-sensor-performance-targets-and-testing-protocols. Accessed 2026-12-30.
6. Rumelhart, D. E., Hinton, G. E., & Williams, R. J. “Learning representations by back-propagating errors.” *Nature*, 323 (1986), 533–536. https://doi.org/10.1038/323533a0. Accessed 2026-12-30.
