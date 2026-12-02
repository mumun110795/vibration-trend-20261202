[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/mumun110795/vibration-trend-20261202/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/mumun110795/vibration-trend-20261202/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

# Vibration Trend Classification and Onset Estimation

A dependency-free Python 3 classifier for irregularly sampled vibration series.
For each series it reports one of five labels — `sustained_rise`, `step_stable`,
`spike_recovery`, `no_change`, `insufficient_data` — and, for a change, the
onset time in days.

## How it works

Working in log-amplitude space, the program first separates low inactive
("floor") readings from active ones at the widest gap in the sorted values,
with a guard that keeps a genuine level step intact. It then applies the
brief's data-sufficiency rules (active count, active span, and the
tail-departure rule), and finally chooses between competing explanations of
the series — constant level, a level step, an anchored linear / quadratic /
square-root rise, and a three-segment spike — by clipped least-squares loss
computed from prefix sums. Onsets are refined by walking the smoothed series
back to the first sustained departure from baseline. The detector is fully
deterministic and runs a 30,000-reading case in well under the 1.2 s cap.

## Run

```
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Each `<id>.in` file in the input directory is a JSON object with
`timestamps` and `values` arrays; the matching `<id>.out` receives
`{"label": ..., "onset_time": ...}`.

Entry for make.fun's [Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) bounty.

Submitted to [make.fun](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) · referral [vdsf53gd](https://make.fun/?ref=vdsf53gd)
