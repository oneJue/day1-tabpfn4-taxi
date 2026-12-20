# Predicting NYC Taxi Trip Times with TabPFN-4: How Much History Helps?

*“How long until you get here?”* For [one New York cab ride](media/README.md#the-ride-behind-the-story), TabPFN-4 estimated **25 minutes** with a random sample of 100,000 past trips and **20 minutes** with the full history. The ride took 16 minutes. What changed across a whole week?

We compared predictions for the **same 28,000 rides** from January 25–31, 2024.

- **Full history gave the lowest error.** Increasing the training set from 100,000 to 2,205,325 trips cut root mean squared error (RMSE) by **4.6%**, from 5.375 to 5.127 minutes.
- **One million trips captured 93% of the net reduction in errors over five minutes.** Compared with random 100k, the 1M sample produced 195 fewer misses in 34.8 seconds of batch time. Full history produced 210 fewer in 71.3 seconds.

[![Watch the English film: a yellow cab passes the New York skyline at dusk.](media/poster.jpg)](media/day1.mp4)

[Watch in English · 2:52](media/day1.mp4) · [Captions and transcript](media/README.md) · [All six results](#results-on-the-same-28000-rides) · [Reproduce the analysis](#reproduce-the-analysis)

## Which 100,000 trips would you keep?

**Changing the sample mattered more than expanding it.** Drawing 100,000 trips at random across 24 days instead of taking the latest 100,000 lowered mean absolute error (MAE) from 3.968 to 3.353 minutes. That’s a **37-second** improvement at the same 19,049 tokens. Expanding the random sample to full history reduced MAE by another **6.6 seconds**.

## Where did prediction error fall most?

We grouped rides by how often their route (pickup zone → destination zone) appeared in the full training history.

For the **507 rides** on routes seen just **1–9 times**, MAE fell from 10.57 to 8.49 minutes. The drop averaged **2.08 minutes per ride** and ranged from 1.21 to 3.04 minutes [across the seven test days](cases/taxi/results/day_band_pairs.csv).

![Random 100k to full history: the largest MAE drop per ride was 124.8 seconds on routes seen 1–9 times. Routes seen at least 100 times contributed the most to the overall drop, at 2.49 seconds.](cases/taxi/results/figures/route_gains.png)

The 1–9 group accounted for **1.8% of rides but 34% of the MAE reduction**. Routes seen **100+ times** improved by just **2.7 seconds per ride**, but accounted for 25,940 rides. [Weighted by ride count](cases/taxi/results/paired_four_groups.csv), they contributed slightly more to the overall reduction: **2.49 seconds** versus **2.26 seconds** for the 1–9 group.

## What did the last 1.2 million trips add?

**15 fewer misses for 36.5 extra seconds of batch time**, at the same token count. From 1M to full history, 355 estimates moved within five minutes of the actual duration and 340 moved out. From random 100k to full history, [868 moved in and 658 moved out](cases/taxi/results/exact_crossings.csv), for 210 fewer misses.

## Results on the same 28,000 rides

RMSE gives large errors more weight. MAE is the average absolute difference between predicted and actual duration. A miss is an error of **more than five minutes** in either direction.

| Model and training trips | RMSE (min) | MAE (min) | Misses | Fit + batch prediction | Tokens |
|:--|--:|--:|--:|--:|--:|
| TabPFN-4 · random 100k | 5.375 | 3.353 | 5,127 | 13.2 s | 19,049 |
| TabPFN-4 · random 1M | 5.191 | 3.260 | 4,932 | 34.8 s | 1,033,224 |
| TabPFN-4 · full 2,205,325 | **5.127** | **3.242** | **4,917** | 71.3 s | 1,033,224 |
| TabPFN-4 · latest 100k | 6.032 | 3.968 | 7,200 | 14.1 s | 19,049 |
| TabPFN-3.5 · same random 1M | 5.234 | 3.280 | 5,032 | 407.0 s | 516,612 |
| Historical route mean · full | 6.380 | 3.989 | 6,891 | Not timed | 0 |

**Same million trips, different models.** With identical training rows, test rides, features and two estimators each, TabPFN-4 completed the batch in 34.8 seconds versus 407.0 for TabPFN-3.5: **11.7× as fast at twice the tokens** in these runs.

## How we measured it

- **At pickup.** We used the pickup zone, weekday, time of day (sine and cosine) and the rider’s destination, represented by the recorded drop-off zone. Fare, distance and drop-off time were excluded from the inputs. The route-mean baseline used the global training mean for unseen routes.
- **Training and test split.** The [NYC TLC yellow taxi data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) contained 2,964,624 rows for January 2024. We kept rides lasting 1–120 minutes with both zone IDs in 1–263. Training used January 1–24 pickups completed before midnight at the start of January 25. The random 100k sample is a subset of the random 1M (seed 42). We sampled 4,000 test rides per day for the next seven days. [Sampling code](cases/taxi/data.py)
- **Timing and hardware.** We timed one hosted fit and all 28,000 predictions per run, including network and service time. The Apple Silicon client ran macOS 27.2.1, Python 3.12.13 and `tabpfn-client` 0.11.4. Prior Labs did not expose the server accelerator type or count. Tokens are measured changes in the usage counter. [Timing code](cases/taxi/predict.py) · [Run records and sample hashes](cases/taxi/results/summary.json)

## Reproduce the analysis

From the repository root, with `uv`:

```bash
uv run --python 3.12 --with-requirements requirements.lock ./run_all.sh
```

With [dependencies](requirements.lock) already installed, run `./run_all.sh` offline. It checks all six runs against the [saved predictions](cases/taxi/results/predictions.csv.gz), prints the findings and rebuilds the figure and three CSV tables. It needs no API key or raw data. The original runs supply the timings and token counts.

[Experiment code](cases/taxi/experiment.py) · [Hosted dependencies](requirements-hosted.txt) · [Rebuild the film](media/README.md#rebuild-the-film) · [License](LICENSE)
