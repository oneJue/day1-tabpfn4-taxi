# One ride, two estimates

[Watch the English film · 2:52](day1.mp4) · [English captions](day1.srt) · [中文字幕](day1.zh.srt) · [中文译稿](day1.zh.md)

A cab pulls away. A message arrives: *“How long until you get here?”* Two estimates differ by nearly five minutes. The film follows this ride from pickup to arrival and asks how much more history helped across a week of 28,000 rides.

| Time | In the film |
|:--|:--|
| 0:00 | One cab, two estimates. |
| 0:18 | What we know at pickup and how we set aside a week of rides. |
| 0:40 | Which matters more: how many trips we keep or which ones we choose? |
| 1:12 | The routes with the largest drop in error per ride. |
| 1:31 | How frequent routes contribute to the overall improvement. |
| 1:50 | The five-minute target, batch time and a comparison with TabPFN-3.5. |
| 2:29 | The passenger replies. How close was the estimate? |

## The ride behind the story

The cab traveled from zone 263 to zone 248 in **16.42 minutes**. That pair appeared three times in the training history.

| TabPFN-4 training history | Estimate | Absolute error | Within five minutes? |
|:--|--:|--:|:--|
| Random 100k | 24.53 min | 8.11 min | No |
| Full history | 19.66 min | 3.24 min | Yes |

The estimates and duration come from [test row `2148616`](../cases/taxi/results/predictions.csv.gz), the lowest zero-based source row ID among rides on routes seen 1–9 times. The street scene, route drawing and messages are illustrations. [See the full week’s results](../README.md#results-on-the-same-28000-rides).

## Rebuild the film

From the repository root with Python 3.12:

```bash
python -m pip install -r requirements.lock -r media/requirements-video.txt
python media/build_film.py
```

The MP4 contains a single English audio track and English captions. The separate Chinese subtitles follow the same phrase timings. The renderer checks the frame count, matches the embedded captions to the English SRT and compares each chapter’s audio with its [English narration](narration.json) recording (Kokoro-82M, `af_heart`).

After installation the build runs offline. To render a separate copy, add `--output /path/to/taxi.mp4`.
