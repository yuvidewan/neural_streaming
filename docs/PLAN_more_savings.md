# Plan: more savings before the final test (written 2026-12-24, before any of its code or training)

**Status: waiting for the user's approval. Nothing here has started.**

## Why

Gate H4 failed. The filters shipped on Dec 23 are better, but still below some of its bars. This plan
tries to close the gap in the time we have gained (we are about four weeks ahead), with a fixed limit on
effort. H4's verdict stays FAILED and its bars do not move; the last step below measures again against
the same numbers and is reported as a new gate.

| Development set, x264 low-delay | Now | H4's bar |
|---|---|---|
| camera 1080p | −6.76% | −8% |
| screen | −2.10% | −3%, no clip above 0% |
| animation | −9.84% | −3% (met) |
| camera 720p and 480p, light filter | −2.39% | −4%, every video at most −1% |

## A correction to our own record

`docs/PLAN_hybrid.md` said that the filter wins on every development video except the typing clip (x264
default, +0.55%). That is wrong. **The light filter also loses on CityAlley with x264 default: +2.14% at
720p and +5.72% at 480p.** The scores have been on disk since Dec 14, but H4's verdict, and the count
taken from it, included the light filter with x264 low-delay only. Without the bytes of our side
messages these clips are at −1.62% and −1.11%, so the messages are the cause. Step 1 is the fix.

## What was measured for this plan (Dec 24, development videos, no training)

Five of the 13 quality levels, 96-frame clips. BD-rate against the same encoder without the filter.
Scripts and logs: `outputs/p21_more_savings_plan`.

**1. Side messages cost more than they should.** The sender changes the filter level whenever another one
is a little better. Each change costs about 30 bytes, and with B-frames the best level can change on
almost every frame (91 changes in 96 frames on the worst clip). From the full scores, 13 quality levels:

| Shipped filter | Set | x264 default, now | without message bytes |
|---|---|---|---|
| pilot_fix | camera 1080p | −5.97% | −6.63% |
| full_fix | screen | −1.47% | −2.43% |
| light v2 | camera 720p | −1.93% | −2.99% |
| light v2 | camera 480p | −0.32% | −2.32% |

On the other encoder settings (no B-frames) messages cost 0.03 to 0.44 points.

The new rule (step 1), really run on every frame, all message bytes counted:

| Filter, base | Clips | Today's rule | New rule |
|---|---|---|---|
| light v2, x264 default | 480p, mean of 4 | −0.23% | **−2.31%** |
| | CityAlley 480p | +5.66% | **−1.32%** |
| light v2, x264 default | 720p, mean of 4 | −1.82% | **−2.97%** |
| | CityAlley 720p | +2.43% | **−1.82%** |
| light v2, x264 low-delay | 480p, mean of 4 | −1.94% | **−2.26%** |
| full_fix, x264 default | typing | +0.04% | **−2.93%** |
| pilot_fix, x264 default | CityAlley 1080p | −3.75% | **−5.79%** |

So all three losing clips win with it. (With five quality levels instead of 13 the numbers differ a little
from the full scores: typing is +0.55% there.)

**2. A last layer corrected by the sender.** The sender has the original video. From frames it has
already sent it can work out, by plain least squares and without any training, a small correction of the
filter's last layer that suits this video, and send it (about 100 to 900 bytes, at most about once a
second). The player adds it to its 8-bit weights, so **it does no extra work per pixel**.

- "Same frames": made from the frames it is used on. A file can do this; a live stream would need 1 s of delay.
- "Next frames": made from frames 1 to 48 and used on 49 to 96. No delay, so it suits live streaming.
- The correction's bytes are counted. The level messages are not, in any column.

| Filter | Set, base | Filter alone | Same frames | Filter alone, frames 49 to 96 | Next frames |
|---|---|---|---|---|---|
| pilot_fix | camera, x264 low-delay (8-bit) | −7.02% | −9.31% | −7.05% | **−8.79%** |
| pilot_fix | camera, x264 default | −6.65% | −8.86% | −6.89% | **−8.68%** |
| full_fix | screen, x264 low-delay | −2.15% | −4.82% | −2.01% | **−3.58%** |
| full_fix | screen, x264 default (8-bit) | −2.41% | −6.64% | −2.75% | **−5.57%** |
| full_fix | animation, x264 low-delay | −10.20% | −11.88% | −11.03% | **−11.59%** |
| light v2 | camera 720p, x264 low-delay | −3.07% | −3.98% | −3.03% | **−3.72%** |
| light v2 | camera 480p, x264 low-delay | −2.35% | −2.88% | −2.33% | **−2.73%** |

Rows marked 8-bit put the correction into the player's 8-bit weights; that costs at most 0.1 points on the
mean. With "next frames", every 1080p camera clip and both animation clips gain. Two clips get worse: slides
(−1.11% to −0.58% on x264 default, −0.84% to −0.56% on low-delay) and CityAlley at 480p (−1.67% to −1.60%),
because this test sent every correction, useful or not. The real sender must send one only when it pays.

**3. Ideas that are not worth it now.**

| Idea | Measured | Decision |
|---|---|---|
| a different level for each block of the picture | 0.0 to 0.3 points on every set | no: a new message format for almost nothing |
| the better of two filters for each frame | camera 0.05, screen 0.2, animation 1.3 points | no: twice the sender's work; animation already meets its bar |
| other x264 settings under the filter (colour quality up or down, deblocking weaker or stronger; camera, x264 low-delay) | the usual setting gives −7.07%; the five others −4.27% to −7.07% | no: none is better |

**4. What our training records say** (nothing new was trained):
- pilot_fix has +0.418 dB on held-out crops, the same filter without rounding +0.471 dB. Two repairs each
  won part of that back (the calibration fix, and learned scales: +0.427 dB without the fix). They were
  never used together.
- The scores jump by about 0.013 dB from check to check, and rose most right after the learning rate was
  cut. Averaging the weights over the last steps, and a smoother cut, are standard answers and untested here.
- The light filter was never retrained with the calibration fix, which gave the full filter 1.5 to 1.7
  points on camera video.

## The steps

All bytes are counted, all 13 quality levels are used, and choices are made on development videos only.
Bars are fixed now.

**Step 1: fewer side messages. No training.**
- The sender stays on its level until the summed loss of staying is worth more than one message. It looks
  only at past frames and needs at most 4 filter runs per frame, the limit of gate H1. Format and player
  do not change.
- **Bar:** no set on any base encoder is more than 0.05 points worse than today; every shipped filter's
  clips are below 0% on x264 default, the two CityAlley clips and typing included.
- **If it fails:** today's rule stays wherever it is better, and losing clips are reported as losses.

**Step 2: the corrected last layer. No training.**
- **2a, the measurement:** a real encoder and decoder of the correction, all quality levels, made only
  from frames already sent, sent only when it pays, dropped at a scene cut (one joined clip with a cut is
  added to test this).
  - **Bar, against step 1:** camera on x264 low-delay at least 1.0 point better on the mean; no set worse on
    the mean; no clip more than 0.1 points worse; VMAF NEG on camera not more than 0.3 points worse.
  - **If it fails:** step 2 ends there. The player is not touched.
- **2b, the product:** a new message (old streams keep playing exactly as they do now), the player, the live
  sender, and damaged corrections in the broken-stream tests.
  - **Bars, as before:** 0 frames differ between the player and the reference on both chips; under 1% of
    frames dropped (gate H3's test); 30 frames/s and under 2 s of delay (gate H6's test); no crash on
    damaged messages.

**Step 3: short training trials.** One at a time, at night, at most 2 h each.

| Trial | What | Passes if |
|---|---|---|
| A | pilot_fix's recipe with learned scales as well | held-out at least +0.428 dB (pilot_fix +0.418) |
| B | the better of A and pilot_fix, with averaged weights and a smooth learning-rate cut | at least 0.010 dB better than what it starts from |
| C | the same, with a loss that counts dB instead of squared error | the same |

- A passing trial is scored on the camera videos. It replaces pilot_fix only if it is at least 0.3 points
  better on x264 low-delay and no worse on the mean of any other base.
- **The light filter once more** (8 h, with the calibration fix and with what passed above). It replaces
  light v2 only if it is at least 0.5 points better on x264 low-delay (mean of 720p and 480p) and no worse
  on the mean of any other base.
- **If all three trials fail:** no more training for camera. Only the light filter's run remains.

**Step 4: measure again, then freeze.** Every changed filter gets all five base encoders, VMAF NEG,
bit-exactness and speed. The result is compared with H4's bars and reported as gate S4. After that the
filters and the sender are frozen for the final test.

## Cost and dates

| Step | Graphics card | Dates |
|---|---|---|
| 1 and 2a, scored in one pass | about 14 h (one long night) | Dec 25 to 28 |
| 2b | about 1 h | Dec 28 to Jan 4 |
| 3, three trials and their scores | about 9 h | nights, Dec 29 to Jan 3 |
| 3, the light filter and its scores | about 10 h | one night, by Jan 6 |
| 4 | about 10 h | Jan 7 to 10 |
| **Total** | **about 44 h, never more than 50 h** | **done about Jan 10** |

**Hard stop: Jan 24,** or 50 graphics-card hours, whichever comes first. What has passed by then is kept
and everything else is dropped. That leaves three weeks before the filters are frozen on Feb 15. The dates
assume the laptop can run at night.

## What to expect

Estimates, not promises:

| Set | Now | After steps 1 and 2 | H4's bar |
|---|---|---|---|
| camera, x264 low-delay | −6.76% | about −8.5% | −8%: likely |
| camera, x264 default | −5.97% | about −8.2% | −5% (already met) |
| screen, x264 low-delay | −2.10% | about −3.5% | −3%: likely, but not certain for every clip |
| animation, x264 low-delay | −9.84% | about −10.4% | −3% (already met) |
| light filter, x264 low-delay | −2.39% | about −3.2% | −4%: open, needs the training run |
| losing clips (of 90 results) | 3 | 0 | none may lose |

- The short measurement flatters itself in three ways: five quality levels, 2-second clips without scene
  cuts, and ideas picked on the same videos. The screen clips are generated and repeat themselves, so real
  screen recordings may gain less.
- Training may add 0.3 to 1 point on camera, or nothing. Better training and the correction may repair the
  same errors, so their gains cannot simply be added.
- The final test uses videos never seen here and has the last word.

## What this means for the paper

- "One filter for every video" becomes "one filter for every video, plus a small correction the sender
  works out while streaming". The paper must show both numbers, with and without the correction.
- **The idea of sending filter updates is not new.** VVC's adaptive loop filter sends filter coefficients
  that the encoder works out by least squares. Nokia's group sends updates of neural post-filters, found by
  fine-tuning for each video ("Overfitting multiplier parameters for content-adaptive post-filtering in
  video coding", EUVIP 2022; [arXiv 2007.14267](https://arxiv.org/abs/2007.14267)). A recent preprint does
  it with low-rank updates ([arXiv 2609.37328](https://arxiv.org/abs/2609.37328)).
- What three quick searches on Dec 24 did not find: a neural post-filter's last layer solved directly, live,
  from past frames only, at no extra cost for the player, on H.264 in a browser. Three searches prove
  nothing. A proper literature check comes with step 2a, before any claim.
