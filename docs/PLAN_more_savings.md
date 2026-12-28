# Plan: more savings before the final test (written 2026-12-24, before any of its code or training)

**Status: the user approved steps 1 and 2a on 2026-12-24 ("Yes, start"). Both PASSED the same day (last
section but one). Step 2b: approved by the user the same evening ("Yes, start 2b"); PASSED the same night, all five marks. Step 3: approved
("Start step 3"), started at 22:40 the same evening, paused by the user on 2026-12-27 from 00:43 to 12:56, running: trials A and B missed their bars, C passed its held-out bar on 2026-12-26, is 0.58 points better than pilot_fix on camera with x264 low-delay and better on the other four bases too, so by the rule it can replace pilot_fix (user's yes on 2026-12-27; all four checks passed, and it ships as the camera filter since 2026-12-28, last section); the light filter's run started on 2026-12-27 at 14:44 and ended on 2026-12-28 at 14:45: light_fix is better than light v2 on all five bases (1.10 to 1.55 points, 40 of 40 results), so by the rule it can replace light v2 (user's yes on 2026-12-28; four of its five checks before shipping passed, VMAF NEG missed its limit by 0.016 points; the user decided on 2026-12-29 to use it for everything of 720 lines or less, and it ships since then: last section). Step 3 is finished. Step 4: approved on 2026-12-29 ("Yes, start step 4"); gate S4 PASSED the same night, and the filters and the sender's rules are frozen for the final test (last section). This plan is finished.**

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
- **Solving for sent weights directly is not new either** (literature check with step 2a, Dec 24). Guided CNN
  restoration for AV1 (Kong, Ding, Liu, Mukherjee, Joshi, Chen,
  [ICIP 2020](https://rc.signalprocessingsociety.org/conferences/icip-2020/icip20vid319)) sends weights that
  mix the network's output channels, and the encoder finds them by least squares
  ([Google's ICIP 2024 slides](https://aomedia.org/docs/ML-Efforts-Google-Practical-Codecs-ICIP2024.pdf), which
  say that only 2 channels have been tried). There is a
  [patent](https://patents.google.com/patent/US12401802) on it. The paper must cite this as the closest work.
- What may still be ours, as far as this check could see: the whole last layer (48 feature channels to 24
  outputs) instead of 2 weights; a post-filter for H.264 that every browser can already decode; made live from
  frames already sent; folded into 8-bit weights, so the player's work and its exactness do not change.
- **Limits of the check:** five searches and four papers. The full text of two papers and one page could not be
  read (arXiv 2609.37328, arXiv 2207.05134, and the EUVIP 2022 paper). They must be read before the paper
  claims anything.

## Steps 1 and 2a as built: fixed before the full run (2026-12-24)

Code: `src/nvc/hybrid/sender.py` (`StickyLevel`), `src/nvc/hybrid/correction.py`,
`src/nvc/hybrid/splitfilter.py`, `scripts/hybrid_savings.py`; tests in `tests/test_hybrid_correction.py` and
`tests/test_hybrid_sender.py`.

**Step 1, the rule.**
- Each frame scores the three candidate levels, "off" and the level in force: at most 4 filter runs.
- The loss of staying is (best score minus score of staying) in dB. One dB is worth 18% of the expected bytes
  per frame. The loss is summed; above 30 bytes the sender switches to that frame's best level.
- Frames that carry a message anyway (key frames, a new correction) choose freely.
- Expected bytes per frame: the mean of the frames sent so far, with key frames spread over the distance between
  two of them (60 frames until two have been seen).

**Step 2a, the correction.**
- It changes the centre weights of the last layer (48 or 32 features to 24 outputs) and its biases.
- The sums it is made from fade with a half-life of one second. A correction sent with a frame uses only frames
  sent before it (decode order).
- First try after 4 frames, then at least one second after the last one sent, in steps of a quarter second.
- It is sent if, on the summed frames, four fifths of its gain over the next second is worth more than its bytes,
  and if it helps the frame it is sent with. Every frame then chooses freely between the level with and without
  the correction, by the rule of step 1.
- After a scene cut the sums start again. A cut: the picture moves by 25 levels or more on average, and three
  times as much as in the last frames.
- Coding: a Hadamard transform over each output block, whole-number steps chosen by error and bits together, an
  adaptive range coder. The scorer decodes the bytes and builds the 8-bit layer from what it decoded.
- The size of each feature is a fixed table per filter (`configs/hybrid_correction_*.json`), measured on the 13
  map-fitting clips, never on development video. The short trial above had left this out of its byte count.
- The message is one byte longer (which correction is in force). A new correction adds its bytes and a CRC-32.

**How it is scored.** All 13 quality levels, whole clips from the first frame, in one pass with today's rule. Today's
rule must reproduce the stored scores of gate H4's scorer, or the run stops. For VMAF NEG, pilot_fix uses its x264
default map, because it has none for the visual tuning.

**Changed after small trials, before this was fixed** (five quality levels on a few development clips):
- Expected bytes were a plain mean at first. At the start of a clip that was up to 12 times too high, because of the
  first key frame, and the correction made one 480p clip worse.
- Fast motion (SunBath) was taken for scene cuts.
- Nothing else was tuned: the 18%, the half-life, the one second, the four fifths and the steps are as first written.

**Time:** the exact filter was made about three times faster for this, so the full run needs a few hours instead of the
14 planned.

## Result of steps 1 and 2a (2026-12-24, 19:54): both PASSED

1,248 points: every shipped filter, five base encoders, all 13 quality levels. The run took 2 h 55 min. Files:
`outputs/p21_more_savings/` (`verdict.txt`, `scores/`). Savings against the same encoder without a filter, all
message bytes counted, mean over the clips:

| x264 low-delay | Before | Step 1 | Steps 1 and 2a | H4's bar |
|---|---|---|---|---|
| camera 1080p | −6.76% | −7.06% | **−8.60%** | −8% |
| screen | −2.10% | −2.29% | **−4.67%** | −3%, no clip above 0% |
| animation | −9.84% | −9.87% | **−10.98%** | −3% |
| camera 720p | −2.83% | −3.12% | **−3.76%** | |
| camera 480p | −1.95% | −2.30% | **−2.73%** | |
| light filter, mean of the two | −2.39% | −2.71% | **−3.25%** | −4%: still missed |

| Steps 1 and 2a on the other encoders | x264 default | x264 veryfast | NVENC | Quick Sync |
|---|---|---|---|---|
| camera 1080p | −8.57% | −8.31% | −6.94% | −7.67% |
| screen | −5.82% | −5.77% | −4.35% | −7.94% |
| animation | −12.31% | −11.00% | −7.96% | −10.10% |
| camera 720p | −3.87% | −4.34% | −2.52% | −2.85% |
| camera 480p | −2.90% | −3.38% | −1.93% | −2.09% |

**Against the bars**
- Step 1: no set is worse than before on any encoder. The three losing clips now gain: typing +0.55 → −2.39%,
  CityAlley 720p +2.14 → −1.82%, CityAlley 480p +5.72 → −1.35%.
- Step 2a: camera on x264 low-delay gains 1.54 points over step 1 (bar 1.0). No set and no clip is worse, the clip with
  a scene cut included. The mean VMAF NEG on camera is the same (−5.35 → −5.36%).
- None of the 90 development results loses any more.

**Weak spots**
- **VMAF NEG does not improve.** The correction lowers the squared error, and that is what PSNR counts. By this
  measure of visible quality the mean is unchanged, and SunBath is 0.90 points worse (−7.93 → −7.03%); the other three
  clips gain 0.15 to 0.46. The bar did not say whether it means the mean or each clip. The scorer, written before the
  run, takes the mean. Read per clip, SunBath would miss it.
- The light filter still misses H4's bar.
- These are development clips of 2 to 4 seconds, and the screen clips are generated. H4 stays FAILED; gate S4 and the
  final test decide.

**Open point for step 2b.** Someone who joins or seeks at a key frame does not have the correction in force. The scores
above do not count sending it again there. Repeating it at every key frame of the low-delay encoders costs 0.04 to 0.32
points (camera x264 low-delay −8.60 → −8.46%), and every bar still holds.

**Checks** (`check_rates.py`, `check_player.py` in the same folder)
- Today's rule reproduced all 1,170 stored scores exactly.
- Rates recomputed from the files on disk match the verdict, and a second way of measuring the savings (straight lines
  instead of PCHIP) differs by at most 0.05 points.
- A separate receiver that gets only the stream and the messages, and filters with the 64-bit reference, reached the
  same quality on 52 frames of two streams (within 0.00005 dB, the rounding of the stored numbers) and the same bytes.
- With every frame after the 48th replaced by noise, all choices and corrections before it stayed the same, with and
  without B-frames: the sender uses only the past.

## Step 2b: message, rules and pass marks, fixed before its code (2026-12-24); PASSED

**The message.** The side message of `sei.py` with more behind it; same UUID, so nothing new to announce.

| Bytes | What |
|---|---|
| 21, as today | UUID (16), filter version and level (1), CRC-32 of the decoded picture (4) |
| 1 | number of the correction this picture uses, 1 to 127; 0: none; 128 more: it comes along, but this picture does not use it |
| 4 | CRC-32 of everything behind the UUID (without these 4 bytes) |
| n, only if a correction comes with it | the coded correction (at most 4,096 bytes) |

- A stream that uses corrections has only messages of the longer form. A player that does not know them sees no
  message at all and shows the normal video. Streams with 21-byte messages mean what they meant before.
- **What a player does,** in decode order: a correction is kept under its number, for the filter
  version named. A message uses the one with its number. A keyframe's message without a correction clears it.
- If the number is not the kept one, the correction does not fit the filter, or the message is damaged, the decoded
  picture itself is shown until a message comes that can be followed (R12: never guess). A message is damaged if its CRC
  is wrong, its length is none of ours, or at least 8 of the UUID's 16 bytes stand in front of the picture without a
  message that can be read. (Changed before any counted run: at first only the correction's own bytes had a CRC, so a
  flipped bit in the level or the number would have gone unnoticed. It costs 4 bytes in each message.)
- **Joining and seeking:** a keyframe's message brings the correction in force, so nothing before a keyframe is needed.

**The sender,** on top of the rules of steps 1 and 2a:
- At a keyframe the correction in force is sent again if, on the summed frames, four fifths of its gain until the next
  keyframe (at most one second) is worth more than its bytes. Else it is dropped. (Changed on the first trial, before
  any counted run: at first the keyframe itself also had to look best with it. Keyframes often do not, and half of the
  correction's gain was lost on the first clip. Hence the "comes along" form of the number.)
- The scorer and the live sender use one and the same class for all these choices. The live sender filters, scores and
  sums on the graphics chip with the player's shaders (gate H6's engine).

**Pass marks.** The first four are the plan's, spelled out:
1. **Exact.** For each of the three filters a stream with corrections, one of them with B-frames, one starting in the
   middle: 0 frames differ between the player and the 64-bit reference, on the RTX and on Intel, and at least half of the
   frames corrected. The two older check streams (21-byte messages) as before: 0 frames differ.
2. **Speed in the player.** 60 s with corrections, 1080p at 60 frames/s on the RTX and 720p at 30 frames/s on Intel: under
   1% of the frames late or shown without the filter.
3. **The live sender.** Gate H6's test once more, with the shipped camera filter: 1080p30 for 5 minutes through NVENC with
   the same fixed load. All 9,000 frames sent, each within 2 s, every message right when the stream is read back.
4. **Damage.** 200,000 damaged messages through both readers (Python and JavaScript): no exception, both read the same.
   100,000 damaged streams with corrections under Node, a new kind that hits only side messages included, and 1,000 with
   the browser's real decoder: no exception, all finish, never a picture filtered with a correction other than the
   sender's, and everything right again from the first undamaged keyframe on.
5. **The savings survive.** On the four camera clips with NVENC, the live sender's own streams save as much as the
   scorer says with the same rules: the mean differs by at most 0.1 points.

**The counted damage runs so far, and how the next one counts (written before it, 2026-12-24).** Pass mark 4 asks for
100,000 damaged streams without a fault. Three runs of 100,800 each missed it, every time through a real and rare flaw
of the player; none of them was in the new message or its checksum:

| Run | Faults | Cause, and what changed |
|---|---|---|
| 1 | 1 picture with a wrong correction | One flipped bit in the length of a picture's packet header: the reader skipped the picture's first 64 bytes, our message among them. Now a picture that does not begin with a start code counts as damaged. |
| | 3 times the filter stayed off one keyframe interval too long | A gap in the timestamps was blamed on the picture behind the keyframe. Now it is noticed at the keyframe itself. |
| 2 | 5 pictures (3 streams) with a wrong correction | A stretch of the stream came twice, by chance in a multiple of 16 packets, so that the counters fit. Now going back to a timestamp there was already counts as damage. |
| | 1 stream with 4 wrong pictures, filtered with the right correction | Exactly 16 packets lost at the end of a picture: the known limit of the 4-bit counters (docs/PLAN_hybrid.md, "Broken streams"). Not changed. |
| 3 | 4 pictures (1 stream) with a wrong correction | After a decoder failure the player believed that the stream reorders its pictures, and no longer noticed a missing one. |
| | 1 stream went on 1.5 s late on the clock, sound and picture together | Known since the morning. Now only believed timestamps teach the player how far apart the pictures are. |

The 200,000 damaged messages passed in the first run (0 exceptions, 0 differences between the two readers); the readers of
the message have not changed since.

Runs repeated until one passes prove little, so **run 4 is three times as large as the mark asks: 302,400 new streams.** It
passes only if all four conditions of the mark hold in all of them: no exception, all finish, never a picture filtered
with a correction other than the sender's, everything right again from the first undamaged keyframe on. The test also
counts wrong pictures filtered after lost packets, which is not one of the four; if any turn up they are reported with
their cause.

### Results of step 2b (2026-12-24)

**Run 4 passed: 302,400 new streams, 0 faults of the four kinds.** Its first start gave no result: the test program
kept every finished timer in memory, twelve copies of it filled the machine's 15.6 GB, and Windows went down. The program now
lets go of them (reports before and after the change are identical on 1,200 cases), runs in short processes, and stops
by itself below 2 GB of free memory. The player's code did not change between the rule above and the run.

- 20.4 million pictures played, 9.8 million of them with a correction, never one with a correction other than the sender's.
- **Not one of the four, but counted:** in 2 streams 7 and 3 wrong pictures were filtered (with the right correction)
  after lost packets. In both, exactly 16 packets were lost inside one picture: the known limit of the 4-bit counters.
- The 1,000 streams with Chrome's real decoder: 0 faults, all finished, 492 decoder failures survived.

| Pass mark | Result |
|---|---|
| 1 exact | **Passed.** 5 streams, 516 frames, on both chips: 0 frames differ in the picture shown, the level, the correction or the message. Corrected: camera 116 of 120 (starts in the middle), screen 80 of 96 (with 63 B-frames), light 96 of 120. |
| 2 speed | **Passed.** RTX, 1080p at 60 frames/s: 0 of 3,650 frames late or shown without the filter. Intel, 720p at 30: 0 of 1,820. |
| 3 live sender | **Passed.** 9,000 of 9,000 frames sent in 5 minutes, the slowest 0.53 s after its capture (median 0.17 s, bar 2 s), under a load that reads 49.0% alone (40 to 60% asked). 6,899 frames corrected; read back: 0 of 1,232 messages wrong. The rule takes 15 ms per frame (median); 1 frame in 100 takes more than 59 ms (25 ms without corrections), when a new correction is worked out. |
| 4 damage | **Passed** in the fourth run, see above. 200,000 damaged messages: 0 exceptions, 0 differences between the two readers. |
| 5 savings survive | **Passed** in the second run: −6.84% from the live sender's own streams, −6.84% from the scorer (they differ by 0.00003 points). |

**Two measurements were repeated, and why:**
- *Savings.* The first run missed the bar: −6.96% live against −6.84% from the scorer, 0.124 points apart where 0.1 is allowed.
  The test sent all 13 streams of a clip through one filter object, and the sums of one stream's last frame were still
  waiting when the next stream began, so it had one frame too many to learn from. All 48 points behind a clip's first were touched; the
  first ones agreed exactly. A new stream now begins clean, with a test that the old code fails. The live program was
  never affected: it sends one stream and empties the sums before it. The first result is kept in `savings_first.json`.
- *Speed.* The first run had no late frame either, but counted 59.8 s, because the player does not count the 10 frames it
  warms up with. The second one ran for 61 s, so that 60 are counted.

Reports: `outputs/p21_more_savings/step2b/` (`s2b_verdict.json`), `outputs/p20_hybrid_phase3/s2b_verdict.json`.

## Step 3: the trials' exact settings, fixed before trial A (2026-12-24, 22:40)

**Approved by the user on 2026-12-24 ("Start step 3").** The bars are those of the table in "The steps". What it left open is fixed here.

All three use gate H2's data and code: the same training crops (camera, 32 per step), the same calibration file and
quantile, the same held-out crops, a check of the exported integer filter every 15 minutes, the best check counts. Each
runs 2 hours, once, with no tuning. A trial passes only if its exported tables are also exact on three real frames.

| | A | B | C |
|---|---|---|---|
| Starts from | the float pilot, as pilot_fix did | the better of A and pilot_fix on the held-out crops, whether or not A passed | the same filter as B |
| Scales | calibrated with the fix, then learned (rate 1e-4, within a factor of 8), as on Dec 16 | as in the filter it starts from: learned on if that is A, fixed if it is pilot_fix | as B |
| Learning rate | 5e-5, a tenth of it for the last quarter | 5e-5, falling along a cosine to 0 | as B |
| Weights checked and exported | the current ones | their running average (0.9995 per step, about the last 2,000 steps; learned scales too) | as B |
| Loss | squared error, 6:1:1 | the same | mean over the crops of the logarithm of (that error + 1/12 of a grey level squared, the rounding of the output) |
| Bar, held-out | at least +0.428 dB | at least 0.010 dB above the filter it starts from | the same as B |

- C starts where B starts, not from B, so that the loss is the only difference between them.
- After C, only the passing trial with the best held-out gain is scored on the camera videos (one candidate, so that luck
  gets one chance and not three). Both filters are scored with the sender as it ships now (steps 1, 2a and 2b, corrections
  repeated at keyframes), each with its own level map and feature sizes. The candidate replaces pilot_fix only if it is at least 0.3
  points better on x264 low-delay and no worse on the mean of any other base.
- pilot_fix was trained 1.5 h and the learned scales of Dec 16 for 2 h, so A may gain a little from time alone. That does
  not matter for the decision; it is said here so that nobody credits the scales with all of it.
- The held-out gains jump by about 0.013 dB from check to check, and the best of nine checks is a lucky pick. The camera
  score decides, not the held-out number.
- The queue runs by itself, one heavy job at a time (`outputs/p21_more_savings/step3/run_a.sh`, then `run_bc.sh`;
  `scripts/hybrid_step3.py` holds the bars). The candidate's x264 low-delay score comes first. If it is not 0.3 points
  better there, the other four base encoders are not measured, because they cannot change the decision.

### The light filter's run, fixed before it starts (2026-12-26, 15:20, trial C still training)

- **Recipe:** exactly full_fix's (the calibration fix, the dense calibration schedule, 70% camera, 15% screen, 15%
  animation), with light v2's 32 channels and 8 hours, from the start. "What passed above" is nothing so far: A and B
  missed their bars. If C passes, its loss belongs in this run and the run waits until it is built in.
- **There is no held-out bar.** The checks every 15 minutes only pick the checkpoint. Light v2 reached +0.2543 dB on the same
  crops. The exported tables must be exact on three real frames.
- **Scoring:** the new filter and light v2, each with its own level map and feature sizes and the sender as it ships now, on
  the four camera videos at 720p and at 480p. The mean is over those eight results. The rule is the one of "The steps":
  at least 0.5 points better on x264 low-delay, no worse on the mean of any other base. x264 low-delay comes first; the
  other four bases are measured only if 0.5 is reached.
- `outputs/p21_more_savings/step3/run_light.sh` waits for trial C's queue to end, then runs all this by itself.

**Changed on 2026-12-26 at 17:25, after trial C passed its held-out bar and before its camera score was known:**

- C's loss goes into this run, in its **last quarter** (2 h), where the learning rate falls to the 5e-5 that C used. The first
  6 hours keep the squared error. Not from the start: in a small CPU test in which a quarter of the crops
  were lossless after H.264 already, C's loss from the start killed the last stream point (all 8 channels dead); without
  those crops, or with the squared error, it did not.
  Of the held-out crops 1% are lossless, all of them screen. C itself went on from a trained filter and saw camera crops only.
- If C turns out **worse** than pilot_fix on the camera videos with x264 low-delay, its loss is not used and the run is the
  one described above.
- The checkpoint is picked among the checks after the switch, by the mean over the crops of the gain in dB with the rounding
  error added to both sides: what the loss trains for, and how C was judged. (Total error, the user's choice of 2026-12-10,
  was chosen because lossless crops ruled the mean; the rounding error stops that.) Both scores are logged at every check. The
  best filter before the switch is kept aside as `mse_best.pt` and is not a second candidate.
- The switch moves weight from camera to screen: with today's light filter, camera crops hold 61% of the gradient's weight under
  C's loss against 76% under the squared error (an estimate from the errors of 1,024 held-out crops).

### Results of step 3 (so far)

**Trial A (2026-12-25, 00:41): MISSED its bar.** Best held-out gain +0.4239 dB against the +0.428 dB asked. The two
training fixes together are 0.006 dB better than pilot_fix (+0.4183) and 0.003 dB worse than the learned scales alone on
Dec 16 (+0.4270); both differences are smaller than the jumps between checks, so combining the fixes gave nothing we can
measure. The exported tables are exact on the three real frames. 107,055 steps; checks: 0.3697, 0.4162, 0.4130, 0.4116,
0.4111, 0.4179, 0.4170, 0.4210, 0.4239, the last one the best.

As fixed above, B and C start from the better of A and pilot_fix, which is A, so their bar is +0.4339 dB.

**Trial B (2026-12-26, 15:16): MISSED its bar.** Best held-out gain +0.4280 dB against the +0.4339 dB asked, 0.004 dB
above its start. Running average and cosine cut do not steady the exported filter: its last check is +0.4231 dB, below
the start. The exported tables are exact on the three real frames. 101,327 steps; checks: 0.4239 (start), 0.4251, 0.4251,
0.4269, 0.4246, 0.4273, 0.4280, 0.4248, 0.4231. The user paused the trial on Dec 25 at 01:37 and it went on from its save
at 0.75 h on Dec 26 at 14:00, settings unchanged.

**Trial C (2026-12-26, 17:17): PASSED its bar.** Best held-out gain +0.4539 dB against the +0.4339 dB asked, 0.030 dB above
its start and 0.026 dB above B, which differs from it only in the loss. The exported tables are exact on the three real
frames. 106,302 steps; checks: 0.4239 (start), 0.4410, 0.4482, 0.4520, 0.4539, 0.4530, 0.4533, 0.4539, 0.4539: steady,
unlike A and B. **What it does not show yet:** the held-out score is itself a mean over crops in dB, which is what this
loss trains for, so part of the gain comes from training for the score. BD-rate also counts dB, so some of it should
carry over; the camera videos decide (candidate `s3_c`, scoring since 17:17).

**Trial C on the camera videos, x264 low-delay (2026-12-26, 19:08): REACHES the 0.3 points, by 0.58.** BD-rate against plain
x264 low-delay, both filters with the sender as it ships now:

| Video | pilot_fix | trial C | better by |
|---|---|---|---|
| CityAlley | −7.38% | −8.22% | 0.84 |
| FlowerKids | −6.47% | −7.00% | 0.54 |
| RaceNight | −8.70% | −8.97% | 0.27 |
| SunBath | −11.30% | −11.97% | 0.67 |
| **Mean** | **−8.46%** | **−9.04%** | **0.58** |

Better on all four, so the held-out gain was not only training for the score. It does not replace pilot_fix yet: it
must also be no worse on the mean of each of the other four bases, which are being measured. By the rule above, its loss goes into
the light filter's last quarter.

**Trial C on the other bases (2026-12-27, 00:34): better on the three measured so far, one to go (it followed at 14:44, below).** Means over the four camera
videos, each against the same plain base encoder:

| Base encoder | pilot_fix | trial C | better by | videos better |
|---|---|---|---|---|
| x264 low-delay | −8.46% | −9.04% | 0.58 | 4 of 4 |
| x264 default | −8.56% | −9.07% | 0.50 | 4 of 4 |
| x264 veryfast low-delay | −8.15% | −8.57% | 0.42 | 4 of 4 |
| NVENC low-latency | −6.84% | −7.65% | 0.81 | 4 of 4 |
| QSV low-delay | not measured yet | not measured yet | | |

The smallest gain of any video is 0.14 points (FlowerKids, x264 veryfast low-delay). The verdict stays open until QSV is
measured: trial C must be no worse there too.

**Paused by the user on 2026-12-27 at 00:43**, eight minutes into the QSV level map, which starts over when the queue goes on
(about 1 h 50 min for map and scores). The light filter's run had not started.

**Trial C, final verdict (2026-12-27, 14:44): BETTER ON ALL FIVE BASES, SO BY THE RULE IT REPLACES pilot_fix.** QSV low-delay, the last
base: pilot_fix −7.58%, trial C −8.46%, 0.88 points better (CityAlley 0.90, FlowerKids 0.63, RaceNight 0.50, SunBath 1.49). Over the
five bases the means are 0.42 to 0.88 points better, and all 20 results (four videos on five bases) are better, the
smallest by 0.14 points.

What this does not show yet: VMAF NEG of trial C is not measured; the four videos are development videos of a few seconds;
gate S4 still has to measure all filters together against H4's numbers. Before it ships: the user's yes, the
bit-exactness and speed checks in the browser on both graphics chips, and its place in the player and the sender (message version 10; pilot_fix stays for
old streams).

The light filter's run started at 14:44 with C's loss in its last quarter, as the rule says (`light_start.json`).

**The light filter's first result (2026-12-28, 00:56): 1.18 POINTS BETTER THAN LIGHT V2 ON x264 LOW-DELAY (bar 0.5).** Trained
23:39 on Dec 27 (8.00 h, 980,933 steps), exported tables exact (0 samples differ on three real frames). BD-rate against x264
low-delay without a filter, the sender as it ships now:

| Video | 720p, light v2 | 720p, light_fix | 480p, light v2 | 480p, light_fix |
|---|---|---|---|---|
| CityAlley | −2.47% | −3.54% | −1.74% | −2.57% |
| FlowerKids | −2.41% | −3.11% | −1.62% | −2.07% |
| RaceNight | −4.24% | −5.33% | −3.01% | −3.90% |
| SunBath | −5.48% | −7.72% | −3.99% | −6.16% |
| **mean** | **−3.65%** | **−4.92%** | **−2.59%** | **−3.67%** |

- Mean of the eight: −3.12 → **−4.30%**; all eight are better, by 0.45 to 2.24 points. H4's numbers for the light filter (mean −4%,
  every video at most −1%) are reached for the first time here. H4 stays FAILED; gate S4 measures them again.
- Light v2 had −3.25% in step 2a. The 0.13 points are the correction sent again at every key frame, which the shipped sender
  does since step 2b. Both filters are measured the same way here.
- **Weak spot: screen.** On the held-out crops light_fix is better on camera (+0.2480 → +0.2766 dB) and animation (+0.1560 →
  +0.1841) and slightly worse on screen (+0.4281 → +0.4098). The rule scores camera videos only, but the light filter serves
  every kind of video at 720 lines or less. So before light_fix could ship, screen and animation at 720p have to be compared
  too, with a pass mark fixed before that run.
- Recipe and loss changed together, so this does not say how much each of them gives.
- The other four bases: light_fix must not be worse on the mean of any of them; about 1 h 15 min each.

**x264 default (2026-12-28, 02:09): 1.10 points better.** Mean of the eight −3.38 → **−4.47%**, all eight better, by 0.40 to
1.98 points. The user paused the queue at 02:40 during the level map of x264 veryfast low-delay, which starts again from its beginning
(31 min lost). Left: x264 veryfast low-delay, NVENC and QSV (about 3 h 40 min), then trial C's checks (about 1 h 45 min).

**The light filter, final verdict (2026-12-28, 14:45): BETTER ON ALL FIVE BASES, SO BY THE RULE IT REPLACES light v2.** Mean of the
eight results (four camera videos at 720p and 480p), restarted at 11:22 on Dec 28:

| Base | light v2 | light_fix | Points better | Per video | Its weakest video |
|---|---|---|---|---|---|
| x264 low-delay | −3.12% | −4.30% | 1.18 | 0.45 to 2.24 | −2.07% |
| x264 default | −3.38% | −4.47% | 1.10 | 0.40 to 1.98 | −2.17% |
| x264 veryfast low-delay | −3.71% | −4.88% | 1.16 | 0.46 to 1.86 | −2.95% |
| NVENC low-latency | −2.15% | −3.50% | 1.35 | 0.46 to 3.39 | −1.44% |
| QSV low-delay | −2.39% | −3.94% | 1.55 | 0.63 to 3.83 | −2.06% |

All 40 results are better, the smallest by 0.40 points. This does not show how it does on screen and animation at 720 lines
or less (weak spot above), nor VMAF NEG; the four videos are development videos of a few seconds. Before it ships: the user's yes,
pass marks fixed first for screen and animation at 720p, exactness on both chips and 720p30 on the Intel chip, then its place
in the player and the sender (message version 11; light v2 stays for old streams).

## Trial C into the project: pass marks, fixed before any of its checks (2026-12-27, 16:36)

The user said "Yes, use trial C" on 2026-12-27. It is built in as message version 10 (`web/hybrid/model_s3_c`, the player's list, the
sender, the checker). The camera default stays pilot_fix until all four marks are met; then trial C becomes the default
above 720 lines, and pilot_fix stays in the player for older streams.

1. **Exact:** no frame differs from the 64-bit reference, on the RTX and on the Intel chip: the 52 development points at every level (4,992
   frames), a stream from the live sender with version 10 and corrections, started in the middle, with at least half of its frames
   corrected, and step 2b's camera stream with version 9.
2. **Speed:** 60 s of 1080p60 with corrections in the player on the RTX, less than 1% of the frames late or unfiltered.
   Intel is not timed at 1080p: weaker chips have to keep up at 720p30 (R7), where the light filter runs.
3. **Live sender:** gate H6's test: 9,000 frames at 1080p30 beside the fixed load, each out in under 2 s.
4. **VMAF NEG** on the four camera videos (x264 default with its visual tuning, the setting of H4 and of step 2a), pilot_fix scored again with
   the sender as it ships: trial C's mean not more than 0.3 points worse, the limit of step 2a. If it is missed, the user
   decides again with the numbers.

A Chrome run with the page hidden (screen off or locked) or without a report is not a result and is run again; any other result
counts. Code: `scripts/hybrid_new_filter.py`; queue: `outputs/p21_more_savings/trial_c/run_checks.sh`, behind the light
filter's run, about 1 h 45 min (an estimate).

### Result (2026-12-28, 15:57): ALL FOUR MARKS PASSED, TRIAL C SHIPS AS THE CAMERA FILTER

| Mark | Result |
|---|---|
| 1 exact | **Passed.** 0 of 4,992 frames differ on the RTX and 0 on the Intel chip, and the two chips agree on every frame. In the player, on both chips: the version-10 stream started in the middle and step 2b's version-9 stream, 120 frames each, 116 corrected, 0 differ. |
| 2 speed | **Passed.** 1080p60 on the RTX: 3,650 frames, 0 late, 0 unfiltered, 2,754 corrected. |
| 3 live sender | **Passed.** 9,000 frames at 1080p30 beside the fixed load: median 0.17 s, longest 0.53 s (bar 2 s). |
| 4 VMAF NEG | **Passed.** Mean of the four camera videos −5.36% (pilot_fix) → −5.37% (trial C); the limit was 0.3 points worse. |

VMAF NEG per video, pilot_fix → trial C: CityAlley −7.59 → −7.50%, FlowerKids −2.42 → −2.50%, RaceNight −4.39 → −4.40%, SunBath −7.02 →
−7.09%. **So trial C's gain is in PSNR only:** 0.42 to 0.88 points there, and nothing measurable by this measure of visible
quality. Any claim about it has to say which measure it means.

Changed with it: the live sender's camera default above 720 lines (`SHIPPED` in `scripts/hybrid_live.py`), the player's list
(version 9 stays for older streams) and the list of released files in `tests/test_hybrid_shipped.py`. `SHIPPED` in
`scripts/hybrid_savings.py` stays at the filters steps 1 and 2a measured, so that their results can be made again; gate S4
has to name trial C. All 225 hybrid tests pass on this machine, the graphics card's included, and a live run without a named
filter sends version 10 for camera and version 8 for screen, 0 checksum mismatches.

## The new light filter into the project: pass marks, fixed before any of its checks (2026-12-28, 16:56)

The user said "Yes, build it in" on 2026-12-28. light_fix is built in as message version 11 (`web/hybrid/model_light_fix`). The
default for 720 lines or less stays light v2 until all five marks are met; light v2 stays in the player for older streams in any case.

1. **Screen and animation.** The four screen development clips at 1280×720 and the two animation clips at 1280×536, scaled from the
   development clips with the ladder's downscale; all five bases, 13 points each; both filters with the sender as it ships; BD-rate
   against the same encoder without a filter. On every base and for each of the two kinds of content, light_fix's mean may be at
   most 0.3 points worse than light v2's (the limit of step 2a), and no clip that gains with light v2 may lose with light_fix.
2. **VMAF NEG** on the four camera videos at 720p (x264 default with its visual tuning): light_fix's mean at most 0.3 points worse.
3. **Exact:** no frame differs from the 64-bit reference, on the RTX and on the Intel chip: the 52 development points at 720p at
   every level (4,992 frames), a stream from the live sender with version 11 and corrections, started in the middle, with at
   least half of its frames corrected, and step 2b's light stream with version 2.
4. **Speed:** 60 s of 720p30 with corrections in the player on the Intel chip (R7), less than 1% of the frames late or unfiltered.
5. **Live sender:** gate H6's test at 720p30: 9,000 frames beside the fixed load, each out in under 2 s.

If mark 1 is missed for one kind of content only, light_fix can still ship for the others and light v2 stay for that one (the sender
knows the source type): then the user decides with the numbers. The same if only mark 2 is missed. A Chrome run with the page
hidden or without a report is not a result and is run again; any other result counts. 480p is not measured for screen and
animation. Code: `scripts/hybrid_new_filter.py --filter light_fix`; results in `outputs/p21_more_savings/light_fix`.

### Result (2026-12-28, 18:26): FOUR OF FIVE MARKS PASSED, VMAF NEG MISSED

| Mark | Result |
|---|---|
| 1 screen and animation | **Passed**, both kinds, all five bases (table below); no clip loses. |
| 2 VMAF NEG | **MISSED.** Mean of the four camera videos at 720p −3.70% (light v2) → −3.38% (light_fix): 0.316 points worse, the limit was 0.3. |
| 3 exact | **Passed.** 0 of 4,992 frames differ on the RTX and 0 on the Intel chip, and the two chips agree on every frame. In the player, on both chips: the version-11 stream started in the middle (120 frames, 118 corrected) and step 2b's version-2 stream (120 frames, 96 corrected), 0 differ. |
| 4 speed | **Passed.** 720p30 on the Intel chip: 1,820 frames, 0 late, 0 unfiltered, 1,455 corrected. |
| 5 live sender | **Passed.** 9,000 frames at 720p30 beside the fixed load: median 0.15 s, longest 0.21 s (bar 2 s). |

Mark 1, mean BD-rate (PSNR), light v2 → light_fix:

| Base | Screen, 4 clips | Animation, 2 clips |
|---|---|---|
| x264 low-delay | −2.86 → −3.03% | −5.54 → −7.75% |
| x264 default | −3.15 → −3.36% | −6.27 → −8.42% |
| x264 veryfast low-delay | −2.48 → −2.89% | −6.11 → −7.86% |
| NVENC low-latency | −1.65 → −2.09% | −4.16 → −6.45% |
| QSV low-delay | −3.99 → −4.46% | −5.30 → −8.01% |

25 of the 30 results are better. The other five are the terminal clip, worse on every base by 0.17 to 0.55 points, but still a gain
over the plain encoder. The weak spot of the held-out crops (screen) does not show in the means.

VMAF NEG per video, light v2 → light_fix: CityAlley −4.25 → −4.52%, FlowerKids −1.36 → −1.28%, RaceNight −2.73 → −2.43%, SunBath −6.44 →
−5.29%. PSNR on the same streams: −3.34 → −3.98%.

**Where the miss comes from (looked at after the result, so it explains and does not change it).** Over the seven better quality settings
(CRF 20 to 32) light_fix is also ahead on VMAF NEG, −2.10 → −2.64%, and higher at 23 of 28 points. Over the seven worst
(CRF 32 to 44; the plain encoder scores 70 to 80 at CRF 32 and 21 to 39 at CRF 44) it is behind, −4.45 → −3.74%, and higher at only 7 of the 24 points above
CRF 32. SunBath gives most of the miss.

By the rule fixed before the run the user decides, because only mark 2 is missed. Until then light v2 stays the default for 720 lines or
less. The mark stays missed whatever is decided. All 235 hybrid tests pass on this machine, the graphics card's included.

### Decision (2026-12-29): light_fix SHIPS FOR EVERY SOURCE OF 720 LINES OR LESS

Asked with the numbers above whether light_fix should serve all videos of 720 lines or less or only screen and animation, the user chose
"All of them". Mark 2 stays missed: a text about light_fix has to say that on camera at 720p it saves 3.38% by VMAF NEG where light
v2 saved 3.70%, next to its better PSNR numbers.

Changed with it: `SMALL` in `scripts/hybrid_live.py`, the player's list (version 2 stays for older streams) and the list of released
files in `tests/test_hybrid_shipped.py`; `scripts/hybrid_s2b.py` names light v2, which its streams were made with. `SHIPPED` in
`scripts/hybrid_savings.py` stays at the filters steps 1 and 2a measured; gate S4 has to name trial C and light_fix. All 236 hybrid
tests pass, the graphics card's included. Live runs without a named filter send version 11 for camera and screen at 720 lines and for animation at 536,
and version 10 for camera at 1080 lines, 0 checksum mismatches in 120 frames each.

## Step 4, gate S4: rules, fixed before the run (2026-12-29)

The user said "Yes, start step 4" on 2026-12-29. Code: `scripts/hybrid_s4.py`, tests in `tests/test_hybrid_s4.py`, results in
`outputs/p21_more_savings/s4`.

- **What is measured:** what ships, with the sender as it ships (message-saving levels, corrections, corrections sent again at key frames): trial C
  for camera at 1080p, full_fix for screen and animation, light_fix for everything of 720 lines or less. All 13 quality levels, all side
  messages counted, BD-rate against the same encoder without a filter.
- **Bars: gate H4's, unchanged.**

| Content | Base | Bar |
|---|---|---|
| camera 1080p | x264 low-delay | mean ≤ −8% |
| camera 1080p | x264 default, x264 veryfast low-delay, NVENC | mean ≤ −5% each |
| camera 1080p | Quick Sync | mean ≤ −3% |
| screen; animation | x264 low-delay, x264 default, x264 veryfast low-delay, NVENC | mean ≤ −3% each, no clip above 0% |
| 720p and 480p camera together | x264 low-delay | mean ≤ −4%, every video ≤ −1% |
| camera 1080p, VMAF NEG | x264 default with its visual tuning | mean ≤ 0% |

- Also needed: exactness, speed and the live sender passed for the two new filters (trial C's four marks and light_fix's five have these).
- **Reported without a bar:** Quick Sync on screen and animation (as in H4), light_fix on the other bases and on screen and animation at 720p,
  VMAF NEG at 720p (−3.38%, a missed mark of its own), the joined clip with a scene cut, every clip that loses on any setting, and every mean without the corrections.
- **What is already known.** The scores of trial C and light_fix were made with this sender for their own verdicts between 2026-12-26 and 12-28 and
  are used again, so their rows are known now: they meet their bars. To show that nothing has moved since, one point of each of these 27 score
  files is measured again and has to come out the same in bytes, choices, corrections and quality; if one differs, the gate stops.
  full_fix was last measured on 2026-12-24 without the repeats at key frames (screen −4.35 to −5.82%, animation −7.96 to
  −12.31% on the four bases): its ten settings are measured now, and trial C on the cut clip on two bases.
- **If every bar is met:** gate S4 passed, and the three filters, their level maps, their correction units and the sender's two rule files are frozen for the final
  test by their SHA-256 (`configs/hybrid_frozen.json`, held by a test). A later change needs the user's yes and this gate again.
- **If a bar is missed:** it is reported as missed, nothing is frozen, no new training starts, and the user decides.
- H4 stays FAILED in either case. These are development clips of 2 to 4 seconds which many choices were made on; the final test on videos never
  seen has the last word.

### Result (2026-12-29, 02:46): GATE S4 PASSED, THE FILTERS AND THE SENDER ARE FROZEN

The run took 1 h 29 min. All 27 repeated points came out the same. Every bar is met, and none of the 130 results (each clip on each
setting) loses. Files: `outputs/p21_more_savings/s4/verdict.txt`, `verdict.json`, `repeat.json`. All message bytes are counted.

| Content | Base | Gate H4 (Dec 14) | Without corrections | **Gate S4** | Worst clip | Bar |
|---|---|---|---|---|---|---|
| camera 1080p | x264 low-delay | −4.14% | −7.80% | **−9.04%** | −7.00% | −8% |
| camera 1080p | x264 default | −3.38% | −7.51% | **−9.07%** | −7.12% | −5% |
| camera 1080p | x264 veryfast low-delay | −3.88% | −6.52% | **−8.57%** | −7.22% | −5% |
| camera 1080p | NVENC | −2.94% | −6.26% | **−7.65%** | −5.65% | −5% |
| camera 1080p | Quick Sync | −3.75% | −7.08% | **−8.46%** | −6.85% | −3% |
| screen | x264 low-delay | −1.55% | −2.29% | **−4.42%** | −2.18% | −3%, no clip above 0% |
| screen | x264 default | −1.40% | −2.59% | **−5.79%** | −1.61% | the same |
| screen | x264 veryfast low-delay | −1.80% | −2.70% | **−5.54%** | −3.01% | the same |
| screen | NVENC | −1.56% | −2.45% | **−4.03%** | −2.88% | the same |
| screen | Quick Sync | −1.85% | −2.60% | **−7.69%** | −4.50% | reported |
| animation | x264 low-delay | −6.08% | −9.87% | **−10.91%** | −9.35% | −3%, no clip above 0% |
| animation | x264 default | −6.60% | −10.74% | **−12.30%** | −11.21% | the same |
| animation | x264 veryfast low-delay | −6.33% | −9.88% | **−10.91%** | −9.94% | the same |
| animation | NVENC | −3.86% | −6.44% | **−7.92%** | −6.58% | the same |
| animation | Quick Sync | −5.42% | −8.44% | **−10.06%** | −8.31% | reported |
| camera 720p and 480p | x264 low-delay | −2.39% | −3.89% | **−4.30%** | −2.07% | −4%, every video −1% |
| camera 1080p, VMAF NEG | x264 default, visual tuning | −4.52% | −5.48% | **−5.37%** | −2.50% | 0% |

Reported without a bar: light_fix gains on all its other settings (camera 720p −3.97 to −5.47%, camera 480p −3.04 to −4.28%, screen 720p
−2.09 to −4.46%, animation 720p −6.45 to −8.42%); the clip with a scene cut −8.32% (x264 low-delay) and −7.90% (x264 default); VMAF NEG at
720p −3.38%.

**What to keep in mind, and to say wherever these numbers are used:**
- **Screen passes only because of the corrections.** Without them all four screen means miss the −3% bar (−2.29 to −2.70%). The screen clips
  are generated and repeat themselves, so real screen recordings may gain less.
- **The small-video bar is met by 0.30 points only.** 720p has −4.92% and 480p −3.67%; the bar is on both together, as in gate H4.
- Repeating the corrections at key frames costs full_fix 0.01 to 0.32 points against the scores of Dec 24.
- The corrections make VMAF NEG slightly worse on camera 1080p (−5.48% to −5.37%). light_fix's missed VMAF NEG mark at 720p stays missed.
- The sets are small (4 camera videos, 4 screen clips, 2 animation clips, 2 to 4 seconds each), and many choices were made on them.
  Expect the final test to come out lower.
- Gate H4 stays FAILED. The bars are the same, the filters and the sender are newer.
- These savings are against the same encoder without our filter. How we stand against x264's default settings when the base is a faster or
  low-delay encoder, and against x265, is a separate comparison (R1), measured in the final test.

**Frozen:** 27 files by SHA-256 in `configs/hybrid_frozen.json`: the three filters, their level maps, their correction units, and
`src/nvc/hybrid/sender.py` and `correction.py`. `tests/test_hybrid_s4.py` fails if one of them changes. trial C and light_fix have no
map of their own for x264's visual tuning and use their x264 default map there, the rule fixed on 2026-12-24. All 241 hybrid tests pass.
