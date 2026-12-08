# Plan: the H.264 + learned filter pilot (draft 2026-12-08, fixed before any code or run)

## Why

The budget pilot ended in STOP on 2026-12-08 (`outputs/p16_budget_pilot/verdict.json`). On the
fair protocol, the 9,029 MAC/pixel pilot is +104.5% against x264 low-delay, and our current codec
(about 400,000 MAC/pixel) is +104.1%. A fully learned codec at this project's scale needs about
twice H.264's bits, whatever the decoder size. The user chose the hybrid direction the same day.

The hybrid keeps H.264 as the codec and adds a small learned filter at the decoder:
- the sender encodes with plain x264, as today;
- the receiver decodes the H.264 stream with any normal decoder, then runs a filter of at most
  10,000 MAC per pixel on each decoded frame;
- for each frame the sender tries every filter strength, and "off", against the original frame
  and sends the best choice as a 4-bit side message.

What this gives against `docs/REQUIREMENTS.md`, if the filter helps:

| Req. | Effect |
|---|---|
| R1 | Cannot lose to the same x264 stream by more than the side bits, because "off" is always allowed. Wins only if the filter gains. |
| R7 | The filter is held to 10,000 MAC per pixel; H.264 decoding uses the GPU's hardware decoder, which every PC has. |
| R8, R21 | Encoding is x264 (or a hardware H.264 encoder later), which is already real time. |
| R9 | The filter is outside the prediction loop, so tiny differences between GPUs do not build up from frame to frame. Bit-exact decoding is no longer needed for correct video. |
| R18 | The base stream plays in every browser and player; only the improvement needs our player. |

What it does not change: H.265 (x265) is about 30% to 40% better than x264, and published
post-filters give about 5% to 15%. So the hybrid can beat H.264 but very probably not H.265.
R1 asks only for H.264, and the x265 numbers are reported anyway.

## What gets built

- A filter network in `src/nvc/hybrid/`, with the script `scripts/hybrid_pilot.py`.
- It works on 8-bit YUV 4:2:0 directly (R13), with no RGB conversion: luma is pixel-unshuffled
  to the chroma resolution or lower and joined with the two chroma planes. The output is a
  correction added to the decoded frame.
- It is spatial only (one frame in, one frame out). A temporal version is left for later.
- One model covers every strength level: it gets the level (0 to 14) as an input. Level 15
  means "off".

### Budget, enforced in code

- At most 10,000 MAC per pixel for one frame at 1920x1080, counted with PyTorch's FLOP counter
  (MAC = FLOP / 2), as in the budget pilot. A unit test fails if the filter goes over.
- The layer widths are chosen on the budget alone and written into `configs/hybrid_pilot.json`
  in an amendment before any training.
- The sender runs the filter 15 times per frame to choose the level. That is 150,000 MAC per
  pixel, well inside an RTX-class GPU at 1080p30, and it is reported, not gated.

### Side information

The level for each frame (4 bits) is counted in the rate. For the pilot it is a separate count;
in a product it would travel in an H.264 SEI user-data message that normal players ignore.

## Training

- **Data:**
  - our DAVIS train split (the sequence names in `data/frames/train`), at the original 480p from
    `data/external/DAVIS/JPEGImages/480p`. It is already on disk;
  - Vimeo-90K chunks 4 and 5 (Kaggle `wangsally/vimeo-90k-4` and `-5`, about 8.70 and 8.86 GiB),
    downloaded after asking, used and deleted.
- **Making training pairs:** each clip is encoded with the exact x264 low-delay arm of the fair
  protocol (`fair.ARMS["x264_lowdelay"]`: preset medium, `-tune psnr`, no B-frames, keyframe
  every 30 frames) from its 4:2:0 YUV, at a random CRF from 18 to 46. The pair is the decoded
  frame and the 4:2:0 source. P-frames and I-frames are both kept.
- **Level used in training:** the CRF bucket, `level = clamp((crf - 18) // 2, 0, 14)`. At
  encode time the sender may pick any level; the label only teaches the model what each level
  means.
- **Loss:** MSE weighted 6:1:1 over Y, U and V, the same weights as the score.
- **Settings:** 256x256 crops (128x128 for chroma), bf16, gradient clipping at 1.0, checkpoints
  every 30 minutes.
- **Hard cap:** 24 GPU hours on the RTX 5060. Whatever exists at the cap is evaluated. No
  extension after seeing a result.

The development videos are never used in training or in any choice before the verdict.

## Evaluation

- **Videos:** the budget pilot's four UVG development videos (CityAlley, FlowerKids, RaceNight,
  SunBath; 1080p, 96 frames, already on disk in `C:/pilot_scratch/dev`).
- **Base streams:** the x264 low-delay streams already made for the budget pilot, at CRF 20 to
  44 in steps of 2 (13 points per video, about 31.5 to 45 dB). Nothing about them changes.
- **Hybrid point:** for each base stream, decode it, choose the level per frame against the
  source, filter, and score. Rate = the H.264 stream bytes + 4 bits per frame.
- **Score:** PSNR on YUV weighted 6:1:1, per-video PCHIP BD-rate, with the fair protocol's
  coverage check and the streaming band (1 to 8 Mbps at 1080p30).
- **Reported:** the same hybrid curve against x264 default, x265 low-delay and x265 default,
  how often each level is chosen, and how often "off" wins.
- **Speed (reported):** filter frames per second at 1080p on the RTX 5060 (PyTorch, fp16). The
  720p number on the Intel UHD Graphics needs the `onnxruntime-directml` package, asked for
  separately; its absence does not change the verdict.

## Verdict (fixed now)

The score is the mean over the four videos of the per-video BD-rate of the hybrid against plain
x264 low-delay, over CRF 20 to 44.

| Result | Verdict | What happens |
|---|---|---|
| mean −5% or better, and at least 3 of 4 videos at −3% or better | **GO** | write the full hybrid plan: a temporal filter, the hardware encoder as base, the fair evaluation on the test sets, screen and animation content, and a player |
| mean between −2% and −5%, or a −5% mean with fewer than 3 videos at −3% | **GRAY** | report to the user; options are a temporal filter, more data, or stopping |
| mean worse than −2% | **STOP** | a 10,000 MAC/pixel post-filter is judged too weak to beat H.264 by a useful margin; back to the user |

Why these lines: −3% is the fair protocol's robust-win line (`fair.ROBUST_WIN`). A spatial-only
filter under the budget that cannot reach −5% on four videos is unlikely to reach a convincing
margin with a temporal input added. The verdict counts only if the budget test passes.

## What the pilot does not test

- hardware H.264 encoders (NVENC, Quick Sync), whose streams look different from x264's;
- screen and animation content (R6);
- the test sets (UVG test, MCL-JCV, fresh Xiph) and the streaming ladder below 1080p (R3);
- carrying the side message inside the H.264 stream, and a player (R18).

## Order and time

1. Code the filter, its budget test, the pair maker and the evaluation, with tests. About a day.
2. Amendment 1: widths and schedule from the budget and measured speed on random data, before
   any training. Download the two Vimeo chunks (asking first).
3. Make the training pairs (CPU, x264). A few hours.
4. Train, at most 24 GPU hours.
5. Evaluate and give the verdict. A few hours.

About three days in all.
