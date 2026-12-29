# Plan: the full H.264 + learned filter codec (draft 2026-12-09, after the pilot's GO, before any new code or run)

## Why

The hybrid pilot (`docs/PLAN_hybrid_pilot.md`, `outputs/p17_hybrid_pilot/verdict.txt`) ended in
**GO** on 2026-12-09. On the four UVG development videos, plain x264 low-delay plus a 9,072
MAC/pixel learned filter needs 8.28% fewer bits than plain x264 low-delay for the same quality
(CityAlley −7.79%, FlowerKids −6.53%, RaceNight −7.78%, SunBath −11.02%). The filter was not
overfitted: +0.471 dB on held-out clips against +0.489 dB on training clips.

The pilot proved one thing on one encoder setting. This plan turns it into the codec that is
delivered by **31 March 2027** and checked against every line of `docs/REQUIREMENTS.md`.

What the pilot left open, and what this plan has to close:

| Open point | Why it matters | Where it is handled |
|---|---|---|
| The sender tries 15 levels: 10 frames/s at 1080p on the RTX 5060 | R8: live encoding needs 30 | gate H1 |
| Only x264 medium low-delay was tried as the base | the B-frame default arm is +39% against us; NVENC is the realistic live encoder | gate H4, and the R1 rule below |
| Float filter on CUDA only | R7 (integrated GPUs), R9 (same frames everywhere), R18 (a player) | gates H2, H3 |
| Camera video only | R6 needs screen, animation and games | gate H4, final test |
| No player, no side message inside the stream | R12, R18, R19, R20, R22 | phase 3 |
| Four development videos only | R14: claims only on video never used for a choice | final test |

H.265 is not a goal of this plan. The pilot is +24.5% against x265 low-delay, and a 10,000
MAC/pixel post-filter is very unlikely to close that. The x265 numbers are reported, never hidden.

## What gets built

**Sender** (the streamer's PC):
1. YUV 4:2:0 frames in (R13).
2. A normal H.264 encoder: NVENC for live streaming (R8, R21), x264 where quality matters more
   than CPU time. Rate control, scene cuts and keyframes are the encoder's own (R10, R11, R12).
3. The sender decodes its own stream, runs the filter at a few levels against the source, and
   picks the best level, or "off", for each frame.
4. The level, the model version and a checksum of the frame go into an SEI message inside the
   H.264 stream. Normal players skip it, so the stream plays everywhere as plain H.264.

**Receiver** (the viewer): a web page.
1. The browser's own H.264 decoder (WebCodecs, using the GPU's hardware decoder).
2. The filter in WebGPU, in integer arithmetic, at the level the SEI message names.
3. Display. Without WebGPU, or without the SEI message, it plays the plain H.264 picture.

**The filter** keeps the pilot's shape: luma pixel-unshuffled by 4 and chroma by 2, 48 channels,
3 residual blocks, a per-level scale and shift. Two changes:
- **Integer arithmetic.** 8-bit weights and activations, 32-bit sums, fixed-point rescaling,
  trained with fake quantisation. Integer sums give the same answer on every GPU, so the
  picture is bit-identical on NVIDIA, Intel and AMD (R9). It is also faster on integrated GPUs
  (packed 8-bit dot products, `dot4I8Packed` in WebGPU).
- **A temporal variant** that also sees the previous decoded H.264 frame. It uses the base frame,
  not the previous filtered frame, so nothing feeds back and nothing can drift. It must fit the
  same 10,000 MAC/pixel budget and must earn its place at gate H5.

Widths, the integer format and the temporal input layout are fixed in an amendment from the
budget alone, before any training run, as in the pilot.

## How results are compared (R1): a change that needs the user's approval

The fair protocol says our codec "beats H.264 on a video" only if it wins against both headline
x264 arms there: x264 default (B-frames, long GOP) and x264 low-delay. That rule was written for a
codec with one fixed structure.

The hybrid has no structure of its own: it is whatever H.264 configuration it runs on, plus the
filter. **Proposed rule:** the hybrid built on base setting X is compared against plain X. The
hybrid "beats H.264 on a video" if it wins against plain x264 default when built on x264 default,
**and** against plain x264 low-delay when built on x264 low-delay, in the full range and in the
streaming band. Every cross comparison (for example hybrid low-delay against x264 default) is
still reported in the same table.

Why this is fair: both sides send the same H.264 stream and pay the same latency, and the hybrid
pays for its side bits. What the rule does not claim is that a learned codec beats H.264's own
tools; the claim is that H.264 plus this filter beats H.264 without it. The paper says exactly
that.

## Gates (bars fixed now; they never move after a result)

**Development sets.** The four UVG development videos are now used for a decision, so they
become the camera development set and can never appear in a final claim. Screen and animation
development clips are fixed in amendment 1, before any training, and kept apart from both the
training data and the final test sets.

| Gate | When | What is measured | Bar | If it fails |
|---|---|---|---|---|
| **H0 novelty** | Dec 10–13 | a literature check: H.274 neural-network post-filter SEI and whether it is usable with H.264; JVET low-complexity filters (about 10–20 kMAC/pixel); NAS (OSDI 2018), NEMO (MobiCom 2020), LiveNAS (SIGCOMM 2020); NVIDIA RTX Video Super Resolution and browser WebGPU enhancers | no published work already shows a universal (not per-video) post-filter for H.264 at ≤ 10,000 MAC/pixel, real time on integrated GPUs, with a fair BD-rate gain as large as ours | stop and re-plan with the user |
| **H1 sender** | Dec 14–20 | a cheap level rule on the pilot model: predict the level from the frame's mean QP, try that level and its two neighbours plus "off" | at most 0.5 points of mean BD-rate lost against the 15-level search (−8.28%), with at most 4 filter runs per frame | keep the full search and test whether R8 can still hold at gate H6 |
| **H2 integer** | Dec 14–27 | the pilot model fine-tuned with fake quantisation, at most 2 GPU hours; a NumPy integer reference; the WebGPU version | at most 1.0 point of BD-rate lost against the float filter on the camera development set; WebGPU output bit-identical to the reference on the RTX 5060 and on this laptop's Intel GPU, on every frame of the 52 development points | stop and decide R9 with the user (the fallback is a small tolerance, which changes R9's wording) |
| **H3 speed** | Dec 14–27 | the whole player path in Chrome: WebCodecs decode, the integer filter in WebGPU, display | 720p at 30 frames/s or more, with under 1% dropped frames over 60 s, on this laptop's Intel GPU; 1080p at 60 or more on the RTX 5060 | stop and re-plan R7 with the user (options: a lighter filter for the 720p and lower rungs) |
| **H4 v2 model** | by Jan 24 | the new model on all development sets, built on each base setting | camera: mean ≤ −8% on x264 low-delay; ≤ −5% on x264 default (B-frames), on x264 veryfast and on NVENC; ≤ −3% on Quick Sync, which is never trained on. Screen and animation: mean ≤ −3%, no clip worse than 0%. VMAF NEG, built on x264 with its default visual tuning against the same x264: mean BD-rate ≤ 0% on the camera development set | below a bar: report it, keep the pilot model for that setting, and re-plan with the user before the final test |
| **H5 temporal** | by Jan 24 | temporal against spatial v2, same budget, same data, same GPU hours | at least 1.5 points better on the camera mean, no development set worse, and gate H3 still met | the spatial model ships; the temporal result is reported |
| **H6 live sender** | by Feb 14 | 1080p30 from a file through NVENC, the level choice and SEI insertion, for 5 minutes, while a fixed load uses about half of the GPU | 30 frames/s or more sustained; under 2 s from frame in to stream out | stop and re-plan R8/R21 with the user |

## The final test (run once, after the model is frozen)

Before the run, amendment 2 records the SHA-256 of the frozen weights, the final arm list and the
exact clips. The run happens once. If a video loses, the count of wins is the result. Nothing is
retrained or rerun after seeing it.

- **Camera:** UVG test (7), MCL-JCV (30), the fresh Xiph set (22, `docs/PLAN_v2_codec.md`,
  hash-checked against the training data first). From the original 8-bit 4:2:0 files.
- **Animation:** the four Xiph films of fair-eval amendment 1, check C.
- **Screen:** the four generated clips of check C, plus a set of real screen recordings chosen
  and fixed in amendment 1 (the HEVC screen-content test sequences are the first candidate).
- **Games:** a set chosen and fixed in amendment 1, with a licence check. If no usable set is
  found, R6 stays "untested" for games and the paper says so.
- **Ladder (R3):** 720p, 480p and 360p made from the UVG and MCL-JCV originals, each scored in
  its own bitrate window.
- **Also:** the three scene-cut clips and the two 300-frame clips of the fair plan, and CBR
  streams at fixed bitrates (R11).
- **Arms, each with and without the filter:** x264 medium default, x264 medium low-delay, x264
  veryfast low-delay, NVENC low-latency (all with `-tune psnr` for the PSNR headline), and x264
  medium default with its own visual tuning for the VMAF comparison (R2). x265 default and low-delay are reported for reference.
- **Metrics:** PSNR on YUV weighted 6:1:1 (the headline); VMAF NEG and VMAF against x264 with its
  default visual tuning (R2); MS-SSIM. VMAF NEG matters here: plain VMAF can be raised by
  sharpening, and a post-filter is exactly the kind of tool reviewers suspect of that.
- **Devices:** speed and bit-exactness on the RTX 5060, this laptop's Intel GPU, and before any
  final claim one machine with an Intel Iris Xe or AMD Radeon integrated GPU (R7, R9). Because
  the player is a web page, any such PC can run the check by opening it; the user needs to find
  one by early March.

## Requirements: what this plan moves

| Req. | How |
|---|---|
| R1 | gates H1, H4, the final test, under the comparison rule above (needs approval) |
| R2 | VMAF NEG and VMAF at gate H4 and in the final test |
| R3, R4, R5 | the filter works at any size (edge padding); trained on downscaled data too; the ladder in the final test; frame rate is the container's |
| R6 | screen and animation training data and development sets; final test per content type; games if a set is found |
| R7 | integer filter ≤ 10,000 MAC/pixel; gate H3; the Iris Xe or Radeon check |
| R8, R21 | NVENC base and the cheap level rule; gate H6 |
| R9 | integer arithmetic; gate H2; cross-device check in the final test |
| R10, R11, R12 | the H.264 encoder's own scene cuts, rate control and keyframes (at least every 2 s); a CRC in the SEI message, checked by the player |
| R13 | YUV 4:2:0 in and out, no RGB step anywhere |
| R14 | development sets apart from test sets; the final test runs once |
| R15 | weights (about 600 KB) versioned in git; the player is a static page, tested on a PC that never had Python |
| R16 | still not required |
| R17 | Vimeo-90K is research-only: fine for the paper, not for a product. Every new dataset gets a licence check before download |
| R18 | the web player |
| R19 | timestamps come from the container (MP4 or MPEG-TS); an audio sync check in the player |
| R20 | fuzz tests of the SEI parser and the player's demuxer; H.264 decoding is the browser's |
| R22 | the SEI message names the model; the player keeps every released model (each is about 600 KB) |

## Data

Reused: the pilot's pairs in `C:/hybrid_scratch/pairs` (DAVIS train, Vimeo chunks 4 and 5,
x264 medium low-delay). Added, each download asked for first with its size, used, then deleted:
- the same clips re-encoded with x264 default (B-frames), x264 veryfast, x264 with its visual
  tuning, NVENC, and CBR settings, plus downscaled copies for the ladder. Quick Sync is kept out of
  training on purpose, to test an unseen encoder;
- screen content from a generator script that uses different text and layouts from the test
  clips (code, documents, terminals, slides, spreadsheets; scrolling, typing, window moves, a
  cursor);
- animation from Blender open films that are not in the test set (CC BY; the Sintel film is left
  out because the test uses its trailer);
- possibly more Vimeo-90K chunks, if amendment 1 shows the data is the limit.

Training runs are capped at 12 GPU hours each, about 40 GPU hours for the whole plan. The checkpoint
that is used is always the best on held-out clips (`best.pt`), as in the pilot.

## Order and dates

Heavy jobs run one at a time in one detached chain that resumes after a stop. Coding happens while
the GPU trains.

| Phase | Dates | Work |
|---|---|---|
| 0 | Dec 10–13 | commit the pilot results; gate H0; amendment 1 (widths, integer format, data lists, development clips, screen and game sets) |
| 1 | Dec 14–27 | gates H1, H2, H3 on the pilot model: level rule, integer filter, WebGPU kernels and their speed |
| 2 | Dec 28–Jan 24 | new training pairs and data; spatial v2 and temporal training; gates H4, H5 |
| 3 | Jan 25–Feb 14 | live sender, SEI format, web player, fuzzing, versioned models; gate H6 |
| 4 | Feb 15–Mar 7 | amendment 2, then the final test, run once; the integrated-GPU check on a second PC |
| 5 | Mar 8–31 | release (code, weights, player, README, the requirements table) and the paper, about a week of it buffer |

**Note (2026-12-29):** gate S4 measured the shipped filters and sender against gate H4's bars and passed all of them
(`docs/PLAN_more_savings.md`, last section). H4 stays failed. The filters and the sender's rules are frozen since then
(`configs/hybrid_frozen.json`), about seven weeks before phase 4's date.

If any gate shows the plan cannot meet its requirements, work stops at that point and the plan is
changed together with the user (the stop rule in `docs/REQUIREMENTS.md`).

## The paper

The paper is written only when the user asks, from the final test only. The venue is the user's
choice. Dates, none officially announced yet:
- **ACM Multimedia 2027:** deadline about 8 April 2027 (tracker estimate). It fits the plan: the
  final results exist by 7 March. This is the recommended target.
- **ICCV 2027:** deadline about 5–8 March 2027 (tracker estimate), the same week as the final
  test. Not recommended.
- **NSDI '28, spring deadline:** probably April 2027 (inferred from NSDI '27, which was 23 April
  2026). A systems venue, which suits the player and live-sender parts.

No venue can be promised. The novelty risk is real: neural post-filters, standard SEI messages for
them, and client-side enhancement for streaming all exist. The contribution has to be the full
set together: a universal filter under 10,000 MAC/pixel, bit-identical integer output on every GPU
vendor, real time in a browser on integrated GPUs, a sender that guarantees no frame gets worse,
and a fair, pre-registered evaluation across camera, screen and animation content. Gate H0 checks
this before any work is spent.

## What does not change

Plans and amendments are committed before their runs; bars never move; failures are reported;
heavy jobs run one at a time; downloads and deletions are asked for first; Vimeo chunks are
deleted after use; training runs on the RTX 5060; commits carry no Co-Authored-By trailer.

## Amendment 1a (2026-12-09, after gate H0 and before any phase-1 code or run)

**Gate H0 passed** (`docs/RESEARCH_hybrid_novelty_2026-12.md`): nothing found meets the whole bar.
Every part of the idea exists somewhere, so the paper claims the measured combination, not the
idea. The closest work (Hu et al., ICIP 2024: a 516 MAC/pixel wrapper that also codes at a lower
resolution) is a required baseline. Adding a resolution mode of our own is put to the user; this
amendment does not add it.

Amendment 1 is split. This part (1a) fixes what phase 1 needs. Part 1b (widths of the v2 and
temporal filters, data lists, development clips, screen and game sets, SEI syntax) comes before
phase 2.

**Gate H1, the sender's level rule.**
- A frame's QP is the mean over its slices of 26 + `pic_init_qp_minus26` + `slice_qp_delta`,
  read by our own H.264 header parser, so the rule works for any encoder.
- The QP-to-level map is fitted on 13 clips that are neither development nor test video and
  that the filter never trained on: the 4 held-out DAVIS training clips (bus, horsejump-high,
  libby, rollerblade) and the 9 DAVIS val sequences (bmx-trees, car-roundabout, dogs-scale,
  drift-straight, mallard-water, pigs, skate-park, stunt, upside-down), at 854x480, coded with the
  x264 low-delay arm at CRF 18 to 46 in steps of 2. For every frame the 15-level search's winner
  is recorded (frames where "off" wins are left out). For each integer QP the map gives the median
  winning level; a QP with no frames takes the level of the nearest QP that has some; the map is
  then made non-decreasing. It is written to `configs/hybrid_sender.json` and committed before
  the development run.
- Candidates per frame: the mapped level and its two neighbours (clipped to 0..14, duplicates
  dropped) and "off". Ties go to "off", then to the lower level, as before.
- Measured on the same 52 development streams. The run stores all 16 scores of every frame, so
  the full search and the rule are compared without a second run. Bar unchanged: a mean BD-rate
  of −7.78% or better (at most 0.5 points worse than −8.28%). Also reported: how often the rule
  picks the same level as the full search, and the sender's frames/s at 1080p with 4 filter runs.

**Gate H2, the integer filter.**
- Weights int8, symmetric, one scale per output channel. Convolution inputs int8: the pixel
  planes as value − 128, and ReLU outputs as 0..127. Sums and biases int32.
- The per-level scale and shift is folded into each layer's rescaling, so for a given level a
  layer is: int32 sum, then an integer multiply and a rounded right shift, then a clamp. Every
  step is defined in 32-bit integer arithmetic (a product that could overflow is split), so
  NumPy and WebGPU compute the same numbers. The output is an integer correction added to the
  decoded pixel and clamped to 0..255.
- Training starts from the pilot's `best.pt`, with fake quantisation and straight-through
  rounding, on the pilot's pairs, for at most 2 GPU hours. The checkpoint is chosen on the
  held-out crops scored by the exact integer reference. Format details left open here (the
  width of the residual path, how scales are rounded) are chosen on held-out training crops,
  never on development video.
- Bit-exactness: the WebGPU output is compared with the NumPy reference on all 4,992 frames of
  the 52 development points.

**Gate H3, the speed test.**
- A test page served from this laptop. The four development videos are scaled to 1280x720,
  coded with the x264 low-delay arm at CRF 30, and played back to back in a loop for 60 s.
- Each frame: WebCodecs decode (hardware preferred), its Y, U and V planes copied to the GPU,
  the integer filter in WebGPU, conversion to RGB and display on a canvas.
- Frames are shown at 30 frames/s. A frame counts as dropped if its filtered picture is not
  ready by its display time. Throughput without pacing is reported too.
- The Intel GPU is tested in the Claude app's browser (Chromium 156), which offers only the Intel
  GPU on this laptop (`gen-12lp`, with `packed_4x8_integer_dot_product` and `shader-f16`). The
  RTX 5060 at 1080p is tested in Chrome. The GPU names are recorded with each result.

**Addendum to amendment 1a (2026-12-09, before the official gate-H3 run).** "Its display time"
was not defined. It is now: the player shows each frame a fixed 100 ms (3 frame times at 30
frames/s) after it arrives, and works on up to 2 frames at once (the next frame is copied in
while the GPU filters the current one). A frame is dropped if its filtered picture is not ready
within those 100 ms. This is how a player pipelines its work; the delay is fixed, not tuned,
and adds 100 ms to the stream's end-to-end delay, inside R8's 2 s. Found while building the test:
one frame at a time, with no overlap, the copy and the filter run one after the other and every
frame takes longer than one frame time even when the average speed is close to 30 frames/s.

## Decision record (2026-12-10, after gates H2 and H3, decided by the user before any further run)

**Results** (`outputs/p18_hybrid_phase1/`):
- H1 passed: −8.03%.
- H2 failed on quality. The integer filter is −6.38% with the full level search and −6.21% with
  the sender rule, against −8.28% for the float filter and a bar of −7.28%. All 4 videos still
  gain, by 4.8% to 9.0%.
- H2's bit-exactness part passed. The browser output equals the integer reference on all 4,992
  frames on both the Intel GPU and the RTX 5060, and the browser's hardware decode equals
  ffmpeg's.
- H3 failed on the Intel GPU (the 16-EU UHD of the i7-14650HX). At 720p and 30 frames/s,
  506 of 1,800 frames were dropped (28.1%); unpaced, it reached 31.2 frames/s. The filter alone
  takes 23.3 ms. In 20 s diagnostics, hardware decode topped out at about 32 frames/s and
  software decode reached 40.9 frames/s.
- H3 passed on the RTX at 1080p and 60 frames/s: 0 of 3,600 frames dropped, 160 frames/s
  unpaced.
- Diagnosis of the H2 loss (`diag/`): the int8 inputs of the convolutions that read the
  residual stream cost about 0.027 dB on held-out crops. The fine-tuned weights cost another
  0.05 dB: their float graph scores 0.420 dB against the pilot's 0.471.

**Decision 1 (H2, R9): the integer filter stays, and R9 keeps its wording.**
- Phase 2's models are trained with fake quantisation, in the integer format of amendment 1a,
  for their whole training rather than a short fine-tune at the end.
- Every gate from H4 on, and the final test, scores the exported integer filter, never the
  float one.
- H4's bars do not change. Where H4 says "keep the pilot model", that now means the pilot's
  integer filter (−6.38%).

**Decision 2 (H3, R7): a lighter filter for small pictures, and the faster decoder.**
- (a) A light filter for pictures 720 lines high or less. It has the same structure with
  32 channels instead of 48, which is 4,320 multiply-adds per pixel (48% of the full filter).
  It is trained the same way, on the same data. The player uses it when the decoded height is
  720 or less, and the full filter above that.
- (b) The player decodes in hardware unless software is faster. At start-up it decodes the
  first 30 frames both ways, timing each frame including its copy to the GPU, and keeps the
  faster decoder for the session.
- (c) H3 runs again before the final test, by the end of phase 2. It uses the phase-2 integer
  filters and this rule, with the same bars and protocol: 60 s, a 100 ms display delay,
  720p30 on this Intel GPU with the light filter, and 1080p60 on the RTX with the full filter.
- (d) The light filter's quality bar is set in amendment 1b, before it is trained.

## Amendment 1b (2026-12-10, before any phase-2 code, data or run)

This part fixes what phase 2 needs. Phase 1 finished two weeks early, so phase 2 starts now; the
later phases keep their dates.

**The three phase-2 filters.** All are integer filters in the format of amendment 1a. The widths
come from the budget alone. Everything not listed keeps the pilot's shape: luma unshuffled by 4,
chroma by 2, 3 residual blocks, a per-level scale and shift for 15 levels plus "off".

| Filter | Input | Channels | Multiply-adds per pixel | Used for |
|---|---|---|---|---|
| full v2 | the decoded frame | 48 | 9,072 | pictures taller than 720 lines |
| light v2 | the decoded frame | 32 | 4,320 | pictures 720 lines high or less (decision 2) |
| temporal v2 | the decoded frame and the previous decoded frame in display order (at the first frame and at every IDR frame, the frame itself) | 48 | 9,720 | replaces full v2 only if it passes gate H5 |

**Training** (decision 1: integer-aware from the first step).
- Fake quantisation is on from step 0, exactly as in the H2 fine-tune.
- Activation scales are calibrated per channel, at the 0.9999 quantile chosen at H2, on the same
  fixed training crops (seed 7). This happens at step 0 and again at every 5% of the run until
  50%; after that the scales are frozen.
- The pilot's schedule: Adam, learning rate 5e-4, cut to a tenth at 75% of the run, batch 32,
  crops of 256, seed 0.
- Hours: full v2 12 GPU hours, temporal v2 12 (gate H5 asks for the same hours), light v2 8. With
  H2's 1.5 hours that makes 33.5 of the plan's 40.
- The checkpoint is the best on held-out crops, scored every 15 minutes by the exact integer
  reference. Held out: the pilot's held-out camera clips (the hash keeps the original set and clip
  names, so the four DAVIS map-fitting clips stay unseen), plus every tenth screen clip and every
  tenth animation segment by index. Development clips are never used to pick a checkpoint.

**Training data.** New pair files go to `D:/hybrid_pairs` (D is a partition of the same NVMe
drive, with 267 GB free). Nothing comes from development or test video.
- Camera: the pilot's sources, already on disk inside its pair files: the DAVIS training clips
  and Vimeo-90K chunks 4 and 5. No new download. Their x264 low-delay copies are kept.
- Five new base settings for training: x264 medium default (B-frames), x264 veryfast low-delay,
  x264 medium default with its visual tuning, NVENC low-latency at constant QP, and NVENC
  low-latency CBR. Quick Sync is never used in training.
- Each DAVIS clip gets 2 rate points of each new setting. Each Vimeo clip gets 2 copies with
  settings drawn at random from the five. CRF or QP is drawn uniformly from 18 to 46. A CBR
  bitrate is the bitrate x264 low-delay reaches on that clip at a CRF drawn the same way. All
  draws use fixed seeds.
- Smaller pictures: each DAVIS clip at 640x360 (the ladder's downscale method), with 3 copies
  drawn from the six settings.
- Screen: a new generator, `scripts/make_screen_train.py`. It is written only after the test
  generator `scripts/make_screen_clips.py` (fair-eval amendment 1, check C) is committed.
  - Content: text from Python's own standard library (installed with Python, PSF licence) in
    several fonts, sizes and colour themes; terminals; spreadsheets of random numbers; slides of
    random charts and shapes; web-style pages; a mouse cursor.
  - Motion: scrolling at 2 to 24 pixels per frame, typing at 2 to 10 characters per frame,
    window drags, slide cuts, and the cursor moving alone.
  - It never uses the test clips' sources: the paper, this repository's files and the paper's
    figures. It does use the same system fonts as the test clips; that overlap cannot be avoided
    and the write-up says so.
  - Size: 80 clips of 32 frames at 30 frames/s, 40 at 1920x1080 and 40 at 1280x720, with 3
    copies of each drawn from the six settings.
- Animation: Cosmos Laundromat (Blender Foundation, 2015), in the lossless 8-bit PNG frames
  that media.xiph.org hosts (2048x858, 24 frames/s, 18,191 frames).
  - It is in no test set; the animation test uses four other films.
  - Licence: CC BY-SA 4.0. That is fine for research. If released weights count as an
    adaptation, they carry the same licence, and the release notes say so (R17).
  - Only a fixed subset is downloaded: 44 segments of 32 frames, evenly spaced over frames 240
    to 14,399. A segment is skipped if any of its frames is under 200 KB (titles, black, credits).
  - Two development clips of 96 frames start at frames 4,320 and 10,080. Training segments within
    480 frames of them are dropped.
  - About 1,600 frames, roughly 3.5 GB. Asked for first, and deleted once the pairs are made.
  - Converted to 4:2:0 BT.709 like the other sources, at full size and at half size
    (1024x428), with 3 copies drawn from the six settings.
- The pilot found no overfitting (+0.471 dB held out against +0.489 dB on training clips), so
  more Vimeo chunks are not added.

**Development sets.** Fixed now; never trained on and never in the final test.
- Camera: the four UVG development videos at 1080p as before, plus their 1280x720 and 854x480
  downscales (the ladder's method) for the light filter.
- Screen: 4 clips from the training generator with seeds 1001 to 1004, 1920x1080, 96 frames.
  Every tenth file in the sorted list of standard-library files is kept for these clips only.
  They come from the same generator as the training clips, so they flatter the filter; the final
  test uses other content.
- Animation: the two Cosmos Laundromat clips above. They are other shots of the training film,
  so they flatter it too.

**Base settings.** Added to `fair.ARMS` with their exact ffmpeg arguments, committed before any
stream is made:
- x264 veryfast low-delay: libx264, preset veryfast, `-tune psnr`, no B-frames, GOP 30, CRF;
- NVENC low-latency: h264_nvenc, preset p4, low-latency tuning, no B-frames, GOP 30, one QP for I
  and P frames; and its CBR form, for training only;
- Quick Sync low-delay: h264_qsv, preset medium, no B-frames, GOP 30, constant QP. It is never
  in training.
- Every base has 13 development rate points: CRF or QP 20 to 44 in steps of 2.

**The sender for each base.** Each base gets its own QP-to-level map, fitted as in amendment
1a on the 13 map-fitting clips coded with that base, using the model being scored. The map is
committed to `configs/` before that model's development run. The candidates per frame are the
same as at H1. Quick Sync gets a map too: the map is the sender's own table, fitted on no
development or test video.

**Side information and the SEI message.**
- The message is a `user_data_unregistered` SEI message (payload type 5) with UUID
  `32808766-4699-4a86-a347-7cb10812ce53`.
- Payload: 1 byte (the model version in the high 4 bits; the level 0 to 14, or 15 for "off", in
  the low 4 bits), then the CRC-32 of the frame's decoded Y, U and V planes.
- It is sent in the access unit of every IDR frame, and whenever the level differs from the
  previous access unit's in decode order. A frame without one keeps the last level.
- From gate H4 on, the rate counts the real bytes of these NAL units: start code, header and
  emulation prevention included, not 4 bits per frame.
- Measured on the phase-1 runs (`diag/`), this costs about 0.1 points at 1080p: the float rule
  goes from −8.03% to −7.91%, the integer rule from −6.21% to −6.08%. Sending it on every frame
  would cost 0.7 points.
- The phase-1 results keep their 4-bit accounting, and this correction is reported beside them.

**Gate H4 details.**
- H4 scores the exported integer filter with the sender rule and real SEI bytes, which is what
  ships. The full level search is reported beside it.
- The camera bars apply per base, as in the gates table. The screen and animation bars (mean
  ≤ −3%, no clip worse than 0%) apply on each of the four trained bases; Quick Sync is reported.
- Light filter bar (decision 2d): on the 720p and 480p camera development videos with x264
  low-delay, mean ≤ −4% and no video worse than −1%. The other bases are reported. Below the
  bar: report it and re-plan with the user before the final test.
- Bit-exactness is checked again for every phase-2 model on both GPUs: the 52 development
  points at 1080p for full and temporal v2, and the 720p points for light v2.

**Gate H5 details.** "The camera mean" is the x264 low-delay camera mean. "No development set
worse" means: on every trained base, the camera, screen and animation means of the temporal
filter are no worse than spatial v2's.

**Downloads in phase 2:** only the Cosmos Laundromat subset. The real screen recordings and the
games set are test-only, so they are chosen and fixed in amendment 1c before phase 4, each
download asked for first.

**Dates** (phase 2 now starts early; the later phases keep their dates):
- Dec 10–12: this amendment; the new arms; both screen generators; the pair scripts; the download
  after the user's yes.
- Dec 12–14: training pairs and development anchors (CPU, plus NVENC on the RTX).
- Dec 14–17: training, one run at a time: full v2 (12 h), light v2 (8 h), temporal v2 (12 h).
- Dec 17–21: the maps for each base, gates H4 and H5, bit-exactness, the H3 rerun.
- Dec 22 to Jan 24 (the plan's end of phase 2): over four weeks of slack for a failed gate.

**Not in this amendment:** a resolution mode (coding at lower resolution plus a learned
upscale, as in Hu et al.). The user chose on 2026-12-10 to add it to phase 2. It gets its own
part, amendment 1b-2, with its own gate, written and approved before any resolution-mode code
or run. The work above does not wait for it.

**A risk stated before the runs.** H4's camera bar on x264 low-delay (−8%) is above what the
pilot reaches as an integer filter: −6.21% with the rule, about −6.1% with real SEI bytes. Phase 2
has to win back about 2 points through integer-aware training and the wider data. If it does
not, H4's failure action applies; the bar does not move.

**Addendum to amendment 1b (2026-12-10, before any phase-2 training pair is made).** The
pilot labelled each training sample by its x264 CRF, which NVENC and CBR streams do not have.
In phase 2 a frame's label is its own mean slice QP, read from the stream by our header parser
(the same number the sender's map uses), in buckets of two from QP 20, clamped to levels 0..14:
`level = min(max((QP - 20) // 2, 0), 14)`. The pilot's x264 low-delay versions are re-encoded
from the stored sources rather than copied; a smoke test showed the re-encoded frames are
byte-identical to the pilot's. The upscaler's pairs go to `C:/hybrid_scratch/pairs_v2` and the
others to `D:/hybrid_pairs`, so neither drive fills up (about 55 GB and 185 GB).

**Second addendum to amendment 1b (2026-12-10, before any phase-2 training run).** Drawing
training frames uniformly, as the pilot did, would make screen and animation about 2% of all
samples. Batches therefore draw 70% camera, 15% screen and 15% animation frames (uniform within
each share), and the held-out crops used to pick the checkpoint are drawn with the same shares
from a fixed seed. The trainer saves a resume point with every 15-minute check, so a stopped run
continues from there.

**Third addendum to amendment 1b (2026-12-10, after the first full-filter run failed and before
its restart).** The first full run stopped at 0.75 h and is discarded. Its held-out integer gain
was still −0.09 dB at 0.5 h, where phase 1 had been at +0.2 to +0.3 dB. There were three causes:
1. **Scales fixed too early.** The activation scales came from the untrained model at step 0
   and stayed until the first recalibration at 5% (0.6 h). Activations grew while training, so
   15–50% of the values at each clamp were cut off, and the model learned to depend on that.
2. **Measured on the wrong path.** Recalibration measured the float path, which has no clamps.
   After training with clamps, its residual stream reached 242 where the integer path held
   under 2. The new scales were up to 400 times too large, the loss jumped, and one channel
   that never fires kept the fixed floor of 1e-4. That gave a requant multiplier past 2^14, and
   the integer export at 0.75 h failed. It failed again on every restart from 0.5 h.
3. **Windows out of resources.** Two restarts stopped on error 1450 in the data loader.

The fixes, set before the restart:
- Scales are measured on the integer path itself, with rounding and clamps on, taking each
  value just before its clamp (three passes, quantile 0.9999 as before).
- At step 0 the float scales are only the starting point.
- Calibration runs at 0.5, 1, 2, 3 and 4% of the run, then every 5% until 50% as before.
- A channel that never fires gets 1% of its tensor's median scale.
- An export that still fails triggers one more calibration, logged.
- A requant constant too large for int32 stops the export instead of wrapping.
- The loader restarts after a 60 s wait on errors 1450 and 1455, at most 20 times.
- Every calibration logs the share of values past each clamp.

Recalibrating the discarded model this way does not rescue it (−29 dB), so the full filter
starts again from scratch. The 0.5 h loss is the only cost.

Early check on the restarted run: at the 0.5 h validation the held-out integer gain must be
above 0 dB. Also, after the first hour, no calibration may find more than 1% of values past a
clamp. If either fails, the chain is stopped and the plan is discussed with the user before
any further training. The gates themselves do not change.

**Early check result and a correction (2026-12-10, 21:14).** The restarted run failed the
early check: its held-out integer gain at 0.5 h was −0.217 dB, and the chain was stopped as
agreed. The cause is the score. It is the mean of per-crop dB gains, and some screen crops are
already lossless in the decoded stream (PSNR capped at 120 dB). There, a change of one level
costs 30 to 76 dB on that crop, and a few such crops pull the mean below zero.

On total squared error, which is what the gates measure, the 0.5 h model improves every group:
camera +0.172 dB, screen +0.152, animation +0.132, all crops +0.164. Its integer path loses
0.018 dB against its float path. The same flaw also explains the first run's −0.09 dB: on total
error, that run was at +0.183 dB at 0.5 h, so its quality was not the problem. Its real
problems were the clipping it depended on and the export crash.

Changing the score, or this check, is now the user's decision.

**Decision (the user, 2026-12-10, before the run resumed).**
- **Score.** The held-out score is the gain on total squared error (6:1:1) over all 1,024
  held-out crops, and it picks the checkpoint. Per-group gains are logged.
- **Resume.** The run resumes from its 0.5 h save. Checkpoint choice starts again from that
  save, re-scored at +0.164 dB.
- **Early check.** Its 0.5 h bar is read on the new score, so it passes. The clipping bar still
  applies: after the first hour, no calibration may find more than 1% of values past a clamp.
- **Unchanged.** The gates themselves are not affected.

A resume test on a copy of the save ran the extra calibrations at once and reached +0.194 dB.
Clipping stayed at 0.036%, so the restarted model does not depend on clipped values.

**Clipping bar result (2026-12-10, 22:05).** The resumed run failed the clipping bar. At its
calibration at 1.19 h, 2.246% of the values at one point (the first block's middle ReLU) were
past the clamp, against a bar of 1%. The chain was stopped as agreed.

On the 1.0 h save, that share is almost all one channel (channel 0 of that point), with 93.1% of
its values past the clamp. Its scale was 0.000121, about 2.5% of the point's median: the channel
was nearly unused when the scales were set at 0.6 h and came back to life afterwards. Two more
nearly unused channels at the same point are at 5.0% and 1.3%. Every other point is at or below
0.142%.

The loss did not jump at the recalibration (4.03e-4 against about 4.0e-4 before). The held-out
gain was +0.164, +0.212 and +0.204 dB at 0.5, 0.75 and 1.0 h. As written, the bar counts the
share of all values at a point, so one fully clipped channel out of 48 is already about 2%. How
to go on is the user's decision.

**Decision (the user, 2026-12-10, before the run resumed).**
- **What is measured.** The clipping bar is read on each point's typical channel: the median
  over its channels of the share of values past the clamp. The bar fails if, after the first
  hour, that median is above 1% at any point in any calibration.
- **Logged too, not part of the bar.** The share over all of a point's values, and the worst
  single channel.
- **Resume.** The run resumes from its 1.0 h save.
- **On that save, before resuming.** Typical channel 0.077%, worst point 2.101%, worst channel
  r0 channel 0 at 93.1%.
- **Unchanged.** The 0.5 h held-out bar and the gates.

**Run note (2026-12-11, 00:00).** At 2.59 h of training a CUDA call ran out of GPU memory. The
training script already skips a batch on that and waits, but its clean-up call failed with the
same error and the attempt ended (the process took about four minutes to exit). The chain
retried as designed: attempt 2 resumed at 00:09 from the 2.50 h save, so 0.09 h of training was
repeated. The run itself uses about 1.4 GB of the GPU's 8 GB, so another program most likely
held the memory for a moment; Windows logged nothing. The script now stops at once when that
clean-up fails, and leaves without waiting on exit after any error. No criterion changed.
Calibrations 7 to 9 (1.19 to 2.4 h) found the typical channel at 0.153%, 0.016% and 0.039%,
and the held-out gain reached +0.256 dB at 2.5 h.

**Run note (2026-12-11, 13:25).** The user stopped all jobs at 00:19 and started them again at
12:47 (from the 2.50 h save). At 3.11 h a second GPU error ended the run (cuDNN: "execution
failed", again inside a training step, again with no Windows event). This time the process kept
one thread inside the graphics driver after exiting, so its launcher never returned and the chain
waited for 20 minutes. A fresh process could still use the GPU normally. Stopping the launcher
freed both the chain and the GPU memory. The chain now runs a guard every minute (guard.ps1) that
does this by itself, but only for a hybrid_v2 run that has exited and stays listed on two checks
in a row. A training run may now be retried 20 times instead of 8, and each eval step 3 times
(both resume from their saves). The run resumed at 13:49 from the 3.00 h save, so 0.11 h of
training was repeated. No criterion changed. Calibration 10 (2.9 h) found the typical channel at
0.069%; the held-out gain was +0.255 dB at 2.75 h and +0.243 dB at 3.0 h (best so far +0.256).

**Run note (2026-12-11, evening).** Two more GPU errors ended attempts, at 5.5 h (16:33, cuDNN)
and 5.96 h (17:08, CUDA out of memory). The guard freed the chain both times without help. While
training, the PC had 0.1 to 0.8 GB of free RAM (8 GB with no training), and the loader twice hit
Windows error 1450. Heat and power were ruled out: 62 °C, at the 55 W laptop power cap, no
thermal slowdown, on mains power. Each loader worker held about 3.5 GB of memory-mapped
pair-file pages, so the dataset now reads only the rows a crop needs. Checked on 1,772 real items
(filter, held-out, temporal, upscaler), the crops are byte-identical to the memory-mapped code.
The loader now uses 2 workers instead of 4, at the same speed (70,588 against 70,175 steps per
training hour, and 72,727 with the new reads). Free RAM stayed low, because the same pages now sit
in the Windows file cache (6.1 GB) instead of the workers, so whether memory causes the GPU errors
is still open. Two mistakes of mine cost about 0.35 h of training. The new dataset code went in
while a run was going, and when the loader restarted after error 1450, its new workers loaded the
new code against the old dataset object and stopped the run (17:53). Then a script meant to stop
the run just after its 6.50 h save stopped the retried run before that save (18:12). The full run
resumed at 18:17 from the 6.25 h save. **The clipping bar passed:** all 15 calibrations are done,
the last (6.0 h) with the typical channel at 0.006%, and none after the first hour above 0.153%.
Held-out gain: +0.276 dB at 6.0 h (best so far), +0.269 dB at 6.25 h. No criterion changed.

**Run note (2026-12-12, 00:04): full v2 is done.** The run reached its 12 h budget at 00:03
(837,715 steps). The last attempt, resumed at 18:17 on the read-based dataset with 2 workers,
ran its 5.75 h with no GPU error and no loader error, against four GPU errors in the 5 h before.
That is one clean stretch, not proof that memory was the cause. The checkpoint kept is the best
on held-out crops: +0.3155 dB at 12.0 h (camera +0.308, screen +0.554, animation +0.176). The
gain rose from about +0.27 dB at 6 h to about +0.31 dB from 9.25 h on, and was still at its best
in the final validation. This number is for picking the checkpoint only; it is not comparable to
the pilot's +0.471 dB, which used other crops, camera only, in float. Light v2 started at 00:03,
by the chain. H4 judges full v2 on the development sets after the light run, the anchors and the
maps.

**Run note (2026-12-12, 01:02): stopped by the user.** Both chains, the light run and the
watchers were stopped at 0.93 h of the light run. Light v2 resumes from its 0.75 h save (step
85,893); about 0.18 h repeats. Held-out integer gain so far: +0.197 dB at 0.5 h, +0.207 dB at
0.75 h. Full v2 is finished (`done` in its state file), so the chain skips it on restart. No
criterion changed. **Resumed at 12:50 on 2026-12-12** (the user said start): both chains were
relaunched, and the light run reports "resumed at step 85893, 0.75 h".

**Run note (2026-12-12, 20:09): light v2 is done.** The run reached its 8 h budget at 20:08
(915,531 steps) with no GPU or loader error in its 7.25 h after the restart. Since the dataset
change, training has now run 13 h with no error, against about one error every 1 to 3 h before.
The checkpoint kept is the best on held-out crops: +0.2543 dB at 6.75 h (camera +0.248, screen
+0.428, animation +0.156); the last validation (8.0 h) was +0.246 dB. Full v2 scored +0.3155 dB
on the same crops, so the 32-channel filter gives up about 0.06 dB for less than half the
compute. The H4 steps started at 20:08 with the camera 1080p anchors.

**Run note (2026-12-13, 01:52): stopped by the user.** Both chains and the watcher were stopped.
Done before the stop: every development anchor (camera 1080p, 720p and 480p, screen, animation)
and the full-filter maps for x264 low-delay, x264 default and x264 veryfast. The NVENC map for
the full filter was about 23 minutes into its roughly 80; it restarts from its first clip (the
encoded streams are cached, the scoring is not). Still to do for H4: the full-filter maps for
NVENC, Quick Sync and x264 visual tuning, the five light-filter maps, the scores and the verdict,
about 23 h after a restart. Nothing has been scored yet. No criterion changed. **Resumed at
12:55 on 2026-12-13** (the user said start): both chains were relaunched, the finished anchors
were skipped in a minute, and the NVENC map restarted from its first clip at 12:56.

**Run note (2026-12-14, 01:22): stopped by the user, and the first H4 number is bad.** Both
chains and the watcher were stopped during the second score. Done: all 11 maps (full v2 on six
bases, light v2 on five) and one score, full v2 on camera 1080p with x264 low-delay, with the full
level search beside the rule. The score for x264 default was about 30 minutes in; it resumes from
its saved points. Still to do for H4: nine more full-v2 scores (four camera bases, screen and
animation on five bases), ten light-v2 scores, and the verdict, about 11 h after a restart.

After the stop I read the one finished score (CPU only, nothing rerun). On camera 1080p with x264
low-delay, full v2 with the sender rule and real SEI bytes is **−4.14%** (CityAlley −2.66,
FlowerKids −2.69, RaceNight −4.87, SunBath −6.33), and −4.27% with the full level search. The bar
is −8%, so this camera bar will fail at H4. Worse, it is about 2 points behind the pilot's
integer filter on the same four videos (−6.21% with the rule, about −6.1% with real SEI bytes,
−6.38% with the full search). Phase 2 was meant to win 2 points back and lost 2 more. The rule
costs only 0.13 points against the full search, so the maps are not the cause; the model itself
is weaker on camera video. The held-out crops gave an early sign that I set aside: full v2's camera
gain there was +0.308 dB, against the pilot's +0.471 dB. I called the two "not comparable", which
was right about the numbers but wrong as a reason to ignore the gap. Likely causes, none tested:
30% of the training batches are screen and animation, the camera share is split across six base
encoders, and the model trained with fake quantisation from step 0 instead of in float first.
H4's failure action is fixed: report it, keep the pilot's integer filter for any setting below
its bar, and re-plan with the user before the final test. The bar does not move. Because the next
chain steps (temporal v2, then H5 against this spatial v2, then the upscalers) all build on full
v2, whether to run them as planned is the user's decision before the chain restarts.

**Decision (the user, 2026-12-14, before the chain restarted): finish H4, then re-plan.** The
chain runs the remaining H4 scores and the verdict, then stops (`run_phase2.sh` now exits after
"H4 DONE"). Temporal v2, H5, the upscalers and H7 wait for the re-plan; the H7 chain is not
relaunched. The rest of H4 (the other bases, screen, animation, the light filter) shows whether
the loss is camera-only or everywhere, which the re-plan needs. No criterion changed.

**Gate H4 (2026-12-14, 21:20): FAILED.** The chain finished every score and the verdict, then
stopped itself as decided. From `outputs/p19_hybrid_phase2/h4_verdict.txt` (BD-rate against the
same base encoder, sender rule, real SEI bytes):

| Set | Base | Mean | Worst clip | Bar | Result |
|---|---|---|---|---|---|
| camera 1080p | x264 low-delay | −4.14% | −2.66% | −8% | FAIL |
| camera 1080p | x264 default | −3.38% | −0.52% | −5% | FAIL |
| camera 1080p | x264 veryfast low-delay | −3.88% | −1.64% | −5% | FAIL |
| camera 1080p | NVENC low-latency | −2.94% | −1.88% | −5% | FAIL |
| camera 1080p | Quick Sync (never trained on) | −3.75% | −2.51% | −3% | pass |
| screen | x264 low-delay | −1.55% | −0.32% | −3%, none > 0% | FAIL |
| screen | x264 default | −1.40% | −0.20% | same | FAIL |
| screen | x264 veryfast low-delay | −1.80% | −0.18% | same | FAIL |
| screen | NVENC low-latency | −1.56% | −0.66% | same | FAIL |
| screen | Quick Sync | −1.85% | −0.68% | reported | (would fail) |
| animation | x264 low-delay | −6.08% | −5.46% | −3%, none > 0% | pass |
| animation | x264 default | −6.60% | −6.31% | same | pass |
| animation | x264 veryfast low-delay | −6.33% | −6.33% | same | pass |
| animation | NVENC low-latency | −3.86% | −3.55% | same | pass |
| animation | Quick Sync | −5.42% | −4.70% | reported | (would pass) |
| camera, VMAF NEG | x264 default, visual tuning | −4.52% | −1.82% | ≤ 0% | pass |
| camera 720p + 480p, light v2 | x264 low-delay | −2.39% | −0.77% | −4%, every video ≤ −1% | FAIL |

What it shows:

- The loss is not camera-only. Camera misses on all four trained bases (by 1.1 to 3.9 points),
  screen misses on all four, and the light filter misses both parts of its bar. Animation passes
  on every base, but it is the smallest set (two clips).
- All 62 per-video numbers in this table are below zero. (**Corrected 2026-12-24:** the table has the
  light filter with x264 low-delay only. Its other scores, made the same day, hold two losses that were
  not reported here: CityAlley with x264 default, +2.14% at 720p and +5.72% at 480p, caused by the bytes
  of the side messages. See `docs/PLAN_more_savings.md`.) On no other base, set or metric did the filter
  make a development clip worse than its own base encoder. VMAF NEG passing (−4.52%) says the PSNR gain
  is not blur that a perceptual metric punishes.
- Screen gains are small everywhere (typing and slides clips −0.18% to −1.59%; the spreadsheet
  clip −2.4% to −4.1%).
- The light filter's gain shrinks with picture size: 720p mean −2.83%, 480p mean −1.95%.
- The pilot's integer filter has a measured number on one setting only, camera with x264
  low-delay (−6.21% with the rule), where full v2 is 2 points behind it. On every other setting
  the pilot was never run, so whether full v2 is behind the pilot there is not known.
- One harmless error: at 21:04 Windows refused to rename a finished score file ("Access is
  denied", most likely OneDrive holding it). The chain retried after 5 minutes and the step
  finished from its saved points. An earlier anchors file had the same error and the same retry.

The fixed failure action ("report it, keep the pilot model for that setting, and re-plan with
the user before the final test") cannot be applied exactly as written in two places. For the
camera bases other than x264 low-delay and for screen, the pilot's integer filter has no number;
keeping it needs it scored there first, on the development sets, which exist for decisions like
this. For the light setting (pictures 720 lines high or less, on the Intel GPU) the pilot is the
9,072 MAC/pixel filter that failed gate H3 on that GPU (28% dropped frames at 720p30), so it
cannot be kept there. How to settle both is part of the re-plan. No bar moved.

**Decision (the user, 2026-12-14, after the H4 verdict): test the pilot first.** Before any
retraining, the pilot's integer filter (gate H2, `C:/hybrid_scratch/h2_int`, 48 channels,
9,072 MAC/pixel) is scored with the same tool, rule and real SEI bytes as full v2, on every
camera and screen setting of gate H4. Fixed before the run:

- **What runs** (`outputs/p19_hybrid_phase2/run_pilot_check.sh`, one job at a time, about
  13 h): QP-to-level maps for the pilot on the five bases (x264 low-delay, x264 default, x264
  veryfast low-delay, NVENC low-latency, Quick Sync), fitted on the same 13 map-fitting clips;
  scores on camera 1080p and screen for all five bases; then `hybrid_v2_eval.py compare-pilot`,
  which writes `h4_pilot_check.txt` and `.json`. Animation is left out, because full v2 passed
  there on every base. The light setting is left out, because the pilot failed gate H3 at 720p on
  the Intel GPU. The pilot's tables give bit-identical output between the NumPy reference and the
  GPU path the tool uses (checked on three levels before the run).
- **Sanity check first.** The pilot on camera with x264 low-delay is scored first. If its mean
  differs from gate H2's −6.21% by more than 0.5 points, the chain stops before the long part
  (the map now comes from this tool, and SEI bytes are real, so a small difference is expected).
- **Per-setting choice (H4's failure action).** For each failed setting, the model with the
  lower mean BD-rate is kept for it. This choice is made on development videos, which is what
  they are for; neither model's bar moves, and whether the kept model meets the bar is reported.
- **How the camera result is read, to aim any retraining.** With d = pilot mean minus full v2
  mean on each trained camera base: (a) if d ≤ −0.5 on all four, including the three bases only
  v2 trained on (x264 default, veryfast, NVENC), training on many bases did not help even there,
  so the recipe (camera share, fake quantisation from step 0) is the likelier cause; (b) if d ≤
  −0.5 on x264 low-delay but d ≥ −0.5 on the three v2-only bases, training on many bases paid off
  there and cost on low-delay; anything else is "mixed". This check cannot tell the camera share
  from fake quantisation from step 0; a retrain plan would have to.
- **How the screen result is read.** (c) If the pilot, never trained on screen, is within 0.5
  points of full v2 or ahead on all four trained bases, v2's screen batches bought nothing
  measurable on screen BD-rate.
- After the check, the user decides what comes next (retraining, which recipe, or moving on).
  Temporal v2, H5, the upscalers and H7 stay on hold until then.

**Run note (2026-12-15, 01:34): sanity check passed, then stopped by the user.** The chain
started at 23:11 on Dec 14. The pilot's map for x264 low-delay was fitted, and its camera score
came out at **−6.07%** with this tool against −6.21% at gate H2 (0.14 points apart; the bar for
going on was 0.5). Per video: CityAlley −4.72, FlowerKids −4.50, RaceNight −6.08, SunBath −8.97,
against full v2's −2.66, −2.69, −4.87, −6.33, so on its own base the pilot is ahead on every
video. The user then stopped everything at 01:34, about 20 minutes into the pilot's map for x264
default. Map fitting has no per-clip resume, so that map starts again from its first clip (its
encodes are cached on disk). Left: four maps, eight scores and the comparison, about 11 h after a
restart. `run_pilot_check.sh` skips the finished map and the finished score's points.
Resumed at 12:40 on 2026-12-15 (the user said start): the finished score and the sanity check
were re-read in under a minute, and the x264 default map started again from its first clip.

**Pilot check result (2026-12-15, 23:55).** The chain finished and stopped itself. From
`outputs/p19_hybrid_phase2/h4_pilot_check.txt` (mean BD-rate against the same base encoder,
sender rule, real SEI bytes):

| Set | Base | Full v2 | Pilot | Pilot − v2 | Kept (lower mean) | Kept model vs H4 bar |
|---|---|---|---|---|---|---|
| camera | x264 low-delay | −4.14% | −6.07% | −1.93 | pilot | misses −8% |
| camera | x264 default | −3.38% | −5.32% | −1.94 | pilot | meets −5% |
| camera | x264 veryfast low-delay | −3.88% | −5.14% | −1.26 | pilot | meets −5% |
| camera | NVENC low-latency | −2.94% | −4.65% | −1.71 | pilot | misses −5% |
| camera | Quick Sync | −3.75% | −5.39% | −1.64 | pilot | meets −3% |
| screen | x264 low-delay | −1.55% | −0.41% | +1.14 | full v2 | misses −3% |
| screen | x264 default | −1.40% | +0.12% | +1.51 | full v2 | misses −3% |
| screen | x264 veryfast low-delay | −1.80% | −0.39% | +1.40 | full v2 | misses −3% |
| screen | NVENC low-latency | −1.56% | −0.30% | +1.26 | full v2 | misses −3% |
| screen | Quick Sync | −1.85% | −1.20% | +0.66 | full v2 | (reported) |

- **Camera, reading (a).** The pilot is ahead on every base by 1.3 to 1.9 points, including the
  four it never trained on. Every one of its 20 camera numbers is below zero (worst −2.71%,
  CityAlley on x264 default). Training on many base encoders was not needed for camera video; the
  recipe is the likelier cause of full v2's loss. This check cannot say which part of the recipe:
  the 30% of batches that were screen and animation (sharing a 9,072 MAC/pixel filter between
  content types), or fake quantisation from step 0.
- **Screen, (c) does not hold.** Full v2's screen batches bought 0.7 to 1.5 points on screen.
  The pilot makes some screen clips worse than plain H.264 (typing +1.11% and spreadsheet +0.31%
  on x264 default), so it cannot be used for screen at all.
- **By the fixed rule:** the pilot is kept for camera on all five bases; full v2 is kept for
  screen (still below its bar) and for animation (passed). The pilot meets the camera bar on
  x264 default, veryfast and Quick Sync, and misses it on x264 low-delay (−6.07% against −8%) and
  NVENC (−4.65% against −5%). No bar moved.
- **What a longer integer fine-tune of the pilot could give.** Gate H2's fine-tune log
  (`outputs/p18_hybrid_phase1/h2_train_state.json`) shows the held-out integer gain flat from
  0.5 h to 1.5 h (+0.384, +0.386, +0.382, +0.392, +0.387 dB) against +0.471 dB for the float
  filter. The roughly 2-point loss from float (−8.28%) to integer (−6.38%) looks like a limit
  of the integer format, not of training time.
- Running two models means a way to pick between them in the sender and the player. That is a
  design change and needs the user's approval and its own pre-registration.

**Decision (the user, 2026-12-16, after the pilot check): recover the integer loss first.**
The fixed integer format stays (int8 weights with one scale per output channel, int8
activations with one scale per channel, the same (M, k, C) requantisation), so gate H2's
bit-exactness and gate H3's speed are not reopened. What changes is how the activation scales
are set: in gate H2 they were fixed once by calibration (quantile 0.9999) and never trained; now
they are trained with the weights (learned step sizes). Fixed before the run:

- **What runs** (`outputs/p19_hybrid_phase2/run_lsq.sh`): `scripts/hybrid.py train-int
  --learn-scales` from the float pilot (`outputs/p17_hybrid_pilot/train/best.pt`, +0.4712 dB
  held-out), calibrated as in gate H2, then 2 h of fine-tuning on the pilot's training pairs
  (camera only, as in gate H2). The scales are trained as logs with Adam at lr 1e-4, each kept
  within a factor of 8 of its calibrated value; the weights keep gate H2's lr and schedule. The
  best checkpoint by held-out integer gain is kept, as in gate H2. One run, no tuning of these
  settings. A smoke run reproduced gate H2's starting score exactly (+0.2108 dB at step 0).
- **Gate (held-out crops, the same crops and code as gate H2):** the best integer gain must be
  at least 0.3921 + (0.4712 − 0.3921) / 2 = **+0.43165 dB**, so at least half of the gap between
  gate H2's integer filter and the float filter is won back. The exported tables must also match
  between the NumPy reference and the GPU path on three real frames. If either fails, the chain
  stops, nothing is scored, and the user decides what comes next.
- **If it passes:** maps for the new model on the five bases, its camera scores on all five
  (`compare-lsq`), and for each base the model with the lowest mean among full v2, the pilot and
  the new model is kept (gate H4's failure action). H4's camera bars are reported against the
  kept model and do not move. About 12 h in all.
- Screen, animation, the light filter and the temporal filter are not part of this run. If the
  method works, applying it to them is the user's decision.

**Run note (2026-12-16, 01:16): stopped by the user during the fine-tune.** The chain started
at 00:35 and was stopped at 0.66 h of the 2 h fine-tune (step 36,000). Held-out integer gain so
far: +0.2108 dB at step 0, +0.4106 dB at step 14,022, +0.4127 dB at step 28,181. That is above
gate H2's best (+0.3921 dB) but below this run's bar (+0.43165 dB), and it is not the result:
the gate reads the best of the whole 2 h run. The fine-tune has no resume, so after a restart it
runs again from the float pilot with the same settings (about 2 h 10 min before the gate); the
partial run's files in `C:/hybrid_scratch/h2_lsq` are overwritten at its first check.

**Run note (2026-12-16, 21:01): the project left OneDrive, and the run restarted.** The user
moved the project out of OneDrive to `C:/Users/Aditya/Desktop/Github/Real-Time Neural Video
Compression`. The first move left 45,725 files behind (most of the Python packages, the DAVIS
frames, 547 tracked result files, 6 source files); at the user's request the rest were moved
with robocopy, never overwriting (0 files left in the OneDrive copy). The editable install now
points at the new `src`. Checks: git history intact (61710ac), no tracked file missing or
changed, numpy, scipy, torch (CUDA on the RTX 5060) and the project import from the new folder,
and the full test suite passes (2,133 passed, 14 skipped). The data outside OneDrive
(`C:/hybrid_scratch`, `C:/pilot_scratch`, `D:/hybrid_pairs`) was never touched. The
learned-scales chain restarted at 21:01 from the float pilot and reproduced the starting score
(+0.2108 dB at step 0).

**Result (2026-12-16, 23:02): the learned-scales check FAILED.** The 2 h fine-tune ran to the
end (107,892 steps). Held-out integer gain at each check:

| Hours | 0 | 0.25 | 0.5 | 0.75 | 1.0 | 1.25 | 1.5 | 1.75 | 2.0 |
|---|---|---|---|---|---|---|---|---|---|
| dB | +0.2108 | +0.4033 | +0.4158 | +0.4204 | +0.4165 | +0.4178 | +0.4195 | **+0.4270** | +0.4262 |

The best is **+0.4270 dB**, 0.0047 dB under the bar of +0.43165 dB. It wins back 0.0349 of the
0.0791 dB between gate H2's integer filter (+0.3921) and the float pilot (+0.4712), so 44%, where
the bar asked for 50%. The exactness half passed (0 samples differ between NumPy and the GPU on
three real frames). The gain stayed flat between 0.5 h and 1.5 h and moved only after the
learning rate dropped at 1.5 h. As fixed before the run, the chain stopped: no maps, no camera
scores, and gate H4's verdict stands. The checkpoint is kept in `C:/hybrid_scratch/h2_lsq` and
the run's record in `outputs/p19_hybrid_phase2/lsq_train_state.json`. What comes next is the
user's decision.

**Decision (the user, 2026-12-16, 23:30, after the learned-scales check): freeze the filters,
start phase 3, and run gates H5 and H7 in the background.** Why: H4's camera bar on x264
low-delay (−8%) is at the float pilot's own score (−8.28%), so no integer filter of this size is
likely to reach it, while R1 (a win on every video) holds on all 62 development numbers (corrected
2026-12-24: not on the light filter's x264 default scores, which those 62 left out). Gate H4
stays FAILED and no bar moves. Fixed before any run:

- **Kept filters** (H4's failure action, the lower development mean per setting, all already
  measured):
  - camera, all five bases: the pilot's integer filter (gate H2, `C:/hybrid_scratch/h2_int`):
    −6.07% x264 low-delay, −5.32% x264 default, −5.14% veryfast, −4.65% NVENC, −5.39% Quick Sync;
  - screen and animation: full v2;
  - pictures 720 lines high or less: light v2 (−2.39%, under its −4% bar; the pilot cannot run
    there, gate H3);
  - the learned-scales model is not used, because its own check failed.
  The sender picks the filter from the source type the streaming app already knows: camera
  capture uses the pilot, screen, window and game capture use full v2. The SEI message already
  names the model, so the player needs no new field.
- **Gate H7** (amendment 1b-2, bars unchanged): train the full upscaler (12 h, as fixed there),
  fit its maps on x264 low-delay and NVENC, run the camera, screen and animation sets on x264
  low-delay and camera on NVENC, then the verdict. The light upscaler (8 h) is trained only if
  H7 passes, and its 720p row (only reported in 1b-2) runs after it. H7's bars compare the mode
  against full v2 alone, as written. If H7 passes, the camera mode is scored again with the
  pilot as the full-size filter before anything ships, and it ships on camera only if bar 1 also
  holds against the pilot alone (at least 2 points better, no video worse).
- **Gate H5** (bars unchanged): train temporal v2 (12 h, the recipe of amendment 1b), fit its
  maps and score it on the four trained bases (camera, screen, animation), then the verdict
  against spatial v2, as written. If it passes, it replaces a kept filter only on the settings
  where its development mean is lower than that filter's (the pilot on camera, v2 on screen and
  animation), and the H3 rerun and the bit-exactness check then cover it too.
- **Order**, one heavy job at a time, in `outputs/p19_hybrid_phase2/run_h5h7.sh`: upscaler
  training, H7, temporal training, H5. Training resumes from its last save after a stop, and the
  scoring steps resume from their saved points. Smoke runs of both trainings (0.02 h each)
  finished without error on 2026-12-16. About 48 h of GPU in all (12 + about 10 + 12 + about
  14). With these two runs, phase 2 uses about 47.5 training hours, over the plan's estimate of
  about 40.
- **Phase 3 starts now** as code work while the GPU trains. First the H3 rerun (decision 2c:
  light v2 at 720p30 on the Intel GPU with the faster-decoder rule, full filter at 1080p60 on the
  RTX). It runs on a quiet machine, with the chain stopped between steps and restarted after.
  Then the bit-exactness check of every kept model on both GPUs, then the live sender (gate H6)
  and the player.

**Run note (2026-12-17, 02:02): stopped by the user, and the upscaler run is broken.** The chain
started at 23:50 and was stopped at 0.74 h of the upscaler's 12 h (step 47,000). The run was not
learning:
- the training loss rose from 9.96e-4 at step 3,000 to about 1.30e-3 from step 20,000 on, and
  stayed there;
- at each recalibration the activation scales had to grow by more: ×185 at 5% of the run (19% of
  activations clipped before it), ×3,102 at 10% (52%), ×16.5 million at 20% (87%), ×32 million
  at 40% (100%);
- at both held-out checks (0.25 h and 0.5 h) the integer export failed ("multiplier too large
  for the integer format"), so both read +0.0000 dB.
The smoke run (0.02 h) did not show this, because it packs all 15 calibrations into 72 seconds;
it was too short to test stability. This is a training fault, not a result: the run is set aside
as `C:/hybrid_scratch/v2_up_full_run1_discarded` (so the chain cannot resume it), and H7's bars
are untouched. Before the upscaler trains again, the cause is found and fixed in a written
addendum, and the restarted run is checked at its first 0.25 h. The temporal run uses the same
trainer, so it is checked the same way. Nothing else changed.

**Fourth addendum to amendment 1b (2026-12-17, after the broken upscaler run and before its
restart): the cause and the fix.** No bar changes.

*Correction to the run note above:* the four recalibrations came at 0.5, 1, 2 and 4% of the run
(steps 4,058, 8,055, 16,101 and 31,030), not at 5, 10, 20 and 40%.

*What went wrong.* I ran the upscaler again from scratch (same seed, data and code) in short,
instrumented runs that log what each calibration does to the scales, the int8 weights and the
loss on fixed crops:
- **The model came to depend on clipping.** A value past its clamp gets no gradient, so it
  drifts unchecked between calibrations. By step 4,000, 14.5% of the values at one point were
  past their clamp. With the clamps the loss on fixed crops was 1.05e-3; without them it was
  2.28e-3, worse than plain bilinear (1.44e-3).
- **The recalibration was a shock.** Wider clamps let those values through, and the loss more
  than doubled (1.05e-3 to 2.30e-3). After that, the last residual stream went negative
  everywhere. The ReLU before the tail then passed nothing, so no layer got a gradient again:
  the last two layers' weights stopped changing at step 4,000.
- **Then the runaway.** The next calibration found 93% of a typical channel past its clamp and
  took the loss on fixed crops to 6.9e-2. From then on the scales chased dead and runaway
  values, up to ×32 million.
- **A second flaw: the floor for dead channels.** A channel that never fires got 1% of the
  median scale over all channels of its tensor. In one test more than half of a block's middle
  channels had stopped firing, so the median was 0 and the floor became 1e-8. A channel that
  came back to life was then 100% clipped, and the next calibration grew it ×356,000.

The filters took the same kind of early shocks (×385 and ×1,050 at full v2's first
calibrations) but never fell into the dead state, so this was luck as much as design.

*What was tested* (each run from scratch, the upscaler's settings):

| Calibrations | Dead-channel floor | Result |
|---|---|---|
| at steps 4,000 and 8,000 (as in the broken run) | old | the failure, reproduced |
| at step 4,000 | 1% of the live channels' median | still failed at step 4,000: loss 1.04e-3 to 1.70e-3, last layers frozen |
| every 250 steps to 8,000, then at 10,000, 12,000 and 14,000 | 1% of the live channels' median | no failure: from step 1,000 on, the worst point had 0.03–0.06% of its values past the clamp, no calibration moved the fixed-crop loss by more than 0.1%, the paths with and without clamps agreed, and the training loss reached 9.2e-4 at step 14,000 (the broken run: 9.7e-4 at 4,000, then stuck at 1.3e-3) |

*The fix* (set before the restart):
- **Calibrations by step at the start:** every 250 steps to 4,000, every 500 to 8,000, every
  1,000 to 16,000 and every 2,000 to 32,000. That is 40 calibrations of about 12 s each, about
  8 minutes of wall time, not counted in the training hours. After them, every 5% of the run
  until 50%, as before. These replace the 0.5, 1, 2, 3 and 4% points of the third addendum.
- **Dead-channel floor:** 1% of the median over the tensor's live channels.
- **A new log line:** each calibration logs the loss on four fixed training batches just before
  and just after it, so a shock shows at once.
- **Old saves:** a run saved under the old schedule cannot resume. The trainer stops and asks
  for a fresh start.
- **Counting:** a recalibration after a failed export no longer counts toward the schedule. In
  the broken run it had made the trainer skip the 3% point.
- **Unchanged:** integer-aware from step 0, the quantile, data, hours, held-out rule and every
  gate bar. Full v2 and light v2 are finished and not affected. The temporal filter (gate H5) and
  the light upscaler use the same trainer, so they get the same schedule.

A smoke run of the fixed trainer (0.02 h, from scratch) went through every new code path: 15
calibrations, the integer export, and a held-out integer gain of +0.89 dB after 1,381 steps.
That shows the code works, not that the run stays stable.

*Restart and early checks* (fixed before the restart):
- The upscaler starts again from scratch, 12 h, through `run_h5h7.sh` as decided on
  2026-12-16. The broken run stays set aside.
- **At the 0.25 h check:**
  - the held-out integer gain is above 0 dB and the export works;
  - after step 1,000, no calibration moved the fixed-crop loss by more than 10%;
  - the typical channel past its clamp is at most 1% (the clipping bar of 2026-12-10).
- **From then until the last calibration (at 50% of the run):** every calibration must still meet
  the last two points.
- If any check fails, the chain is stopped and the plan is discussed with the user.
- The temporal run gets the same checks.

**Run note (2026-12-17, 19:02): the restarted upscaler passed its 0.25 h check.** The chain
restarted at 18:39. At 0.25 h (step 18,415) the held-out integer gain over the integer bilinear
upscale is **+1.37 dB** (camera +0.58, screen +4.31, animation +0.10), and the export works. In
the 29 calibrations after step 1,000, the typical channel past its clamp was at most 0.081%
(bar 1%) and the largest move of the fixed-crop loss was +9.0% (bar 10%), at step 1,250, when
a channel that had gone quiet came back. From step 1,500 on, no calibration moved it by more
than 0.1%. These gains are measured against the bilinear upscale, not against full v2, so they
say nothing yet about gate H7. The checks stay on until the calibration at 50% of the run.

**Gate H3 rerun: fixed before it runs (2026-12-17, phase 3, decision 2c).** The code is ready.
The official run waits for a quiet machine.
- **What runs.** The bench page (`web/hybrid/bench.html?mode=speed`) with both player rules:
  - the model rule (decision 2a, new): the light filter when the decoded picture is 720 lines
    high or less, the full filter above (`model=auto`);
  - the decoder rule (decision 2b): `decoder=probe`, unchanged since commit e7533fd.
- **Models**, exported from the tables the H4 scores used:
  - light v2 (`C:/hybrid_scratch/v2_light`) as `web/hybrid/model_light`, sha256 f2c5249cbf8d…;
  - full v2 (`C:/hybrid_scratch/v2_full`) as `web/hybrid/model_full`, sha256 d437daa2a809….
  - Since 2026-12-16 the pilot's integer filter (`web/hybrid/model`, 97ebde6e9ae7…) serves
    camera video above 720 lines. It has the same shape and kernels as full v2, so it is also
    run at 1080p on the RTX. That row is reported, not gated.
- **Protocol, unchanged from phase 1:**
  - the same two streams: `h3_720p.264`, sha256 689c8db874cf…, and `h3_1080p.264`, 9bdaaf034a35…
    (the four development videos, x264 low-delay CRF 30);
  - played in a loop for 60 s at level 6;
  - frames shown 100 ms after they arrive (3 frame times at 30 frames/s, 6 at 60), at most
    2 frames in flight;
  - a paced run for the bar, and an unpaced run for throughput.
- **Browsers.** The Intel GPU runs in the Claude app's browser, which offers only that GPU. The
  RTX 5060 runs in Chrome (now version 159) with its own profile, `--force-high-performance-gpu`
  and `--disable-background-timer-throttling`, launched by `scripts/hybrid_h3.py rtx`.
- **Bars, unchanged:**
  - 720p at 30 frames/s with under 1% of frames dropped over 60 s, on the Intel GPU (light
    filter);
  - 1080p at 60 frames/s with under 1% dropped, on the RTX (full filter).
- **Valid runs.** A run counts only if the page stayed visible throughout, and the stream,
  model, rules, delay, level and frame count it recorded match the above.
  `scripts/hybrid_h3.py verdict` checks each one. An invalid run is repeated, never counted.
- **Quiet machine.** The H5/H7 chain is stopped right after a 15-minute save, nothing else runs,
  and the chain is relaunched straight after the runs.
- **If a bar fails:** stop and re-plan R7 with the user, as the gate table says.
- **Not in this run:** the temporal filter (if it passes H5) and the upscalers (if they pass H7)
  get their own speed runs after their gates.

*Checks before the run (not results):*
- **Bit-exact.** In the Intel GPU's browser, the light filter matches the integer reference on
  all 384 frames of `h3_720p.264`, at all 15 levels, with 0 decode mismatches. This also closes
  the open check of the 32-channel filter in WebGPU with the real model.
- **Smoke run.** A 10 s unpaced run picked the light filter and software decode (probe:
  hardware 9.4 ms per frame, software 2.2 ms). It reached 52.3 frames/s, but with training
  running, so this is not a result.
- **Not yet tested:** the Chrome launcher for the RTX, because the RTX is training.

**Result (2026-12-17, 20:06–20:11): gate H3 rerun PASSED** (`outputs/p20_hybrid_phase3/`,
`h3_rerun_verdict.txt`). All six runs are valid, made on a quiet machine with the chain stopped:

| Run | GPU | Model | Dropped (bar < 1%) | Median latency | Unpaced |
|---|---|---|---|---|---|
| 720p at 30 frames/s | Intel UHD (gen-12lp), Claude app browser | light v2, 32 channels | **0 of 1,800** | 18.2 ms | 62.2 frames/s |
| 1080p at 60 frames/s | RTX 5060, Chrome 159 | full v2, 48 channels | **0 of 3,600** | 6.7 ms | 260.5 frames/s |
| 1080p at 60, reported | RTX 5060, Chrome 159 | the pilot's integer filter | 0 of 3,600 | 6.7 ms | 257.4 frames/s |

- **Decoder.** The probe picked software decode in every run. Per frame, with the copy to the
  GPU: Intel hardware 8.8 ms against software 1.7 ms; RTX hardware 5.8–16.8 ms against software
  3.0 ms.
- **Against phase 1.** Phase 1's Intel run, with the 48-channel filter and hardware decode,
  dropped 28.1% and reached 31.2 frames/s unpaced.
- **What this does not show:**
  - Only this laptop is tested. Its 16-thread CPU does the software decode, so a weaker CPU
    may not keep up. The check on an Iris Xe or Radeon machine (R7) is still open.
  - The temporal filter and the upscalers are not covered. They get their own runs if they pass
    H5 and H7.

**Run note (2026-12-17, 20:03): the restarted upscaler failed its pre-registered check, and the
chain stays stopped.**
- **What failed.** The calibration at 10% of the run (step 87,839) came after a gap of about
  43,000 steps. About five of the first block's middle channels had been silent at the 5%
  calibration and so were floored at 1% of the live median. They had since come back to life
  and were 100% clipped (worst point 10.3%; typical channel 0.12%). Freeing them moved the
  fixed-crop loss by **+200%** (bar 10%). The model died as in the first run: training loss
  1.3e-3, and held-out gain +0.0014 dB at 1.25 h.
- **Before that, the run was healthy.** Held-out gain was +1.37, +1.43, +1.43 and +1.46 dB at
  0.25, 0.5, 0.75 and 1.0 h. Every calibration up to the one at 5% (gaps of 2,000 to 13,000
  steps) moved the loss by 0.2% or less.
- **Files.** The chain had just been stopped for the H3 rerun, right after the 1.25 h save, and
  is not relaunched. The best checkpoint, at 1.0 h (+1.46 dB), is kept in
  `C:/hybrid_scratch/v2_up_full`. The resume point there holds the dead model and must not be
  resumed.
- **Next.** As fixed before the run, the plan is discussed with the user before any further
  training. The temporal run uses the same trainer, so it waits too.

**Decision (the user, 2026-12-17, after the second upscaler failure): the median floor, and a
calibration every 2,000 steps until 50%.** Both are set before the restart, and no bar changes.
- **Quiet channels.** A channel whose scale comes out below 1% of the median of its tensor's
  live channels gets that median. A silent channel counts as quiet too. Live channels are those
  above 1% of the tensor's largest scale, so many nearly silent channels cannot drag the median
  down. A channel that comes back to life then has a typical channel's headroom; under the old
  rule it was 100% clipped until the next calibration.
- **Schedule.** As before: every 250 steps to 4,000, every 500 to 8,000, every 1,000 to 16,000
  and every 2,000 to 32,000. Then **every 2,000 steps until 50% of the run's hours**, instead of
  every 5% of the run, after which the scales are frozen. The longest gap is 2,000 steps
  (previously about 43,000). This means about 200 calibrations of about 12 s each, roughly
  40 minutes of wall time, not counted in the training hours.
- **The trainer logs** the step where the scales freeze. A save made under an older schedule
  refuses to resume.
- **Same recipe for the temporal filter and the light upscaler.** Full and light v2 keep the
  models they trained under the older schedule.
- **Checks done before the restart:**
  - 55 hybrid tests pass, including new ones for the quiet-channel rule and the schedule;
  - a 0.02 h smoke run from scratch went through the new schedule and the freeze, exported,
    and reached +0.70 dB. That checks the code, not stability.
- **Restart from scratch.** The failed run is set aside as
  `C:/hybrid_scratch/v2_up_full_run2_discarded`, with its 1.0 h checkpoint (+1.46 dB) inside.
- **Early checks, as before:**
  - at 0.25 h, a held-out integer gain above 0 dB, and the export works;
  - after step 1,000, no calibration moves the fixed-crop loss by more than 10%, and the typical
    channel past its clamp stays at most 1%.
  These are checked until the scales freeze at 50% of the run. If any fails, the chain stops
  and the plan is discussed with the user.

**Run note (2026-12-17, 20:51): the third upscaler run passed its 0.25 h check.** The chain
restarted at 20:27, from scratch.
- **Held-out.** At 0.25 h (step 17,979) the integer gain over bilinear is **+1.36 dB** (camera
  +0.57, screen +4.28, animation +0.09), and the export works.
- **Before step 1,000** the bumps were +10.8%, +21.8% and +4.0% at steps 250, 500 and 750. The
  check does not count these.
- **After step 1,000**, in all 29 calibrations, the typical channel past its clamp was at most
  0.081%, and the fixed-crop loss moved between −0.3% and +0.1%. No channel came back to life
  fully clipped; the second run still had +3% and +9% bumps at steps 1,000 and 1,250.
- **From now on**, the watcher stops the chain itself if a check fails, until the scales freeze
  at 50% of the run.

**Bit-exactness of the kept filters: fixed before it runs (2026-12-17, phase 3).** Amendment 1b
says bit-exactness "is checked again for every phase-2 model on both GPUs: the 52 development
points at 1080p for full and temporal v2, and the 720p points for light v2".
- **Models.** The three kept since 2026-12-16:
  - the pilot's integer filter, for camera video above 720 lines;
  - full v2, for screen and animation above 720 lines;
  - light v2, for pictures 720 lines high or less.
  The pilot passed this check at gate H2, but the browser's filter code has changed since (the
  temporal and upscaler forms), so it is checked again. The temporal filter and the upscalers
  get the same check only if they pass H5 or H7.
- **Streams.**
  - At 1080p: gate H2's 52 development points (the four camera videos, x264 low-delay, CRF 20
    to 44, 96 frames each: 4,992 frames).
  - At 720p, for light v2: the same videos and settings at 1280x720 from the phase-2
    development set (`C:/hybrid_scratch/web/dev_streams_720p`, 4,992 frames).
- **Protocol, as at H2:**
  - the browser decodes each stream (WebCodecs, hardware preferred), filters frame f at level
    f mod 15, and hashes the decoded and the filtered frame;
  - `hybrid.py verify-web` decodes the same streams with ffmpeg and runs the exact integer
    reference.
- **Bar**, on the Intel GPU and on the RTX, for each model:
  - none of the 4,992 decoded frames differs from ffmpeg's;
  - no filtered frame differs from the reference;
  - the two GPUs' hashes are identical frame by frame.
  `scripts/hybrid_bitexact.py verdict` judges this.
- **If it fails:** stop and decide R9 with the user, as at gate H2.
- **When.** The Intel pages run now in the Claude app's browser, beside the training. This is a
  correctness check, not a speed check. The reference (on CUDA) and the RTX pages (in Chrome)
  need the RTX, so they wait for a pause of the H5/H7 chain of about 30 to 40 minutes. The user
  decides when.

*Progress (2026-12-17, 21:26): the Intel pages are done.* All three models produced hashes for
all 4,992 frames in the Claude app's browser (Intel UHD, gen-12lp).
- **Not yet the verdict.** The reference comparison and the RTX pages are still to come.
- **Pilot unchanged since H2.** Its hashes equal gate H2's, which were checked against the
  reference, on all 4,992 frames. The browser code changed since H2, but the pilot's output did
  not.
- **Decoding unchanged.** The decoded frames under full v2 equal gate H2's decode.

**Result (2026-12-17, 22:33): the bit-exactness check PASSED** (`outputs/p20_hybrid_phase3/`,
`bitexact_verdict.txt`).

| Model | Frames | Intel UHD: decode / filter mismatches | RTX 5060: decode / filter mismatches | Frames where the GPUs differ |
|---|---|---|---|---|
| pilot (camera, above 720 lines) | 4,992 at 1080p | 0 / 0 | 0 / 0 | 0 |
| full v2 (screen and animation, above 720 lines) | 4,992 at 1080p | 0 / 0 | 0 / 0 | 0 |
| light v2 (720 lines or less) | 4,992 at 720p | 0 / 0 | 0 / 0 | 0 |

- **Setup.** The Intel GPU ran in the Claude app's browser (Chromium 156), the RTX in Chrome 159.
  The reference ran on CUDA during a pause of the H5/H7 chain.
- **The pause.** The chain was stopped right after the upscaler's 1.0 h save (21:42), restarted
  at 22:33, and resumed at step 73,115.
- **The upscaler up to the pause.** Before the pause, 56 calibrations after step 1,000 were all
  within the checks: the typical channel was at most 0.081%, the worst single channel 1.5%, and
  the loss moved between −0.4% and +0.1%. Held-out rose from +1.36 to +1.44 dB from 0.25 to
  1.0 h.
- **What this does not cover.**
  - The Iris Xe or Radeon machine (R7, R9) is still open.
  - The temporal filter and the upscalers are checked only if they pass H5 or H7.

**Gate H6, the live sender: code written, fixed before it runs (2026-12-17, phase 3).** The bars
are the gate table's and do not change.
- **What runs** (`src/nvc/hybrid/live.py`, `scripts/hybrid_live.py`):
  1. Frames come from a file at the frame rate and go to ffmpeg's NVENC encoder.
  2. The stream is split into access units, and the sender decodes it again (ffmpeg, software,
     one thread), so it sees exactly what a player will decode.
  3. For each frame it reads the QP from the slice headers and predicts a level with the
     filter's NVENC QP-to-level map. It runs the integer filter at that level and its two
     neighbours, and scores them and "off" against the source with the H1 rule.
  4. At every IDR frame and every level change it inserts the SEI message (amendment 1b's
     format: model version, level, CRC-32 of the decoded frame) before the frame's first slice.
  5. The access unit goes out.
  The stream may have no B-frames, so decode order equals display order.
- **The first real SEI messages.** Until now the side message was only counted, never written
  into a stream. Tests (`tests/test_hybrid_sei.py`, `test_hybrid_live.py`) show:
  - its bytes equal those gate H4 counted;
  - inserting it changes no decoded frame, and the player's access-unit rule still sees every
    frame;
  - the parser survives 3,000 malformed inputs;
  - end to end on the CPU (x264, a small picture, a random model), the stream a player
    receives has a correct CRC in every message, the levels a player tracks equal the sender's
    choices, and the rule recomputed offline on the player's decoded frames picks the same level
    on every frame.
- **A faster exact filter** (`src/nvc/hybrid/fastint.py`). The module proves that the player's
  split 16-bit arithmetic equals one 64-bit multiply, shift and add, plus a 32-bit wrap where an
  overflow is possible. Tests show it equals the reference on random models, on the three kept
  models, and on a layer where wrapping really happens.
  - **Found on the way:** in full v2 and light v2, the first convolution of two blocks has
    multipliers up to 2^13. A worst-case input there would wrap 32-bit arithmetic in the player
    and the reference alike, so they still agree; real frames stay in range (4,992 of 4,992
    bit-exact).
  - The pilot never needs the wrap.
- **Protocol:**
  - **Source.** The four 1080p camera development videos (`C:/pilot_scratch/dev`), played back
    to back in a loop at 30 frames/s, for 9,000 frames (5 minutes). A frame's "in" time is its
    capture slot.
  - **Encoder.** NVENC, the `nvenc_cbr` arm (preset p4, low-latency tune, high profile, no
    B-frames, an IDR frame every 30 frames, so every second), at 6,000 kbit/s CBR, with
    `-zerolatency 1 -delay 0`.
  - **Filter.** The pilot's integer filter (the camera filter, SEI version 6) with its NVENC map
    (`configs/hybrid_v2_map_pilot_nvenc_lowlatency.json`). A warm-up of three frames runs
    before the clock starts.
  - **Fixed load.** A second process on the RTX does fp16 matrix products for 50 ms of every
    100 ms.
    - It is measured alone first, for 30 s. It must read 40 to 60% mean GPU utilisation in
      nvidia-smi (`h6_load_alone.json`); that is what counts as "about half of the GPU".
    - It is then started before the sender and runs through the whole run. Its utilisation
      during the run is recorded too (`h6_load.json`).
  - **Quiet machine otherwise.** The H5/H7 chain is paused right after a 15-minute save, and
    nothing else runs.
- **Bars, as in the gate table:** "30 frames/s or more sustained; under 2 s from frame in to
  stream out". This is read as: all 9,000 frames are sent, and every frame is out within 2 s of
  its capture slot. A sender slower than 30 frames/s builds a backlog that passes 2 s within the
  5 minutes, so the 2 s bound on every frame also covers "sustained".
- **Valid only if:**
  - the player check of the sent stream passes: 9,000 decoded frames, every message's CRC
    equal to the decoded frame's, and the tracked levels equal to the sender's choices;
  - the load ran as above.
  An invalid run is repeated.
- **Reported, not gated:** a 60 s unpaced run with the same load (throughput), latency median,
  p99 and maximum, the rule's time per frame, the bitrate and the side-message bytes.
  `scripts/hybrid_live.py verdict` writes `h6_verdict.txt`.
- **If it fails:** stop and re-plan R8/R21 with the user, as the gate table says.
- **Not measured yet: speed.** The rule runs the integer filter at three levels on every 1080p
  frame, on a GPU half taken by the load, inside 33 ms. The RTX is training, so this is untested.
  If PyTorch is too slow, the same exact arithmetic is already fast in the player's WebGPU
  kernels (about 4 ms per level at 1080p on the RTX in the H3 rerun). Running them from Python
  would need a new package (`wgpu`), a download the user decides on. That would be an
  engine change, not a change to the bars.

**Smoke run (2026-12-17, 23:08): the PyTorch sender is far too slow, so the official H6 run was
not made.**
- **The pause.** The chain was paused right after the upscaler's 1.5 h save (+1.46 dB) and
  restarted at 23:09, resuming at step 108,565.
- **Smoke run.** A 5 s paced run on the RTX with no load (not the gate run) worked end to end:
  150 frames; the player check found 0 CRC mismatches and matching levels; NVENC delivered each
  access unit about 47 ms after capture; 6,270 kbit/s. But it sent only **5.2 frames/s**: the
  level rule took **157 ms per frame** (median; p99 284 ms), so latency grew to 24 s.
- **Profile** (the pilot at 1080p):

  | What | Time |
  |---|---|
  | the integer filter, 1 level | 71 ms |
  | the integer filter, 3 levels | 236 ms |
  | one convolution, 3 levels: copying the 3x3 neighbourhoods (34 ms) and an int8 matrix product | about 26 ms, 8 per frame |
  | one rescale step in the fast form | 4.4 ms |

  PyTorch has no fused integer convolution, so this path cannot reach the roughly 10 ms that
  three levels need on a half-loaded GPU.
- **Not a gate result.** The official run would certainly fail, so it was not made. The stop
  rule applies: the way to make the sender fast is decided with the user. The bars stay as
  written.

**Decision (the user, 2026-12-17): the sender runs the player's WebGPU kernels.** It uses
`wgpu` 0.33.0 (wgpu-native), installed in the project's environment. pip added only wgpu, cffi,
pycparser and rendercanvas; numpy and torch were unchanged. It is declared as the `sender`
extra in `pyproject.toml`.
- **The engine** (`src/nvc/hybrid/wgpu_filter.py`):
  - The shader generators are a line-for-line Python port of `web/hybrid/filter.js`.
  - `filter.js` now exports them (`shaderSources`, unused by the page), so a test runs the
    player's own code under Node and checks the WGSL is **byte-identical**. That holds for every
    layer shape of the three kept models and for the pack and compose shaders.
  - The host side follows the player's buffers, ping-pong and dispatch order.
  - The model is read from the player's own files (`web/hybrid/<model>/filter.json`, `.bin`).
  - For the rule, one submission packs the frame once and filters it at up to three levels.
    A small extra shader sums each candidate's and "off"'s squared error against the source,
    per plane, on the GPU, so only those sums come back.
- **Checks on the Intel GPU** (Vulkan), while the RTX trains:
  - pilot, full v2 and light v2 match the NumPy reference at five levels on random frames, and
    the pilot does at level 9 on a real 1080p frame;
  - the GPU's squared-error sums equal NumPy's exactly;
  - end to end with x264 and the pilot's own files and map, the stream a player receives is
    right on every frame, and the rule recomputed offline on the player's decoded frames makes
    the same choice every time.
  - 84 hybrid tests pass.
- **Unchanged.** The H6 protocol and bars as fixed above. `scripts/hybrid_live.py run` now uses
  this engine by default (`--engine wgpu`, the RTX adapter); the PyTorch engine stays as
  `--engine torch`.
- **Speed on the RTX** is not measured yet. From the H3 rerun (the same kernels: 260 frames/s
  at 1080p, one level per frame, with decoding and display), three levels should take about
  12 to 15 ms per frame. The official run needs another pause of the chain.

**Result (2026-12-18, 00:12–00:20): gate H6 PASSED** (`outputs/p20_hybrid_phase3/`,
`h6_verdict.txt`).
- **The pause.** The chain was paused right after the upscaler's 2.25 h save (+1.47 dB) and
  restarted at 00:21, resuming at step 161,760.
- **Smoke run first** (5 s, no load, not the gate run): the WebGPU rule took 9.5 ms per frame,
  against 157 ms with PyTorch, and the sender kept 29.6 frames/s.
- **The first official attempt (00:00) gave no result,** because of two bugs of mine:
  - **The load lapsed.** Its `nvidia-smi` sampling ran inside the busy loop, and a slow call
    stalled it. Alone it read 40.4% (inside the bar, but 8 to 37% for 11 of its 30 s), and
    during the run it dipped to 19 to 38% at times.
  - **The player check ran out of memory.** It held the whole decoded 5-minute stream (28 GB)
    in memory, and it ran after the timing had finished, so the timings were lost when I
    stopped the process.
  
  The fixes, made before the second attempt:
  - the load samples from its own thread;
  - the check decodes frame by frame;
  - the run writes its timings before the check.
  
  The first attempt's stream checked clean afterwards (9,000 frames, 0 CRC mismatches); its
  load file is kept as `h6_attempt1_load_alone.json`. As the plan says for a run without a
  result, the whole sequence was repeated.
- **The official run** (second attempt, all conditions as pre-registered):

  | | Result | Bar |
  |---|---|---|
  | frames sent | 9,000 of 9,000 (5 min at 1080p30) | all 9,000 |
  | time from capture slot to stream out | median 0.166 s, p99 0.183 s, **max 0.431 s** | every frame under 2 s |
  | throughput | 29.99 frames/s (lowest 10 s window 29.0) | 30 sustained (covered by the bar above) |
  | fixed load | 49.5% GPU use alone (every second between 47 and 51%); 65.1% during the run (lowest sample 43%) | 40 to 60% alone |
  | player check | 9,000 decoded frames, 1,332 SEI messages, 0 CRC mismatches, tracked levels equal the sender's | must pass |

- **Reported, not gated:**
  - **Time per frame.** The level rule took 15.6 ms median under the load (p99 25 ms,
    maximum 69 ms). NVENC delivered each access unit 40 ms after capture (median) and the
    sender's own decode 146 ms after capture.
  - **Unpaced, with the same load:** 58.6 frames/s.
  - **Bitrate:** 6,003 kbit/s. The SEI messages were 38,628 bytes in all, about 1 kbit/s.
  - **Levels chosen:** 0 to 5 on 79% of frames, "off" on 21%.
- **What this does not show:**
  - **Only this laptop.** The streamer's PC is assumed to be RTX 3060-class (R8); this is a
    laptop RTX 5060.
  - **A synthetic load.** It is fp16 matrix products, not a real game or screen capture (R21).
  - **The sender alone.** The source comes from a file, so capture costs nothing. The sender's
    own decode uses one CPU thread of a strong 16-thread CPU.
  - **Sender-side delay only.** The delay is measured at the sender, without the network or the
    player's 100 ms display delay.
  - **Not tested:** 1080p60 and the light filter at 720p (the gate asks for 1080p30), and the
    full v2 filter for screen content (it has the pilot's shape and cost).

**The web player (2026-12-18, phase 3; R12, R18, R20, R22): built and checked frame by frame.**
- **What it is.** `web/hybrid/player.html` and `player.js`, using `filter.js` and a new
  `sei.js` (the side message, CRC-32, level tracking).
  - It decodes the stream with WebCodecs and keeps the faster decoder (decision 2b).
  - It reads each access unit's side message. A frame without one keeps the last level.
  - Models are looked up by the message's 4-bit version in `web/hybrid/models.json` (R22):
    6 = the pilot, 1 = full v2, 2 = light v2, each with its sha256.
  - In play mode, frames are shown at the stream's rate with the 100 ms display delay. Verify
    mode hashes every shown frame instead.
- **The rule for what is shown, the same in the player and in the checker:**
  - "Trusted" is set at every message: the decoded frame's CRC-32 must equal the message's, and
    the version must be one the player has. It holds until the next message (R12: a frame whose
    decode differs from the sender's is not filtered, nor are the frames after it).
  - Trusted with a level 0 to 14: the filter. Anything else, the decoded frame itself:
    `filter.js` gained an exact "off" path (the corrections are cleared and only the compose
    pass runs).
  - Frames are matched to their access units by timestamp.
- **Checks:**
  - **Node** (`tests/test_hybrid_player_js.py`): the JS parser agrees with the sender's on over
    600 messages, including foreign SEI messages and emulation prevention. CRC-32 equals zlib's
    for I420 and NV12 layouts with padded strides. Level tracking on a real x264 stream with
    inserted messages matches. **R20:** 200,000 fuzzed inputs (random, truncated, mutated)
    through the parser and both access-unit splitters raise nothing. 88 hybrid tests pass.
  - **Every shown frame** (`scripts/hybrid_player_check.py`, Intel GPU). The reference is
    independent of the player's code: ffmpeg decoding, the sender's message code, the same rule,
    and the exact integer filter on the CPU. For every frame it compares the decoded frame,
    filter-or-plain, the shown frame's SHA-256, the version, the level and the CRC verdict:

    | Stream | Frames | Filtered / plain | Every frame equal |
    |---|---|---|---|
    | the first 90 frames of the H6 sender stream (pilot, NVENC, 1080p) | 90 | 15 / 75 | yes |
    | the same, damaged: frame 4's CRC flipped, frame 61's message names version 9 | 90 | 10 / 80 (frames 4 and 5 plain, filtering back at frame 6; frames 61 to 63 plain) | yes |
    | light v2 at 720p, a new sender run (x264, Intel GPU) | 90 | 90 / 0 | yes |

  - **Play mode:** 10 s of the light stream at 720p30 on the Intel GPU, with no frames late
    (0 of 290). The first try had every frame late: the shaders compiled inside the timed loop.
    The player now loads the stream's models and shows 10 frames before the clock starts, as the
    H3 bench does.
- **Not done yet:**
  - **Containers.** The player reads raw H.264 (Annex B) with the frame rate given on the page.
    Timestamps from MP4 or MPEG-TS and the audio sync check (R19) are still to come, and with
    them the demuxer's fuzzing (R20).
  - **Live input.** The player loads a whole file. Receiving a live stream over the network is
    not built yet.
  - **Not tested:** the player on the RTX, the plain fallback without WebGPU (coded, not tested),
    and an Iris Xe or Radeon PC.
  - The temporal filter and the upscalers join `models.json` only if they pass H5 or H7.

**Containers and sound (2026-12-18, phase 3; R19, R20): MPEG-TS with AAC audio, checked.**
- **Why MPEG-TS first.** It is what live streaming sends (HLS segments). It carries H.264 as
  plain NAL units, so the side messages pass through unchanged. Fragmented MP4 can follow the
  same pattern.
- **Sender** (`scripts/hybrid_live.py mux`): wraps a sent stream into MPEG-TS. The video is
  copied as it is, timestamps are generated at the frame rate, and the audio (an audio file, or
  1 kHz test beeps) is encoded as AAC.
  - ffmpeg keeps every slice and every side message byte for byte; it only adds an access-unit
    delimiter. The command checks this on each mux.
  - `-shortest` with raw H.264 input gave an empty audio track (the video packets have no
    timestamps); the audio now gets the video's length instead.
  - Muxing frame by frame inside the live sender, and sending over the network, come with the
    live-input work.
- **Demuxer** (`web/hybrid/ts.js`): reads the PAT and PMT, the first H.264 and AAC streams, PES
  timestamps (90 kHz), and splits ADTS audio into raw AAC frames.
  - **Against ffmpeg** (`tests/test_hybrid_ts_js.py`): the video equals ffmpeg's own extraction
    NAL for NAL, the PTS equal ffprobe's, every side message survives, and the audio frames match
    ffprobe's within 1 tick.
  - **R20:** 3,000 mutated, truncated and junk streams, and it never threw.
- **Player:**
  - **Container timestamps.** It reads MPEG-TS or raw H.264, and times every frame by its PTS.
  - **A fixed display time.** A frame arrives at its PTS slot and is shown exactly 100 ms
    later. Filtered frames wait in a ring of four GPU buffers until then, so the next frame's
    filtering cannot overwrite them (`filter.js`'s drawer now takes the buffer to draw).
  - **Sound at the same instant.** The audio is decoded with WebCodecs and scheduled on the
    audio clock for each PTS slot plus the same 100 ms. The audio clock's output timestamps
    convert between the two clocks, so the filter's delay moves sound and picture together.
- **Checks** (Intel GPU, Claude app browser):
  - **Every shown frame, from MPEG-TS** (the same independent checker, which now takes TS):
    the damaged pilot stream (10 filtered, 80 plain) and light v2 at 720p (90 filtered) are
    exact on all 90 frames each. The raw H.264 path is still exact.
  - **Playing with sound:** 20 s of the light stream in MPEG-TS at 720p30. No frame was late
    (0 of 590), and all 930 audio buffers were scheduled in time.
  - **Each frame's draw against the moment its audio is heard:** median +0.5 ms, between
    −0.9 and +2.5 ms, 95% within 1.5 ms.
  - **One fix on the way.** The first run scheduled all the audio at once, right after the clock
    started. That blocked the page: 34 frames were late, up to 321 ms. The audio is now scheduled
    about one second ahead, a little at a time.
  - 90 hybrid tests pass.
- **What this does not show:**
  - **The screen step.** The page cannot see how long the canvas takes to reach the screen
    (the next display refresh, typically one or two frames, 16 to 33 ms). So true lip sync is
    estimated as the picture up to about 33 ms after the sound. Common broadcast tolerances (EBU
    R37: sound up to 40 ms before the picture or 60 ms after it; corrected 2026-12-23, this line
    had the two the wrong way round) allow that, but it was not measured with a
    camera and a microphone.
  - **One machine.** The audio output was this laptop's (32 ms output latency).
  - **Still to come:** MP4, live network input, and long runs.

**Live input (2026-12-18, phase 3; R8, R19): sender to player while it is sent, measured end to
end.**
- **Transport.** MPEG-TS over plain HTTP, streamed as it is produced. HLS segments would add
  seconds, and WebRTC cannot easily carry the side messages.
- **Sender** (`scripts/hybrid_live.py run --live URL`): each finished access unit, side message
  included, goes to an ffmpeg MPEG-TS muxer as it comes. The video is copied, frame i gets
  PTS = i × 3,000, and there is no mux delay. The muxer's output is pushed to the relay as it
  is produced (a chunked POST). `--encoder-args` passes encoder options: for live x264, lookahead
  and frame threading are off, as live encoders do.
- **Relay** (`web/hybrid/serve.py`, POST and GET `/live/<name>`): holds the stream in memory. A
  viewer gets the latest PAT and PMT, everything from the last video keyframe (the muxer's
  random-access flag on the video PID, read from the PMT), then the stream as it arrives.
  `tests/test_hybrid_live_relay.py`: a viewer who joins before any data gets the whole stream; a
  viewer who joins halfway gets the tables, a keyframe, and then exactly the original from that
  IDR on.
- **Player** (`player.html?live=/live/<name>.ts&buffer=300`):
  - It reads the response as it arrives. `ts.js` is now incremental; fed in chunks of every size
    from 1 byte to 64 KB, it gives exactly the frames of the whole file.
  - It plays on a clock: a frame is shown at (arrival of the live-edge frame) + (PTS − that
    frame's PTS) + the buffer.
  - The live edge is the newest frame of the join burst. Older frames, from the keyframe on, are
    decoded (later frames need them) and checked, but not shown.
  - Every model is run once on a tiny frame before connecting, so all shaders are compiled
    first.
  - It records each frame's arrival, ready, due and drawn wall-clock times.
  - `scripts/hybrid_live_check.py` joins these with the sender's capture times. Both run on one
    machine, so they share its clock.
- **Test, 60 s:**
  - **Sender:** x264 at 640×360 and 30 frames/s, the light filter's rule on the Intel GPU.
  - **Player:** the Claude app browser on the same Intel GPU, joining a few seconds in, with a
    300 ms buffer. The RTX is training, so the 1080p30 version with NVENC waits for a pause.
- **Three runs, two fixes of mine:**
  - **Slow start.** The first run's first frame took 3.1 s and playback stayed about 1 s behind
    live. Each of the 13 ring buffers had compiled its own copy of the draw shader (now
    compiled once per model and format). The clock was anchored to the stale keyframe (now to
    the live edge).
  - **Lazy compilation.** The second run's first frame took 6.4 s: the browser compiles a
    pipeline on its first use. Fixed by the warm-up before connecting, which takes 4 s and adds
    nothing to the delay.
  - **The third run:**

  | | Result |
  |---|---|
  | end-to-end delay (capture to displayed) | **median 0.53 s**, p95 0.53 s, max 0.74 s; **all 1,292 frames under 2 s** |
  | of which: sender (capture to sent) | median 0.16 s (max 0.65 s) |
  | of which: relay and network (local) | median 0.07 s |
  | of which: player (arrival to drawn) | median 0.31 s (the 300 ms buffer) |
  | join | at a keyframe 28 frames before the live edge: those 28 decoded and checked, not shown |
  | frames | 1,292 shown, none missing, 0 CRC mismatches, 1,280 filtered |
  | late | 27 (2.1%), in one burst, when the sender stalled for 0.65 s (sender and player share the Intel GPU) |

- **What this does not show:**
  - **No real network.** Sender, relay and player are on one machine, so there is no loss and
    almost no jitter. Over a real network the buffer has to cover its jitter, and TCP
    retransmissions can stall the stream.
  - **Small and slow.** 360p with x264 and the Intel GPU, not 1080p30 with NVENC.
  - **Video only.** Sound live is not wired yet; sound was checked with files.
  - **A test relay.** The relay is a small Python server: no TLS, no scaling to many viewers.
    The player's hardware-or-software decoder probe is not used live yet.

**Live input at 1080p30 on the RTX (2026-12-18, 01:30–01:32).** The chain was paused right
after the upscaler's 3.25 h save (+1.49 dB) and resumed at 01:32 at step 230,687.
- **Sender, 60 s:** the four 1080p camera videos, NVENC (the `nvenc_cbr` arm, 6,000 kbit/s), the
  pilot's WebGPU level rule, streamed live to the relay. 1,800 frames at 29.9 frames/s, the rule
  10.6 ms per frame (median), and its own player check clean.
- **Player:** Chrome 159 on the RTX, joining 8 s in with a 300 ms buffer. Its warm-up took
  0.14 s. It joined at a keyframe 10 frames before the live edge.

| | Result |
|---|---|
| end-to-end delay (capture to displayed) | **median 0.524 s**, p95 0.525 s, max 0.536 s; all 1,490 frames under 2 s |
| of which: sender | median 0.129 s (max 0.179 s) |
| of which: relay and network (local) | median 0.068 s |
| of which: player | median 0.326 s (the 300 ms buffer) |
| frames | 1,490 shown (1,184 filtered, 316 at "off"), **0 late**, none missing, 0 CRC mismatches |

- **What this does not show:** it is still one machine (no real network), video only, and
  without the H6 fixed load. Sender and player shared the RTX.

**Result (2026-12-19, 15:09): gate H7 FAILED** (`outputs/p19_hybrid_phase2/h7_verdict.*`, per
video in `h7/`).
- **The upscaler:** trained the full 12 h, ending 2026-12-18 at 21:02 with a best held-out
  integer gain of +1.5420 dB. Its scales froze at 6 h after 236 calibrations, none failing.
- **The map step** then failed three times and the chain stopped. Fixed in `0e85ee3`: cuBLAS
  (CUDA 13, RTX 5060) refuses an int8 product whose row count is not a multiple of 32, so
  `_conv_i8` now pads the rows; its results are unchanged. The chain was stopped by the user
  from 03:55 to 12:41 on Dec 19 and resumed each step where it stopped.

| Bar | Result | |
|---|---|---|
| 1. worth adding (vs A1: at least 2 points better than full v2 alone, no video worse) | mode −9.68%, full v2 alone −4.14% (5.55 points better), but FlowerKids is worse (−2.38% against −2.69%) | **FAIL** |
| 2. better than plain switching (vs A2: mean ≤ −5%, no video above 0%) | mean −4.46%, worst −2.66% | **FAIL** (mean) |
| 3. no harm elsewhere | screen: mode −11.43%, alone −1.69%; animation: mode −19.20%, alone −6.25% | PASS |
| reported: camera on NVENC | mode −3.07%, alone −2.94% (vs A1); −3.07% vs A2 | |

- **Camera, per video:**

  | | mode | full v2 alone | mode vs plain switching |
  |---|---|---|---|
  | CityAlley | −2.66% | −2.66% | −2.66% |
  | FlowerKids | −2.38% | −2.69% | −3.76% |
  | RaceNight | −4.87% | −4.87% | −4.87% |
  | SunBath | −28.82% | −6.33% | −6.55% |

- **What it means:** the camera gain comes from one video, SunBath. On the other three the sender
  almost never picks the lower size, so the mode equals the filter alone, and on FlowerKids it
  is slightly worse. On screen and animation the mode helps a lot. As written, **the mode does
  not ship**, and the light upscaler is not trained. The chain went on to temporal training for
  H5 at 15:09.

**The temporal run collapsed, and the chain was stopped (2026-12-19, 17:15).** The temporal
filter for H5 started training at 15:09, with the same calibration schedule as the upscaler's
third run.

| held-out check | 0.25 h | 0.50 h | 0.75 h | 1.00 h | 1.25 h | 1.50 h | 1.75 h |
|---|---|---|---|---|---|---|---|
| integer gain | **+0.178 dB** (best) | +0.156 | +0.169 | +0.172 | +0.096 | +0.0003 | **+0.0000** |
| full v2 at the same time (2026-12-10) | – | +0.164 | +0.212 | +0.204 | +0.215 | +0.216 | +0.232 |

- **The calibrations were clean.** All 78 calibrations moved the loss by at most +1.8%, and from
  step 1,000 on no typical channel was clipped above 1%.
- **The training loss rose about 8%**, from 4.0e-4 at 0.7 h to 4.33e-4 at 1.56 h. So the network
  itself seems to have lost what it learned, not just its integer copy.
- **Its output is now its input** on every held-out crop. Before the collapse it was already
  behind full v2 at the same time.
- **Stopped under the stop-and-re-plan rule.** I stopped the chain at 17:15, right after a save.
- **What is kept:**
  - `C:/hybrid_scratch/v2_temporal/resume.pt` (1.75 h, dead);
  - `int_best.pt` (0.25 h, +0.178 dB), the checkpoint the run would ship as it stands.
- **H5 waits for the user's re-plan.**

**Why the temporal run collapsed, and the fix (2026-12-19, 17:30–20:30; the user chose "diagnose
it first").**

- **The output layer lost its input.** The tail sees the last point of the residual stream
  through a ReLU. At 1.75 h all 48 of that point's channels were negative on every value of the
  fixed crops: 18 of 48 were already dead in the 0.25 h checkpoint. With no input, the tail adds
  only its bias, so the output is the decoded frame. The float network is dead too (its loss on
  fixed crops is the identity's, -0.08%), and Adam's second moments are about 1e-10 on every
  weight, i.e. no gradient reaches them.
- **Why it ran away: one scale per stream channel, set by values that never matter.** The
  residual stream has one scale per channel, shared by its four points and measured by |value|.
  The last point's negative values never reach the output (the integer network clamps to -128
  and the ReLU zeroes them), and nothing pushes them back up, so a dead channel there drifts
  negative without limit. Its |value| then set its channel's scale for the whole stream:
  - at 0.25 h the scale was 3x what the first three points need (127 x scale: 3.6 against
    0.7-1.0);
  - at 1.75 h it was about 900x (last point down to -940, scale median 25), so the earlier
    points' useful values were rounded away. The network grew its weights to survive the
    rounding (head x3.5, film x5), which grew the scale again.
- **Spatial v2 carries the same handicap, milder.** Its stream scale is about 3x too coarse
  (127 x scale 7.0 against 2.2-2.5 needed, set by the last point's negative values, 7.4), and 7
  of its 48 last-point channels are dead (light v2: 3 of 32; the discarded first full run: 35 of
  48 at step 31,382). It did not run away, maybe because the older schedule recalibrated
  rarely after the first 4%. It cannot be fixed after the fact: measured again (no retraining),
  its held-out gain falls from +0.3155 dB to -5.2 dB (old rule) or -5.8 dB (new), because it
  trained against its frozen scales. Light v2 moves +0.254 -> +0.260 dB (new rule), too little
  to re-ship.
- **The fix (training only; the integer format, the runtimes and every exported table are
  unchanged):** `calibrate_int` measures the last stream point by its positive part. Clipping
  that point's negative values at -128 changes no output. A new test reproduces the old scale
  (7.87 for a channel pushed to -1,000) and checks the integer network still follows fake
  quantisation; 96 hybrid tests pass. The trainer now logs, at every held-out check, how many
  last-point channels are dead and the stream scale. Its run label changed too, so the dead
  run cannot be resumed under the new rule.
- **Test: the same recipe with the fix, from scratch, 0.75 h** (`C:/hybrid_scratch/
  v2_temporal_fixtest`, 19:03-20:01, stopped after its 0.75 h save, so it can be continued as
  the rerun):

| held-out check | 0.25 h | 0.50 h | 0.75 h |
|---|---|---|---|
| temporal, fixed | **+0.187 dB** (9 of 48 dead) | **+0.230** (6 dead) | **+0.257** (7 dead) |
| temporal, first run | +0.178 (18 dead) | +0.156 | +0.169 |
| full v2 at the same time (2026-12-10) | – | +0.164 | +0.212 |

  The stream scale stayed at 127 x 0.0070-0.0079, the size the first three points need. The
  dead count stopped growing (channels came back), and the training loss at 0.76 h is 3.94e-4,
  against about 4.05e-4 in the first run. The first run collapsed between 1.0 and 1.75 h, so the
  rerun needs watching past 2 h.
- **Fairness question for the user:** H5 asks for "the same budget, same data, same GPU hours".
  The fixed temporal run has a recipe fix that shipped spatial v2 did not have. So a temporal
  win against shipped v2 could partly come from the fix rather than from the previous frame.

**User's decision (2026-12-19, about 20:10): "both from the start".** Gate H5 compares the
temporal filter with spatial v2 trained again under the same recipe, the fix included. The bars
are unchanged:
- at least 1.5 points better on the x264 low-delay camera mean;
- no development set worse, on every trained base and every content type;
- gate H3 still met.

- **The new spatial run, `full_fix`.** Same network, data, seed and 12 GPU hours as full v2; only
  the calibration schedule and the fix differ (both are the temporal run's).
  - It does not replace shipped full v2. If it beats it, whether it should is a later decision:
    replacing it would need maps, H4-type scores, bit-exactness and H3 again.
  - The verdict reports shipped full v2 beside both, and what the fix alone is worth to the
    spatial filter.
- **The temporal run** continues from the 0.75 h test (its folder becomes
  `C:/hybrid_scratch/v2_temporal`). The dead first run is kept as `v2_temporal_run1_discarded`.
- **Order**, one heavy job at a time, in `outputs/p19_hybrid_phase2/run_h5.sh`:
  1. temporal training (11.25 h left);
  2. full_fix training (12 h);
  3. maps and scores for temporal (four trained bases: camera, screen, animation; the 15-level
     search on camera x264 low-delay);
  4. the same for full_fix;
  5. `verdict-h5`.
- **Watcher** (`C:/hybrid_scratch/watch_h5.sh`): stops the chain right after a save if half or
  more of the last-point channels are dead, or if, from 1.0 h on, a held-out gain falls below
  60% of the run's best. It also stops on the usual calibration, Traceback and STOPPED checks.
  Replayed on the first temporal run's log, it stops at the 1.25 h check.
- **ETA:**
  - temporal trained about 08:30 Dec 20;
  - full_fix trained about 22:00 Dec 20;
  - scores about 28 h after that;
  - H5 verdict around Dec 22, 02:00.

## The pilot has the same calibration flaw; the new order (2026-12-21)

**Where H5 stood when the user stopped the chain (03:59 Dec 21).** Temporal training was done
(best held-out integer gain +0.3496 dB). full_fix was saved at 9.75 of 12 h, at +0.3608 dB. On
the held-out camera crops the two were level: at 9.25, 9.50 and 9.75 h, full_fix scored +0.348,
+0.343 and +0.347 dB and temporal +0.337, +0.346 and +0.346. So H5's main bar (1.5 points
better) looked unlikely to be met. The plan already says what then happens: the spatial model
ships and the temporal result is reported.

**Finding (no training).** The pilot, which ships for camera above 720 lines, was made integer
at gate H2 with the float calibration (`calibrate`). That calibration pooled the last stream
point by |value| into the shared stream scale. The pilot has no fully dead channel there (0 of
48), but that point's negative tail is about 3x its positive part (q99.99 median 2.36 against
0.72, worst channel 16.1). The tail's ReLU zeroes those values, so they cost precision at every
other point and buy nothing. Integer gain on gate H2's held-out crops before any fine-tuning:

| Quantile | as at gate H2 | last point by its positive part |
|---|---|---|
| 0.999 | +0.1995 dB | +0.3554 dB |
| 0.9999 (H2's choice) | +0.2497 dB | +0.3605 dB |
| 0.99999 | -0.0240 dB | +0.3221 dB |

The float pilot scores +0.4712 dB on these crops, and the shipped integer pilot (after H2's
1.5 h fine-tune) +0.3921 dB. This looks like the main cause of H2's integer loss of about 2
points on camera, which more training and learned scales did not fix.

**User's decision (2026-12-21, about 04:45): the new order.** Bars of every gate are unchanged.
1. **The pilot fine-tuned again with the fix (`pilot_fix`).** Gate H2's recipe exactly (its
   calibration file and quantile 0.9999, 1.5 h, lr 5e-5, the same crops) with
   `train-int --last-positive`. Then its own x264 low-delay map and its camera score.
   - Fixed before the result: worth taking further if its x264 low-delay camera mean is at
     least 0.5 points better than the shipped pilot's in the same scorer (-6.07%); per video
     reported. "Further" means the other camera bases, bit-exactness on both GPUs, H3, and the
     user's decision. It does not replace the pilot before that.
   - A 126-step smoke run of this recipe already scored +0.4051 dB held-out (step 0: +0.3697).
2. **full_fix** finishes its 12 h and gets every score H5 compares (four trained bases; camera,
   screen, animation; the 15-level search on camera x264 low-delay). These scores also decide,
   later, whether full_fix replaces shipped full v2.
3. **Gate H5, main bar first.** Temporal gets its x264 low-delay map and camera score
   (`h5-main`). H5 needs every bar. If this one is missed, H5 has failed and the temporal
   filter's other scores (about 11 GPU hours) are skipped, because they cannot change the
   result. If it is met, every other bar is scored and `verdict-h5` decides as before.
- **Chain:** `outputs/p19_hybrid_phase2/run_h5b.sh`, one heavy job at a time. Every step resumes
  after a stop, except the pilot fine-tune, which has no resume and starts again (1.5 h at most
  lost).
- **Watcher:** `C:/hybrid_scratch/watch_h5.sh`, same rules, now reading only log lines written
  after it starts (it watches full_fix's training).
- **Started 12:40 Dec 21** (chain PID 30704, watcher PID 38244). **ETA:**
  - pilot_fix result about 16:30 Dec 21;
  - full_fix trained about 19:10 Dec 21;
  - full_fix scored about 09:10 Dec 22;
  - H5 main bar about 12:10 Dec 22 (if met, about 11 GPU hours more).

**Results so far (18:30 Dec 21).**
- **pilot_fix** (fine-tune done 14:10): best held-out integer gain **+0.4183 dB** (gate H2
  +0.3921, float +0.4712; learned scales had reached +0.4270). Exact on 3 real frames (0 samples
  differ). Camera, x264 low-delay, same scorer (`pilot_fix_camera.txt`):

  | Video | shipped pilot | pilot_fix | better by |
  |---|---|---|---|
  | CityAlley | -4.72% | -5.20% | 0.48 |
  | FlowerKids | -4.50% | -5.40% | 0.89 |
  | RaceNight | -6.08% | -6.98% | 0.90 |
  | SunBath | -8.97% | -9.48% | 0.51 |
  | **mean** | **-6.07%** | **-6.76%** | **0.70** |

  0.70 points is above the 0.5 fixed before the result, so pilot_fix is **worth taking
  further** (the other camera bases, bit-exactness on both GPUs, H3, then the user's decision).
  Every video gains. It still misses gate H4's camera bar (-8.0%), and H4 stays failed: bars do
  not move. The gap to the float pilot (-8.03% at gate H1) shrinks from about 2.0 to 1.3 points.
  The follow-up checks are not in `run_h5b.sh`; `hybrid_bitexact.py` and `hybrid_h3.py` do not
  know pilot_fix yet.
- **full_fix** trained 18:28 Dec 21: best held-out integer gain **+0.3661 dB** at 12.00 h
  (camera +0.3531, screen +0.6761, animation +0.2059; 860,189 steps; last point 4/48 channels
  dead). Shipped full v2: +0.3155. Temporal: +0.3496. The watcher ended with DONE.
- **Revised ETA:** full_fix scored about 08:30 Dec 22; H5 main bar about 11:30 Dec 22.

**pilot_fix's follow-up, queued (user's decision 2026-12-21, about 18:45: "Yes, queue them").**
- `outputs/p19_hybrid_phase2/run_pilotfix.sh` (started 18:59 Dec 21, PID 41100) waits for the H5
  chain (PID 30704). It starts only if that chain logs "H5 CHAIN DONE"; after a stop or a
  failure there it logs that it did not start, and is relaunched with the H5 chain.
- Then, one heavy job at a time: pilot_fix's own maps and camera scores on x264 default, x264
  veryfast low-delay and NVENC low-latency, and `scripts/hybrid_pilot_fix.py camera` (four bases
  next to the shipped pilot; `pilot_fix_bases.txt`). Reported for the user's decision with gate
  H4's camera bars beside it; no new bar.
- After that, from the Claude session (a visible browser is needed; a detached job has none):
  - bit-exactness, same bar as the kept filters (0 of 4,992 frames differ on either GPU, the GPUs
    identical): `hybrid_bitexact.py rtx --model pilot_fix`, the Intel page in the Claude app's
    browser, `reference --gpu rtx/intel --model pilot_fix`, `verdict --model pilot_fix`
    (`bitexact_verdict_pilot_fix.*`; the kept filters' verdict is untouched);
  - H3's protocol at 1080p60 on the RTX, reported next to the shipped pilot and never gated, as
    the pilot's own run was: `hybrid_h3.py rtx --name h3r_1080p_rtx_pilot_fix --name
    h3r_1080p_rtx_pilot_fix_unpaced`, then `candidate` (`h3_pilot_fix.*`). H3's gate uses light
    v2 on the Intel and full v2 on the RTX, so its verdict does not change.
- pilot_fix is exported for the browser (`web/hybrid/model_pilot_fix`, sha256 8ca58b8d...). It is
  not in the player's `models.json`; that, and replacing the pilot, is the user's decision after
  these checks.
- **ETA:** if H5's main bar is missed: bases about 17:30 Dec 22, browser checks about 18:30 Dec 22.
  If it is met: about 11 hours later.
- **Stopped by the user 03:11 Dec 22, restarted 11:41 Dec 22** (H5 chain PID 38884, follow-up
  PID 27160). full_fix's four maps and its x264 low-delay camera score were done; that score's
  15-level search took 3 h 08 min, not the 40 min of a normal score, and H5's main bar needs the
  same search. **ETA now:** full_fix scored about 19:00 Dec 22; H5 main bar about 23:30 Dec 22;
  if it is missed, pilot_fix's other bases about 05:40 Dec 23, then about 1 hour of browser checks.

**full_fix scored (17:16 Dec 22).** Same scorer as gate H4, own map per base, sender rule, real SEI
bytes (`full_fix_scores.txt`, `scripts/hybrid_full_fix.py`). Mean BD-rate against each base:

| Set | Base | shipped full v2 | full_fix | better by | shipped pilot |
|---|---|---|---|---|---|
| camera | x264 low-delay | -4.14% | -5.74% | 1.61 | -6.07% |
| camera | x264 default | -3.38% | -5.05% | 1.67 | -5.32% |
| camera | x264 veryfast low-delay | -3.88% | -5.62% | 1.74 | -5.14% |
| camera | NVENC low-latency | -2.94% | -4.47% | 1.52 | -4.65% |
| screen | x264 low-delay | -1.55% | -2.10% | 0.55 | |
| screen | x264 default | -1.40% | -1.47% | 0.07 | |
| screen | x264 veryfast low-delay | -1.80% | -2.38% | 0.58 | |
| screen | NVENC low-latency | -1.56% | -2.43% | 0.87 | |
| animation | x264 low-delay | -6.08% | -9.84% | 3.76 | |
| animation | x264 default | -6.60% | -10.61% | 4.01 | |
| animation | x264 veryfast low-delay | -6.33% | -9.78% | 3.45 | |
| animation | NVENC low-latency | -3.86% | -6.44% | 2.58 | |

- Better than shipped full v2 on all 12 settings. 3 of 40 base-video pairs are worse, all screen:
  spreadsheet on x264 low-delay (-3.25% to -3.03%) and veryfast (-3.50% to -3.43%), and typing on
  x264 default (-0.47% to **+0.55%**). That typing clip now costs bits against plain x264 default;
  shipped full v2 had no clip above 0% there.
- Gate H4's bars, for reference only (H4 stays failed): met on 6 of 12 settings (camera on x264
  default and veryfast, all four animation), against 4 of 12 for shipped full v2. Every screen
  bar (-3%) is still missed, and camera x264 low-delay (-8%) too.
- On camera the shipped pilot is still ahead on three of the four bases (by 0.19 to 0.33 points);
  pilot_fix is further ahead on x264 low-delay (-6.76%), its other bases are not scored yet.
- **What H5 now needs:** temporal at about -7.2% or better on x264 low-delay camera (full_fix's
  -5.74% less 1.5 points).
- full_fix does not replace shipped full v2 by itself. For screen and animation that would still
  need its QSV and VMAF NEG scores (two maps, four scores, about 5 GPU hours), bit-exactness on
  both GPUs and H3 on the RTX (H3's gate used shipped full v2). Queued at 18:35 (below).
- **ETA now:** H5 main bar about 22:00 Dec 22; if it is missed, pilot_fix's other bases about
  04:00 Dec 23, then about 1 hour of browser checks.

**full_fix's remaining checks, queued (user's decision 2026-12-22, about 18:30: "Yes, queue them").**
- `outputs/p19_hybrid_phase2/run_fullfix.sh` (started 18:35 Dec 22, PID 15132) waits for pilot_fix's
  follow-up (PID 27160). It starts only if that logs "PILOT FIX BASES DONE"; after a stop or a
  failure it logs that it did not start, and is relaunched with the other two chains.
- Then, one heavy job at a time: full_fix's own maps on QSV low-delay and x264 default with its
  visual tuning, its QSV scores (camera, screen, animation), its camera score with VMAF NEG, and
  `scripts/hybrid_full_fix.py checks` (`full_fix_checks.txt`, next to shipped full v2). Gate H4's
  bars beside them for reference; no new bar.
- The browser checks of both candidates then run together from the Claude session, because the GPU
  is busy until this chain ends. For full_fix, as for pilot_fix:
  - bit-exactness, same bar (0 of 4,992 frames differ on either GPU, the GPUs identical), with
    `--model full_fix` (`bitexact_verdict_full_fix.*`);
  - H3's protocol at 1080p60 on the RTX, reported next to shipped full v2 and not gated:
    `hybrid_h3.py rtx --name h3r_1080p_rtx_full_fix --name h3r_1080p_rtx_full_fix_unpaced`, then
    `candidate --model full_fix` (`h3_full_fix.*`).
- full_fix is exported for the browser (`web/hybrid/model_full_fix`, sha256 f042d3b0..., the same
  shape as shipped full v2). It is not in the player's `models.json`; that, and replacing full v2
  for screen and animation, is the user's decision after these checks.
- pilot_fix has no QSV score queued: its follow-up covers the four trained bases only.
- **ETA**, if H5's main bar is missed: H5 about 22:00 Dec 22, pilot_fix's bases about 04:00 Dec 23,
  full_fix's checks about 09:00 Dec 23, both candidates' browser checks about 11:00 Dec 23. If it
  is met, everything after H5's main bar moves about 11 hours later.

**GATE H5: FAILED on its main bar (21:54 Dec 22).** Bars unchanged; baseline full_fix, as decided on
2026-12-19 (`h5_verdict.txt`). Camera, x264 low-delay, own maps, sender rule, real SEI bytes:

| Video | shipped full v2 | full_fix | temporal | temporal better by |
|---|---|---|---|---|
| CityAlley | -2.66% | -4.13% | -4.71% | 0.58 |
| FlowerKids | -2.69% | -4.25% | -4.06% | -0.19 |
| RaceNight | -4.87% | -6.60% | -6.44% | -0.16 |
| SunBath | -6.33% | -8.00% | -8.50% | 0.50 |
| **mean** | -4.14% | **-5.74%** | **-5.93%** | **0.18 (bar 1.5)** |

- H5 needs every bar, so its other bars were not scored (decision of 2026-12-21).
- Checks on the result: both models were scored on the same base streams (equal bytes at all 52
  points). A separate BD-rate calculation (cubic fit over the full shared range) gives -5.93%
  against -5.75%. The 15-level search does not change it: -6.10% against -5.92%.
- Where the previous frame helped: SunBath at low bitrates (+0.13 to +0.17 dB at the three lowest).
  On FlowerKids and RaceNight it is level or slightly worse at most bitrates.
- **Consequence, as the gate says:** the spatial model ships and the temporal result is reported.
  The temporal filter gets no browser checks and does not join `models.json`. It is also behind the
  shipped pilot (-6.07%) and pilot_fix (-6.76%) on this set.
- pilot_fix's follow-up started by itself at 21:55. **ETA:** its other bases about 04:00 Dec 23,
  full_fix's checks about 09:00 Dec 23, both candidates' browser checks about 11:00 Dec 23.
- **Stopped by the user 03:03 Dec 23.** pilot_fix is scored on two more camera bases: x264 default
  -5.97% (shipped pilot -5.32%, 0.65 better) and x264 veryfast low-delay -5.71% (-5.14%, 0.57
  better); every video gains on both. The NVENC low-latency map was running and starts over (a map
  saves only at its end). full_fix's checks had not started. **Left:** about 2 hours for NVENC,
  about 5 hours for full_fix's checks, then up to 2 hours of browser checks for both candidates.

**pilot_fix on all four trained camera bases (13:06 Dec 23; restarted by the user 11:05).** Own map
per base, sender rule, real SEI bytes (`pilot_fix_bases.txt`). Mean BD-rate against each base:

| Base | shipped pilot | pilot_fix | better by | full_fix | H4 bar (reference) |
|---|---|---|---|---|---|
| x264 low-delay | -6.07% | **-6.76%** | 0.70 | -5.74% | -8%, missed |
| x264 default | -5.32% | **-5.97%** | 0.65 | -5.05% | -5%, met |
| x264 veryfast low-delay | -5.14% | **-5.71%** | 0.57 | -5.62% | -5%, met |
| NVENC low-latency | -4.65% | **-5.30%** | 0.65 | -4.47% | -5%, met |

- Better on 4 of 4 bases and on all 16 base-video pairs (smallest gain 0.07 points, SunBath on
  veryfast). It is the best filter so far on camera on every trained base.
- The separate BD-rate calculation (cubic fit, full shared range) agrees within 0.05 points on
  every mean.
- Gate H4 stays failed; its bars are only shown for reference (shipped pilot met 2 of these 4).
- **Before it can replace the shipped pilot:** bit-exactness on both GPUs and H3's protocol on the
  RTX (browser checks, after full_fix's checks), then the user's decision. It has no QSV score
  (shipped pilot: -5.39% there); that needs one map and one camera score, about 2 GPU hours.
- full_fix's checks started by themselves at 13:07 (PID 3844). **ETA:** about 18:10 Dec 23, then the
  browser checks of both candidates, done about 20:00.

**pilot_fix on QSV, queued (user's decision 2026-12-23, about 13:30: "Yes, queue it").**
- `outputs/p19_hybrid_phase2/run_pilotfix_qsv.sh` (started 13:37 Dec 23, PID 32188) waits for
  full_fix's checks (PID 3844). It starts only if they log "FULL_FIX CHECKS DONE"; after a stop or a
  failure it logs that it did not start, and is relaunched behind them.
- Then pilot_fix's own map on QSV low-delay, its camera score there, and
  `scripts/hybrid_pilot_fix.py qsv` (`pilot_fix_qsv.txt`, next to the shipped pilot's -5.39%). Gate
  H4's bar (-3%) beside it for reference; no new bar.
- The browser checks of both candidates now run after this job.
- **ETA:** full_fix's checks about 18:10 Dec 23, pilot_fix on QSV about 20:10, browser checks about
  22:00.

**full_fix's remaining scores (18:09 Dec 23).** Own map per base, sender rule, real SEI bytes
(`full_fix_checks.txt`). QSV low-delay is a base no filter trained on; VMAF NEG is camera against
x264 default with its visual tuning. Mean BD-rate:

| Setting | shipped full v2 | full_fix | better by | H4 bar (reference) |
|---|---|---|---|---|
| QSV, camera | -3.75% | **-5.37%** | 1.63 | -3%, met |
| QSV, screen | -1.85% | **-2.58%** | 0.73 | -3%, missed |
| QSV, animation | -5.42% | **-8.44%** | 3.02 | -3%, met |
| VMAF NEG, camera | -4.52% | **-5.04%** | 0.53 | 0%, met |

- Better on all 4 settings and on all 14 clips; no clip above 0% (worst: terminal, -0.86%). With the
  four trained bases, full_fix is ahead of shipped full v2 on all 16 settings; 3 of 54 pairs are
  worse, all screen, and typing on x264 default (+0.55%) is still the only loss against a plain base.
- On QSV camera it ties the shipped pilot (-5.37% against -5.39%). pilot_fix's score there is next.
- Gate H4 stays failed; screen misses its -3% bar on every base with full_fix too.
- The separate BD-rate calculation (cubic fit, full shared range) agrees within 0.1 points on camera,
  screen and VMAF NEG. On animation it gives smaller savings for both filters (-5.10% and -8.08%)
  with the same gap (2.98 points). The base streams are identical at every point.
- **Before it can replace shipped full v2 on screen and animation:** bit-exactness on both GPUs and
  H3's protocol on the RTX, then the user's decision.
- pilot_fix's QSV job started by itself at 18:09 (PID 32188). **ETA:** about 20:10 Dec 23, then the
  browser checks of both candidates, done about 22:00.

**pilot_fix on QSV low-delay camera (20:10 Dec 23).** A base no filter trained on; own map, sender
rule, real SEI bytes (`pilot_fix_qsv.txt`). BD-rate against plain QSV:

| Video | shipped pilot | pilot_fix | better by | full_fix |
|---|---|---|---|---|
| CityAlley | -4.43% | -4.98% | 0.56 | -3.63% |
| FlowerKids | -4.00% | -4.86% | 0.85 | -4.04% |
| RaceNight | -4.45% | -5.25% | 0.81 | -5.10% |
| SunBath | -8.67% | -9.49% | 0.82 | -8.72% |
| **mean** | **-5.39%** | **-6.15%** | **0.76** | **-5.37%** |

- pilot_fix is now ahead of the shipped pilot on all five camera bases and all 20 base-video pairs,
  and it is the best camera filter on every base. H4's QSV bar (-3%) is met, for reference only.
- The separate BD-rate calculation gives -6.17% against -5.41%; the base streams are identical.
- Both candidates' browser checks run next. The user approved one push of `master` after them
  (19:41 Dec 23).

**Both candidates pass the browser checks (21:04 Dec 23).** Same bars and protocol as the kept
filters (`bitexact_verdict_<model>.txt`, `h3_<model>.txt` in `outputs/p20_hybrid_phase3`):

| Check | pilot_fix | full_fix |
|---|---|---|
| Bit-exactness, Intel: frames that differ from the exact reference (bar 0 of 4,992) | 0 | 0 |
| Bit-exactness, RTX: the same | 0 | 0 |
| Intel against RTX: frames that differ | 0 | 0 |
| H3's protocol, 1080p at 60 frames/s on the RTX: dropped of 3,600 (bar under 1%) | 0 | 0 |
| Unpaced speed (kept filter it would replace) | 261.1 (257.4) frames/s | 262.3 (260.5) frames/s |
| Median latency (kept filter) | 6.7 (6.7) ms | 6.5 (6.7) ms |

- The 1080p runs are reported, not gated: gate H3's verdict stands with the filters it used.
- **Every check asked for is done. Two decisions are left to the user:**
  - pilot_fix for the shipped pilot (camera above 720 lines): better on 5 of 5 bases, by 0.57 to
    0.76 points, and on all 20 base-video pairs.
  - full_fix for shipped full v2 (screen and animation above 720 lines): screen better by 0.07 to
    0.87 points, animation by 2.58 to 4.01, on 5 of 5 bases each. Against it: typing on x264
    default goes from -0.47% to +0.55%, a loss against the plain base, and two more screen pairs
    are slightly worse (spreadsheet, by 0.22 and 0.07 points).
- Until the user decides, the kept filters and `web/hybrid/models.json` stay as they are. Gate H4
  stays failed either way.

**Decision (the user, 2026-12-23, 21:12: "Yes, use both"): the two fixed filters ship.** They
replace the filters kept on 2026-12-16, and no bar moves:

| Source | Shipped now (version in the side message) | Before |
|---|---|---|
| camera, above 720 lines | **pilot_fix** (9) | the pilot (6) |
| screen, window, game capture, animation, above 720 lines | **full_fix** (8) | full v2 (1) |
| anything of 720 lines or less | light v2 (2) | light v2 (2) |

(**Since 2026-12-28** camera above 720 lines is trial C, version 10, and **since 2026-12-29** anything of 720 lines or less is light_fix,
version 11: `docs/PLAN_more_savings.md`, last two sections.)

- **Known cost, accepted with the decision:** the typing clip on x264 default loses 0.55% against
  plain x264 default, where full v2 gained 0.47%. So R1 (a win on every video) now holds on every
  development number of the shipped filters except that one. (**Corrected 2026-12-24:** except three of 90:
  the light filter also loses on CityAlley with x264 default, +2.14% at 720p and +5.72% at 480p.)
- **What changed:** `web/hybrid/models.json` has versions 9 and 8 and keeps 6 and 1 for older
  streams (R22). `scripts/hybrid_live.py run` picks the shipped filter from `--content` (camera,
  screen, animation) and the height; `--model` still names any filter.
  `scripts/hybrid_player_check.py` knows all five versions. `tests/test_hybrid_shipped.py` holds
  the player, sender, checker and scorer to the same versions, and every released file to its
  sha256.
- **What did not change:** gates H3, H4 and H6 and their verdicts stand with the filters they were
  judged with. H4 stays failed. The speed bench's `model=auto` still names those filters.
- **Playback, every shown frame against the independent reference**
  (`player_check_shipped_2026-12-23.json`; new sender runs with NVENC at 1080p):

  | Stream | Frames | Filtered / plain | Exact on Intel | Exact on the RTX |
  |---|---|---|---|---|
  | camera, pilot_fix | 192 | 167 / 25 | yes | yes |
  | screen, full_fix | 192 | 89 / 103 | yes | yes |
  | camera, old pilot | 192 | 178 / 14 | yes | yes |
  | screen, old full v2 | 192 | 102 / 90 | yes | yes |
  | camera, damaged: one CRC flipped, one message naming version 14 | 192 | 163 / 29 (4 more plain, as the rule says) | yes | yes |
  | the pilot stream made on 2026-12-18, before the change | 90 | 15 / 75 | yes | not run |

  This is also the player's first frame-by-frame check on the RTX.
- **Live, 60 s at 1080p30 on the RTX** (`live1080_shipped*.json`; the 2026-12-18 run with the old
  pilot in brackets): end-to-end delay median 0.531 s (0.524), max 0.545 s (0.536); 1,520 frames
  shown, 0 late, none missing, 0 CRC mismatches; the level rule 10.2 ms (10.6) per frame. The
  player's warm-up before connecting took 2.1 s (0.14): it now prepares five filters, and this
  was their first run in that browser. It adds nothing to the delay.
- **Not covered:** sender, relay and player were on one machine; animation has no live run of its
  own (full_fix was checked on screen content); an Iris Xe or Radeon PC is still untested.

**Live sound: design and bars, fixed before any run (2026-12-23, 21:45; the user: "Start live
sound").** Live streams carry no sound yet; files do (2026-12-18).
- **Sender** (`hybrid_live.py run --live URL --audio beeps|FILE`): the sound is handed over in
  10 ms blocks as it would be captured, on the same clock as the frames, encoded as AAC (48 kHz
  stereo, 128 kbit/s) by the live muxer, and stamped so that a sample captured at time t has the
  same timestamp as a frame captured at t. AAC's 1,024-sample start-up delay is taken out at the
  source, because ffmpeg would otherwise move the video's timestamps instead.
- **Player:** each AAC frame is decoded as it arrives and scheduled on the audio clock for the
  moment the picture with the same timestamp is due. The picture never waits for the sound: if the
  browser wants a click before it plays sound, the picture runs and the sound joins after the
  click. The audio device's clock drifts against the page's; when the two are 10 ms apart, the
  sound steps back into place (counted).
- **What is measured, per frame:** when it was drawn, minus when the sound with the same timestamp
  is heard, read from the audio clock at that moment (so drift is included).
- **Two runs of 60 s, with test beeps (1 kHz for 50 ms at every whole second):** 1080p30 with
  pilot_fix, watched in Chrome on the RTX; 720p30 with light v2, watched in the Claude app's
  browser on the Intel GPU. The sender uses NVENC and the RTX in both.
- **Bars, for each run:**
  1. In time: 95% of frames within 7 ms of their sound, and none outside 40 ms sound early or
     60 ms sound late. 7 ms leaves room for the step to the screen, up to 33 ms, inside R37's 40.
  2. No breaks: from the first sound played to the last, no AAC frame late or missing.
  3. The right sound: every beep found in the player's decoded sound starts within 5 ms of its
     whole second, and none is missing.
  4. The picture is no worse: median delay from capture to screen at most 0.60 s, under 1% of
     frames late, none missing, no CRC mismatch.
- **Not covered, said now:** the sound is a test signal or a file, not a microphone; sender and
  player are on one machine; the last step to the loudspeaker and the screen is not measured with
  a microphone and a camera; a viewer's clock drifting from the sender's over hours (it slowly
  eats or grows the buffer, for the picture as well) is not handled yet.

**Live sound: built, and what short trials changed before the counted runs (2026-12-23).**
- **The sound has an encoder of its own.** Given both inputs, one ffmpeg stopped reading the
  sound until the video ended (raw H.264 packets carry no timestamps for its scheduler), so the
  picture came out up to 7 s late. With timestamps added it still came out one frame time later
  than without sound, and a 1 s stall in the sound held the picture back 0.9 s. So a second
  ffmpeg encodes the sound and the sender puts its packets into the video's stream, with the
  table of contents (PMT) rewritten to list them (`src/nvc/hybrid/mpegts.py`). The video's
  packets are the same with and without sound, and so is their delay (median 33.7 ms through
  muxer and relay in both).
- **The page drew frames up to 15 ms late.** In the first trial (Intel, 20 s) only 86% of frames
  were within 7 ms of their sound. The audio clock was within 1 ms; the page's draw timer was
  late, because Chrome runs a timer set 32 ms or more ahead on Windows' coarse clock. Waiting in
  two steps (to 20 ms before, then the rest) cut the timer's error from up to 15.4 ms to at most
  1.8 ms. Files use the same wait now.
- **Second trials, 15 s each:** every frame within 2.3 ms of its sound on both GPUs. The first
  trial also had 14 late frames of 601, all in the first second after joining on the Intel GPU;
  the second had none. The bars have not moved.

**Live sound: PASSED on both GPUs (2026-12-23, 21:55).** Every bar, both runs, first try with the
committed code (`89a8e81`):

| | 1080p30, pilot_fix, RTX (Chrome) | 720p30, light v2, Intel (Claude app) | Bar |
|---|---|---|---|
| Sound played | 62.5 s | 62.6 s | 60 s run |
| Frames within 7 ms of their sound | 98.3% | 100% | 95% |
| Frame drawn after its sound: median (range) | +0.5 ms (-1.1 to +9.4) | +0.7 ms (-1.9 to +3.7) | -60 to +40 ms |
| Median in the first and the last 10 s | +0.43, +0.48 ms | +0.68, +0.81 ms | (reported) |
| AAC frames played / late / missing | 2,931 / 0 / 0 | 2,934 / 0 / 0 | 0 late, 0 missing |
| Steps back into place | 0 | 0 | (reported) |
| Test beeps found, furthest from its second | 62 of 62, 0.08 ms | 63 of 63, 0.08 ms | all, 5 ms |
| Capture to screen, median (max) | 0.533 s (0.542) | 0.515 s (0.517) | 0.60 s |
| Picture frames late / missing / CRC mismatches | 0 / 0 / 0 of 1,861 | 0 / 0 / 0 of 1,861 | under 1%, 0, 0 |

- **What this does not show:** what the design note said (a test signal, one machine, no
  microphone or camera at the end), and three more. The time a sample is heard is the browser's
  own figure for this laptop's output (32 to 48 ms); the click some browsers want before sound,
  and stepping back after drift, were tested only against a simulated audio clock, since neither
  run needed them; and a sound file as the source was tested only up to the encoder.
- **Tests:** 2,215 passed, 14 skipped (7 new, `tests/test_hybrid_live_sound.py`). Reports:
  `outputs/p20_hybrid_phase3/live1080_sound*.json`, `live720_sound*.json` and their `web_*`.

**Real network test: design and bars, fixed before any run (2026-12-23, 22:15; the user: "Yes,
start it").** So far sender and viewer were one machine. Now a second device on the same Wi-Fi
watches the stream this laptop sends.
- **The page needs HTTPS there:** browsers give WebGPU, WebCodecs and SHA-256 only to secure
  pages, and plain HTTP is one only on the machine itself. The relay gets a Wi-Fi mode: a second,
  encrypted port with a certificate made for the test. It asks for a random key and serves only
  the player's files, the live streams and the clock; it takes only the player's report. Sending
  a stream, the scratch folder and everything else stay on this machine. It is open only while
  testing.
- **Two clocks:** the player asks this laptop's time over the same connection, 15 times before
  and after the run, and uses the answer with the shortest round trip. Its error is at most half
  of that round trip, and it is reported.
- **Run:** 720p30, light v2, NVENC at 3,000 kbit/s, with the test beeps, at least 60 s of
  picture and 55 s of sound, 300 ms buffer. If the device has a graphics card of its own, a
  second run at 1080p30 with pilot_fix at 6,000 kbit/s, same bars.
- **Bars:**
  1. Delay from capture to screen: every frame under 2 s (R8), median at most 0.70 s.
  2. Picture: under 1% of frames late, none missing, no CRC mismatch.
  3. Sound: 95% of frames within 7 ms of their sound and none outside 40 ms early or 60 ms late;
     under 1% of AAC frames late, none missing; every beep within 5 ms of its second.
- **Not valid, so repeated and not counted:** a clock error over 25 ms, a page that was hidden
  during the run, or too short a run.
- If frames are late, the report separates those that arrived late (the network) from those the
  device filtered too slowly.
- **Not covered:** the internet (longer delays, lost packets, many viewers), and more than one
  second device.

**Real network test: ready, NOT RUN (2026-12-23, 23:47).** The encrypted mode, the clock
comparison and the verdict are built and tested (`f16b978`); a 20 s dry run with the viewer on
this machine worked (two clocks that are the same one compared as 0.2 to 0.3 ms apart). The port
was open on the Wi-Fi from 23:02 to 23:47 and no second device reached it, so there is no
result. Known: Windows blocked Python until its own question was answered at 23:18; other
devices on the Wi-Fi answer this laptop, so the router does not keep them apart. Not known:
whether McAfee's firewall lets the page through, and whether a device tried after 23:18. To run
it: `python scripts/hybrid_lan_run.py --name lan_wifi720 --address <Wi-Fi address>`. The bars
have not moved.

**The normal picture when the filter cannot run: what must happen, fixed before the code
(2026-12-24; the user: "Fix no-WebGPU viewing").** The plan promises the plain H.264 picture
without WebGPU. The live player shows nothing then, and with files it was coded but never tested.
- **Six cases:** (1) the browser has no WebGPU; (2) it has it but offers no adapter; (3) the
  adapter gives no device; (4) the filter fails to start; (5) the device is lost in the middle
  (driver reset); (6) the decoded frames cannot be read by the page (some devices hand out frames
  only the browser can draw), so neither the CRC check nor the filter is possible.
- **What must happen:** the decoded picture is shown at the moment the filtered one would have
  been, with its sound, and the page says that it is the normal picture and why.
- **Checks,** each case live (720p30 with beeps, 15 s or more) and cases 1, 2 and 5 also with a file:
  1. Every frame drawn, under 1% late, none missing. Case 5: frames waiting in the lost device's
     buffers may be lost, at most 0.5 s of picture, and everything after that is drawn.
  2. The right picture: once a second the canvas is read back and compared with the decoded frame
     converted by the BT.709 rule the filter's own drawing uses, as averages of 8x8 blocks: mean
     difference at most 1.5 of 255. As a control the same check with BT.601's colours must fail.
  3. Sound: 95% of frames within 7 ms of their sound, no AAC frame late or missing.
  4. Cases 1 and 2 with real browser switches and case 5 by ending the browser's own graphics
     process, not only by a test switch in the page.
- **Nothing else changes:** with WebGPU working, every shown frame still equals the exact
  reference (`hybrid_player_check.py`), and the filter stays on in the live run.
- **Not covered:** browsers without WebCodecs (they get a clear message, no picture), and a
  graphics chip that works but is too slow for the filter.
- **Added after the first trials, before the counted runs (2026-12-24; no bar changed):**
  - On many page loads the Intel chip needs about 110 ms a frame, not 16, for the first two seconds
    of filtering, so the picture came up to 2.7 s late at the start. This has nothing to do with the
    fallback: a page that only runs the filter shows it too, and so does the player with everything
    working (142 of 485 frames late). New rule: a frame whose filter is not done when it is due
    is shown unfiltered; with two frames still in work the chip gets no more; a file starts once its
    filter keeps up. (Only stopping at two frames was tried first: 7 and 5 of 481 late, not enough.)
    Bars for the working filter, live: under 1% late, every frame drawn, and after the first 5 s at
    least 99% of the frames meant for the filter shown filtered.
  - The colour check needs strong colours: on the four camera clips BT.601 is only 0.7 to 1.3 off, so
    the control could not fail. The stream now also has a colour test pattern.
  - This Chrome (159) has no switch that takes WebGPU away. For case 1 the browser deletes
    `navigator.gpu` before the page loads (debugging port).

**Result (2026-12-24): 14 of 15 counted runs passed; one case missed the lateness bar.** Verdicts in
`outputs/p20_hybrid_phase3/plain_check.json`; code `web/hybrid/plain.js`, `scripts/hybrid_plain_runs.py`,
`scripts/hybrid_plain_check.py`.

| Case | Live, 720p30 with sound | File, 720p30 with sound |
|---|---|---|
| 1 no WebGPU (Chrome) | passed | passed |
| 2 no graphics chip (Chrome, `--disable-gpu`) | passed | passed |
| 3 the chip gives no device (Intel, test switch) | passed | not run |
| 4 the filter does not start (Intel, test switch) | passed | not run |
| 5 device lost (Intel, test switch) | passed, plain picture after 34 ms | passed, 33 ms |
| 5 graphics process really ended (Chrome, RTX) | passed, on time again after 0.31 s | **FAILED: 9 of 350 frames late (2.6%, bar 1%)** |
| 6 frames the page may not read (Intel, test switch) | passed | not run |
| filter working, RTX and Intel | passed, 0 late | passed, 0 late |

- **The failed case:** all late frames fall in the 0.46 s Chrome needs to restart its graphics process;
  the lost and late picture adds up to 0.4 s, inside the 0.5 s allowed for a lost device, but the 1%
  bar has no exception for it, so it stays failed. A file has only 100 ms of frames waiting, live 300 ms.
- **Right picture:** at most 0.46 of 255 off (bar 1.5); BT.601 as the control 2.9 to 4.6 on average.
  Chrome's own drawing without a graphics chip gets blue wrong by up to 12 of 255 (2.65 on average
  on the test pattern, over the bar), so the player tests the browser's colours once and converts the
  picture itself where they are off: 0.13, 6 ms for a 1080p frame.
- **Sound:** 98.3 to 100% of live frames within 7 ms of their sound; no AAC frame late or missing.
- **The slow start on Intel:** the working filter had 142 of 485 frames late before the new rule, 0
  after it (37 frames in the first 3 s shown unfiltered); after 5 s every frame meant for the filter
  was filtered. The cause is outside the player and not proven (the chip's driver is the guess).
- **The filter's pictures did not change:** 0 frames differ from the exact reference (90 of light v2 on
  Intel; 192 of the tampered camera stream on Intel and on the RTX).
- **1080p30 without a graphics chip** (extra, no bar): 350 of 350 frames drawn, none late, at most 18 ms
  from their sound.
- Tests: 2,227 passed, 14 skipped.
- **Not shown:** a real device without WebGPU (only this laptop, Chrome 159 and the app's browser);
  cases 3, 4 and 6 outside a test switch; whether the change between the two canvases is visible as a
  flicker; 1080p60 without a graphics chip; Firefox and Safari.

**Broken streams (R20): what must happen and the pass marks, fixed before the code (2026-12-24; the
user: "Test broken streams").** Until now only the small readers were fuzzed (the SEI parser, 200,000
inputs; the MPEG-TS demuxer, 3,000; neither ever threw). The player around them was not, and reading
it shows places where one bad frame ends the video: the live loop waits for ever for a picture the
decoder never delivers; a decoder error is only logged; a damaged timestamp can put a frame hours
ahead; a damaged first table of contents locks the wrong stream in; a picture of another size keeps
the old canvas; the 33-bit timestamps wrap after 26.5 hours.
- **What must happen:** damage never ends the playback. What cannot be decoded is left out, the last
  picture stays, and from the first undamaged keyframe on everything is right again. After damage the
  player has noticed (a lost packet, a decoder error, a missing picture) the filter stays off until a
  message's CRC proves the picture. A file or stream with nothing playable ends with a clear message.
- **Kinds of damage:** lost packets (one, a burst, a whole second), flipped bits, overwritten bytes,
  inserted junk, missing bytes, repeated and swapped packets, damaged timestamps, a timestamp jump,
  damaged tables of contents, a stream joined in the middle, a change of picture size, false sound
  headers. Every case has a seed, so that it can be repeated.
- **Pass marks:**
  1. *Readers and recovery logic* under Node with a pretended decoder that fails at random: 100,000
     damaged streams, no exception, none that does not finish, at most 16 MB held back.
  2. *With the browser's real decoder:* 3,000 damaged short streams, 2,000 in Chrome and 1,000 in the
     app's browser: no exception, every one finishes, and from the first keyframe that starts after
     the damage every picture is there and bit-identical to the undamaged stream's. After lost
     packets no wrong picture is filtered.
  3. *The player itself, live* (720p30 with sound; 12 kinds of damage one after the other, 1 to 2 s
     each, with 5 s of undamaged stream between them), on the RTX and on Intel: it plays to the end,
     and after each one the picture is on time and filtered again within one keyframe interval plus
     0.5 s of the damage's end, the sound within 1 s. The same stream as a file: it plays to the end
     and the pictures are back at the next keyframe.
  4. *Nothing playable* (empty, random bytes, a web page, sound only, cut after 1,000 bytes, a
     missing file): a clear message within 10 s, no endless wait.
  5. *The relay:* 20,000 damaged inputs without an exception; a malformed upload gets an error and
     the relay goes on serving.
  6. *Undamaged streams as before:* the exact reference (0 frames differ) and the live checks of the
     working filter, on both chips.
- **Not covered:** faults inside the browser's own H.264 and AAC decoders; flipped bits that nothing
  announces are shown as the decoder delivers them until the next keyframe; reconnecting after the
  connection itself breaks; the sender's tools, which only read their own encoder's output.

**Broken streams: all six pass marks met (2026-12-24); one file run failed a stricter check of the
judge, see below.** The counted runs used damage the code had never seen (fresh seeds) and code that
did not change between them. New: `web/hybrid/intake.js`
(clock, reader, decoder and filter rules after damage), `damage.js`, `broken.js`, `broken.html`,
`broken_node.mjs`, `broken_make.mjs`, `scripts/hybrid_broken.py`, `scripts/hybrid_nothing.mjs`,
`scripts/hybrid_chrome_sound.mjs`; reports `outputs/p20_hybrid_phase3/broken_*.json`, `web_broken_*.json`.

| Pass mark | Result |
|---|---|
| 1 readers and recovery, 100,000 streams | 100,800: no exception, all finished, at most 14 KB held back (limit 16 MB); 65,927 checked picture by picture, 0 failed |
| 2 real decoder, 2,000 in Chrome and 1,000 in the app's browser | 0 failed, all finished, 1,628 decoder failures survived; 0 wrong pictures filtered after lost packets |
| 3 the player, live and as a file, RTX and Intel | live 28 of 28 (14 kinds of damage on two chips: the 12, a timestamp jump, a change of size): picture on time and filtered again after 0.83 s at the latest (limit 1.5 s), every frame within 7 ms of its sound from 1 s on. As a file: played to the end, pictures back after 0.80 s at the latest; 27 of 28 in the stricter check |
| 4 nothing playable, 18 cases | a clear message every time, after 5.9 s at the latest (limit 10 s) |
| 5 the relay | 20,000 damaged inputs without an exception; 12 malformed uploads each got an error and the relay went on |
| 6 undamaged streams | exact: 0 of 90 (light v2) and 0 of 90 (tampered camera stream) frames differ on each chip; working filter live and as a file: 0 late, 100% of live frames within 7 ms of their sound, both chips |

- **What changed for the viewer:** before this, one bad frame could end the video. Now the last picture
  stays, playback goes on at the next keyframe, and the filter comes back only once a keyframe's check
  value (CRC) is right.
- **The run that failed the judge:** Intel, as a file, "repeated packets": one frame was shown unfiltered
  3.6 s after the damage, 3 s after everything was back. The chip had not finished it in time, and the
  player then shows the normal picture rather than a late one (its rule since this morning). The
  judge asks that every frame be filtered, for files too; the pass mark asks of a file only that it plays
  to the end with its pictures back at the next keyframe. The judge was not changed and the run not
  repeated: `broken_player_intel.json` says failed.
- **The counted runs were made twice.** The first set passed as well. An extra outside the pass marks,
  300 streams with Chrome's *hardware* decoder, then failed once: that decoder gives a damaged unit's
  picture and reports the error after it, and the player threw the healthy keyframe behind it away (one
  more keyframe interval without a picture). Fixed, and everything above was counted again on new
  seeds; the extra is now 0 of 1,000.
- **Two million more** (R20 asks for millions; the same code, new seeds, readers and recovery under Node):
  2,016,000 damaged streams, no exception, all finished, at most 17 KB held back, nothing left in memory
  afterwards. Of 1,318,469 checked picture by picture 2 deviated, both understood and left as they are:
  a sender's clock that jumped ahead by 7.5 s looks like 7.5 s of lost video, so the filter stayed off
  until the next keyframe; and after nearly all timestamps of a stretch were damaged, the right pictures
  went on 4 s later on the clock, sound and picture together. `broken_node_2million.json`.
- **An old fault, found by these runs:** after lost sound, Chrome's AAC decoder counts its output on
  from the first frame it was given, so all later sound came too early by as much as was lost. A gap in
  the sound now starts a new decoder.
- **Do the tests notice a fault?** Eight faults were put back one at a time (no table check, no junk
  check, filter back at any message, a picture without end, and so on). Two tests missed theirs at first
  and were sharpened; now all eight are noticed.
- **Known limits:**
  - MPEG-TS numbers its packets with 4 bits. If exactly 16 packets (or a multiple) are lost inside a
    picture, or two swapped ones are 16 apart, nothing shows it, and pictures may be filtered wrongly
    until the next message (128 pictures in the 100,800 streams, from swapped, repeated, inserted and
    missing bytes). Flipped bits do the same (2,235 pictures), as the pass marks said.
  - Pictures can be late while the damage lasts: one frame in each live run (its end arrived only after
    the lost second), and 17 and 16 frames in the first set's file runs, all while the timestamps were
    damaged. None was late after 1.5 s.
  - *Bluetooth headphones:* with AirPods as the output, only 55 to 59% of the frames of an undamaged live
    stream were within 7 ms of their sound (worst 14 ms), with the old code as with the new, against
    100% on the laptop's speakers. The counted runs therefore used the speakers. 14 ms is less than half
    a frame at 30 frames/s, but the 7 ms bar was only ever met on speakers.
- **Not shown:** Firefox and Safari; a real network's losses; faults inside the browser's own decoders;
  MP4; reconnecting after the connection itself breaks.
- Tests: 2,235 passed, 14 skipped (eight of them, which look for uncommitted changes in `src`, only after the commit).

**MP4 files (R19, R20): what gets built and the pass marks, fixed before the code (2026-12-24; the
user: "Start MP4").** The player reads MPEG-TS and raw H.264; most video files are MP4.
- **What gets built:** `web/hybrid/mp4.js` reads MP4 with its index at the end or at the front, and
  fragmented MP4 (recorders and web streaming write it): H.264 video (`avc1`, `avc3`) and AAC sound,
  with the times of the index, its start delays and its cuts (a file cut without re-encoding holds
  pictures that must be decoded but not shown). Decoder, CRC, filter and sound rules stay the ones
  MPEG-TS uses. `hybrid_live.py mux` writes MP4 when the output's name ends in `.mp4`.
- **Pass marks:**
  1. *The reader agrees with ffmpeg:* at least 20 files (index at the end and in front, fragmented in
     three ways, B-frames, 23.976, 25, 30, 60 frames/s and uneven steps with a pause of over 10 s, no
     sound, a start delay, cut at the start, a piece cut out of the middle, parameter sets only in the
     index and only in the pictures, 64-bit positions, extra tracks), two of them written by other
     programs (Windows and Chrome's recorder). For every picture and every sound frame the same bytes,
     the same time (within 1/90,000 s of rounding) and the same "do not show"; every side message as in
     the raw stream.
  2. *Exact:* light v2 (720p) and the tampered camera stream (1080p) from MP4, 90 frames each, on the RTX
     and on Intel: 0 frames differ from the exact reference.
  3. *Playback:* 12 s of 720p30 with sound and the working filter, on both chips: 0 late, every frame
     filtered, drawn within 7 ms of its sound. In a plain, a fragmented and a cut file each test beep
     starts within 5 ms of its true time.
  4. *Damaged files:* 100,000 under Node and with the real decoders 2,000 in Chrome and 1,000 in the
     app's browser (flipped bits and overwritten bytes in the pictures and in the index, missing and
     inserted bytes, cut short). No exception; each one plays or ends with a clear message; never more
     bytes handed to the decoder than the file has (plus parameter sets); no wait of over 10 s for the
     next picture. If only picture bytes were damaged: from the next undamaged keyframe on every
     picture is there, bit-identical and at its time. In the player on both chips: it plays to the end
     and is filtered again from that keyframe on; up to 1% of the frames may be shown unfiltered
     because the chip was busy.
  5. *Not playable:* sound only, H.265, encrypted, cut before the index, an index without pictures,
     random bytes behind an MP4 beginning: within 10 s a message that says what is wrong.
  6. *As before:* MPEG-TS on both chips (exact light stream, the working filter as a file), all tests.
- **Not covered:** live MP4 (live stays MPEG-TS), seeking, loading only parts of a file (it is loaded
  whole, as MPEG-TS files are), H.265, the rotation mark of phone videos. In a plain MP4 the index says
  where each picture lies, so bytes missing from the middle make what lies behind them unreadable.

**MP4 files: the pass marks are met; in 20 times the damaged files the mark asks for, one breaks the
10 s rule (2026-12-24).** The player reads MP4 (`web/hybrid/mp4.js`), and one loader
(`web/hybrid/source.js`) serves MP4, MPEG-TS and raw H.264, in the page and under Node. Tools:
`scripts/hybrid_mp4.py`, `web/hybrid/broken_mp4.js`, `web/hybrid/mp4_list.mjs`; tests
`tests/test_hybrid_mp4.py`; reports `outputs/p20_hybrid_phase3/mp4_*.json`, `web_mp4_*.json`. All
numbers are from the final code (`a3f1517`).

| Pass mark | Result |
|---|---|
| 1 the reader agrees with ffmpeg | 26 of 26 files (one by Windows, one by Chrome's recorder): 2,305 pictures and 3,227 sound frames, no difference in bytes, times or "do not show"; 351 side messages as in the raw streams |
| 2 exact | 0 of 90 (light v2) and 0 of 90 (tampered camera stream) frames differ, on the RTX and on Intel |
| 3 playback | plain, fragmented and cut file on both chips: every judged frame filtered (350, 350 and 359 per run), 0 late, at most 2.6 ms from its sound; 69 beeps per chip, each within 0.1 ms of its true time |
| 4 damaged files | Node: 2,016,000 files, no exception, none unfinished, 1 with a wait of over 10 s (not among the first 100,000; below). Chrome 2,000 and the app's browser 1,000: 0 failures, 5,097 decoder errors survived. Player, 4 damaged places in 24 s, plain and fragmented, both chips: all 590 judged frames of each run shown and filtered |
| 5 not playable | 7 of 7 files: a message within 0.3 s that says what is wrong |
| 6 as before | MPEG-TS on both chips: 0 of 90 frames differ, 0 late; all tests: 2,243 passed, 14 skipped |

- **The count of damaged files was made three times.** In the first 100,800, 2 would have made the player
  wait far longer than 10 s for the next picture; in the next 218,400 there was 1 more. Each time damage
  had hit two numbers that were to confirm each other, or the unit they are counted in (the movie's
  clock; the start of the last fragment, of picture and sound; the unit of all picture times). The rule
  was tightened twice, the three files became tests, and everything was checked again with the final
  code, on new damage.
- **The one failure in the third count** (seed 61217189): the same bit is wrong in the start times of two
  neighbouring fragments, so they confirm a pause of 198 years. The code was not changed again for it.
- **Found on the way:** the server for other devices hands out only listed files, and the player's two
  new modules were not on its list: another device could not have loaded the player. Its test did not see
  `mp4.js`, because it looked for names without digits. Both fixed.
- **Where ffprobe was not taken at its word** (3 of the 26 files): it shifts the pictures, not the sound,
  of the fragmented B-frame file by 67 ms against that file's own index, so the times of the same video
  as a plain MP4 are used; for the piece cut out of the middle the truth is known, because the cut was
  made here; and it does not mark sound before the start of a fragmented file.
- **Do the tests notice a fault?** Ten faults were put into the code one at a time: 900 random damaged
  files noticed four, tests built for the purpose four more, the comparison with ffprobe one. The tenth
  (a count in one table not checked) is harmless, because another table limits it. The judge of the
  player's runs missed one of seven false reports at first (a cut that is one picture off); it now also
  recognises each picture by its level.
- **Known limits:**
  - An MP4 file has no packet counters. Damage in picture bytes that the decoder does not report is
    shown, and filtered, until the next message's CRC (as flipped bits in MPEG-TS).
  - A damaged index can leave picture and sound apart by up to 10 s; nothing in the file shows it.
  - A silent fragmented file whose every picture stays for over 10 s would run too fast.
  - The first 10 frames, the player's usual warm-up, are not timed.
  - `mux` cannot write raw H.264 with B-frames (it carries no times; the sender uses none).
- **Not shown:** Firefox and Safari; files of over 10 MB; HE-AAC sound; seeking.

## Amendment 1b-2 (2026-12-10, approved by the user before any resolution-mode code or run): the resolution mode

The user chose on 2026-12-10 to add a resolution mode to phase 2. In this mode the sender may code
a segment at half the width and height, and the player upscales it with a learned integer
upscaler instead of the plain upscale every player already does. This follows Hu et al. (ICIP
2024), the closest published work, where most of the gain at 4K came from coding at a lower
resolution.

**Why the comparison needs care.** Coding at a lower resolution at low bitrates is an old trick:
streaming ladders already do it, with a plain upscale in the player. A gain measured only against
plain H.264 at full resolution would mostly be the trick, not our upscaler. So this mode is always
measured against two anchors:
- **A1:** plain H.264 at full resolution (the R1 rule's anchor);
- **A2:** plain H.264 with the same resolution switching and the same decision rule, upscaled
  with bicubic interpolation the way a player does it.

Wherever the resolution mode appears in a headline, its result against A2 is shown next to it.

**The upscaler.**
- It has the pilot filter's shape, working on 4x4 blocks of output pixels. The input is the
  decoded half-size frame, with luma unshuffled by 2 and chroma not unshuffled: 6 planes. The
  output is 24 planes, the full-size frame's luma unshuffled by 4 and chroma by 2. As in the
  filter, there are 3 residual blocks, a per-level scale and shift for 15 levels, and integer
  arithmetic as in amendment 1a.
- The output is an integer bilinear 2x upscale of the decoded frame plus the learned correction.
  The bilinear taps are 1/4 and 3/4, which is exact in integers. "Off" means the bilinear upscale
  alone.
- Full upscaler: 48 channels, 8,586 multiply-adds per output pixel, for outputs taller than 720
  lines. Light upscaler: 32 channels, 3,996 multiply-adds per output pixel, for outputs of 720
  lines or less. Both are within the 10,000 budget, and each costs a little less than the
  matching filter at the same output size, so the speed tests carry over.
- Training is the same as the phase-2 filters: integer-aware from step 0, the same schedule,
  data and held-out rule, 12 GPU hours for the full upscaler and 8 for the light one. The inputs
  are each training source downscaled by 2 with the ladder's method and coded with the six
  training settings; the target is the full-size source. Sizes that do not divide evenly are
  cropped to a multiple of 4 first.
- This adds 20 GPU hours to the plan, making 53.5 against the 40 it started with. The user
  accepted more GPU hours when choosing to add the mode now.

**The sender's decision.**
- The unit is a segment of 2 s, starting with an IDR frame.
- For each segment the sender codes both versions at the same CRF or QP: full size, and half
  size. It runs the filter or the upscaler at its chosen levels, then keeps the version with the
  lower cost J = D + λ·R. Here D is the sum of squared errors at full size, weighted 6:1:1 like
  the metric; R is the bits, SEI bytes included; λ = 0.85 · 2^((QP − 12)/3) is H.264's own mode
  decision rule, with QP the full-size version's mean frame QP. A2 uses the same rule, with the
  bicubic upscale in place of the upscaler and no filter.
- The upscaler's levels use a QP-to-level map per base, fitted at half size on the 13
  map-fitting clips, exactly as for the filter.
- This decision looks one segment ahead, which adds up to 2 s of delay. That suits video on
  demand, and live streams that accept the extra delay, but not R8's 2 s end-to-end live target.
  A live stream instead decides each segment from the previous one. That causal version is
  measured on the 300-frame clips of the final test and reported; the development clips (96
  frames) are only one segment long.
- A resolution change starts a new SPS and an IDR frame, which plain H.264 players handle. The
  SEI message gets no new field, because the player sees the frame size from the decoder.

**Gate H7, the resolution mode** (by Dec 22, on the camera development set at 1080p, x264
low-delay, the 13 CRF points, integer filters, the sender rule and real SEI bytes):
1. **Worth adding:** against A1, the mode's mean BD-rate is at least 2 points better than full v2
   alone, and no development video is worse than with full v2 alone.
2. **Better than plain switching:** against A2, mean ≤ −5% and no video worse than 0%.
3. **No harm elsewhere:** on the screen and animation development sets, the mode's means are no
   worse than full v2 alone's.

NVENC, the other bases and the 720p output size with the light upscaler are reported. If any
bar fails, the mode does not ship and the result is reported. Bit-exactness on both GPUs is
checked as for the filters. Speed is part of the H3 rerun: the full upscaler at 1080p output on
the RTX, and the light upscaler at 720p output on the Intel GPU.

**Dates.** The upscaler pairs are made with the other phase-2 pairs (Dec 12–14). The two
upscaler runs follow the three filter runs (Dec 17–18). Gate H7 runs with H4 and H5, and all
three verdicts are due by Dec 22. That leaves about four weeks of slack before Jan 24.

**Not in this part:** Hu et al.'s own pre- and post-filter pair as a baseline arm, and any
pre-filter at the sender. The baseline arm is fixed with the final test's arms in amendment 1c.

## Amendment 1c, part 1 (2026-12-29): the real screen recordings and the game clips of the final test

**Status: approved by the user on 2026-12-29 ("Yes, download them"), downloaded and checked the same night (result below) with
`scripts/fetch_final_clips.py`, whose docstring fixed the overlap rule before the download.** When this list was made, only the listing pages, the licence texts, each file's first line
(size, frame rate, pixel format) and one 6-byte read per large game file had been fetched. No picture has been seen.

**Source.** The test set that the Alliance for Open Media uses to develop AV1 and AV2 (`media.xiph.org/video/aomctc/test_set/`), and the ten game
recordings by Twitch in Xiph's derf collection (`media.xiph.org/video/derf/twitch/y4m/`). It replaces the HEVC screen-content sequences as
first candidate: the files are public and each has its own licence text.

**Rules, so that nothing is picked by its result or its look:**
1. Screen: every clip of the official class `b2_scc`, except those with 10 bits per sample (browsers and our filters use 8) and those whose
   licence does not cover this project.
2. Games: all ten Twitch recordings. Five have an official 130-frame excerpt in class `b1_syn`, which is used as it is. The other five exist only
   as 11 GB files; frames 1781 to 1910 (counted from 0) are taken, the position that the official StarCraft excerpt names.
3. All 130 frames of each clip, 8-bit 4:2:0 as delivered, original size and frame rate, no conversion.

| Real screen clip | Size, frames/s | MB | Licence |
|---|---|---|---|
| Debugging | 1920×1080, 30 | 404 | CC BY 4.0 (Netflix) |
| Spreadsheet | 1920×1080, 30 | 404 | CC BY 4.0 (Netflix) |
| Wikipedia | 1920×1080, 30 | 404 | CC0 (Thomas Daede) |
| SceneComposition_1 | 1920×1080, 15 | 404 | CC BY-SA 4.0 (Yu-Chen Sun) |
| SceneComposition_2 | 1920×1080, 15 | 404 | CC BY-SA 4.0 (Yu-Chen Sun) |
| MobileDeviceScreenSharing | 1078×2220, 15 | 467 | CC BY-SA 4.0 (Yu-Chen Sun) |
| MissionControlClip3 | 1920×1080, 60 | 404 | academic research and standards work only (Apple; part of it Vidyo) |

| Game clip (all 1920×1080, 60 frames/s, 404 MB) | From |
|---|---|
| DOTA2, EuroTruckSimulator2 (v2), MINECRAFT, STARCRAFT, WITCHER3 | official excerpt, whole file |
| CSGO, Fallout4, GTAV, Hearthstone, RUST | bytes 5,539,633,131 to 5,943,985,910 of the large file |

Licence of all ten: "placed in the public domain", with the note that a recording "may contain copyrighted work which can only be used in
compliance with fair use".

**Total: 17 clips, 6.9 GB.** 74 GB are free on the laptop.

**Left out, and why:**
- Slides1 and Slides2r (Tencent): "may only be used for the purpose of developing, testing and promulgating technology standards".
- BigBuckBunnyStudio1 and MissionControlClip1: 10 bits per sample. The first also shows a film of our animation set.
- Sniper (class `b1_syn`): its licence text does not say what it shows, so it cannot be called a game recording without looking.
- LSCD (714 screen clips, [arXiv 2308.09332](https://arxiv.org/abs/2308.09332)): about 1 TB.
- [GamingVideoSET](https://sites.google.com/view/ku-wmn/datasets/gamingvideoset) (24 games clips, non-commercial use): not needed beside the ten.

**How they are used:**
- After the download: MD5 against the published list where it has the file, our own SHA-256 for every file, header, frame count and frame
  markers, and the hash check against the training frames. A clip that matches the training data is dropped and listed.
- Programs may check the files. Nobody looks at the pictures, and nothing is encoded or scored, before the one final run.
- The unusual size (1078×2220) and 15 frames/s are first tried on a generated clip, never on the test clip.
- All 17 clips are above 720 lines, so they get full_fix, the filter for screen, window and game capture.
- Real screen recordings are reported as their own group and are the screen result; the four generated clips stand beside them. Games are their
  own group. Each group gets its mean, worst clip and count of wins, in the arms of the final test.
- The clips are not passed on with our release. Pictures of MissionControlClip3 and of the games are not published without a separate check.

**Known limits, stated before the run:**
- Seven screen clips from four owners is a small set, and the two SceneComposition clips seem to come from one recording. Each clip lasts 2 to 9 s.
- No filter was trained or tuned on games. The result there is open and may be small or a loss.
- MissionControlClip3 shows camera video inside a screen.

**Still open for amendment 1c:** the final list of arms with Hu et al.'s baseline. The original files of the camera and animation sets, which
earlier plans fixed, get their own download list with sizes.

### Result of the download (2026-12-29, 03:22): all 17 clips are as listed, none overlaps with the training data

- **Files:** `C:/hybrid_scratch/final_test` (6.9 GB). Every clip has its listed size, frame rate, 8-bit 4:2:0 format and 130 whole frames. The 12
  clips with a published MD5 match it; the five cut from the long game files have none, so our own SHA-256 is their only fingerprint. All
  17 SHA-256 are in `outputs/p22_final_test/clips.json`, the licence texts in `licences/`.
- **Overlap:** 2,210 frames against 641,907 Vimeo hashes, all 6,208 DAVIS frames and 2,944 generated screen frames. No pair is within
  6 bits; the nearest is 8. Control on pictures we already had: 20 of 20 enlarged copies found, 0 of 380 other pairs. Not compared: the Cosmos Laundromat training
  frames, which are no longer stored as pictures (none of the 17 clips is from that film).
- No picture was shown or saved, and nothing was encoded.

### The original camera and animation files (sizes read on 2026-12-29, nothing downloaded)

| Set | What is needed | Download | Source |
|---|---|---|---|
| UVG test, 7 videos | the 4:2:0 archives | 5.3 GB | ultravideo.fi |
| MCL-JCV, 30 videos | the first 96 frames | about 9 GB | Hugging Face, by byte range |
| Fresh Xiph set, 22 videos | the first 96 frames | 7.3 GB | media.xiph.org, by byte range |
| Four animated films | 96 frames after the first 240 | about 1 GB (estimate) | media.xiph.org; three are packed (xz), so only their start is read and unpacked |

**Found while reading the headers:** 7 of the 22 fresh videos are stored as 4:2:2, not 4:2:0 (aspen, controlled_burn, red_kayak, snow_mnt,
speed_bag, touchdown_pass, west_wind_easy). H.264 as browsers play it is 4:2:0, so they need one conversion, with a rule that is fixed before any run.
**Before these downloads:** that rule, a licence check of the four sets, and the user's yes.


## Amendment 1c, part 2 (2026-12-29, proposed; needs the user's yes): the arms, the published baseline, the conversion rule and the licences

Written before any video of the final test is coded or looked at. The filters and the sender's rules stay as frozen in
`configs/hybrid_frozen.json`.

### 1. Licences of the original camera and animation files (read at the source on 2026-12-29)

| Set | Licence text says | Use here |
|---|---|---|
| UVG, 7 | CC BY-NC 3.0 | yes, cite Mercat et al. 2020 |
| MCL-JCV, 30 | free to use, copy and distribute with the copyright notice (USC, 2016) | yes, cite Wang et al. 2016 |
| Fresh Xiph: blue_sky, pedestrian_area, riverbed, rush_hour, station2, sunflower, tractor | "No restrictions" (TU Munich) | yes |
| Fresh Xiph: aspen, controlled_burn, red_kayak, snow_mnt, speed_bag, touchdown_pass, west_wind_easy | research purposes only, NTIA/ITS named as owner | yes, with the acknowledgement |
| Fresh Xiph: dinner, factory, life | benchmarking, research and testing only (HDgreetings) | yes |
| Fresh Xiph: crowd_run, ducks_take_off, in_to_tree, old_town_cross, park_joy | only for "developing, testing and presenting technology standards" (SVT) | **no** |
| Big Buck Bunny, Elephants Dream, Sintel trailer | Creative Commons Attribution | yes, credit the Blender Foundation |
| Sita Sings the Blues | CC0 | yes |

**The five SVT videos are left out.** Part 1 left out two Tencent clips for almost the same sentence, and one rule has to hold for all sets. The fresh Xiph
set is therefore 17 videos, not 22. This is decided by the licence alone, before any run.

dinner, factory and life come from a maker of video greeting cards and may be computer-made pictures; the owner's page is gone and nobody looks at
the clips. They stay in the camera group, where `docs/PLAN_v2_codec.md` put them, with the camera filter. The group's mean is also given without them.

### 2. One conversion, for the seven 4:2:2 videos

`scale=flags=lanczos+accurate_rnd+full_chroma_int` from yuv422p to yuv420p, 8-bit, with FFmpeg 9.0 (`to_420` in
`scripts/fetch_final_clips.py`). It is the ladder's filter from the fair plan. Tested on generated pictures: luma is unchanged to the bit, colour lands
in the middle of the two rows it replaces, and nothing moves sideways. All seven are progressive by their headers. The converted 4:2:0 file is the source
for every arm.

### 3. The arms

"With the filter" means the frozen filters and the frozen sender rules, with all side bytes counted, against the same H.264 stream without them.

| Arm | Rate points | With the filter | Role |
|---|---|---|---|
| x264 medium default, `-tune psnr` | CRF 8 to 46, step 2 | yes | headline, R1 |
| x264 medium low-delay, `-tune psnr` | CRF 8 to 46, step 2 | yes | headline, R1 |
| x264 veryfast low-delay, `-tune psnr` | CRF 20 to 44, step 2 | yes | reported |
| NVENC low-latency | QP 20 to 44, step 2 | yes | reported (the live sender's encoder) |
| Quick Sync low-delay | QP 20 to 44, step 2 | yes | reported (an encoder never used in training) |
| x264 medium default, own visual tuning | CRF 20 to 44, step 2 | yes | VMAF NEG, VMAF and MS-SSIM on luma (R2) |
| x265 medium default and low-delay, `-tune psnr` | CRF 8 to 46, step 2 | no | reference |
| Size switching, see 4 | CRF 8 to 46, step 2 | no / rebuilt network / yes | the published baseline |
| NVENC CBR | 3, 4.5, 6, 8 Mbit/s at 30 frames/s, scaled with the frame rate | yes | R11: bitrate error, and the gain |

- **Two ranges.** The wins for R1 are counted over the fair plan's whole range (CRF 8 to 46) and over the streaming band. The range of gates H4
  and S4 (20 to 44) is given beside them, so the final numbers can be compared with the development numbers. Below CRF 18 the filters were
  never trained; the result there is open.
- **Too narrow a range.** If a curve does not reach both ends of the streaming band on a video, points are added in steps of 2 at that end,
  down to 0 and up to 51. This is mechanical.
- **Cross comparisons** in the same table: the hybrid on x264 low-delay against x264 default, and both headline hybrids against both x265 arms.
- **Ladder:** UVG (7) and MCL-JCV SRC01 to SRC10, as check B of the fair plan fixed them, at 720p, 480p and 360p, with both headline arms, light_fix, CRF 20 to 44
  and the bitrate windows of R3.
- **Scene cuts, long clips:** both headline arms, CRF 20 to 44.
- **Groups:** camera (UVG, MCL-JCV and Xiph each, and together), animation, real screen, generated screen, games. Each gets its mean, median, worst clip
  and count of wins, and a 95% interval of the mean from 10,000 bootstrap draws over its clips (seed 0).

### 4. The published baseline: Hu et al., ICIP 2024 (arXiv 2407.07395)

Amendment 1a made it a required baseline. **It cannot be run as published:** no code or weights were found, its streams are 10-bit H.265 and VVC, which
is not what we send, and it has a learned network at the sender that was trained with a stand-in for the codec. What can be compared fairly on our H.264 streams is its
receiver side and its size switching. Base: x264 medium low-delay. Every video is coded at full size, 2/3, 1/2 and 1/4 (sides rounded to even), shrunk and
enlarged with Lanczos; for each video the best points of all sizes together form the curve, as in the paper. Quality is always measured at full size.

| Curve | Sizes | What runs after decoding |
|---|---|---|
| B1 plain switching | all four | nothing but the enlargement; no network |
| B2 rebuilt network | full and 1/2 | their post-processor, rebuilt by us from their Figure 3, one set of weights per size |
| B3 ours with switching | all four | our frozen filters (light_fix on the smaller sizes), then the same enlargement |

- **The rebuild matches the paper in size:** 8,188 parameters (8.2K in the paper) and 506 multiply-adds per pixel (516 in the paper).
- **Its training, if approved:** the pairs our camera filter learned from (DAVIS, Vimeo-90K chunks 4 and 5) and, for 1/2 size, the stored pairs of our own
  upscaler; the pilot's loss and schedule shape; 4 hours for each of the two networks. If the last hour still adds more than 0.005 dB, that network trains 4 hours
  more, so that it is not held back. Measured speed: 36 steps/s with 64 crops of 256×256. It is trained and frozen before amendment 2 and is always called
  "our rebuild", never Hu et al.'s result.
- Their published savings (22.6% against H.265 on 4K video) are quoted only with the note that codec, video size and choice of settings differ.
- B2 is compared with our filter alone and with B3. It has no bar: if a network with 1/18 of our cost comes close, that is reported.
- B1 to B3 need every size coded in advance, so they are for stored video, not for live. The player is not claimed to support a change of size inside a stream.

**What the development videos already say (x264 low-delay, from gate H7's stored runs, full or half size):**

| Development set | Plain switching alone (B1) | Our filter alone (S4) |
|---|---|---|
| camera, 4 videos | −5.79% (all of it from SunBath, −23.6%) | −9.04% |
| screen, 4 clips | −1.59% | −4.42% |
| animation, 2 clips | **−16.32%** | −10.91% |

So on animation, coding at half size without any network saves more than our filter does over the whole range. In the streaming band it saved 0% and −1.7% on those two
clips, and nothing on three of the four camera videos. The two can be combined (B3), and whatever B1 gives is printed next to our result.

### 5. How it is run

- **Once.** The runner is written and tried on development and generated clips first (also 1078×2220, 15 frames/s and 29.97 frames/s). It can stop and go on.
- **Unread until complete:** its log shows progress only, no quality numbers. The result file is opened when every arm is finished.
- Every hybrid point uses the exact integer filter and the real bytes of every message. One stream of each group is also played in the browser on both graphics
  chips and compared frame by frame.
- **Time, from measured speeds** (12.6 s for a filter point of 96 frames at 1080p): two headline arms about 12 h, three reported arms 12 h, visual arm 6 h, size
  switching 7 h, x265, ladder, CBR and the rest 7 h. Together about **45 hours of computing**, one job at a time, so about five nights.
- **Disk:** 68 GB are free. About 21 GB of downloads, about 20 GB of extracted 4:2:0 frames, about 5 GB for the smaller sizes: at most about 46 GB.
  The coded streams would need up to about 85 GB more (estimate, mostly the points below CRF 20), so they are not kept: size and SHA-256 of each are stored.

### 6. The download list (nothing is downloaded before the user's yes)

| Set | What | Download |
|---|---|---|
| UVG, 7 | the 1080p 8-bit archives | 5.3 GB |
| MCL-JCV, 30 | the first 96 frames | about 9 GB |
| Fresh Xiph, 17 | the first 96 frames | 5.8 GB |
| Four films | 96 frames after the first 240 | about 1 GB (estimate) |
| **Total** | | **about 21 GB** |

After the download all 54 camera videos and the four films get the overlap check of part 1. UVG and MCL-JCV already passed it against the Vimeo
frames in November (`outputs/p12_audit2`: 21 candidates, all different scenes).

**A limit to state in the paper:** UVG and MCL-JCV were used in October and November to score our earlier neural codec, so they are not new to
the project. The hybrid filters were never trained, tuned or scored on them. The 17 Xiph videos, the real screen clips and the games are new to both.

**Then:** the runner, the rebuild's training, amendment 2 (SHA-256 of all weights, the exact clips and commands), and the one final run.

### Addendum (2026-12-29, after the user's "Yes, and train too" and before any training or test run)

The user approved the plan above, the download and the training. While building the network (`src/nvc/hybrid/rebuilt.py`,
`scripts/hybrid_rebuilt.py`) these details were fixed:

- **Enlargement for B2:** the paper enlarges bilinearly before its network, so B2 does too (the integer 2x enlargement our upscaler was measured
  against). B1 and B3 keep Lanczos, the stronger plain choice in the paper's Table 1.
- **B2 may leave its network out:** its curve is the best of its own points and B1's points at the same two sizes. This can only help the baseline.
- **Cost:** 506 multiply-adds per pixel by the counting of the paper's tool, which counts an enlarging layer at its output size. Counted the way
  our own filters are counted it is 403, against 9,072 for our camera filter (1/22). The text above says 1/18, which mixes the two ways.
- **Training data:** the full-size network sees camera video only, the same pairs as our camera filter; the half-size network sees our upscaler's pairs
  with their shares (70% camera, 15% screen, 15% animation). The full-size pairs with screen and animation frames were deleted earlier. On screen and animation
  the full-size baseline is therefore a network for camera video, as the paper's own is (photographs), and this is said wherever B2 is shown there.
- **The 4 extra hours,** if the last hour still added more than 0.005 dB on held-out crops: the same learning-rate shape once more (5e-4, a tenth of it in the last
  hour). At most 8 hours per network. The best held-out checkpoint counts, scored every 15 minutes on total squared error with 8-bit output.
- **Our own guesses,** because the paper does not say: ReLU after each 1x1 layer except the last, and a start at "no change".

### Result of the second download (2026-12-29, 13:41): all 58 files are as listed, none overlaps with the training data

- **Files:** 18.6 GB in `C:/hybrid_scratch/final_test` ({uvg,mcljcv,xiph,films}), all 8-bit 4:2:0, 1920×1080, real frame rate, 96 frames (300 for Bosphorus and
  Jockey). SHA-256 and sources are in `outputs/p22_final_test/originals.json`. The sources publish no checksums, so these are the only fingerprints. The
  UVG archives (5 GB) are kept in `_archives`.
- **Overlap:** 5,976 frames against 641,907 Vimeo hashes, all 6,208 DAVIS frames and 2,944 generated screen frames. On the frames stored here nothing
  is within 6 bits. Four clips have Vimeo candidates: sintel_trailer (45 frames), videoSRC08 (18), videoSRC06 (1) and blue_sky (1).
- **The four, compared with the pictures themselves** (`outputs/p22_final_test/check_candidates.py`): the hybrid filters learned from Vimeo chunks 4 and 5 only,
  and those frames are stored here. videoSRC06, videoSRC08 and blue_sky have no candidate in them. sintel_trailer has some in 15 clips there, with a correlation of at most
  0.21 where a match needs 0.90. **No clip is dropped.**
- **A limit found on the way:** by their brightness, about 45 of the 96 Sintel frames are a small title on black, or black. The rule "96 frames after the first 240"
  was fixed in the fair plan and stays; the animation group's mean is also given without this clip.
- 45 GB of disk space are left.

### The final test's program (2026-12-29, written before any video of the test was coded)

`scripts/final_test.py` runs the approved arms, `scripts/final_report.py` makes the tables. 902 jobs, 16,940 points, about 43 hours by the measured speeds. It scores with the same code as gate
S4 (`hybrid_savings.score_point`); the two older sender rules are left out because the shipped one does not depend on them. Reading
large streams is faster now, with the same result on 7 real streams and 4,000 random ones. It opens the test's videos only when
`configs/final_test.json` (amendment 2) exists and every weight, program, setting and clip still has the fingerprint written there. The log shows
progress only, and the report refuses to open while a job is missing.

**Details that the plan left open, fixed now:**

- **Encoder threads:** x264 and x265 always get 4 threads, because their streams depend on the number. All development streams were made that way.
- **Added points go down to CRF 2, not 0:** x264 at CRF 0 writes a lossless format that browsers do not play. Added points count for the streaming band
  only, never for the whole range.
- **1/2 size of the phone clip (1078×2220):** half of 1078 is odd, so the picture is first continued to 1080 columns by repeating the last one, and cut back
  after enlarging. The other sizes are rounded to even sides.
- **The filter for a smaller size follows the frozen rule by height:** light_fix at 720 lines or less. The phone clip still has 1480 and 1110 lines at 2/3
  and 1/2, so it keeps full_fix there. The sentence "light_fix on the smaller sizes" above is right for all other clips.
- **MS-SSIM** is measured on luma by FFmpeg's libvmaf, averaged over the frames and turned into dB as −10·log10(1 − mean).
- **Constant bitrate:** the four targets are scaled with the frame rate, not with the picture size. The bitrate error counts the messages.
- **The report lists by name** every clip that loses, every clip whose streaming band is narrower than 1 dB, and every clip where the two BD-rate methods differ by more
  than 3 points.
- **A job that fails** is written to the log and the run goes on; the test then counts as not complete until it is repaired and finished.

**Tried so far:** 16 tests and one rehearsal of all kinds of jobs, on small generated clips on the processor. **Not tried yet:** the graphics card. That waits for
the training and then starts by itself (`outputs/p22_final_test/run_trial.sh`): development videos must give gate S4's stored numbers again, then the other kinds of
jobs, then full-size generated clips with 1078×2220, 15, 23.976 and 29.97 frames/s. The browser check of the odd-sized stream follows.
