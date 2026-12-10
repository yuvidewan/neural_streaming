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
