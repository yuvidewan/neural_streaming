# Requirements: what "done" means (2026-11-26)

This is the written definition of the goal. Every plan says which requirements it moves. Every
result is checked against the whole list, and an unmet requirement is reported as a blocker, not
a footnote. A requirement is added here the moment it is found, before any work that depends on
it.

The user's choices (2026-11-26) set the targets:
- **Decoding devices:** any PC with a GPU, integrated graphics included. Changed on 2026-11-26
  from "any PC, including PCs without a GPU" after conflict C1 (below).
- **Use:** live streaming.
- **Content:** camera video, screen sharing and text, and animation and games.

Status key: **fails**, **untested**, **partial**, **met**. Measurements quoted are from
`docs/FLAW_CHECK_2026-11-26.md` and from the checks run on 2026-11-26.

## Open conflicts (decide before v2 work starts)

**C1. Decoder cost: resolved on 2026-11-26.** Real-time 1080p at 30 frames/s means decoding 62
million pixels per second. This laptop's CPU runs our network at about 125 billion multiply-adds
per second, which allows only about 2,000 multiply-adds per pixel. Our decoder is about 300 times
over that, and DCVC-RT's (about 172,000 per pixel) about 86 times. No known trained neural video
codec is that cheap and beats H.264, so the user widened R7 from "no GPU" to "any GPU, integrated
graphics included".

Integrated GPUs differ a lot. This laptop's own Intel UHD Graphics (the small iGPU of the HX
chips) is close to CPU class, about 3,000 multiply-adds per pixel at 1080p30. A mainstream Intel
Iris Xe (about 2 TFLOPS in 16-bit) allows about 10,000, and an AMD Radeon 780M about 35,000, at
realistic efficiency. The budget is therefore fixed as:

- **The whole decoder, at most 10,000 multiply-adds per pixel** (temporal context, entropy
  parameters and reconstruction together, per P-frame and per I-frame).
- That gives real-time 1080p30 on an Iris Xe-class iGPU and real-time 720p30 on weaker iGPUs like
  this laptop's UHD Graphics.
- DCVC-RT's decoder would have to be about 17 times lighter, and ours about 40 times.
- Measured in three ways:
  - the exact count (PyTorch's FLOP counter);
  - real-time frames per second at 720p on this laptop's UHD Graphics through DirectML;
  - before any final claim, 1080p on a real Iris Xe-class or Radeon-iGPU machine (none is
    available yet).

This is a heavy constraint on compression. Whether a decoder this light can beat H.264 is the
main research risk of v2, and the plan has to test it early.

**C2. Content against training data.** Every model so far was trained on Vimeo-90K camera footage,
and every test set is camera footage. R6 needs screen, text, animation and game content in both
training and testing.

**C3. Low bitrates against our rate range.** Our lowest 1080p point is 2.4 to 3.3 Mbps. Streaming
ladders go down to about 0.4 Mbps at lower resolutions (R3).

## Requirements

From 2026-12-09 the codec being built is the hybrid: H.264 plus a learned filter of at most
10,000 multiply-adds per pixel (`docs/PLAN_hybrid.md`, which maps every row below to a gate). The
statuses below describe the old fully learned codec, except where a row says "hybrid".

| # | Requirement | How it is measured | Status today | Covered by |
|---|---|---|---|---|
| R1 | Beats H.264 on PSNR on every test video, over the full range and in the streaming band | `docs/PLAN_fair_eval.md` protocol: original YUV to the anchors, YUV PSNR, x264 medium `-tune psnr`, per-video BD-rate | **fails**: fair RGB check vs x264 4:4:4 is +37% (UVG), +62% (MCL-JCV), +64% (DAVIS) per video; YUV protocol not yet run. **Hybrid pilot (2026-12-09):** −8.28% against plain x264 low-delay on the 4 UVG development videos, 4 of 4 won; development only, not a claim; +39.2% against x264 default, which the hybrid has not been built on yet | `docs/PLAN_hybrid.md` gates H1, H4 and the final test |
| R2 | Beats H.264 on what viewers see: VMAF per video, against x264 with its default visual tuning | VMAF (and MS-SSIM) per video, same protocol | **untested** | fair eval amendment 1, check A |
| R3 | Codes and wins at every rung of a live-streaming ladder (typical, at 30 frames/s): 1080p 3–8 Mbps, 720p 1.5–4, 480p 0.8–1.5, 360p 0.4–0.8 | per-rung BD-rate in the bitrate window | **fails / untested**: only 1080p tested; lowest point 2.4–3.3 Mbps; 720p, 480p, 360p never coded | fair eval (1080p band) and amendment 1, check B (720p, 480p, 360p); v2 |
| R4 | Any frame size: 360p to 4K, landscape and portrait, sizes not divisible by 16 | encode and decode exact at each size; memory fits the target device | **fails**: crashes when a side does not divide by 16; a 4K frame needs 10.8 GiB (8 GiB card), 34 s per frame | fair eval adds padding (amendment 1 check B codes 854×480); v2 needs tiling or a lighter model |
| R5 | Frame rates 24 to 60 (and 120) | coded and scored at real frame rate | **partial**: 24–120 coded at 1080p; rate control missing (R11) | |
| R6 | Content: camera video, screen sharing and text, animation and games, each with its own test set | per-category BD-rate and win counts on sets fixed before use | **fails / untested**: camera only, in training and testing | fair eval amendment 1, check C (4 animated films, 4 generated screen clips); games still to choose; v2 training data |
| R7 | Decodes in real time on any PC with a GPU, integrated graphics included: decoder at most 10,000 multiply-adds per pixel; 1080p30 on an Iris Xe-class iGPU, 720p30 on weaker iGPUs | exact multiply-add count; frames/s at 720p on this laptop's UHD Graphics (DirectML); 1080p on an Iris Xe or Radeon iGPU machine before any final claim | **fails**: decoder about 400,000 multiply-adds per pixel, 2 frames/s at 1080p on the RTX 5060, about 0.1 frames/s on the CPU. **Hybrid:** filter 9,072 multiply-adds per pixel, 207 frames/s at 1080p on the RTX 5060 (fp16, PyTorch). Gate H3 (2026-12-10), integer filter in the browser: the RTX passes 1080p60 (0 of 3,600 dropped), but this laptop's 16-EU UHD **fails** 720p30 (28.1% dropped). A light filter for 720p and below (4,320 multiply-adds per pixel) and a faster-decoder rule follow (plan decision record) | `docs/PLAN_hybrid.md` gates H2, H3 |
| R8 | Encodes in real time on the streamer's PC (assumed: a PC with a consumer NVIDIA GPU such as an RTX 3060), with under 2 s of delay | encode frames/s and delay at 1080p | **fails**: 0.8 frames/s at 1080p. **Hybrid:** the sender's 15-level search runs at 10 frames/s at 1080p on the RTX 5060 | `docs/PLAN_hybrid.md` gates H1, H6 |
| R9 | Decodes to identical frames on every device and software version, NVIDIA, Intel and AMD GPUs included | bit-identical decode on a second machine, on the CPU and on an integrated GPU | **fails**: same GPU only (CPU 0 of 10). **Hybrid (gate H2, 2026-12-10):** the integer filter in WebGPU gives bit-identical pictures on the Intel UHD and the RTX 5060 on all 4,992 development frames; AMD and a second machine untested. It costs quality: −6.38% against the float filter's −8.28% | v2 amendment 1; the integer arithmetic has to give the same result through DirectML on Intel and AMD as through CUDA |
| R10 | Handles scene cuts | the cut clips of the fair eval; an I-frame (or equivalent) at cuts | **fails**: fixed I-frame every 30 frames, never measured | fair eval measures; v2 |
| R11 | Rate control: holds a target bitrate with a buffer limit (CBR or capped VBR) | bitrate error and buffer use on streaming clips | **fails**: five fixed quality points | v2 |
| R12 | Damaged data is detected, and a viewer can join or resync at a random-access point at least every 2 s | checksums per frame; join a stream mid-way | **partial**: I-frames every 30 frames; no checksum | v2 |
| R13 | 8-bit 4:2:0 BT.709 in and out (the live-streaming format) | YUV in and out, scored in YUV | **partial**: works only in RGB, converted at both ends | fair eval measures the cost; v2 should code YUV directly |
| R14 | Claims are made only under the fair protocol, on video never used for any choice | fresh sets fixed before work starts | **partial**: protocol written, not run; fresh camera set fixed (22 Xiph); no fresh screen or animation sets | fair eval; v2 gate 6 |
| R15 | Models and code can be rebuilt and shipped: weights versioned and backed up, a decoder that installs on another PC | release artefacts; a clean-machine install test | **fails**: 346 MB of weights only on this laptop; never installed elsewhere | to plan |
| R16 | 10-bit and HDR video | | **not required now**, listed as a known gap | |
| R17 | Training data licensed for the intended use | licence check of each dataset | **partial**: Vimeo-90K is research-only, fine for research, not for a product | to check before any release |
| R18 | Viewers can play it: a player people can install, or run in a web browser through WebGPU. Browsers and streaming platforms play only H.264, HEVC, VP9 and AV1 | play a stream on a PC that never had Python or PyTorch installed | **fails**: decoding needs Python, PyTorch and CUDA; there is no player | to plan |
| R19 | Stream timing: timestamps and the frame rate are in the stream, so video stays in sync with audio and plays at the right speed; segments start with an I-frame for adaptive streaming | sync check against an audio track; segment cut at every I-frame | **fails** for the old codec: the `.nvct` format carries no timestamps and no frame rate. **Hybrid (2026-12-24): the timing is met in the browser player** (`docs/PLAN_hybrid.md`, "MP4 files"): times come from MPEG-TS or MP4, and in the MP4 checks every judged frame was drawn within 3 ms of its sound on both chips. Not built: cutting segments for adaptive streaming | v2 bitstream |
| R20 | A damaged or malicious stream is rejected without crashing or reading out of bounds (the C range coder and the parser included) | fuzz test: millions of mutated streams, no crash, no memory error | **untested** for the old codec's C range coder. **Hybrid (2026-12-24): met in the browser player for its readers and recovery:** 2 million damaged streams, none crashed or hung; 4,000 through the browsers' real decoders, right again from the next keyframe; the relay took 20,000. Not covered: faults inside the browser's own decoders, Firefox and Safari | fair eval amendment 1, check D; `docs/PLAN_hybrid.md`, "Broken streams" |
| R21 | Real-time encoding while the streamer's GPU also runs a game or screen capture | encode frames/s at 1080p with a fixed GPU load running | **untested** (our encoder is not real time even with the GPU to itself) | v2 gate 4 |
| R22 | Old streams keep decoding after the models change: every stream names its model version, and the player keeps or fetches that version | decode a stream made with an older model after an update | **partial**: streams carry 8-byte model identities and the decoder refuses a mismatch; there is no versioned model store. **Hybrid (2026-12-23): met on this laptop.** Each stream names its filter version and the player keeps every released one (`web/hybrid/models.json`); after two filters were replaced, streams made with the old ones still play exactly, frame by frame | with R15 |

## How this list is used

- A plan states which R-numbers it moves and how it will measure them.
- A result is never quoted without the status of R1, R2, R7 and R9 next to it.
- **Stop rule (the user, 2026-11-27):** the moment any evidence suggests the current plan cannot
  reach these requirements (a budget conflict, a result far off the needed trend, literature
  showing nobody has done it), work on that plan stops right there, and the plan is changed
  together with the user before anything else runs.
- 2026-11-26: R18 to R22 added after thinking through live streaming from capture to the
  viewer's screen (playback, timing, damaged streams, a shared GPU, model versions).
- 2026-11-26: R7 widened from CPU-only to any GPU, integrated included, with a 10,000
  multiply-add per pixel decoder budget (C1).
- 2026-12-09: the hybrid pilot passed (GO); the hybrid becomes the codec being built
- 2026-12-10: gates H2 and H3 on the pilot model. Integer filter bit-exact on Intel and NVIDIA, but −6.38% instead of −8.28% (H2 quality failed); 720p30 fails on this laptop's Intel GPU. The user chose to keep exact integer decoding (train integer-aware from the start) plus a light filter for 720p and below and a faster-decoder rule
  (`docs/PLAN_hybrid.md`). Its proposed R1 comparison rule (hybrid on base X against plain X)
  needs the user's approval before it is used.
- Any requirement that turns out wrong or missing is fixed here first, with the date.
