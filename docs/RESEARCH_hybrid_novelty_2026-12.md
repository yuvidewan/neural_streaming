# Gate H0: is the hybrid new? (2026-12-09)

Gate H0 of `docs/PLAN_hybrid.md`. The bar, fixed before the check: no published work already
shows a universal (not per-video) post-filter for H.264 at ≤ 10,000 MAC/pixel, real time on
integrated GPUs, with a fair BD-rate gain as large as ours (−8.28% against x264 low-delay).

**Result: passed.** Nothing found meets all of it. But every single part of the idea exists
somewhere, so the contribution is the combination and the evidence, not the idea.

## Closest work found

| Work | What it is | How it differs from ours |
|---|---|---|
| Hu, Zhang, Guleryuz, Mukherjee, Wang, "Standard compliant video coding using low complexity, switchable neural wrappers", ICIP 2024, [arXiv 2407.07395](https://arxiv.org/abs/2407.07395) | one universal pre/post network pair around x265 (medium) and VVenC; 516 MAC/pixel, 8.2K parameters; the encoder picks a downsampling ratio and pre-filter per video (4 bits) by trying all and keeping the best PSNR; −22.6% BD-rate against HEVC on 4K UVG, −9.3% against VVC | HEVC and VVC, not H.264; 4K, where most of the gain comes from coding at a lower resolution (post-filter alone with downsampling −18.1%); choice per video, not per frame; speed only on an RTX 3060 (7.7 ms per 1080p frame); no integer or browser work. **The closest work, and a strong baseline: its downsampling idea is not in our plan** |
| VSEI (ITU-T H.274) neural-network post-filter SEI messages, NNPFC and NNPFA, completed 2023 ([Nokia, Aug 2023](https://www.nokia.com/blog/ai-boosts-versatile-video-coding/)); a 2023 MPEG report says they were added to AVC, HEVC and VVC ([MPEG 143 report](https://multimediacommunication.blogspot.com/2023/08/mpeg-news-report-from-143rd-meeting.html)) | standard syntax for an encoder to describe post-filters and pick one per picture | the signalling idea is standard, so ours is not new; we should use this syntax rather than a private message (amendment 1b decides, after reading the H.274 and H.264 texts) |
| Santamaria et al., EUVIP 2022, as summarised by Nokia (same blog) | post-filters "with a complexity suitable for real-time operation in current consumer products" give about 8% bitrate reduction on VVC; about half of that comes from fine-tuning per video | VVC; half the gain needs per-video overfitting; our −8.28% is a universal model on H.264, a weaker base codec, so it is not directly comparable |
| Nokia public NNPF software, July 2026 ([blog](https://www.nokia.com/blog/from-standards-to-public-software-nokia-advances-ai-enhanced-video-for-all/), [code](https://github.com/nokia/fraunhoferhhi-vvdec/blob/master/nnpf/README.md)) | VVC decoder + NNPF SEI + real-time inference through OpenVINO on consumer hardware; with weight updates sent per video: −2.93% Y PSNR, −5.15% VMAF against VTM anchors (first 64 pictures) | VVC; per-video weight updates; OpenVINO (Intel only), not a browser; no integer cross-vendor claim found |
| NAS (OSDI 2018), NEMO (MobiCom 2020), LiveNAS (SIGCOMM 2020) | client-side super-resolution for streaming, with content-aware models trained per video or online | per-content models; much heavier networks; not an encoder-signalled filter with a "never worse" choice |
| Qu et al., [arXiv 2311.13616](https://arxiv.org/abs/2311.13616) | online quality enhancement with look-up tables; +0.49 dB at QP 37 on HEVC low-delay; 40.5 fps at 720p on an RTX 3090 | HEVC; 228 MB of tables; desktop GPU |
| Ma et al. (Amazon), [arXiv 2401.14641](https://arxiv.org/abs/2401.14641) | 22K-parameter artifact removal + super-resolution, quantisation-aware (12-bit) | no BD-rate, no speed, no bit-exactness claim |
| NVIDIA RTX Video Super Resolution, browser WebGPU upscalers on GitHub | post-processing of browser video | closed or hobby work; no signalled level, no measured coding gain |

## What this means for the plan

1. **The paper cannot claim the idea** (a signalled neural post-filter, or real-time
   post-filtering). What it can claim, if the gates pass, is the measured combination: H.264,
   which every browser plays; a universal filter under 10,000 MAC/pixel; bit-identical integer
   output on every GPU vendor; real time in a browser on integrated GPUs; a live sender; and a
   pre-registered evaluation across camera, screen and animation content and an encoder never
   trained on. That is a systems contribution. ACM Multimedia or a systems venue fits it better
   than ICCV.
2. **Hu et al. must be a baseline.** A reviewer will ask why we do not also code at a lower
   resolution. Proposal for the user (not part of the approved plan): add a resolution mode, in
   which the sender may code a 2-second segment at a lower resolution and the filter also
   upscales, inside the same 10,000 MAC per output pixel. At 1 to 3 Mbps for 1080p this is
   likely to be worth much more than the filter alone.
3. **Use the standard SEI syntax** (NNPFC/NNPFA) if the H.264 text allows it.

Not checked here (no access): the full texts of H.274 V4 and H.264's latest edition, and Nokia's
EUVIP 2022 paper. They are read before amendment 1b fixes the SEI format.
