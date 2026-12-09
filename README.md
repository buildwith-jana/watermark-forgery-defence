# A Content-Bound Cryptographic Defence Against Watermark Forgery in Deep-Learning-Based Video Watermarking

**M.Tech Dissertation — Preliminary (Phase I) Work**

- **Author:** Chikka Srujanavani (P25IS004)
- **Supervisor:** Dr. Sankita J. Patel
- **Department:** Computer Science and Engineering, Specialization in Information Security and Privacy
- **Institute:** Sardar Vallabhbhai National Institute of Technology (SVNIT), Surat
- **Session:** 2026–2027

---

## Abstract

The rapid rise of AI-generated video has made content provenance a pressing security concern, and
invisible watermarking is a leading mechanism for marking and later detecting synthetic media.
Deep-learning video watermarks such as **VideoSeal** achieve high capacity and robustness, but recent
work — notably the **VideoMarkBench** benchmark — shows they are highly vulnerable to *watermark
forgery*: an attacker can make an unwatermarked or malicious video verify as a genuinely watermarked
one, causing false attribution. This happens because current detectors check only whether the correct
bits are present, not whether the watermark *belongs to* the video carrying it.

This work proposes a **training-free, content-bound, key-protected** watermarking scheme for
pre-trained video watermarks. Each video segment carries a message built from a perceptual-hash
content fingerprint, an owner identifier, and a keyed cryptographic tag (**HMAC-SHA256**), verified by
a forgery-aware aggregation rule. As a preliminary step, the content-binding and verification core has
been implemented and demonstrated on a real AI-generated video clip under a hash-collision forgery
attack.

## Problem and approach

- **Problem:** pre-trained deep-learning video watermarks are forgeable because the watermark is not
  tied to the content it sits on.
- **Proposed defence:** bind each watermark to (a) a perceptual-hash fingerprint of the content and
  (b) a secret key, via an HMAC tag, with a forgery-aware temporal aggregation rule.
- **Base paper / tools:** VideoMarkBench (benchmark) and VideoSeal (pre-trained video watermark).

## Preliminary results (on a real AI video)

| Measurement | Result | Meaning |
|---|---|---|
| VideoSeal bit accuracy | **0.996** | watermark recovered near-perfectly |
| VideoSeal PSNR | **49.6 dB** | watermark is imperceptible |
| VideoSeal SSIM | **0.997** | image structure preserved |
| Collision forgery — **keyless** binding | **100% forged** | a public fingerprint is unsafe |
| Collision forgery — **keyed** binding | **0% forged** | the proposed defence blocks every forgery |
| Genuine video after JPEG / noise / blur / resize / frame-drop | **accepted** | the defence stays usable |

![Preliminary results](figures/results.png)

*Figure: security (forgery success), usability, genuine-vs-forged separation, and threshold choice,
over 30 trials on a real AI clip.*

## Repository structure

```
.
├── code/            content-binding + hash-collision demo
│   ├── content_binding_demo.py   core: fingerprinting, HMAC tag, attacks, verification
│   └── run_real.py               30-trial experiment on a real AI clip -> results figure
├── report/          preliminary report (PDF + Word)
├── presentation/    defence presentation (PDF + Beamer source + images)
├── figures/         pipeline and results figures
├── requirements.txt
├── LICENSE
└── README.md
```

## How to run the code

> A GPU is only needed for the VideoSeal embedding experiment (run on Google Colab / Kaggle).
> The content-binding and hash-collision demo below runs on CPU.

```bash
# 1. install dependencies
pip install -r requirements.txt

# 2. run the content-binding demo on a video of your choice
python code/content_binding_demo.py --genuine path/to/ai_clip.mp4

# 3. reproduce the 30-trial experiment and regenerate the results figure
python code/run_real.py
```

The VideoSeal embedding/extraction step (bit accuracy 0.996, PSNR 49.6 dB) was run on a GPU via Google
Colab/Kaggle using the official VideoSeal package:
`pip install git+https://github.com/facebookresearch/videoseal`

## Status and next steps

This is **preliminary (Phase I)** work. The content-binding layer is validated in isolation on one
real clip; the planned work is:

- integrate the content-bound message through the VideoSeal encoder/decoder (with error correction);
- evaluate the full system under VideoMarkBench, WMCopier and WmForger attack suites;
- test an adaptive hash-collision attack against the keyed binding and harden if needed;
- characterise the security–robustness–quality trade-off and set the operating threshold on more data.

## Acknowledgements

This work builds on publicly released research: the **VideoSeal** model (Fernandez et al.) and the
**VideoMarkBench** benchmark and VideoMarkData videos (Jiang et al.), and the open-source Python,
PyTorch, OpenCV and SciPy ecosystems.
