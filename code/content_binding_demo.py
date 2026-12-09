#!/usr/bin/env python3
"""
Content-bound video watermark vs. hash-collision forgery  --  complete demo
===========================================================================
Demonstrates, on ONE real video, why a KEYED content-bound watermark resists a
forgery that defeats a KEYLESS one.

What is real here:
  * perceptual-hash content fingerprint (naive, keyless) and a KEYED fingerprint,
  * a real cryptographic tag  HMAC-SHA256(secret_key, fingerprint || owner_id),
  * the full verification logic (content match AND tag authenticity),
  * a white-box hash-collision attack and a content-transplant attack.

What is NOT run here (needs a GPU + model download):
  * the actual VideoSeal embedding/extraction of the message into pixels.
    The message that WOULD be embedded is built in full; see embed_with_videoseal()
    for the exact VideoSeal calls to enable on your own machine with --use-videoseal.

Usage
-----
  # on your AI-generated video:
  python3 content_binding_demo.py --genuine my_ai_video.mp4
  # optionally supply the attacker's own clip (else a synthetic one is made):
  python3 content_binding_demo.py --genuine my_ai_video.mp4 --attacker other.mp4
  # on a self-contained synthetic sample (no input needed):
  python3 content_binding_demo.py

Outputs (in --outdir): genuine.mp4, forgery_raw.mp4, forgery_collision.mp4,
forgery_transplant.mp4, result.png, metrics.json
"""
import argparse, os, json, hmac, hashlib
import numpy as np, cv2, imageio.v2 as imageio
from scipy.fft import dctn, idctn

# ----------------------------------------------------------------- config
SIDE      = 8          # naive pHash: 8x8 low-freq block  -> 64 bits
KSIDE     = 16         # keyed hash:  16x16 low-freq feature (255 coeffs)...
KCOEFFS   = KSIDE * KSIDE - 1
NBITS_K   = 63         # ...secretly projected to 63 bits (comparable to naive's 64)
MAXF      = 48         # cap frames read (keeps it fast)

# ----------------------------------------------------------------- video io
def read_video(path, maxf=MAXF):
    rd = imageio.get_reader(path)
    frames = []
    for i, f in enumerate(rd):
        if i >= maxf: break
        if f.ndim == 2: f = np.stack([f]*3, -1)
        frames.append(f[..., :3][..., ::-1])          # RGB->BGR
    rd.close()
    fr = np.stack(frames)
    H, W = fr.shape[1:3]
    s = 256 / max(H, W)                                # normalise size
    if s < 1:
        fr = np.stack([cv2.resize(x, (int(W*s), int(H*s))) for x in fr])
    return fr

def write_video(frames, path, fps=12):
    imageio.mimwrite(path, [f[..., ::-1] for f in frames], fps=fps, codec="libx264",
                     pixelformat="yuv420p", macro_block_size=None, output_params=["-crf", "16"])

def synth(kind, H=240, W=240, NF=24):
    out = []
    for t in range(NF):
        img = np.zeros((H, W, 3), np.float32); yy, xx = np.mgrid[0:H, 0:W]
        if kind == "genuine":
            img[..., 2] = 60 + 150*xx/W; img[..., 1] = 30 + 90*yy/H
            img += 45*np.sin(2*np.pi*(xx+yy)/55)[..., None]
            cv2.circle(img, (int(40+t*6), int(H*0.5+30*np.sin(t/3))), 34, (250,250,250), -1)
        else:
            img[..., 1] = 70 + 130*yy/H; img[..., 0] = 40 + 120*xx/W
            img += 45*np.sin(2*np.pi*xx/38)[..., None]
            cv2.rectangle(img, (0,40), (W,95), (210,60,60), -1)
            cv2.rectangle(img, (int(30+t*5),120), (int(30+t*5)+70,210), (20,140,240), -1)
        out.append(np.clip(img,0,255).astype(np.uint8))
    return np.stack(out)

# ----------------------------------------------------------------- hashing
def mean_gray32(frames):
    g = cv2.cvtColor(frames.mean(0).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (32,32), interpolation=cv2.INTER_AREA).astype(np.float64)

def dct_block(m, side):
    return dctn(m, norm="ortho")[:side, :side].flatten()

def naive_fp(frames):                               # keyless standard pHash (public)
    L = dct_block(mean_gray32(frames), SIDE); return L > np.median(L)

def keyed_fp(frames, key):                          # secret-key fingerprint
    R = np.random.default_rng(key).standard_normal((NBITS_K, KCOEFFS))
    c = dct_block(mean_gray32(frames), KSIDE)[1:]
    c = (c - c.mean()) / (c.std() + 1e-9)
    y = R @ c; return y > np.median(y)

def hamming(a, b): return int(np.sum(np.asarray(a) != np.asarray(b)))

# ----------------------------------------------------------------- crypto tag
def make_tag(fp_bits, owner_id, secret_key):
    """Real cryptographic binding: HMAC-SHA256(secret_key, fingerprint || owner)."""
    payload = np.packbits(np.asarray(fp_bits, np.uint8)).tobytes() + owner_id.encode()
    return hmac.new(str(secret_key).encode(), payload, hashlib.sha256).hexdigest()

def build_watermark(frames, owner_id, secret_key, keyed):
    """The message that VideoSeal would embed: fingerprint + owner + crypto tag."""
    fp = keyed_fp(frames, secret_key) if keyed else naive_fp(frames)
    return {"fingerprint": np.asarray(fp, int).tolist(), "owner_id": owner_id,
            "tag": make_tag(fp, owner_id, secret_key), "keyed": keyed}

def verify(frames, watermark, secret_key, threshold):
    """Verifier accepts only if BOTH checks pass."""
    fp_stored = np.asarray(watermark["fingerprint"], bool)
    tag_ok = hmac.compare_digest(
        watermark["tag"], make_tag(fp_stored, watermark["owner_id"], secret_key))
    fp_now = keyed_fp(frames, secret_key) if watermark["keyed"] else naive_fp(frames)
    dist = hamming(fp_stored, fp_now)
    content_ok = dist <= threshold
    return {"tag_ok": bool(tag_ok), "content_bits_diff": dist,
            "content_ok": bool(content_ok), "ACCEPTED": bool(tag_ok and content_ok)}

# ----------------------------------------------------------------- attacks
def _apply(frames, delta32):
    d = cv2.resize(delta32, frames.shape[1:3][::-1], interpolation=cv2.INTER_CUBIC)[..., None]
    return np.clip(frames.astype(np.float64) + d, 0, 255).astype(np.uint8)

def attack_collision(B, target_naive_fp, margin=0.06, iters=80):
    """White-box collision: push B's 8x8 low-freq coeffs across the median to match
    the (public) naive fingerprint of A, with minimal change."""
    m = mean_gray32(B); D = dctn(m, norm="ortho"); L = D[:SIDE,:SIDE].flatten().copy()
    tgt = np.asarray(target_naive_fp, bool)
    for _ in range(iters):
        med = np.median(L); wrong = (L > med) != tgt
        if not wrong.any(): break
        step = margin * (np.std(L) + 1e-6)
        for i in np.where(wrong)[0]: L[i] = med + (step if tgt[i] else -step)
    D[:SIDE,:SIDE] = L.reshape(SIDE,SIDE)
    return _apply(B, idctn(D, norm="ortho") - m)

def attack_transplant(B, A, k=16):
    """Copy A's k×k low-freq content into B (defeats even a keyed hash, but visibly)."""
    mB, mA = mean_gray32(B), mean_gray32(A)
    DB, DA = dctn(mB, norm="ortho"), dctn(mA, norm="ortho")
    DB[:k,:k] = DA[:k,:k]
    return _apply(B, idctn(DB, norm="ortho") - mB)

def psnr(a, b):
    mse = np.mean((a.astype(np.float64)-b.astype(np.float64))**2)
    return float("inf") if mse == 0 else round(20*np.log10(255/np.sqrt(mse)), 1)

# ----------------------------------------------------------------- VideoSeal hook
def embed_with_videoseal(frames, message_bits):
    """Enable on a machine with GPU + `pip install videoseal`. Reference calls:

        import torch, videoseal
        from videoseal.utils.cfg import setup_model_from_model_card
        model = setup_model_from_model_card("videoseal_1.0")   # 256-bit
        vid = torch.from_numpy(frames[..., ::-1]/255.).permute(0,3,1,2).float()
        msg = torch.tensor(message_bits)[None]                  # pad/truncate to nbits
        out = model.embed(vid, msg, is_video=True)
        wm_frames = (out['imgs_w'].permute(0,2,3,1).numpy()[..., ::-1]*255).astype('uint8')
        # extraction: model.extract_message(vid_w, aggregation='avg', is_video=True)
    """
    raise NotImplementedError("Run with --use-videoseal on a GPU machine (see docstring).")

# ----------------------------------------------------------------- figure
def make_figure(vids, metrics, threshold, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    order = ["genuine","raw","collision","transplant"]
    titles = ["A: genuine (registered)","B: raw forgery",
              "B': collision attack","B'': content transplant"]
    fig = plt.figure(figsize=(12.5, 7.6))
    fig.suptitle("Content-bound watermark vs. hash-collision forgery",
                 fontsize=14, fontweight="bold")
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1, 1.1], hspace=0.4, wspace=0.25)
    for i, k in enumerate(order):
        ax = fig.add_subplot(gs[0, i]); ax.imshow(vids[k][len(vids[k])//2][..., ::-1]); ax.axis("off")
        ax.set_title(titles[i], fontsize=10, fontweight="bold")
    ax = fig.add_subplot(gs[1, :])
    sc = [m for m in metrics if m["scenario"] != "genuine"]
    x = np.arange(len(sc)); w = 0.38
    nd = [m["keyless_binding"]["content_bits_diff"] for m in sc]
    kd = [m["keyed_binding"]["content_bits_diff"] for m in sc]
    ax.bar(x-w/2, nd, w, color="#c0392b", label="Keyless binding")
    ax.bar(x+w/2, kd, w, color="#1b5e20", label="Keyed binding (secret key)")
    ax.axhline(threshold, ls="--", color="k", lw=1)
    ax.text(len(sc)-0.5, threshold+0.4, f"match threshold = {threshold}", fontsize=8, ha="right")
    for xi, m in enumerate(sc):
        for dx, b in ((-w/2, m["keyless_binding"]), (w/2, m["keyed_binding"])):
            ax.annotate("FORGED" if b["ACCEPTED"] else "safe",
                        (xi+dx, b["content_bits_diff"]+0.5), ha="center", fontsize=8,
                        color=("#c0392b" if dx < 0 else "#1b5e20"),
                        fontweight="bold" if b["ACCEPTED"] else "normal")
    ax.set_xticks(x); ax.set_xticklabels(
        [f'{m["scenario"]}\nPSNR {m["psnr_vs_attacker"]} dB' for m in sc], fontsize=9)
    ax.set_ylabel("Fingerprint bits different from A"); ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Lower bar = looks like A to the verifier;  <= threshold AND valid tag = forgery accepted",
                 fontsize=10)
    fig.savefig(out, dpi=130, bbox_inches="tight"); plt.close(fig)

# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--genuine"); ap.add_argument("--attacker")
    ap.add_argument("--outdir", default="cb_out"); ap.add_argument("--owner-id", default="OWNER-01")
    ap.add_argument("--key", type=int, default=20261203); ap.add_argument("--threshold", type=int, default=16)
    ap.add_argument("--use-videoseal", action="store_true")
    a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True)
    op = lambda n: os.path.join(a.outdir, n)

    A = read_video(a.genuine) if a.genuine else synth("genuine")
    B = read_video(a.attacker) if a.attacker else synth("attacker")
    write_video(A, op("genuine.mp4")); write_video(B, op("forgery_raw.mp4"))
    A = read_video(op("genuine.mp4")); B = read_video(op("forgery_raw.mp4"))   # measure on saved mp4

    if a.use_videoseal:
        embed_with_videoseal(A, build_watermark(A, a.owner_id, a.key, keyed=True)["fingerprint"])

    # Owner registers A under both a keyless and a keyed content-bound watermark.
    wm_keyless = build_watermark(A, a.owner_id, a.key, keyed=False)
    wm_keyed   = build_watermark(A, a.owner_id, a.key, keyed=True)

    # Attacker (who holds genuine A's watermark) tries to forge it onto their video.
    B_collision  = attack_collision(B, wm_keyless["fingerprint"])   # cheap, invisible-ish
    B_transplant = attack_transplant(B, A)                          # strong, visible
    write_video(B_collision,  op("forgery_collision.mp4"))
    write_video(B_transplant, op("forgery_transplant.mp4"))
    vids = {"genuine": A, "raw": B,
            "collision":  read_video(op("forgery_collision.mp4")),
            "transplant": read_video(op("forgery_transplant.mp4"))}

    def assess(name, V):
        # Forger replays A's stored watermark (valid tag) on video V.
        return {"scenario": name, "psnr_vs_attacker": psnr(B, V),
                "keyless_binding": verify(V, wm_keyless, a.key, a.threshold),
                "keyed_binding":   verify(V, wm_keyed,   a.key, a.threshold)}

    metrics = [{"scenario": "genuine", "psnr_vs_attacker": None,
                "keyless_binding": verify(A, wm_keyless, a.key, a.threshold),
                "keyed_binding":   verify(A, wm_keyed,   a.key, a.threshold)},
               assess("raw",        vids["raw"]),
               assess("collision",  vids["collision"]),
               assess("transplant", vids["transplant"])]
    json.dump({"threshold": a.threshold, "owner": a.owner_id, "metrics": metrics},
              open(op("metrics.json"), "w"), indent=2)
    make_figure(vids, metrics, a.threshold, op("result.png"))

    print(f"\nRegistered genuine video A under owner '{a.owner_id}' (threshold {a.threshold} bits)\n")
    print(f"{'scenario':12} | {'keyless binding':24} | {'keyed binding':24} | PSNR")
    print("-"*82)
    for m in metrics:
        genuine = m["scenario"] == "genuine"
        def f(r):
            if genuine: v = "accepted (correct)" if r["ACCEPTED"] else "WRONGLY REJECTED"
            else:       v = "FORGERY ACCEPTED" if r["ACCEPTED"] else "blocked"
            return f"{v:18} d={r['content_bits_diff']:2}"
        print(f"{m['scenario']:12} | {f(m['keyless_binding']):24} | {f(m['keyed_binding']):24} | {m['psnr_vs_attacker']}")
    print(f"\nFiles written to: {a.outdir}/  (result.png, metrics.json, *.mp4)")

if __name__ == "__main__":
    main()
