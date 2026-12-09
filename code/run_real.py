import os, json, numpy as np, cv2
import content_binding_demo as cb
OUT="/home/claude/hashdemo/exp_real"; os.makedirs(OUT, exist_ok=True)
RNG=np.random.default_rng(7); KEY=20261203; THRESH=16; NTRIALS=30
A = cb.read_video("/home/claude/hashdemo/ai_clip.mp4")   # real AI clip = genuine
print("genuine real clip:", A.shape)
wl=cb.build_watermark(A,"OWNER-01",KEY,keyed=False); wk=cb.build_watermark(A,"OWNER-01",KEY,keyed=True)

def rand_attacker(H,W,NF=24):
    out=[]; yy,xx=np.mgrid[0:H,0:W]; c=RNG.integers(0,256,3); freq=RNG.uniform(25,55); ang=RNG.uniform(0,np.pi)
    base=(c[0]*xx/W+c[1]*yy/H); tex=40*np.sin(2*np.pi*(np.cos(ang)*xx+np.sin(ang)*yy)/freq); col=RNG.integers(0,256,3); sh=RNG.integers(0,2)
    for t in range(NF):
        img=np.zeros((H,W,3),np.float32)
        for ch in range(3): img[...,ch]=np.clip(base+tex+c[ch]*0.2,0,255)
        p=int(20+t*5)
        if sh: cv2.circle(img,(p,H//2),30,[int(x) for x in col],-1)
        else: cv2.rectangle(img,(p,H//3),(p+60,H//3+70),[int(x) for x in col],-1)
        out.append(np.clip(img,0,255).astype(np.uint8))
    return np.stack(out)
H,W=A.shape[1:3]
e1={"collision":{"kl":0,"ky":0,"ps":[]},"transplant":{"kl":0,"ky":0,"ps":[]}}; fd=[]
for _ in range(NTRIALS):
    B=rand_attacker(H,W)
    Bc=cb.attack_collision(B,wl["fingerprint"]); Bt=cb.attack_transplant(B,A)
    for nm,V in (("collision",Bc),("transplant",Bt)):
        e1[nm]["kl"]+=cb.verify(V,wl,KEY,THRESH)["ACCEPTED"]
        rk=cb.verify(V,wk,KEY,THRESH); e1[nm]["ky"]+=rk["ACCEPTED"]; e1[nm]["ps"].append(cb.psnr(B,V))
        if nm=="collision": fd.append(rk["content_bits_diff"])
for k in e1:
    e1[k]["kl_rate"]=round(e1[k]["kl"]/NTRIALS,3); e1[k]["ky_rate"]=round(e1[k]["ky"]/NTRIALS,3); e1[k]["ps_mean"]=round(float(np.mean(e1[k]["ps"])),1)
D={"JPEG q30":lambda f:np.stack([cv2.imdecode(cv2.imencode(".jpg",x,[cv2.IMWRITE_JPEG_QUALITY,30])[1],1) for x in f]),
   "JPEG q50":lambda f:np.stack([cv2.imdecode(cv2.imencode(".jpg",x,[cv2.IMWRITE_JPEG_QUALITY,50])[1],1) for x in f]),
   "noise":lambda f:np.clip(f+RNG.normal(0,12,f.shape),0,255).astype(np.uint8),
   "blur":lambda f:np.stack([cv2.GaussianBlur(x,(5,5),0) for x in f]),
   "resize .5x":lambda f:np.stack([cv2.resize(cv2.resize(x,(W//2,H//2)),(W,H)) for x in f]),
   "frame-drop":lambda f:f[RNG.random(len(f))>0.3]}
gd=[]; e2={}
for nm,fn in D.items():
    r=cb.verify(fn(A.copy()),wk,KEY,THRESH); e2[nm]={"acc":r["ACCEPTED"],"d":r["content_bits_diff"]}; gd.append(r["content_bits_diff"])
Ts=list(range(0,34)); tp=[float(np.mean(np.array(gd)<=T)) for T in Ts]; fa=[float(np.mean(np.array(fd)<=T)) for T in Ts]
ok=[T for T in Ts if np.mean(np.array(gd)<=T)==1.0]; op=min(ok) if ok else None
json.dump({"genuine":"real AI clip (Hunyuan, 61f)","trials":NTRIALS,"threshold":THRESH,"E1":e1,"E2":e2,
           "E5":{"operating_point_T":op,"forgery_at_op":(fa[op] if op is not None else None)}},
          open(OUT+"/metrics.json","w"),indent=2)
print("E1",json.dumps({k:{kk:e1[k][kk] for kk in('kl_rate','ky_rate','ps_mean')} for k in e1}))
print("E2",{k:e2[k]["acc"] for k in e2},"genuine diffs",gd)
print("op T",op,"forgery@op",(fa[op] if op is not None else None))
# figure
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig,ax=plt.subplots(2,2,figsize=(13,9)); ax=ax.ravel()
fig.suptitle("Hash-collision forgery on a real AI video (Hunyuan clip) - content-binding defence\nbinding layer; VideoSeal integration = future work",fontsize=11,fontweight="bold")
x=np.arange(1); w=0.38
ax[0].bar(x-w/2,[e1["collision"]["kl_rate"]],w,color="#c0392b",label="keyless binding")
ax[0].bar(x+w/2,[e1["collision"]["ky_rate"]],w,color="#1b5e20",label="keyed binding")
ax[0].set_xticks(x);ax[0].set_xticklabels(["collision\nattack"]);ax[0].set_xlim(-0.6,0.6);ax[0].set_ylim(0,1.05);ax[0].set_ylabel("forgery success rate");ax[0].legend(fontsize=8)
ax[0].set_title(f"E1 Security (n={NTRIALS}; lower=better)\ncollision attack PSNR {e1['collision']['ps_mean']} dB",fontsize=9)
ax[0].text(0-w/2,e1["collision"]["kl_rate"]+0.02,e1["collision"]["kl_rate"],ha="center",fontsize=8)
ax[0].text(0+w/2,e1["collision"]["ky_rate"]+0.02,e1["collision"]["ky_rate"],ha="center",fontsize=8)
nm=list(e2); dd=[e2[n]["d"] for n in nm]; cols=["#1b5e20" if e2[n]["acc"] else "#c0392b" for n in nm]
ax[1].bar(range(len(nm)),dd,color=cols); ax[1].axhline(THRESH,ls="--",c="k"); ax[1].set_xticks(range(len(nm))); ax[1].set_xticklabels(nm,rotation=40,ha="right",fontsize=8)
ax[1].set_ylabel("keyed bits vs genuine"); ax[1].set_title("E2 Usability (green<=thresh = genuine still accepted)",fontsize=9)
ax[2].hist(gd,bins=range(0,64,3),alpha=0.7,color="#1b5e20",label="genuine (distorted)"); ax[2].hist(fd,bins=range(0,64,3),alpha=0.7,color="#c0392b",label="collision forgeries")
ax[2].axvline(THRESH,ls="--",c="k"); ax[2].set_xlabel("keyed bits vs genuine"); ax[2].set_ylabel("count"); ax[2].set_title("E3 Separation under keyed binding",fontsize=9); ax[2].legend(fontsize=8)
ax[3].plot(Ts,tp,"-o",ms=3,c="#1b5e20",label="genuine accepted"); ax[3].plot(Ts,fa,"-o",ms=3,c="#c0392b",label="forgery accepted"); ax[3].axvline(THRESH,ls=":",c="gray")
if op is not None: ax[3].axvline(op,ls="--",c="k"); ax[3].text(op+0.3,0.3,f"op T={op}\nforgery {fa[op]:.0%}",fontsize=8)
ax[3].set_xlabel("match threshold (keyed bits)"); ax[3].set_ylabel("rate"); ax[3].set_title("E5 Threshold choice",fontsize=9); ax[3].legend(fontsize=8); ax[3].set_ylim(-0.05,1.08)
fig.tight_layout(rect=[0,0,1,0.93]); fig.savefig(OUT+"/results_real.png",dpi=130,bbox_inches="tight"); print("figure saved")
