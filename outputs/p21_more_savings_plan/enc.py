"""x264 settings that suit the filter: each against plain x264 low-delay, with and without the filter. Development videos."""
import sys,time,json,torch,numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path[:0]=["scripts","src",sys.argv[1]]
import hybrid_v2_eval as e
from nvc.hybrid import h264, sender
from nvc.hybrid.filter import _plane_psnr
fair=e.fair; S=Path(sys.argv[1]); dev=torch.device("cuda"); base=sys.argv[2]
opts={"plain":"","chroma+3":"chroma-qp-offset=3","chroma+6":"chroma-qp-offset=6","deblock-3":"deblock=-3,-3","deblock+2":"deblock=2,2","chroma-3":"chroma-qp-offset=-3"}
pts=[20,26,32,38,44]; vids=e.videos("camera1080"); D=S/"enc"/base; D.mkdir(parents=True,exist_ok=True)
def enc(x):
    v,o,q=x; p=D/f"{v.name}_{o}_{q}.264"
    if p.is_file(): return
    arm=fair.ARMS[base] if isinstance(fair.ARMS,dict) else [a for a in fair.ARMS if a.name==base][0]
    fair._pipe(["-y","-f","rawvideo","-pix_fmt","yuv420p","-s",f"{v.width}x{v.height}","-r",f"{v.fps:g}","-i",str(v.path),"-frames:v",str(v.frames),*arm.arguments(q),*(["-x264-params",opts[o]] if opts[o] else []),"-threads","5","-pix_fmt","yuv420p","-f","h264",str(p)],None)
t=time.time()
with ThreadPoolExecutor(4) as ex: list(ex.map(enc,[(v,o,q) for v in vids for o in opts for q in pts]))
print("encoded",round(time.time()-t),"s",flush=True)
model=e.IntModel("pilot_fix",dev); table=sender.load_map(e.map_path("pilot_fix",base)); R={}
for v in vids:
    src=fair.split_planes(fair.read_yuv(v),v.width,v.height); st=[e.plane_tensors(src,f,dev) for f in range(0,v.frames,6)]
    for o in opts:
        for q in pts:
            p=D/f"{v.name}_{o}_{q}.264"; dec=fair.split_planes(fair.decode_stream(p),v.width,v.height); pic=h264.parse_stream(p.read_bytes()); a=[];b=[]
            for i,f in enumerate(range(0,v.frames,6)):
                c=sender.candidates(sender.predicted_level(table,pic[f].qp)); _,ps=e.score_frame(model,st[i],e.plane_tensors(dec,f,dev),c)
                w=[sender.weighted(r)/8 for r in ps]; k=int(np.argmax(w)); a.append(ps[-1].tolist()); b.append(ps[k].tolist())
            bpp=p.stat().st_size*8/(v.width*v.height*v.frames); R[f"{v.name}/{o}/{q}"]=(bpp,np.mean(a,0).tolist(),np.mean(b,0).tolist())
json.dump(R,open(S/f"enc_{base}.json","w")); W=np.array([6,1,1])/8
def bd(v,o,k): 
    f=lambda o,k:sorted((R[f"{v.name}/{o}/{q}"][0],float(np.dot(R[f"{v.name}/{o}/{q}"][k],W))) for q in pts); return fair.compare(f("plain",1),f(o,k))["bd_rate"]
for o in opts:
    A=[bd(v,o,1) if o!="plain" else 0 for v in vids]; B=[bd(v,o,2) for v in vids]; print(f"{o:10} without filter {np.mean(A):6.2f}  with filter {np.mean(B):6.2f}  per video",np.round(B,2),flush=True)
print(round(time.time()-t),"s")
