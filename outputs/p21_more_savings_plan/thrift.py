"""The thrifty sender for real: every frame, the 3 candidates + off + the level now in force (at most 4 filter runs).
Switch at an IDR (free: a message is due anyway), or when the summed loss of staying has paid for a message."""
import sys,torch,numpy as np
sys.path[:0]=["scripts","src"]
import hybrid_v2_eval as e
from nvc.hybrid import h264,sender
fair=e.fair; dev=torch.device("cuda"); model,base,set_name=sys.argv[1:4]; pts=[int(x) for x in sys.argv[4].split(",")]; M=e.IntModel(model,dev); T=sender.load_map(e.map_path(model,base)); OFF=15
from concurrent.futures import ThreadPoolExecutor
MSG=30; R={}
def lam(per): return 0.18*per            # bytes one dB of one frame is worth: 18% of the frame's mean bytes
for v in [x for x in e.videos(set_name) if len(sys.argv)<6 or sys.argv[5] in x.name]:
    src=fair.split_planes(fair.read_yuv(v),v.width,v.height)
    for q in pts:
        sp=e.stream_path(set_name,v.name,base,q); st=sp.read_bytes(); dec=fair.split_planes(fair.decode_stream(sp),v.width,v.height); pic=h264.parse_stream(st); N=v.frames; per=len(st)/N; flat=np.concatenate([p.reshape(N,-1) for p in dec],1)
        order=sorted(range(N),key=lambda f:pic[f].decode_index) if hasattr(pic[0],"decode_index") else None
        idr={next(f for f in order if pic[f].idr_period==k and pic[f].slice_type=='I') for k in {x.idr_period for x in pic if x.slice_type=='I'}}; sc={}
        def score(f,lv):
            have=sc.setdefault(f,{}); need=[l for l in lv if l not in have and l!=OFF]
            if need or OFF not in have:
                _,ps=e.score_frame(M,e.plane_tensors(src,f,dev),e.plane_tensors(dec,f,dev),need or [0]); 
                for i,l in enumerate(need or [0]): have[l]=sender.weighted(ps[i])/8
                have[OFF]=sender.weighted(ps[-1])/8
            return {l:have[l] for l in (*lv,OFF)}
        now=[0]*N; new=[0]*N; last=None; debt=0; runs=[]
        for f in order:
            c=sender.candidates(sender.predicted_level(T,pic[f].qp)); s=score(f,c); now[f]=sender.pick(s); lv=c+([last] if last not in (None,OFF,*c) else []); s=score(f,lv); runs.append(len(lv)); b=max(s,key=s.get)
            if last is None or f in idr: new[f]=b; debt=0
            else:
                debt+=(s[b]-s[last])*lam(per)
                if debt>MSG: new[f]=b; debt=0
                else: new[f]=last
            last=new[f]
        for k,ch in (("off",[OFF]*N),("today",now),("thrifty",new)):
            side=e.side_bytes(pic,ch,list(flat),M.version) if k!="off" else 0; R[v.name,k,q]=((len(st)+side)*8/(v.width*v.height*N),float(np.mean([sc[f][ch[f]] for f in range(N)])),side,max(runs))
vs=sorted({k[0] for k in R}); g=lambda v,k:sorted(R[v,k,q][:2] for q in pts)
for k in("today","thrifty"): r=[fair.compare(g(v,"off"),g(v,k))["bd_rate"] for v in vs]; print(model,base,set_name,f"{k:8}{np.mean(r):7.2f}",np.round(r,2),"message bytes",[[R[v,k,q][2] for q in pts] for v in vs],"most filter runs",max(R[v,k,q][3] for v in vs for q in pts),flush=True)
