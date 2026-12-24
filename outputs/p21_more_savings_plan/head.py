"""Headroom on development video, no training: every candidate's error per frame, per 64x64 block and plane, for
two filters; and the normal equations of a sender-made correction of the last layer (48 features -> 24 planes)."""
import sys,time,torch,numpy as np,torch.nn.functional as F
sys.path[:0]=["scripts","src"]
import hybrid_v2_eval as e
from nvc.hybrid import intfilter as qi, h264, sender
from nvc.hybrid.filter import PostFilter
S=sys.argv[1]; set_name,base=sys.argv[2].split("/"); points=[int(x) for x in sys.argv[3].split(",")]; step=int(sys.argv[4]) if len(sys.argv)>4 else 1
dev=torch.device("cuda"); fair=e.fair
def load(m):
    j=torch.load(e.models_dir(m)/"int_best.pt",map_location="cpu",weights_only=False)
    b=PostFilter(j["config"]); b.load_state_dict(j["model"]); q=qi.QATFilter(b,centre_head=False); q.s_h.copy_(torch.tensor(j["s_h"])); q.s_r.copy_(torch.tensor(j["s_r"])); return q.to(dev).eval()
models={m:load(m) for m in ("pilot_fix","full_fix")}
tables={m:sender.load_map(e.map_path(m,base)) for m in models}
def run(q,y,u,v,lv):
    keep={}
    h=q.base.tail
    x,_,_=q._planes(y,u,v)
    orig=F.conv2d
    b=q.base; film=q._film(lv,x.shape[0]); sh=q.s_h.view(1,-1,1,1); fw=qi.fq_weight_in
    z=F.conv2d(qi.pad_head(x),fw(b.head.weight,None),b.head.bias); h=qi.fq_act(F.relu(b._modulate(z,film,0)),q.s_h,0,qi.ACT_MAX)
    for i in range(0,len(b.body),2):
        sr=q.s_r[i//2]; z=F.conv2d(h,fw(b.body[i].weight,q.s_h),b.body[i].bias,padding=1)
        r=qi.fq_act(F.relu(b._modulate(z,film,1+i//2)),sr,0,qi.ACT_MAX)
        d=F.conv2d(r,fw(b.body[i+1].weight,sr),b.body[i+1].bias,padding=1)
        h=h+qi.round_ste(d/sh)*sh; h=torch.maximum(torch.minimum(h,qi.ACT_MAX*sh),-128*sh)
    a=F.relu(h); t=F.conv2d(a,fw(b.tail.weight,q.s_h),b.tail.bias,padding=1)
    return a,x+qi.CENTER+t
def blocks(se,n):                                   # sum of squared error per n x n block
    H,W=se.shape[-2:]; se=F.pad(se,(0,(-W)%n,0,(-H)%n)); return F.avg_pool2d(se,n)*n*n
out={}
anchors=e.read_json(e.anchors_path(set_name))["points"]; t0=time.time()
with torch.no_grad():
  for v in e.videos(set_name):
    src=fair.split_planes(fair.read_yuv(v),v.width,v.height)
    for value in points:
        sp=e.stream_path(set_name,v.name,base,value); st=sp.read_bytes(); dec=fair.split_planes(fair.decode_stream(sp),v.width,v.height); pics=h264.parse_stream(st)
        N=min(v.frames,48); blk=[]; lev=[]; G=[]; 
        for f in range(0,N,step):
            s=[p.float() for p in e.plane_tensors(src,f,dev)]; d=[p.float() for p in e.plane_tensors(dec,f,dev)]
            row=[torch.stack([blocks((d[c]-s[c])**2,64 if c==0 else 32)[0,0] for c in range(3)])]; L=[]
            main="full_fix" if set_name in("screen","anim") else "pilot_fix"
            for m,q in models.items():
                c=sender.candidates(sender.predicted_level(tables[m],pics[f].qp)); c=(c+[c[-1]]*3)[:3]; L+=c
                if m!=main and f%4: row+=[torch.full_like(row[0],float('nan'))]*3; continue
                a,o=run(q,*[(p/255).expand(3,-1,-1,-1) for p in d],torch.tensor(c,device=dev))
                pl=[(p*255).round().clamp(0,255) for p in q._unplanes(o,v.height,v.width)]
                e2=[blocks((pl[c2]-s[c2])**2,64 if c2==0 else 32)[:,0] for c2 in range(3)]
                row+=[torch.stack([x[k] for x in e2]) for k in range(3)]
                if m==("full_fix" if set_name in("screen","anim") else "pilot_fix"):
                    k=c.index(sender.predicted_level(tables[m],pics[f].qp)); tgt=torch.cat([F.pixel_unshuffle(F.pad(s[0],(0,(-v.width)%4,0,(-v.height)%4),mode="replicate"),4),*[F.pixel_unshuffle(F.pad(p,(0,(-p.shape[-1])%2,0,(-p.shape[-2])%2),mode="replicate"),2) for p in s[1:]]],1)[0].flatten(1)
                    A=torch.cat([a[k].flatten(1)/q.s_h.view(-1,1),torch.ones(1,tgt.shape[1],device=dev)]).double(); R=(tgt-(o[k].flatten(1)*255)).double(); Rq=(R)
                    G.append((A@A.T,A@R.T,(R*R).sum(1)))
            blk.append(torch.stack(row).half() if False else torch.stack(row).cpu().numpy().astype(np.float32)); lev.append(L)
        n=len(G); half=[G[:n//2],G[n//2:]]
        out[f"{v.name}/{value}"]=dict(blk=np.stack(blk),lev=np.array(lev),bytes=len(st),qp=np.array([pics[f].qp for f in range(0,N,step)]),order=np.array([pics[f].decode_index for f in range(0,N,step)]),
            idr=np.array([pics[f].slice_type=="I" for f in range(0,N,step)]),
            G=np.stack([sum(g[0] for g in h).cpu().numpy() for h in half]),B=np.stack([sum(g[1] for g in h).cpu().numpy() for h in half]),E=np.stack([sum(g[2] for g in h).cpu().numpy() for h in half]),shape=(v.width,v.height,v.frames))
        x=out[f"{v.name}/{value}"]["blk"].sum((3,4)); P=np.array([v.width*v.height]+[v.width*v.height/4]*2); ps=(10*np.log10(65025*P/x.clip(1e-9))).clip(max=100); w=np.nanmean((ps*np.array([6,1,1])/8).sum(2),0)
        a0=[p for p in anchors[v.name][base] if p["value"]==value][0]["psnr_yuv"]
        print(v.name[:20],value,f"anchor {a0:.3f} off {w[0]:.3f} levels",np.round(w[1:]-w[0],3),f"{time.time()-t0:.0f}s",flush=True)
np.savez_compressed(f"{S}/head_{set_name}_{base}.npz",data=np.array(out,dtype=object))
