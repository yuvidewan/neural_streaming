"""The sender-made last layer, really applied: 8-bit pictures, real compressed bytes, the filter's level chosen per frame with
and without it. 'own': made from the same 48 frames; 'before': made from frames 0-47, used on frames 48-95 (paid once per 48)."""
import sys,lzma,zlib,time,torch,numpy as np,torch.nn.functional as F
S=sys.argv[1]; sets=sys.argv[2]; pts=sys.argv[3]; every=int(sys.argv[4]); MODEL=sys.argv[5]; sys.argv=["x",S,sets,pts]
exec(open(S+"/head.py").read().split("def blocks")[0].replace('("pilot_fix","full_fix")',"(MODEL,)"))
from nvc.evaluation import fair as fr
main=MODEL; q=models[main]; SL=0.18; K=q.base.config["channels"]+1; W8=(6,1,1); t0=time.time(); R={}
def pad4(s,v): return torch.cat([F.pixel_unshuffle(F.pad(s[0],(0,(-v.width)%4,0,(-v.height)%4),mode="replicate"),4),*[F.pixel_unshuffle(F.pad(p,(0,(-p.shape[-1])%2,0,(-p.shape[-2])%2),mode="replicate"),2) for p in s[1:]]],1)
def psnr(o,s,v):
    pl=[(p*255).round().clamp(0,255) for p in q._unplanes(o,v.height,v.width)]
    return sum(w*10*torch.log10(65025/((a-b)**2).mean((1,2,3)).clamp(min=1e-6)) for w,a,b in zip(W8,pl,s))/8
def coded(q1): 
    a=q1.astype(np.int16); lo=np.clip(a,-127,127).astype(np.int8); return min(len(lzma.compress(lo.T.tobytes(),format=lzma.FORMAT_RAW,filters=[{"id":lzma.FILTER_LZMA2,"lc":0,"lp":0,"pb":0}])),len(zlib.compress(lo.T.tobytes(),9)))+12, lo
def solve(g,b,e,n,per,frames):
    top=(0,None,0); sd=np.sqrt(np.diag(g)/n)+1e-9
    grp=[slice(0,16),slice(16,20),slice(20,24)]
    for step in (0.02,0.04,0.08,0.16,0.32):
        Wf=np.linalg.solve(g+1e-3*n*np.diag(sd**2)+1e-6*np.eye(K),b); by,q1=coded(np.round(Wf*sd[:,None]/step)); Wq=q1*step/sd[:,None]
        new=e-2*(Wq*b).sum(0)+np.einsum("ik,ij,jk->k",Wq,g,Wq)
        d=sum(w/8*10*np.log10((e[s].sum()/n/(s.stop-s.start)+1/12)/(max(new[s].sum(),1e-9)/n/(s.stop-s.start)+1/12)) for w,s in zip(W8,grp)); v=d*SL*per*frames-by*8
        if v>top[0]: top=(v,Wq,by)
    return top[1:]
def folded(a,d,W):
    b=q.base; w=b.tail.weight*q.s_h.view(1,-1,1,1)*255; w=w.clone(); D=torch.tensor(W,device=dev,dtype=torch.float32); w[:,:,1,1]+=D[:-1].T
    sw=w.abs().amax((1,2,3),keepdim=True).clamp(min=1e-9)/127; wi=torch.round(w/sw).clamp(-127,127); c=F.conv2d(torch.round(a/q.s_h.view(1,-1,1,1)),wi,padding=1)*sw.view(1,-1,1,1)+(b.tail.bias*255+D[-1]).view(1,-1,1,1)
    return pad4(d,V)+torch.round(c*1024)/1024/255
with torch.no_grad():
  for v in e.videos(set_name):
    V=v; src=fair.split_planes(fair.read_yuv(v),v.width,v.height)
    for value in points:
        sp=e.stream_path(set_name,v.name,base,value); st=sp.read_bytes(); dec=fair.split_planes(fair.decode_stream(sp),v.width,v.height); pics=h264.parse_stream(st); per=len(st)*8/v.frames; N=v.frames; H=N//2
        lvl=[sender.predicted_level(tables[main],pics[f].qp) for f in range(N)]
        acc=[[torch.zeros(K,K,device=dev,dtype=torch.float64),torch.zeros(K,24,device=dev,dtype=torch.float64),torch.zeros(24,device=dev,dtype=torch.float64),0] for _ in range(2)]
        for f in range(0,N,every):
            s=[p.float() for p in e.plane_tensors(src,f,dev)]; d=[p.float()/255 for p in e.plane_tensors(dec,f,dev)]; a,o=run(q,*d,torch.tensor([lvl[f]],device=dev)); r=(pad4(s,v)-o*255)[0].flatten(1).double()
            A=torch.cat([a[0].flatten(1)/q.s_h.view(-1,1),torch.ones(1,r.shape[1],device=dev)]).double(); g=acc[f//H]; g[0]+=A@A.T; g[1]+=A@r.T; g[2]+=(r*r).sum(1); g[3]+=r.shape[1]
        Ws=[solve(*[x.cpu().numpy() for x in g[:3]],g[3],per,H) for g in acc]
        res={k:[] for k in("off","filter","own","before","own8","before8")}
        for f in range(1 if every>1 else 0,N,every*2 if every<4 else every):
            s=[p.float() for p in e.plane_tensors(src,f,dev)]; d=[p.float()/255 for p in e.plane_tensors(dec,f,dev)]; c=sender.candidates(lvl[f]); a,o=run(q,*[p.expand(len(c),-1,-1,-1) for p in d],torch.tensor(c,device=dev))
            off=float(sum(w*10*np.log10(65025/max(float(((x*255-y)**2).mean()),1e-6)) for w,x,y in zip(W8,d,s))/8); b=max(off,float(psnr(o,s,v).max())); res["off"].append((f//H,off)); res["filter"].append((f//H,b))
            for k,i in (("own",f//H),("before",0)):
                if k=="before" and f<H: continue
                if Ws[i][0] is None: res[k].append((f//H,b)); res[k+"8"].append((f//H,b)); continue
                res[k+"8"].append((f//H,max(b,float(psnr(folded(a,d,Ws[i][0]),s,v).max()))))
                X=torch.cat([a/q.s_h.view(1,-1,1,1),torch.ones_like(a[:,:1])],1); o2=o+torch.einsum("nchw,ck->nkhw",X,torch.tensor(Ws[i][0],device=dev,dtype=torch.float32))/255
                res[k].append((f//H,max(b,float(psnr(o2,s,v).max()))))
        m=lambda k,h=None:np.mean([y for x,y in res[k] if h is None or x==h]); B=v.width*v.height*N
        R[f"{v.name}/{value}"]=dict(plain=(len(st)*8/B,m("off")),filter=(len(st)*8/B,m("filter")),own=((len(st)+Ws[0][1]+Ws[1][1])*8/B,m("own")),plain2=(len(st)*8/B,m("off",1)),filter2=(len(st)*8/B,m("filter",1)),own8=((len(st)+Ws[0][1]+Ws[1][1])*8/B,m("own8")),before8=((len(st)+2*Ws[0][1])*8/B,m("before8",1)),before=((len(st)+2*Ws[0][1])*8/B,m("before",1)))
        print(v.name[:18],value,"bytes per correction",[w[1] for w in Ws],f"= {100*sum(w[1] for w in Ws)/len(st):.2f}% of the stream; dB: filter +{m('filter')-m('off'):.3f}, own +{m('own')-m('off'):.3f}, second half: filter +{m('filter',1)-m('off',1):.3f}, from before +{m('before',1)-m('off',1):.3f}; 8-bit: own +{m('own8')-m('off'):.3f}, before +{m('before8',1)-m('off',1):.3f}",f"{time.time()-t0:.0f}s",flush=True)
vs=sorted({k.split("/")[0] for k in R}); c=lambda v,k:sorted(R[f"{v}/{p}"][k] for p in points)
for k,b in (("filter","plain"),("own","plain"),("own8","plain"),("before8","plain2"),("filter2","plain2"),("before","plain2")):
    r=[fr.compare(c(v,b),c(v,k))["bd_rate"] for v in vs]; print(f"{MODEL} {sets} {k:9} {np.mean(r):7.2f}  ",np.round(r,2))
