"""Reads head_*.npz: what a thriftier sender, block-wise choice, a sender-made last layer and a second filter could give."""
import sys,numpy as np
sys.path[:0]=["scripts","src"]
from nvc.evaluation import fair
S=sys.argv[1]; W=np.array([6,1,1])/8; MSG=29*8; SLOPE=0.18          # 1 dB is worth about 18% of the bits
def bd(a,b): return fair.compare(sorted(a),sorted(b))["bd_rate"]
for name in sys.argv[2:]:
    try: D=np.load(f"{S}/head_{name}.npz",allow_pickle=True)["data"].item()
    except FileNotFoundError: continue
    main=1 if name.startswith("camera") else 4; oth=5-main
    vids=sorted({k.split("/")[0] for k in D}); T={}
    for k,x in D.items():
        w,h,N=x["shape"]; B=x["blk"].astype(np.float64); F=B.shape[0]; P=np.array([w*h,w*h/4,w*h/4]); bits=x["bytes"]*8; per=bits/N; bpp=lambda extra:(bits+extra*N/F)/(w*h*N)
        db=lambda sse:np.minimum(10*np.log10(65025*P/np.maximum(sse,1e-9)),100)@W         # [...,3] -> weighted dB
        q=db(B.sum((3,4))); R={}                                          # [F,7]
        off=q[:,0]; R["plain"]=(bpp(0),off.mean()); lv=x["lev"][:,main-1:main+2]; m=q[:,main:main+3]
        best=np.maximum(off,m.max(1)); order=np.argsort(x["order"][:F]); 
        def play(choice):                                                  # choice[f] level or 15; messages in decode order
            n=0;last=None
            for f in order:
                if x["idr"][f] or choice[f]!=last: n+=1
                last=choice[f]
            return n
        lev_best=np.where(off>=m.max(1),15,lv[np.arange(F),m.argmax(1)]); R["today"]=(bpp(play(lev_best)*MSG),best.mean()); R["free messages"]=(bpp(0),best.mean())
        # sticky: stay on the last level until the loss of staying has paid for a message
        ch=np.zeros(F,int); val=np.zeros(F); last=None; debt=0; far=0
        for f in order:
            opts={15:off[f],**{int(l):m[f,i] for i,l in enumerate(lv[f])}}
            b=max(opts,key=opts.get)
            if last is None or x["idr"][f]: c=b; debt=0
            else:
                if last in opts: stay=opts[last]; miss=0
                else: near=min((l for l in opts if l!=15),key=lambda l:abs(l-last)); stay=opts[near]-0.02*abs(near-last)-0.01; miss=1
                debt+=max(opts[b]-stay,0)*SLOPE*per
                if debt>MSG: c=b; debt=0
                else: c=last; opts[last]=stay; far+=miss
            ch[f]=c; val[f]=opts[c]; last=c
        R["thrifty"]=(bpp(play(ch)*MSG),val.mean())
        # block-wise: off or one of the 3 levels per block, weights from the frame's own error
        MSE=B[:,0].sum((2,3))/P; wt=W/np.maximum(MSE,1e-6)/P*4.343                         # dB per SSE
        for n,bs in ((1,64),(2,128),(4,256)):
            by,bx=B.shape[3:]; C=np.zeros((*B.shape[:3],-(-by//n),-(-bx//n)))
            for i in range(by):
                for j in range(bx): C[...,i//n,j//n]+=B[...,i,j]
            J=np.einsum("fcpij,fp->fcij",C,wt); 
            for tag,cs in (("on/off",[0,None]),("levels",[0,main,main+1,main+2])):
                tot=0;ex=0
                for f in range(F):
                    c=[0,main+m[f].argmax()] if cs[1] is None else cs; j=J[f][c]; pr=np.full(len(c),1/len(c))
                    for _ in range(6): a=(j+(-np.log2(pr)/per*1/SLOPE)[:,None,None]).argmin(0); cnt=np.bincount(a.ravel(),minlength=len(c)); pr=np.maximum(cnt,0.5)/np.maximum(cnt,0.5).sum()
                    sse=np.take_along_axis(C[f][c],a[None,None],0)[0].sum((1,2)); b1=-(cnt*np.log2(pr)).sum()+8
                    v=db(sse)
                    if (v-best[f])*SLOPE*per<b1: v=best[f]; b1=1
                    tot+=v; ex+=b1
                R[f"{bs} {tag}"]=(bpp(ex+play(ch)*MSG),val.mean()+tot/F-best.mean())
        # a last layer made by the sender (48 features + 1 -> 24 planes), quantised, for the piece it was made from or the next one
        G,Bq,E=x["G"],x["B"],x["E"]; pos=G[:,48,48]; grp=[slice(0,16),slice(16,20),slice(20,24)]
        def gain(W1,g,b,e,n): 
            new=e-2*(W1*b).sum(0)+np.einsum("ik,ij,jk->k",W1,g,W1); r=0
            for p,s in enumerate(grp): r+=W[p]*10*np.log10((e[s].sum()/n/(s.stop-s.start)+1/12)/(max(new[s].sum(),1e-9)/n/(s.stop-s.start)+1/12))
            return r
        def make(g,b,e,n,frames):                                           # best step size and ridge by what it saves
            top=(0,None,0)
            sd=np.sqrt(np.diag(g)/n)+1e-9
            for step in (0.02,0.04,0.08,0.16,0.32):
                for rid in (1e-4,1e-2):
                    Wf=np.linalg.solve(g+rid*n*np.diag(sd**2)+1e-6*np.eye(49),b); q1=np.round(Wf*sd[:,None]/step); Wq=q1*step/sd[:,None]
                    _,c=np.unique(q1,return_counts=True); bt=-(c*np.log2(c/c.sum())).sum()+60
                    d=gain(Wq,g,b,e,n); s=d*SLOPE*per*frames-bt
                    if s>top[0]: top=(s,Wq,bt)
            return top
        s,Wq,bt=make(G.sum(0),Bq.sum(0),E.sum(0),pos.sum(),F); d=gain(Wq,G.sum(0),Bq.sum(0),E.sum(0),pos.sum()) if Wq is not None else 0
        R["own last layer"]=(bpp(play(ch)*MSG+bt),val.mean()+d)
        s,W1,b1=make(G[0],Bq[0],E[0],pos[0],F//2); d1=gain(W1,G[1],Bq[1],E[1],pos[1]) if W1 is not None else 0; R["from the piece before"]=(bpp(play(ch)*MSG+2*b1),val.mean()+max(d1,-1))
        sel=np.arange(0,F,4); two=np.nanmax(q[sel],1)-best[sel]; R["best of two filters"]=(R["thrifty"][0],val.mean()+two.mean())
        for a,b in R.items(): T.setdefault(a,{}).setdefault(k.split("/")[0],[]).append(b)
        T.setdefault("_n",{}).setdefault(k.split("/")[0],[]).append((int(k.split("/")[1]),play(lev_best),play(ch),round(best.mean()-val.mean(),3),far))
    print("==",name,len(D),"points"); 
    for a in T:
        if a in("plain","_n"): continue
        r=[bd(T["plain"][v],T[a][v]) for v in vids]; print(f"  {a:24}{np.mean(r):7.2f}   "+" ".join(f"{y:6.2f}" for y in r))
    for v in vids: print("   ",v[:20],"(crf, messages today, thrifty, dB lost, frames guessed)",sorted(T["_n"][v]))
