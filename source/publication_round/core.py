from pathlib import Path as P
import sys,os,math,time,json,re,collections,itertools,statistics as st
sys.path[:0]=[str(P(__file__).parent/'deps'),str(P(__file__).parent.parent/'deps'),str(P(__file__).parent.parent/'quantity_round')]
from infer import num
from ocr_backend import read,T
from PIL import Image,ImageOps
import numpy as np
from scipy import ndimage as ndi
from rapidocr_onnxruntime import RapidOCR
os.environ.setdefault('TESSDIR',str(P(__file__).resolve().parent.parent/'tessdata'))
R=None
def reads(im):
 global R
 a,w,h=np.asarray(im),im.width,im.height
 if R is None:R=RapidOCR(intra_op_num_threads=1,inter_op_num_threads=1,use_cls=False)
 t=time.perf_counter();s=min(2.6,1250/max(w,h));L=read(im.convert('L').resize((round(w*s),round(h*s))),T.PSM.SPARSE_TEXT);tt=time.perf_counter();Q=[[l/s,t/s,r/s,b/s,v,c,'T'] for l,t,r,b,_,c,v in L];D,_=R(a);te=time.perf_counter()
 for box,v,c in D or []:
  bb=np.array(box);Q.append([float(bb[:,0].min()),float(bb[:,1].min()),float(bb[:,0].max()),float(bb[:,1].max()),v,float(c),'R'])
 return Q,dict(tesseract=tt-t,rapid=te-tt)
def number(s):
 s=str(s).strip().replace('−','-').replace('–','-');s=re.sub(r'^([¥$€£])\s*',r'',s.strip());s=s.strip().strip('[]̲');s=s.replace(' ','').rstrip('%')
 if re.fullmatch(r'\([0-9,.]+\)',s):s='-'+s[1:-1]
 return num(s)
def rects(im):
 a=np.asarray(im).astype(np.int32);H,W=a.shape[:2];c=a[:,:,0]*65536+a[:,:,1]*256+a[:,:,2];u,n=np.unique(c,return_counts=True);boxes=[]
 for code in u[np.argsort(-n)[:38]]:
  color=np.array([code//65536,(code//256)%256,code%256]);sat=max(color)-min(color)
  if min(color)>235:continue
  M=c==code
  if M.mean()>.35 or M.sum()<max(15,.00018*W*H):continue
  lab,_=ndi.label(M)
  for i,sl in enumerate(ndi.find_objects(lab)):
   ys,xs=sl;l,r,t,b=xs.start,xs.stop,ys.start,ys.stop;ww=r-l;hh=b-t
   if not (3<=ww<=.88*W and 3<=hh<=.87*H and ww*hh>=max(20,.00015*W*H)):continue
   if (lab[sl]==i+1).mean()<.83:continue
   boxes.append([l,r,t,b,int(code),int(sat)])
 return boxes
def variants(B,W,H):
 V=[]
 for ori in ['v','h']:
  un=(lambda b: [b[0],b[1],b[2],b[3]]) if ori=='v' else (lambda b:[b[2],b[3],b[0],b[1]])
  Paxis,Qaxis=(H,W) if ori=='v' else (W,H)
  for r in B:
   c0,c1,a0,a1=un(r);wid=c1-c0
   for base in [a0,a1]:
    grp=[]
    for bb in B:
     d,e,t,b=un(bb)
     if min(abs(t-base),abs(b-base))>max(2,.006*Paxis) or abs(e-d-wid)>max(2,.23*wid):continue
     grp.append((d,e,t,b,bb))
    grp.sort(key=lambda v:(v[0],-(v[3]-v[2])*(v[1]-v[0])));pk=[]
    for el in grp:
     if pk and el[0]<pk[-1][1]-.16*wid:
      if (el[1]-el[0])*(el[3]-el[2])>(pk[-1][3]-pk[-1][2])*(pk[-1][1]-pk[-1][0]):pk[-1]=el
     else:pk.append(el)
    if len(pk)<2:continue
    span=(pk[-1][1]-pk[0][0])/Qaxis;hs=np.mean([v[3]-v[2] for v in pk])/Paxis
    if span<.12:continue
    sat=np.mean([p[-1][5]>25 for p in pk]);q=len(pk)*min(1,span/.55)*min(1,max(0,hs-.009)/.09)*min(1,wid/(.014*Qaxis))*(.58+.42*sat)
    V.append((q,ori,base,[p[-1] for p in pk]))
 keep=[];sg=set()
 for v in sorted(V,key=lambda p:-p[0]):
  key=(v[1],int(v[2]),tuple(tuple(a[:4]) for a in v[3]))
  if key not in sg:keep.append(v);sg.add(key)
  if len(keep)>=15:break
 return keep
def numeric_tokens(tokens):
 z=[]
 for l,t,r,b,txt,c,src in tokens:
  tokens_val=number(txt)
  if tokens_val!=None:z.append((l,t,r,b,tokens_val,c,src,txt))
 return z
def mux(tick,w,h,ori,base,bb):
 if not bb:return [],[]
 if ori=='v':
  left=min(b[0] for b in bb);right=max(b[1] for b in bb);t0=min(b[2] for b in bb);b0=max(b[3] for b in bb);A=h;S=w
  points=[(r,(t+b)/2,v,c,src,(l,t,r,b),txt) for l,t,r,b,v,c,src,txt in tick if (r<left+.018*w or l>right-.012*w) and t0-.35*h<(t+b)/2<b0+.18*h]
 else:
  top=min(b[2] for b in bb);btm=max(b[3] for b in bb);l0=min(b[0] for b in bb);r0=max(b[1] for b in bb);A=w;S=h
  points=[((t+b)/2,(l+r)/2,v,c,src,(l,t,r,b),txt) for l,t,r,b,v,c,src,txt in tick if ((t+b)/2>btm-.012*h or (t+b)/2<top+.012*h) and l0-.18*w<(l+r)/2<r0+.25*w]
 axes=[]
 for anchor in [y[0] for y in points]:
  pp=[z for z in points if abs(z[0]-anchor)<=max(2,.017*S)];pp=sorted(pp,key=lambda q:-q[3])[:35]
  for x,y in itertools.combinations(pp,2):
   if abs(x[1]-y[1])<.065*A or x[2]==y[2]:continue
   m=(x[2]-y[2])/(x[1]-y[1]);of=x[2]-m*x[1]
   if (ori=='v')!=(m<0):continue
   cells={};res=[]
   for p in pp:
    ep=abs((p[2]-of)/m-p[1])
    if ep>max(2,.009*A):continue
    idx=round(p[1]/max(2,.015*A));a=cells.setdefault(idx,{});a[p[4]]=max(p[3],a.get(p[4],0));res.append(ep)
   if len(cells)<2:continue
   pos=[k*max(2,.015*A) for k in cells];span=(max(pos)-min(pos))/A;both=sum(len(v)>1 for v in cells.values());n=len(cells)
   # An explicit zero tick close to the colored common baseline is actual pixel evidence, not a forced zero.
   zz=int(any(p[2]==0 and abs(p[1]-base)<.04*A for p in pp));score=sum(.55+.45*max(s.values()) for s in cells.values())+.55*both+span+.55*zz
   vals=sorted({p[2] for p in pp if abs((p[2]-of)/m-p[1])<=max(2,.009*A)});step=float(np.median(np.diff(vals)));fit=dict(m=float(m),b=float(of),s=float(score),n=n,both=both,res=float(np.median(res)),lo=min(vals),hi=max(vals),step=step,zero=zz);axes.append((fit,pp))
 seen=set();aa=[]
 for fit,pp in sorted(axes,key=lambda q:-q[0]['s']):
  k=(round(math.log10(abs(fit['m'])),2),round(fit['b']/max(abs(fit['m'])*A,1e-9),1))
  if k not in seen:aa.append((fit,pp));seen.add(k)
 return [q[0] for q in aa[:7]],aa[0][1] if aa else []
def locate(im,tokens):
 B=rects(im);W,H=im.size;tick=numeric_tokens(tokens);V=variants(B,W,H);best=None
 for q,ori,base,bb in V:
  F,pp=mux(tick,W,H,ori,base,bb);f=F[0] if F else None;v=q*(.52+min(1.4,(f['s']/4 if f else 0)))
  if not best or v>best[0]:best=(v,ori,base,bb,F,pp)
 if not best:return {'ori':None,'marks':[],'fits':[],'ticks':[]}
 _,ori,base,bb,F,pp=best;mk=[]
 for l,r,t,b,cc,sat in bb:
  if ori=='v':u=(l+r)/2;tip=t if abs(b-base)<abs(t-base) else b;pos=1 if tip<=base else -1
  else:u=(t+b)/2;tip=r if abs(l-base)<abs(r-base) else l;pos=1 if tip>=base else -1
  reads=[]
  for x,y,xx,yy,v,c,src,tt in tick:
   if ori=='v':
    dist=(tip-yy if pos==1 else y-tip);align=abs((x+xx)/2-u);hdiff=(yy-y)
    ok= -.015*H<dist<.066*H and align<.55*(r-l)+1.5
   else:
    dist=(x-tip if pos==1 else tip-xx);align=abs((y+yy)/2-u);hdiff=(xx-x)
    ok= -.011*W<dist<.085*W and align<.45*(b-t)+1.5
   if ok:reads.append(dict(v=v,c=float(c)*math.exp(-max(0,dist)/max(4,.07*(H if ori=='v' else W))),raw_conf=c,bb=[x,y,xx,yy],src=src,txt=tt))
  reads.sort(key=lambda z:-z['c']);mk.append(dict(x=(l+r)/2 if ori=='v' else tip,y=tip if ori=='v' else (t+b)/2,tip=tip,u=u,pos=pos,box=[l,r,t,b],reads=reads))
 return dict(ori=ori,base=base,marks=mk,fits=F,ticks=[dict(co=p[1],v=p[2],conf=p[3],src=p[4],box=p[5]) for p in pp])


