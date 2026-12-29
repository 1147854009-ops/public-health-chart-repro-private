"""Two independent, raster-only model changes: global label/mark scale factors; discrete category slots with subpixel bar support."""
from register import *
import copy,math,itertools,collections
from core import np,number,numeric_tokens
from policy import scores,grade,cues
def groups(loc,H,W):
 ax=H if loc['ori']=='v' else W
 data=[]
 for q in sorted(loc['ticks'],key=lambda q:q['co']):
  if not data or abs(q['co']-data[-1][0])>max(2,ax*.008):data.append([q['co'],{},'t',[]])
  vals=data[-1][1];v=q['v'];vals[v]=max(vals.get(v,0),max(.10,q['conf']));data[-1][3].append(q['co']);data[-1][0]=float(np.median(data[-1][3]))
 for mk in loc['marks']:
  vals={}
  for o in mk['reads']:vals[o['v']]=max(vals.get(o['v'],0),min(1.,max(.10,o['c'])))
  if vals:data.append([mk['tip'],vals,'b',[]])
 return data
def jointfit(L,H,W,seed=13,mode='joint'):
 if not L['marks']:return L,{}
 data=groups(L,H,W);ax=H if L['ori']=='v' else W
 if mode=='tick_only':data=[i for i in data if i[2]=='t']
 if len(data)<3:return L,{}
 A=np.array([z[0] for z in data]);wt=np.array([1. if z[2]=='t' else .75 for z in data]);roles=np.array([z[2] for z in data]);vs=np.full((len(A),max(len(z[1]) for z in data)),np.nan);lp=np.zeros_like(vs)
 for i,(_,vs0,_,__) in enumerate(data):
  for j,(v,c) in enumerate(sorted(vs0.items(),key=lambda t:-t[1])):vs[i,j]=v;lp[i,j]=c/max(sum(vs0.values()),1e-12)
 F=[(z['m'],z['b']) for z in L['fits']];pairs=[(i,v) for i,z in enumerate(data) for v in z[1]]
 arr=list(itertools.combinations(pairs,2));rng=np.random.default_rng(seed)
 if len(arr)>1200:arr=[arr[i] for i in rng.choice(len(arr),1200,replace=False)]  # hypothesis sample only, no learned weights.
 for (i,v),(j,w) in arr:
  if abs(A[i]-A[j])<.075*ax or v==w:continue
  m=(v-w)/(A[i]-A[j])
  if (m<0)!=(L['ori']=='v'):continue
  F.append((m,v-m*A[i]))
 if not F:return L,{}
 hys=list(dict.fromkeys((round(m,12),round(b,10)) for m,b in F if np.isfinite(m+b) and abs(m)>1e-10))
 if not hys:return L,{}
 sigma=np.array([1.6 if s=='t' else 2.1 for s in roles]);noise=.12
 def stat(m,b):
  e=(vs-(m*A+b)[:,None])/(abs(m)*sigma[:,None]);k=np.exp(-.5*np.nan_to_num(e,nan=1e3)**2)*lp;Likel=noise+(1-noise)*k.sum(1)
  score=float(sum(wt*np.log(Likel)));j=np.argmax(k,1);ids=np.arange(len(A));res=np.abs(e[ids,j]);fit=res<=2.3;return score,vs[ids,j],fit,res
 best=max(hys,key=lambda h:stat(*h)[0]);m,b=best;s,ys,mk,_=stat(m,b);m0,b0=m,b
 for _ in range(4):
  if sum(mk)<3 or np.ptp(A[mk])<.075*ax:break
  z=np.polyfit(A[mk],ys[mk],1,w=np.sqrt(wt[mk])/sigma[mk]);s1,y1,k1,e1=stat(*z)
  if s1<s-1e-7:break
  m,b,s,ys,mk=float(z[0]),float(z[1]),s1,y1,k1
 # Outlier indicators are separate for ticks and mark labels. Do not return an unsupported joint estimate.
 tags=collections.Counter(roles[mk]);n=int(mk.sum());old=L['fits'][0] if L['fits'] else None
 delta=s-stat(old['m'],old['b'])[0] if old else float('inf')
 if n<3 or (not old and (tags['b']<2 or np.ptp(A[mk])<.16*ax)):return L,{}
 l=C=copy.deepcopy(L);step=(old['step'] if old else max(abs(m)*ax*.12,1e-8))
 if old and delta<.15:return L,dict(changed=False,delta=round(delta,4))
 fit=dict(m=m,b=b,s=float(n),n=n,both=tags['t'],res=float(np.median(abs(ys[mk]-(m*A[mk]+b))/abs(m))),lo=min(ys[mk]),hi=max(ys[mk]),step=step,zero=int(bool(any(ys[mk]==0))))
 l['fits']=[fit]+l['fits'];return l,dict(changed=True,end=tags['b'],axis=tags['t'],delta=None if not old else round(delta,4),ratio=None if not old else m/old['m'])
def lattice_proposals(marks,width,S):
 pts=np.array(sorted(m['u'] for m in marks));out=[]
 if len(pts)<3:return []
 # Genuine regular pitch or repeated within-group gaps. Using smallest gap on irregularly spaced bars alone is not evidence of a category.
 D=np.diff(pts);H=sorted({round(d/k,1) for d in D for k in range(1,4) if .90*width<d/k<max(5.5*width,.25*S)})
 for h in H:
  for u in pts:
   delta=np.abs(pts-u-np.rint((pts-u)/h)*h);good=delta<=max(1.65,.16*width)
   if good.sum()<max(3,math.ceil(len(pts)*.66)):continue
   span=pts[good];score=good.sum()-.20*sum(np.maximum(0,np.rint(np.diff(span)/h)-1))+.015*h/width
   out.append((score,u,h))
 if not out:return []
 s,a,d=max(out);return [a+k*d for k in range(math.floor((min(pts)-a)/d)-1,math.ceil((max(pts)-a)/d)+2) if .08*S<a+k*d<.96*S and min(abs(pts-(a+k*d)))>.63*width]
def barcols(a,marks,ori):
 cc=[]
 for m in marks:
  l,r,t,b=m['box'];crop=a[int(t):int(b),int(l):int(r)]
  if not crop.size:continue
  v,c=np.unique(crop,return_counts=True);cc.append(int(v[np.argmax(c)]))
 return set(cc)
def slotfill(im,L,Q,mode='full'):
 out=copy.deepcopy(L);marks=out['marks']
 if len(marks)<2:return out,[]
 W,H=im.size;ori=L['ori'];S=W if ori=='v' else H;A=H if ori=='v' else W;pix=np.asarray(im,dtype=np.int32);code=pix[:,:,0]*65536+pix[:,:,1]*256+pix[:,:,2];color=barcols(code,marks,ori);M=np.isin((code if ori=='v' else code.T),list(color));width=float(np.median([(m['box'][1]-m['box'][0]) if ori=='v' else (m['box'][3]-m['box'][2]) for m in marks]));base=round(L['base']);U=np.array([m['u'] for m in marks]);Pgrid=lattice_proposals(marks,width,S);cand=[]
 # Grouped bars have unequal within- and between-group gaps. Recover a separate pitch from each observed fill, instead of fitting a fake equally spaced all-series lattice.
 colors=collections.defaultdict(list)
 for mr in marks:
  box=mr['box'];vals,cnts=np.unique(code[int(box[2]):int(box[3]),int(box[0]):int(box[1])],return_counts=True)
  if len(vals):colors[int(vals[np.argmax(cnts)])].append(mr)
 for subset in colors.values():
  if 3<=len(subset)<len(marks):
   for cand_u in lattice_proposals(subset,width,S):
    if min(abs(U-cand_u))>.64*width:Pgrid.append(cand_u)
 # Tiny, directly observed square-edged marks of exactly the same color/width as full-height bars.
 for d in range(-4,5):
  yy=base+d
  if yy<0 or yy>=A:continue
  row=M[yy];ix=np.where(np.diff(np.pad(row.astype(int),(1,1))))[0].reshape(-1,2)
  for left,right in ix:
   w=right-left;u=(left+right)/2
   if not (.68*width<=w<=1.32*width and min(abs(U-u))>.61*width and min(U)-max(2.8*width,.12*S)<u<max(U)+max(2.8*width,.12*S)):continue
   if not (0<u<S):continue
   # Exclude plot-wide baseline strokes, annotation rules and stray legend swatches.
   cand.append(dict(u=u,lo=left,hi=right,coords=[yy],mark=True))
 z=[]
 for cc in cand:
  same=next((t for t in z if abs(t['u']-cc['u'])<max(1.5,.21*width)),None)
  if same:same['coords']+=cc['coords']
  else:z.append(cc)
 # Test slot regularity against an independently observed number near the baseline, NOT the reference number/category.
 for x,y,xx,yy,v,cf,src,raw in numeric_tokens(Q):
  if ori=='v':u=(x+xx)/2;tip=(y+yy)/2
  else:u=(y+yy)/2;tip=(x+xx)/2
  if cf<.35 or min(abs(U-u))<.67*width or abs(tip-base)>max(10,.061*A):continue
  cand0=next((t for t in z if abs(t['u']-u)<=max(1.5,width*.45)),None)
  if cand0 is None:
   if mode=='pixels_only' or not Pgrid:continue
   q=min(Pgrid,key=lambda k:abs(k-u))
   if abs(q-u)>max(2,.26*width):continue
   cand0=dict(u=q,lo=q-width/2,hi=q+width/2,coords=[],mark=False);z.append(cand0)
  cand0.setdefault('reads',[]).append(dict(v=v,c=cf,raw_conf=cf,bb=[x,y,xx,yy],src=src,txt=raw))
 F=L['fits'][0] if L['fits'] else None;diag=[]
 for c in z:
  u,coords,rr=c['u'],sorted(set(c['coords'])),c.get('reads',[]);v,cf=grade(rr);ls=int(c['lo']);rs=int(c['hi'])
  if coords:
   if min(abs(p-base) for p in coords)>2 or max(coords)-min(coords)>7:continue
   tip=(min(coords) if abs(min(coords)-base)>=abs(max(coords)+1-base) else max(coords)+1)
   state='raster_small'
  else:
   if F is None or v is None:continue
   basev=F['m']*base+F['b']
   if abs(basev-v)>max(abs(F['m'])*3.1,.018*F['step']):continue
   tip=base;state='printed_zero' if v==0 else 'printed_at_baseline'
  mk=dict(x=float(u if ori=='v' else tip),y=float(tip if ori=='v' else u),tip=float(tip),u=float(u),pos=1 if (ori=='v')==(tip<=base) else -1,box=[ls,rs,min(tip,base),max(tip,base)] if ori=='v' else [min(tip,base),max(tip,base),ls,rs],reads=rr,slot_state=state)
  marks.append(mk);diag.append([float(u),state,v])
 marks.sort(key=lambda m:m['u']);return out,diag
def run(im,Z,seed=13):
 st=time.perf_counter();L=Z['loc'];Q=Z['tok'];W,H=im.size;share=cues(Q);J,meta=jointfit(L,H,W,seed);S,diag=slotfill(im,L,Q);SP,_=slotfill(im,L,Q,'pixels_only');JT,mt=jointfit(L,H,W,seed,'tick_only');SJ,d2=slotfill(im,J,Q);JS,m2=jointfit(S,H,W,seed)
 methods={}
 for k,l in [('old',L),('joint',J),('slots',S),('slots_pixels_only',SP),('joint_ticks_only',JT),('joint_slots',JS),('joint_first_slots',SJ)]:
  mk=scores(l,share); 
  for a,t in zip(mk,l['marks']):
   a['state']=t.get('slot_state','original')
   if a['state'] in ('printed_zero','printed_at_baseline'):a['consensus']=grade(t['reads'])[0]
  methods[k]=mk
 return dict(id=Z['id'],sha=Z['sha256'],ori=L['ori'],meta=meta,slots=diag,arms=methods,seconds_opt=time.perf_counter()-st)
if __name__=='__main__':
 with open(sys.argv[3],'w',encoding='utf8') as fo:
  for p in images(sys.argv[1]):
   im,z=get(p,sys.argv[2]);ans=run(im,z,int(sys.argv[4]) if len(sys.argv)>4 else 13);fo.write(json.dumps(ans,allow_nan=False)+'\n');fo.flush();print(p.stem,len(ans['slots']),ans['meta'],flush=True)

