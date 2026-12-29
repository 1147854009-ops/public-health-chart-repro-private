"""Prediction only, from PNG and pre-2021 knowledge bank. No test titles, units or CSV values."""
import os,sys,math,re,json,itertools,hashlib
from pathlib import Path as P
sys.path[:0]=[str(P(__file__).resolve().parent.parent/'rank_round')]
if not (P(__file__).parent/'tessdata').exists() and (P(__file__).parent.parent/'tessdata').exists():os.environ.setdefault('TESSDIR',str(P(__file__).resolve().parent.parent/'tessdata'))
sys.path.insert(0,str(P(__file__).resolve().parent.parent/'deps'))
from ocr_backend import read,T
from PIL import Image
import numpy as np
from scipy import ndimage as nd
from concurrent.futures import ProcessPoolExecutor
def num(s):
 s=str(s).replace('−','-').replace('–','-').replace(',','').replace(' ','').strip('$£€%~_()[]:;|')
 m=re.fullmatch(r'([+-]?(?:\d+\.?\d*|\.\d+))([kKmMbB]?)',s)
 if not m:return None
 return float(m[1])*{'':1,'k':1e3,'m':1e6,'b':1e9}[m[2].lower()]
def quantity(words,H):
 title=' '.join(i[6].lower() for i in words if (i[1]+i[3])/2<.26*H);body=' '.join(i[6].lower() for i in words if (i[1]+i[3])/2<.88*H);d=' '.join(title.replace('₂','2').split())
 if 'life expectancy' in d:k='life'
 elif 'fertility' in d or 'births per woman' in d:k='fert'
 elif 'child mortal' in d or 'under-five mortal' in d:k='child'
 elif 'emissions per capita' in d or 'emissions per person' in d:k='co2'
 elif 'clean fuel' in d and ('cooking' in d or 'cook' in d):k='clean'
 elif ('renewabl' in d and ('electric' in d or 'generation' in d)):k='renew'
 elif 'access to electricity' in d:k='elec'
 elif 'gdp' in d and 'growth' in d:k='growth'
 elif 'gdp per capita' in d:k='gdp'
 elif 'inflation' in d:k='infl'
 else:return None,False,d
 # Unambiguous lexical titles/units. Child mortality may be stated per 1000 or as %, so it needs a visible unit.
 cues={'child':bool('%' in body or 'percent' in body or 'per 100 live' in body) and ('per 1,000' not in body and 'per 1000' not in body),'growth':'%' in body or 'percent' in body,'infl':'%' in body or 'percent' in body,'life':'year' in body,'fert':'woman' in body,'co2':'tonne' in body or 'ton' in body,'gdp':'$' in body or 'dollar' in body,'clean':'%' in body or 'percent' in body,'renew':'%' in body or 'percent' in body,'elec':'%' in body or 'percent' in body}
 return k,cues[k],d
def endpoint(rgb):
 a=np.asarray(rgb.convert('RGB')).astype(int);h,w,_=a.shape;mask=(a.max(2)-a.min(2)>48)&(a.min(2)<202);mask[:int(.13*h)]=False;mask[int(.88*h):]=False;mask[:,:round(.025*w)]=False;mask[:,round(.97*w):]=False
 lab,n=nd.label(nd.maximum_filter(mask,size=3),structure=np.ones((3,3)));out=[]
 for k,sl in enumerate(nd.find_objects(lab)):
  t,l=sl;span=l.stop-l.start
  if span<.25*w or l.stop<.52*w:continue
  ys,xs=np.where(mask[sl]&(lab[sl]==k+1));right=xs.max();yy=ys[xs>=right-max(1,.0025*w)];out.append((span, l.start+right,float(t.start+np.median(yy))))
 if not out:return None
 _,x,y=max(out,key=lambda z:z[0]);return [float(x),y]
def tokens(im,psm,maxside):
 w,h=im.size;s=min(3.0,maxside/max(w,h));new=im.resize((max(1,round(w*s)),max(1,round(h*s))),Image.Resampling.LANCZOS)
 return [[l/s,t/s,r/s,b/s,num(st),c,st] for l,t,r,b,v,c,st in read(new,psm)],new.width*new.height
def evalnum(x,obs,H,sr):
 m,b=x;cells={}
 for v,c,y,src in obs:
  if abs((v-b)/m-y)>max(2.0,.011*H):continue
  ii=round(y/max(2,.017*H));d=cells.setdefault(ii,{});d[src]=max(c,d.get(src,0))
 n=len(cells);joint=sum(len(v)==2 for v in cells.values());cs=[max(d.values()) for d in cells.values()]
 means=float(np.mean(cs)) if cs else 0;span=(max(cells)-min(cells))*.017 if n else 0
 score=sum(.4+.6*c for c in cs)+.65*joint+.35*span
 return score,n,joint,means,span
def fits(obs,H):
 if len(obs)>38:obs=sorted(obs,key=lambda z:-z[1])[:38]
 can={}
 for (a,c,y,s),(b,d,z,t) in itertools.combinations(obs,2):
  if abs(z-y)<.055*H or a==b:continue
  m=(b-a)/(z-y)
  if m>=0:continue
  of=a-m*y;g=evalnum((m,of),obs,H,None)
  if g[1]<2:continue
  k=(round(math.log10(-m),2),round(of/max(1e-12,abs(m)*H)*30))
  if k not in can or can[k][0]<g[0]:can[k]=(g[0],m,of,*g[1:])
 return sorted(can.values(),reverse=True)[:9]
def legal(v,k,bank):
 if not k:return True
 lo,hi=bank[k]['bounds'];return (lo is None or lo<=v) and (hi is None or v<=hi)
def regular_prior(v,k,bank):
 if not k or bank[k]['center_log'] is None:return 0
 a=bank[k];lv=math.log10(max(abs(v),a['floor']));z=(lv-a['center_log'])/a['width'];return -min(4.,1.5*math.log1p(z*z/2))
def infer(args):
 path,qual,bk=args;orig=Image.open(path).convert('RGB');im=orig if qual=='native' else orig.resize((360,max(1,round(360*orig.height/orig.width))),Image.Resampling.LANCZOS);w,h=im.size;img=im.convert('L');ptr=endpoint(im)
 words,cost=tokens(img,T.PSM.SPARSE_TEXT,1180);k,ok,title=quantity(words,h);obtained=k if ok else None
 col=[r for r in words if r[4] is not None and .003*w<r[2]<.42*w and .10*h<(r[1]+r[3])/2<.84*h];cx=[r[2] for r in col];groups=[]
 for x in cx:
  D=[(r[4],r[5],(r[1]+r[3])/2,0) for r in col if abs(r[2]-x)<=max(2,.012*w)];F=fits(D,h);ys=[s[2] for s in D];span=(max(ys)-min(ys))/h if ys else 0;rs=len({round(y/max(2,.016*h)) for y in ys});g=F[0][0] if F and F[0][3]>=3 and span>=.15 else -20;dense=rs*(.2+span)*(1-.3*x/w)
  groups.append((g,dense,x,D))
 if groups:g,dens,x,D=max(groups,key=lambda a:(a[0],a[1]))
 else:g,dens,x,D=-20,0,.09*w,[]
 ww=max(8,round(.15*w));x0=max(0,min(w-ww,round(x+.021*w)-ww));strip=img.crop((x0,0,x0+ww,h));s=min(3.8,max(1,1150/h));sz=(max(1,round(ww*s)),max(1,round(h*s)));pp=Image.new('L',(sz[0]+32,sz[1]+32),255);pp.paste(strip.resize(sz,Image.Resampling.LANCZOS),(16,16))
 rr=read(pp,T.PSM.SINGLE_BLOCK);zoom=[(num(st),c,((t+b)*.5-16)/s,1) for l,t,r,b,_,c,st in rr if num(st) is not None and abs(x0+(r-16)/s-x)<=max(3,.028*w) and .10*h<((t+b)*.5-16)/s<.84*h];obs=D+zoom;F=fits(obs,h)
 meta=dict(image_hash=hashlib.sha256(orig.tobytes()).hexdigest(),quality=qual,recognized=k,unit_recognized=ok,ocr_title=title,endpoint=ptr,three_initial=g>-20,ocr_pixels=int(cost+pp.width*pp.height),wh=[w,h],n_candidates_raw=len(F),rows=[[v,c,y,src] for v,c,y,src in obs])
 if ptr is None or not F:return meta|{'arms':{}}
 yp=ptr[1];raw=[]
 # Competing x0.1 and x10 are explicit decimal ambiguity candidates. Never silently apply a new unit if no evidence.
 for row in F:
  support,m,b,n,j,cf,sp=row;v=m*yp+b
  for mult in [1,.1,10]:
   vv=v*mult
   if not np.isfinite(vv):continue
   penalty=(0 if mult==1 else (1.15+.38*min(4,j)+.18*min(6,n)))
   raw.append(dict(v=float(vv),s=support-penalty,raw_s=support,from_expansion=mult!=1,mult=mult,n=n,j=j,cf=cf,span=sp,pr=regular_prior(vv,obtained,bk),allowed=legal(vv,obtained,bk)))
 def best(fn,arr):
  return max(arr,key=fn)
 visual=best(lambda a:a['s'],raw);allow=[a for a in raw if a['allowed']] or raw;hard=best(lambda a:a['s'],allow)
 prior=best(lambda a:(a['pr'],a['s']),allow) if obtained else visual
 Fsoft=lambda a:a['s']+1.05*a['pr']-3.0*(not a['allowed'])
 soft=best(Fsoft,raw);alt=[a for a in raw if abs(a['v'])>1e-12 and abs(soft['v'])>1e-12 and (abs(math.log10(abs(a['v']/soft['v'])))>.68 or a['v']*soft['v']<0)];margin=Fsoft(soft)-max((Fsoft(a) for a in alt),default=Fsoft(soft)-3);strong=lambda a: float(a['n']+.55*a['j']+.15*a['cf']+.1*a['span'])
 return meta|{'arms':{'vision_ocr':[visual['v'],visual['cf']],'vision_anchors':[visual['v'],strong(visual)],'hard_range':[hard['v'],strong(hard)],'prior_only':[prior['v'],prior['pr']+strong(prior)*.001],'soft_competition':[soft['v'],float(1.5*min(margin,5)+strong(soft)*.4+(.2 if obtained else 0))]},'winner_scaled':soft['from_expansion'],'n_candidates':len(raw),'scale_margin':margin}
if __name__=='__main__':
 meta=json.loads(P('metadata.json').read_text());ref=json.loads(P('manifest.json').read_text());bk={}
 for r in meta:
  old=[t['v'] for t in r['historical'] if t['v']!=0];lo,hi=r['lb'],r['ub'];a=np.asarray(old)
  floor=max(1e-9,.03*np.median(abs(a))) if len(a) else 1e-8
  q=np.log10(np.maximum(abs(a),floor));cn=float(np.median(q)) if len(q) else None;width=max(.25,float(1.4826*np.median(abs(q-cn)))) if len(q) else .3
  bk[r['key']]=dict(bounds=[lo,hi],floor=float(floor),center_log=cn,width=width,n_hist=len(old),p05=float(np.quantile(a,.05)) if len(a) else None,p95=float(np.quantile(a,.95)) if len(a) else None)
 P('historical_prior.json').write_text(json.dumps(bk,indent=1));rr=[r for r in ref if r['status']=='eligible'];inputs=[(str(P('assets')/(r['id']+'.png')),q,bk) for r in rr for q in ['native','360px']]
 with ProcessPoolExecutor(3) as ex,open('outputs.jsonl','w') as f:
  for i,(r,(pa,q,b),o) in enumerate(zip([r for r in rr for _ in range(2)],inputs,ex.map(infer,inputs,chunksize=2))):
   f.write(json.dumps(o|{'id':r['id']})+'\n');f.flush()
   if i%20==0:print(i,flush=True)


