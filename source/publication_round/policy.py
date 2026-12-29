from core import *
def dist(a,b,step):
 if a is None or b is None:return 1.2
 return min(8,abs(a-b)/(max(.05*step,.02*max(abs(a),abs(b)),1e-9)))
def grade(raw):
 if not raw:return (None,0)
 vals={}
 for r in raw:
  z=vals.setdefault(r['v'],{});z[r['src']]=max(z.get(r['src'],0),r['c'])
 s=[(max(c.values())+.25*(len(c)>1),v) for v,c in vals.items()];sc,v=max(s);return v,sc
def read_box(im,box):
 x,y,xx,yy=box;W,H=im.size;bh=max(2,yy-y);p=im.convert('L').crop((max(0,int(x-1.2)),max(0,int(y-1.2)),min(W,math.ceil(xx+1.2)),min(H,math.ceil(yy+1.2))))
 if not p.width or not p.height:return None,0
 # one bounded OCR action; strip small raised components to the LEFT of a main digit. Do not remove low decimal points, minus signs or normal-height digits.
 a=np.asarray(p);lo=float(a.min());hi=float(a.max());mask=a<(lo+.50*(hi-lo));lab,n=ndi.label(mask);bb=ndi.find_objects(lab);tall=[(i,s) for i,s in enumerate(bb) if s[0].stop-s[0].start>=.56*p.height and s[1].stop-s[1].start>=1]
 ar=a.copy()
 if tall:
  top=min(s[0].start for _,s in tall);bottom=float(np.median([s[0].stop for _,s in tall]));left=min(s[1].start for _,s in tall)
  for i,s in enumerate(bb):
   if s[1].stop<=left+.5 and s[0].stop<top+.66*(bottom-top) and s[0].stop-s[0].start<.75*(bottom-top):ar[lab==i+1]=min(255,hi)
 p=Image.fromarray(ar);fc=min(284/p.width,103/p.height);sz=(max(1,round(p.width*fc)),max(1,round(p.height*fc)));tmp=Image.new('L',(320,128),255);tmp.paste(p.resize(sz,Image.Resampling.LANCZOS),((320-sz[0])//2,(128-sz[1])//2));z=read(tmp,T.PSM.SINGLE_LINE);qq=[(c,number(txt)) for l,t,r,b,_,c,txt in z if number(txt)!=None]
 return (max(qq)[1],max(qq)[0]) if qq else (None,0)
def cues(tokens):
 text=' '.join(r[4].lower() for r in tokens)
 known_share=bool(re.search(r'(percentage of|percent of|percent distribution|share of|portion of)',text)) and not re.search(r'(percent\s+change|growth|increase|decrease)',text)
 return known_share
def propose(loc,im):
 marks,F,ticks=loc['marks'],loc['fits'],loc['ticks'];out=[];W,H=im.size
 if F:
  fit=F[0];m,b,step=fit['m'],fit['b'],fit['step']
 else:m=b=None;step=1
 for i,t in enumerate(marks):
  lab,conf=grade(t['reads']);g=None if m==None else m*t['tip']+b
  if not t['reads']:continue
  box=t['reads'][0]['bb'];gap=dist(g,lab,step);dis=len(set(o['v'] for o in t['reads']))-1
  out.append(dict(kind='bar',i=i,uc=float(min(8,gap)+min(1,max(0,dis))),cf=float(min(1,conf)),box=box))
 for i,p in enumerate(ticks):
  if any(o['kind']=='tick' and abs(o['co']-p['co'])<max(1.5,.01*(H if loc['ori']=='v' else W)) for o in out):continue
  vals=[(f['m']*p['co']+f['b'],f['s']) for f in F];c=0.
  for val,s in vals[1:]:
   df=dist(vals[0][0],val,step);c=max(c,min(6,df)*max(0,min(1,1-(vals[0][1]-s)/3)))
  # One high-confidence tick cannot tell two competing scales apart if the predicted values there coincide.
  mismatch=dist(p['v'],vals[0][0],step) if F else 1
  out.append(dict(kind='tick',i=i,uc=float(c+.2*min(4,mismatch)+.03),cf=float(p['conf']),box=p['box'],co=p['co']))
 return out
def update(loc,act,rr):
 import copy
 L=copy.deepcopy(loc);v,cf=rr
 if not act or v==None or cf<.35:return L
 if act['kind']=='bar':L['marks'][act['i']]['reads'].append(dict(v=v,c=float(cf)*1.10,raw_conf=cf,bb=act['box'],src='crop',txt=str(v)));return L
 if not L['fits']:return L
 pt=L['ticks'][act['i']];new=[]
 for f in L['fits']:
  residual=abs((v-f['b'])/f['m']-pt['co']);z=dict(f);z['s']+=1.8*cf if residual<max(2.,f['res']+2.2) else 0;new.append(z)
 L['fits']=sorted(new,key=lambda f:-f['s']);return L
def scores(L,is_share):
 f=L['fits'][0] if L['fits'] else None;ans=[]
 for mk in L['marks']:
  obs=mk['reads'];v,c=grade(obs);tv,tc=grade([q for q in obs if q['src']=='T']);rv,rc=grade([q for q in obs if q['src']=='R']);g=None if not f else f['m']*mk['tip']+f['b'];step=f['step'] if f else 1
  span=(f['hi']-f['lo']) if f else 1;err=(max(1.8,f['res']+1.5)*abs(f['m'])+.035*step) if f else 0;cl=1 if f is None else sum(1 for q in L['fits'] if q['s']>=f['s']-1.2 and dist(q['m']*mk['tip']+q['b'],g,step)>2)
  gf=(f['n']+.5*f['both']+.25*f['zero']-.6*cl if f else 0);physical_ok=not is_share or v==None or 0<=v<=100
  vr=v if v!=None and (not f or f['lo']-1e-12<=v<=f['hi']+1e-12) else g
  ph=v if v!=None and physical_ok else g
  agree=[a for a in obs if g!=None and abs(a['v']-g)<=err and (not is_share or 0<=a['v']<=100)];cval,cc=grade(agree)
  # Coordinate testimony wins when OCR reads disagree outside measured pixel uncertainty; proximity does not recover an unread token.
  new=cval if cval!=None else (g if g!=None else v);newconf=float(gf+(.9+min(1.,cc) if agree else 0)-(.7 if v!=None and not agree else 0));oldconf=float(c) if v!=None else -.3
  ans.append(dict(x=mk['x'],y=mk['y'],along=mk['u'],box=mk['box'],geometry=g,fit_conf=gf,printed=v,print_conf=oldconf,printed_T=tv,printed_R=rv,visual_range=vr,physical=ph,consensus=new,newconf=newconf,glyph_support=len(agree),radius=err))
 return ans
def predict(p):
 im=Image.open(p).convert('RGBA');bg=Image.new('RGBA',im.size,'white');bg.alpha_composite(im);im=bg.convert('RGB');tic=time.perf_counter();tok,tinfo=reads(im);L=locate(im,tok);pols={};actions=propose(L,im);t3=0
 for name in ['fixed','low_conf','conflict']:
  if actions:
   bars=[a for a in actions if a['kind']=='bar'];lower=sorted(bars or actions,key=lambda q:sum(q['box'][:2]));a=(lower[len(lower)//2] if name=='fixed' else min(actions,key=lambda q:(q['cf'],q['i'])) if name=='low_conf' else max(actions,key=lambda q:(q['uc'],-q['cf'])))
   t=time.perf_counter();rr=read_box(im,a['box']);t3+=time.perf_counter()-t;U=update(L,a,rr)
  else:a=None;rr=(None,0);U=L
  pols[name]=dict(action=a,read=rr,marks=scores(U,cues(tok)))
 return dict(id=P(p).stem,wh=im.size,orientation=L['ori'],percent_share=cues(tok),n_tick_candidates=len(L['fits']),axis=L['fits'][:2],base=scores(L,cues(tok)),policies=pols,global_cost=tinfo,mean_crop_s=t3/3,total_diagnostic_s=time.perf_counter()-tic)
if __name__=='__main__':
 inp=P(sys.argv[1]);pp=sorted(q for q in inp.rglob('*') if q.suffix.lower() in ('.gif','.png','.jpg','.jpeg')) if inp.is_dir() else [inp]
 with open(sys.argv[2],'w',encoding='utf8') as fo:
  for f in pp:
   ans=predict(f);fo.write(json.dumps(ans)+'\n');fo.flush();print(f.name,len(ans['base']),ans['orientation'],round(ans['total_diagnostic_s'],1),flush=True)

