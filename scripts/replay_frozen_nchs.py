"""Recompute the two NCHS temporal cohorts from frozen, public statistical-chart observations.
Uses the unchanged authored calibration and consensus functions. Positional scoring follows
the original orientation and category-interval-constrained Hungarian assignment. No raw
images, OCR inference, refitting on labels or data selection occur in this replay.
"""
import argparse,csv,json,hashlib,math,sys,os
from collections import defaultdict
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OMP_THREAD_LIMIT='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
from scipy.optimize import linear_sum_assignment
R=Path(__file__).resolve().parents[1];sys.path[:0]=[str(R/'source'/p)for p in ('joint_round','publication_round','quantity_round')]
from mechanisms import jointfit
from policy import scores,cues
ARMS={'original':'old','tick_only':'joint_ticks_only','joint_scale':'joint'}
def val(x):
 s=str(x).strip().lower();return None if s in ('','na','n/a','nan','missing','unknown','withheld','suppressed','unreported')else float(s)
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig',newline='')))
def close(a,b):return (a is None and b is None) or (a is not None and b is not None and abs(a-b)<=1e-9)
def score(gold,marks,ori):
 G=sorted(gold,key=lambda q:int(q['position']));gt_ori=G[0]['orientation'].lower()[0];maps={}
 if marks and ori==gt_ori:
  C=np.array([float(q['center'])for q in G]);L=np.array([float(q['span_lo'])for q in G]);H=np.array([float(q['span_hi'])for q in G]);Q=np.array([float(q['along'])for q in marks])
  X=np.where((Q[None,:]>=L[:,None])&(Q[None,:]<=H[:,None]),abs(C[:,None]-Q[None,:]),1e12)
  for i,j in zip(*linear_sum_assignment(X)):
   if X[i,j]<1e11:maps[int(i)]=int(j)
 matched=set(maps.values());rr=[];withheld=0
 extras=sum(q['consensus']is not None and j not in matched for j,q in enumerate(marks))
 for i,g in enumerate(G):
  y=val(g['target']);p=marks[maps[i]]['consensus']if i in maps else None
  if y is None:
   withheld+=int(p is not None);continue
  hit=lambda t:int(p is not None and abs(p-y)<=max(t*abs(y),1e-9))
  rr.append(dict(cohort=g['cohort'],figure=g['figure'],report=g['report'],position=g['position'],reference=y,prediction=p,correct1=hit(.01),correct5=hit(.05),correct10=hit(.10),returned=int(p is not None),absolute_relative_error_pct=abs(p-y)/abs(y)*100 if p is not None and y!=0 else None,factor10=int(p is not None and y!=0 and(abs(p/y)>=10-1e-10 or abs(p/y)<=.1+1e-12)),wrong_sign=int(p is not None and p*y<0)))
 return rr,extras,withheld
def putcsv(p,rs):
 with p.open('w',newline='',encoding='utf8')as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve()
 if out==R or R in out.parents:raise SystemExit('output must be outside released candidate')
 out.mkdir(parents=True,exist_ok=True)
 gg=defaultdict(list)
 for x in rows(R/'data/nchs_position_reference.csv'):gg[(x['cohort'],x['figure'])].append(x)
 rs=[];separate=[];parity=[];totals={}
 for c in ('initial','later'):
  for f in sorted((R/'data/nchs_reader_observations'/c).glob('*.json')):
   q=json.loads(f.read_text(encoding='utf8'));z=json.loads((R/'data/nchs_expected_marks'/c/f.name).read_text(encoding='utf8'));G=gg[c,f.stem]
   assert all(g['source_sha256']==z['source_sha256']==q['sha256']for g in G)
   loc=q['loc'];W,H=q['size'];share=q['percent_share']if 'percent_share' in q else cues(q['tok'])
   pred={'original':scores(loc,share),'tick_only':scores(jointfit(loc,H,W,13,'tick_only')[0],share),'joint_scale':scores(jointfit(loc,H,W,13)[0],share)}
   for name,k in ARMS.items():
    x=pred[name];y=z['arms'][k];assert q['loc']['ori']==z['orientation'] and len(x)==len(y)
    maxdiff=0.;valid=True
    for r,s in zip(x,y):
     assert all(r[k]==s[k]for k in ('along','x','y','box')),(c,f.name,name)
     for field in ('consensus','geometry','printed'):
      valid=valid and close(r[field],s[field])
      if r[field] is not None and s[field] is not None:maxdiff=max(maxdiff,abs(r[field]-s[field]))
    assert valid,(c,f.name,name,maxdiff)
    parity.append(dict(cohort=c,figure=f.stem,arm=name,marks=len(x),max_abs_diff=maxdiff))
    rr,extras,supp=score(G,x,q['loc']['ori']);rs.extend(dict(**r,arm=name)for r in rr)
    separate.append(dict(cohort=c,figure=f.stem,arm=name,extra=extras,withheld_returns=supp))
 # Independent per-position rescoring and aggregation for all 2,328 disclosed positions.
 expected=rows(R/'aggregates/frozen_cohort_results.csv')
 expected_tol=rows(R/'aggregates/tolerance_counts.csv')
 paired=rows(R/'aggregates/frozen_paired_effects.csv');per_report=[]
 for c,(N,M)in {'initial':(1326,1308),'later':(1002,984)}.items():
  cohort='original_351_400'if c=='initial'else'later_551_581'
  t={}
  for name in ARMS:
   q=[x for x in rs if x['cohort']==c and x['arm']==name]; meta=[x for x in separate if x['cohort']==c and x['arm']==name]
   assert len(q)==N and sum(x['returned']for x in q)==M
   vals={k:sum(x[k]for x in q)for k in ('correct1','correct5','correct10','returned','factor10','wrong_sign')};vals.update(MARE=sum(x['absolute_relative_error_pct'] for x in q if x['absolute_relative_error_pct']is not None)/M,extra=sum(x['extra']for x in meta),suppressed_returns=sum(x['withheld_returns']for x in meta))
   exp=next(x for x in expected if x['cohort']==cohort and x['arm']==name)
   for k in ('correct5','correct10','returned','factor10','wrong_sign','extra','suppressed_returns'):assert vals[k]==int(exp[k]),(c,name,k,vals[k],exp[k])
   assert abs(vals['MARE']-float(exp['mare_pct']))<1e-9
   exp1=next(x for x in expected_tol if x['cohort']==cohort and x['tolerance_pct']=='1')
   assert vals['correct1']==int(exp1[name.replace('joint_scale','joint')+'_correct'])
   t[name]=vals
  # Recompute paired report bootstrap directly from per-position results.
  groups=defaultdict(dict)
  for x in rs:
   if x['cohort']==c:groups[(x['figure'],x['position'])][x['arm']]=x
  rep=sorted({x['report']for x in t and [q['original']for q in groups.values()]},key=int)
  rng=np.random.default_rng(18471);draw=rng.integers(0,len(rep),size=(10000,len(rep)))
  for baseline in ('original','tick_only'):
   for metric in ('correct5','correct10','MARE'):
    num=[];den=[]
    for n in rep:
     subset=[q for q in groups.values()if q['original']['report']==n]
     if metric=='MARE':
      subset=[q for q in subset if all(x['absolute_relative_error_pct']is not None for x in q.values())]
      d=sum(q['joint_scale']['absolute_relative_error_pct']-q[baseline]['absolute_relative_error_pct']for q in subset);mul=1
     else:d=sum(q['joint_scale'][metric]-q[baseline][metric]for q in subset);mul=100
     den.append(len(subset));num.append(d)
    A=np.array(num);B=np.array(den);lo,hi=np.quantile(mul*A[draw].sum(1)/B[draw].sum(1),[.025,.975]);delta=float(mul*A.sum()/B.sum())
    endpoint='common_MARE' if metric=='MARE' else 'within'+metric.removeprefix('correct')
    exp=next(x for x in paired if x['cohort']==cohort and x['comparison']=='joint_minus_'+baseline and x['endpoint']==endpoint)
    assert np.allclose([delta,lo,hi],[float(exp['delta_pp']),float(exp['ci95_lower_pp']),float(exp['ci95_upper_pp'])],rtol=1e-10,atol=1e-9)
    per_report.append(dict(cohort=c,baseline=baseline,metric=metric,delta=delta,lower=float(lo),upper=float(hi)))
  totals[c]=t
 assert len(parity)==678 and len(rs)==3*2328
 receipt={'replayed_charts':226,'position_counts':{c:sum(x['cohort']==c for x in rs)//3 for c in ('initial','later')},'arm_replay_parity':678,'max_abs_mark_discrepancy':max(q['max_abs_diff']for q in parity),'all_main_counts_MARE_bootstrap_parity':True,'arm_metrics':totals,'paired_report_cluster_CIs':per_report}
 (out/'frozen_position_replay_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8');putcsv(out/'recomputed_nchs_positions.csv',rs);putcsv(out/'mark_parity.csv',parity)
 print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()

