"""Independently recompute main-result numeric tables from supplied sufficient statistics.

This module does not perform OCR, image localization, calibration or reference adjudication.
No observed value, prediction, or chart/position key is present in marginal-error data.
"""
import argparse, csv, json, math, re, sys, hashlib
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
ARMS=('original','tick_only','joint_scale')
COHORTS={'original_351_400':(1326,1308,208,126,41),'later_551_581':(1002,984,129,100,29)}
p=argparse.ArgumentParser()
p.add_argument('--out', type=Path, default=ROOT.parent/'verification_outputs')
p.add_argument('--mode', choices=['all','initial','later','external'],default='all')
args=p.parse_args();dest=args.out.resolve()
if ROOT==dest or ROOT in dest.parents:
    p.error('--out must be outside the immutable package directory')
dest.mkdir(parents=True,exist_ok=True)
def read(n):
    with (ROOT/n).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(n,x):
    if not x:return
    with (dest/n).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(x[0]));w.writeheader();w.writerows(x)
checks=0
def check(ok,why):
    global checks
    checks+=1
    if not ok:raise AssertionError(why)
def eq(a,b,why,tol=1e-9):
    check(bool(np.allclose(a,b,rtol=1e-10,atol=tol)),f'{why}: {a} vs {b}')
def pretty(x,d=2):return round(float(x),d)
def boot(d,n,factor=1):
    draw=np.random.default_rng(18471).integers(0,len(n),size=(10000,len(n)))
    return list(factor*np.quantile(d[draw].sum(1)/n[draw].sum(1),[.025,.975]))
def arr(rows,col,typ=float):return np.array([typ(x[col])for x in rows])
def row(r,**extras):return dict(**r,**extras)
agg=read('aggregates/report_sufficient_statistics.csv')
ext=read('aggregates/external_transfer_summary.csv')
margin=read('data/fig4_error_marginal_frequencies.csv')
thresholds=read('aggregates/tolerance_counts.csv')
bands=read('aggregates/error_band_transitions.csv')
paired=read('aggregates/frozen_paired_effects.csv')
expected=read('aggregates/frozen_cohort_results.csv')
res=dict(cohorts={},table1=[],table2=[],table3=[],fig3=[],fig4_label_counts=[],gapfill=[],limitations={})
curve=[];reportcontr=[];grouppoints=[]
for c,(N,M,n_screen,n_eligible,nrep) in COHORTS.items():
    if args.mode in ('initial','later') and not c.startswith('original' if args.mode=='initial' else 'later'):continue
    if args.mode=='external':continue
    k=1 if c.startswith('original') else 2
    rr=sorted([x for x in agg if x['cohort']==c],key=lambda r:int(r['report']))
    screening=read('data/nchs_series'+str(k)+'_screening.csv')
    incl=[q for q in screening if q['eligible']=='1']
    eq([len(rr),len(screening),len(incl),len({x['report']for x in incl})],[nrep,n_screen,n_eligible,nrep],c+' screening')
    counts=Counter(q['eligibility_reason']for q in screening)
    check(all(q['native_image_sha256']for q in incl),'included hashes')
    n=arr(rr,'n_disclosed',int);m=arr(rr,'n_common_matched_nonzero',int)
    eq([n.sum(),m.sum(),arr(rr,'n_suppressed',int).sum()],[N,M,1],c+' denominators')
    for method in ARMS:
        r=next(x for x in expected if x['cohort']==c and x['arm']==method)
        ma=arr(rr,method+'_sum_absolute_relative_error_pct')
        sub=[x for x in margin if x['cohort']==c and x['method']==method]
        check(len(sub)>1 and all(set(x)=={'cohort','method','absolute_relative_error_pct','frequency'} for x in sub),'unlinked data fields')
        miss=[x for x in sub if x['absolute_relative_error_pct']=='NO_RETURN']
        check(len(miss)==1,'one missing category')
        missing=int(miss[0]['frequency'])
        fp=sorted((float(x['absolute_relative_error_pct']),int(x['frequency']))for x in sub if x['absolute_relative_error_pct']!='NO_RETURN')
        check(len(fp)==len({v for v,k in fp})and all(math.isfinite(v) and v>=0 and k>0 for v,k in fp),'finite unique frequency bins')
        eq([sum(k for v,k in fp),missing],[M,N-M],'marginal return counts')
        eq(sum(v*k for v,k in fp),ma.sum(),method+' exact marginal MARE numerator')
        # Curve vertices match the paper's error-survival function: each exact positive
        # residual threshold is a vertical drop. At zero, all exact matches are removed.
        remaining=N-sum(k for v,k in fp if v==0)
        curve.append(dict(cohort=c,method=method,threshold_pct=0.0,side='right',outside_count=remaining,outside_pct=100*remaining/N))
        for v,freq in fp:
            if v==0:continue
            curve.append(dict(cohort=c,method=method,threshold_pct=v,side='left',outside_count=remaining,outside_pct=100*remaining/N))
            remaining-=freq
            curve.append(dict(cohort=c,method=method,threshold_pct=v,side='right',outside_count=remaining,outside_pct=100*remaining/N))
        eq(remaining,missing,'curve terminal floor')
        curve.append(dict(cohort=c,method=method,threshold_pct=40.0,side='right',outside_count=remaining,outside_pct=100*remaining/N))
        for tau in (1,5,10):
            hit=sum(freq for v,freq in fp if v<=tau)
            t=next(q for q in thresholds if q['cohort']==c and int(q['tolerance_pct'])==tau)
            eq(hit,int(t[method.replace('joint_scale','joint')+'_correct']),f'{c} {method} threshold {tau}')
    for tau in (5,10):
        hit=[int(arr(rr,a+'_correct'+str(tau),int).sum())for a in ARMS]
        vals={'tolerance_pct':tau,'denominator':N}
        vals.update({arm+'_count':v for arm,v in zip(ARMS,hit)})
        vals.update({arm+'_accuracy_pct':100*v/N for arm,v in zip(ARMS,hit)})
        for a in ARMS[:2]:
            d=arr(rr,'joint_scale_correct'+str(tau))-arr(rr,a+'_correct'+str(tau))
            s=next(x for x in paired if x['cohort']==c and x['endpoint']=='within'+str(tau) and x['comparison']=='joint_minus_'+a)
            delta=100*d.sum()/N; ci=boot(d,n,100)
            eq([delta]+ci,[float(s['delta_pp']),float(s['ci95_lower_pp']),float(s['ci95_upper_pp'])],'table '+str(k)+' paired whole-report bootstrap')
            vals['joint_minus_'+a+'_pp']=delta;vals['joint_minus_'+a+'_ci95']=ci
        res['table'+str(k)].append(vals)
    cmeta=dict(screened=n_screen,excluded=n_screen-n_eligible,eligible=n_eligible,reports=nrep,withheld=1,disclosed=N,common_nonzero=M,screening_reasons=dict(counts),missing=N-M)
    res['cohorts'][c]=cmeta
    for field in ('factor10','wrong_sign','extra','suppressed_returns'):
        cmeta[field]={a:int(arr(rr,a+'_'+field,int).sum())for a in ARMS}
    ma={a:float(arr(rr,a+'_sum_absolute_relative_error_pct').sum()/M) for a in ARMS}
    d=arr(rr,'joint_scale_sum_absolute_relative_error_pct')-arr(rr,'tick_only_sum_absolute_relative_error_pct')
    ci=boot(d,m)
    cmeta['mare_pct']=ma; cmeta['joint_minus_tick_mare_pp']=float(d.sum()/M);cmeta['joint_minus_tick_mare_ci95']=ci
    for tau in (1,5,10):
        t=next(q for q in thresholds if q['cohort']==c and int(q['tolerance_pct'])==tau)
        bn=['0_to_1','over_1_to_5','over_5_to_10','over_10','no_read']
        b=np.zeros((5,5),dtype=int)
        for q in bands:
            if q['cohort']==c:b[bn.index(q['tick_band']),bn.index(q['joint_band'])]=int(q['count'])
        # Cross-paired band frequencies preserve gains and losses, unlike the unpaired marginal counts.
        i=(1,5,10).index(tau)
        gain=int(b[i+1:4,:i+1].sum());loss=int(b[:i+1,i+1:4].sum())
        eq([gain,loss],[int(t['newly_within']),int(t['crossed_out'])],'paired gains and losses')
        res['fig4_label_counts'].append(dict(cohort=c,tolerance_pct=tau,newly_within=gain,crossed_out=loss))
    for q in rr:
        for a in ARMS[:2]:
            for tau in (5,10):
                pref='joint_minus_'+a+'_within'+str(tau)
                reportcontr.append(dict(cohort=c,report=q['report'],comparison='joint_minus_'+a,tolerance=tau,denominator=int(q['n_disclosed']),gain=int(q[pref+'_gain']),loss=int(q[pref+'_loss'])))
    # Hash dedup check for later archive and original eligible images only.
    if k==2:
        hs=[x['native_image_sha256']for x in screening]
        check(len(set(hs))==len(hs)==129 and all(re.fullmatch('[0-9a-f]{64}',h) for h in hs),'129 distinct later native image fingerprints')
        check(all(x['historical_duplicate_flag']=='0'for x in screening),'no historical overlap in supplied locked record')
        allold=read('data/nchs_series1_screening.csv')
        check(not ({x['native_image_sha256'] for x in allold if x['native_image_sha256']} & set(hs)),'no overlap with available first-series fingerprints')
        cmeta['unique_native_image_sha256']=129;cmeta['archived_overlap_count']=0
if args.mode in ('all','initial'):
    s=read('aggregates/subgroups/report_sufficient_statistics.csv')
    targets=read('aggregates/subgroups/archived_relative_error.csv')
    for x in targets:
        rows=sorted([r for r in s if r['stratum']==x['group']],key=lambda q:q['report'])
        m=arr(rows,'matched',int);n=arr(rows,'positions',int)
        eq([len(rows),int(m.sum()),int(n.sum())],[int(x['reports']),int(x['matched']),int(x['positions'])],'fig3 subgroup denominator')
        ma={a:float(arr(rows,a+'_sum_ape_pct').sum()/m.sum())for a in ARMS}
        d=arr(rows,'joint_scale_sum_ape_pct')-arr(rows,'tick_only_sum_ape_pct')
        ci=boot(d,m);delta=float(d.sum()/m.sum())
        eq([ma[a]for a in ARMS],[float(x[a+'_mare_pct'])for a in ARMS],'fig3 paired subgroup MARE')
        eq([delta]+ci,[float(x['joint_minus_tick_only_mare_pct']),float(x['joint_minus_tick_only_ci95_lo_pct']),float(x['joint_minus_tick_only_ci95_hi_pct'])],'fig3 whole-report CI')
        res['fig3'].append(dict(group=x['group'],denominator=int(n.sum()),common_matched_nonzero=int(m.sum()),reports=len(rows),original_mare_pct=ma['original'],ticks_mare_pct=ma['tick_only'],joint_mare_pct=ma['joint_scale'],joint_minus_tick_pp=delta,ci95_lower_pp=ci[0],ci95_upper_pp=ci[1]))
    gaps=read('data/nchs_gapfill_check.csv');check(len(gaps)==3,'gapfill three arms')
    old,joint,full=(next(x for x in gaps if x['arm']==a)for a in ('original','joint_scale','joint_plus_slot'))
    eq([int(old['disclosed']),int(old['withheld']),int(old['correct10']),int(joint['correct10']),int(full['correct10']),int(joint['withheld_returns']),int(full['withheld_returns'])],[53,4,50,52,52,0,1],'selected-source gapfill summary')
    for x in gaps:res['gapfill'].append(row(x,accuracy10_pct=100*int(x['correct10'])/int(x['disclosed'])))
if args.mode in ('all','external'):
    # These are source-level frozen counts, not per-bar measurements. Reproduce
    # presentation and arithmetic; no independent OCR or external truth re-adjudication.
    for x in ext:
        N=int(x['disclosed']);m=int(x['matched_nonzero'])
        check(0<m<=N,'external denominator')
        v={'source':x['source'],'reports_or_articles':int(x['releases_or_articles']),'figures':int(x['figures']),'disclosed':N,'matched_nonzero':m}
        for a in ('original','ticks','joint'):
            v[a+'_correct10']=int(x[a+'_correct10']);v[a+'_correct5']=int(x[a+'_correct5'])
            check(0<=v[a+'_correct5']<=v[a+'_correct10']<=N,'external tolerance ordering')
        for a in ('ticks','joint'):v[a+'_mare_pct']=float(x[a+'_mare_pct'])
        v['joint_minus_ticks10_pp']=100*(v['joint_correct10']-v['ticks_correct10'])/N
        eq(v['joint_minus_ticks10_pp'],float(x['joint_minus_ticks10_pp']),'external effect arithmetic')
        res['table3'].append(v)
res['limitations']={'Tables 1 and 2':'numeric recomputation from report aggregates and paired differences; primary intervals touch zero','Table 3':'frozen source-level aggregates reformatted and arithmetic checked','Fig 3':'numeric recomputation from each report/stratum sum','Fig 4 A/B':'exact unlinked marginal error frequencies and empirical curve vertices; no paired or position-level predictions; curve rebuilt as data, no image panel style check','Fig 4 C/D':'paired gains/losses from supplied aggregate band table','Gap-fill':'historical independent summary consistency; not released per-position source','End-to-end':'not verified publicly; underlying chart reader, reference mapping and raw output not released'}
res['checks']=checks
# Match the target manuscript at its displayed precision (in addition to exact frozen comparisons).
if args.mode=='all':
    exp=[(5,1271,1281,1293,1.66,.14,3.93,.90,.07,2.32),(10,1291,1301,1306,1.13,.07,3.07,.38,0,1.09)]
    for x,y in zip(res['table1'],exp):
        a=(x['tolerance_pct'],x['original_count'],x['tick_only_count'],x['joint_scale_count'],pretty(x['joint_minus_original_pp']),*map(pretty,x['joint_minus_original_ci95']),pretty(x['joint_minus_tick_only_pp']),*map(pretty,x['joint_minus_tick_only_ci95']))
        check(a==y,'R56 printed Table 1')
    for x,y in zip(res['table2'],[(5,969,970,984,1.40,.20,3.17),(10,977,978,984,.60,0,1.64)]):
        a=(x['tolerance_pct'],x['original_count'],x['tick_only_count'],x['joint_scale_count'],pretty(x['joint_minus_tick_only_pp']),*map(pretty,x['joint_minus_tick_only_ci95']))
        check(a==y,'R56 printed Table 2')
    c=res['cohorts']['later_551_581']
    eq([pretty(c['mare_pct'][a],3)for a in ARMS]+[pretty(c['joint_minus_tick_mare_pp'],3)]+[pretty(v,3)for v in c['joint_minus_tick_mare_ci95']],[.326,.302,.084,-.218,-.436,-.064],'R56 printed Table 2 MARE')
    tex=[(1,6,442,283,295,288,273,285,256,2.357,3.123),(1,21,278,274,275,275,271,272,273,.583,.492),(1,22,279,248,248,253,247,247,253,.774,.373),(12,19,336,306,314,314,291,305,305,1.006,1.004),(1,1,10,10,10,10,10,10,10,.194,.194),(3,104,988,876,912,912,812,875,875,1.043,1.043),(3,52,407,333,336,335,310,319,318,5.917,5.891)]
    fields=('reports_or_articles','figures','disclosed','original_correct10','ticks_correct10','joint_correct10','original_correct5','ticks_correct5','joint_correct5')
    for x,y in zip(res['table3'],tex):
        check(tuple(x[k]for k in fields)+(pretty(x['ticks_mare_pct'],3),pretty(x['joint_mare_pct'],3))==y,'R56 printed Table 3')
    check([x['newly_within']for x in res['fig4_label_counts']]==[49,12,5,49,14,6],'R56 Fig4 C/D counts')
    check([pretty(x['joint_minus_tick_pp'],3)for x in res['fig3']]==[-.134,-.159,-.080,-.079,-.167,-.084],'R56 Fig3 subgroup results')
res['checks']=checks
# JSON does not contain local paths or identifying user/environment strings.
(dest/f'summary_metrics_{args.mode}.json').write_text(json.dumps(res,indent=2,ensure_ascii=True)+'\n',encoding='utf-8')
write('fig4_curve_vertices_'+args.mode+'.csv',curve);write('fig3_plot_values_'+args.mode+'.csv',res['fig3']);write('report_contributions_'+args.mode+'.csv',reportcontr)
print(f'PASS | {checks} additional main-result checks ({args.mode}); no raw-image inference')

