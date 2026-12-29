"""Recompute frozen report-level summary metrics. No image ingestion, model, training, network or per-position data."""
from pathlib import Path
from urllib.parse import urlparse
import csv,hashlib,re,sys
import numpy as np
ROOT=Path(__file__).resolve().parent
ARMS=('original','tick_only','joint_scale')
SPECS={'original_351_400':(351,400,208,126,41,1326,1308),'later_551_581':(551,581,129,100,29,1002,984)}
checks=0
def require(ok,why):
 global checks
 checks+=1
 if not ok:raise ValueError(why)
def eq(a,b,why):
 require(np.allclose(a,b,rtol=1e-10,atol=1e-10),f'{why}: got {a}, expected {b}')
def read(rel):
 with (ROOT/rel).open(encoding='utf8',newline='')as f:return list(csv.DictReader(f))
# Verify all payload files, not just the reported aggregate. This is integrity, not authentication.
entries={}
for line in (ROOT/'CHECKSUMS.sha256').read_text(encoding='utf8').splitlines():
 digest,rel=line.split('  ',1)
 p=Path(rel)
 require(bool(re.fullmatch('[0-9a-f]{64}',digest))and not p.is_absolute()and '..'not in p.parts and rel not in entries,'invalid manifest entry')
 entries[rel]=digest
actual=set()
for p in ROOT.rglob('*'):
 if p.is_symlink():raise ValueError('symlink not allowed')
 if p.is_file():actual.add(p.relative_to(ROOT).as_posix())
require(actual==set(entries)|{'CHECKSUMS.sha256'},'unexpected or missing files in candidate')
for rel,d in entries.items():require(hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==d,'file bytes differ: '+rel)
sources=read('sources/screened_source_urls_sha256.csv');agg=read('aggregates/report_sufficient_statistics.csv');armexp=read('aggregates/frozen_cohort_results.csv');pairexp=read('aggregates/frozen_paired_effects.csv')
require(len(sources)==337 and len(agg)==70 and len(armexp)==6 and len(pairexp)==12,'invalid row count')
require(len({(x['cohort'],x['figure'])for x in sources})==len(sources),'duplicate figure')
require(len({(x['cohort'],x['report'])for x in agg})==len(agg),'duplicate report aggregate')
require({x['cohort']for x in sources}==set(SPECS) and {x['cohort']for x in agg}==set(SPECS),'cohort mismatch')
for q in sources:
 for k in ('report_url','native_image_url','official_table_url','official_pdf_url'):
  u=urlparse(q[k]);require(u.scheme=='https'and u.hostname=='www.cdc.gov'and not u.username and not u.password,'source is not an official CDC URL')
 require(q['eligible']in ('0','1'),'invalid eligibility')
 for k in ('native_image_sha256','table_file_sha256','official_pdf_sha256'):
  require((not q[k]and q['eligible']=='0')or re.fullmatch('[a-f0-9]{64}',q[k]) is not None,'invalid or missing eligible SHA')
for c,(first,last,n_screened,n_eligible,n_reports,N,M) in SPECS.items():
 src=[q for q in sources if q['cohort']==c];inc=[q for q in src if q['eligible']=='1'];rr=sorted([q for q in agg if q['cohort']==c],key=lambda q:int(q['report']))
 require(len(src)==n_screened and len(inc)==n_eligible and len(rr)==n_reports,'cohort counts')
 require({int(x['report'])for x in src}==set(range(first,last+1)),'source range is incomplete')
 require({x['report']for x in inc}=={x['report']for x in rr},'eligible report IDs disagree')
 require(all(sum(x['report']==q['report']for x in inc)==int(q['n_charts'])for q in rr),'report graph totals differ')
 def arr(k,d=float):return np.array([d(q[k])for q in rr])
 n=arr('n_disclosed',int);m=arr('n_common_matched_nonzero',int);s=arr('n_suppressed',int)
 require(np.all(n>1)and np.all(m>=0)and np.all(m<=n)and np.all(s>=0),'invalid report denominator')
 eq([n.sum(),m.sum(),s.sum(),arr('n_charts',int).sum()],[N,M,1,n_eligible],c+' denominators')
 draw=np.random.default_rng(18471).integers(0,n_reports,size=(10000,n_reports))
 def ci(d,weights):return np.quantile(d[draw].sum(1)/weights[draw].sum(1),[.025,.975])
 for a in ARMS:
  expect=[q for q in armexp if q['cohort']==c and q['arm']==a];require(len(expect)==1,'expected-arm key');ex=expect[0]
  ret=arr(a+'_returned',int);f=arr(a+'_correct5',int);t=arr(a+'_correct10',int);err=arr(a+'_sum_absolute_relative_error_pct')
  require(np.all((ret>=0)&(ret<=n)&(f>=0)&(f<=t)&(t<=ret)&(m<=ret)),'impossible arm count')
  require(np.all(np.isfinite(err)&(err>=0)),'invalid absolute error sum')
  eq(ret,m,c+' equal common matched positions aggregate')
  vals={'n_reports':len(rr),'n_charts':arr('n_charts',int).sum(),'n_disclosed':n.sum(),'n_common_matched_nonzero':m.sum(),'n_suppressed':s.sum(),'returned':ret.sum(),'missed':(n-ret).sum(),'correct5':f.sum(),'correct10':t.sum(),'accuracy5_pct':100*f.sum()/n.sum(),'accuracy10_pct':100*t.sum()/n.sum(),'mare_pct':err.sum()/m.sum()}
  for k in ('factor10','wrong_sign','extra','suppressed_returns'):
   x=arr(a+'_'+k,int);require(np.all(x>=0),k+' negative');vals[k]=x.sum()
  for k,x in vals.items():eq(x,float(ex[k]),c+' '+a+' '+k)
  print(f"{c:18} {a:12} 10% {t.sum():4}/{N}={vals['accuracy10_pct']:.4f}%  5% {f.sum():4}/{N}={vals['accuracy5_pct']:.4f}%  MARE={vals['mare_pct']:.6f}%")
 for base in ARMS[:2]:
  comparison='joint_minus_'+base
  for tol in (5,10):
   end='within'+str(tol);key='correct'+str(tol);d=arr('joint_scale_'+key,int)-arr(base+'_'+key,int);g=arr(comparison+'_'+end+'_gain',int);loss=arr(comparison+'_'+end+'_loss',int)
   require(np.all(g>=0)and np.all(loss>=0)and np.all(g+loss<=n)and np.array_equal(g-loss,d),'invalid paired transitions')
   expect=[q for q in pairexp if q['cohort']==c and q['comparison']==comparison and q['endpoint']==end];require(len(expect)==1,'expected-pair key');s0=expect[0]
   eq([n.sum(),n_reports,g.sum(),loss.sum()],[float(s0[k])for k in ('denominator','n_reports','gain','loss')],'paired denominators and transitions')
   vv=100*ci(d,n);delta=100*d.sum()/n.sum();eq([delta,vv[0],vv[1]],[float(s0[k])for k in ('delta_pp','ci95_lower_pp','ci95_upper_pp')],c+' '+comparison+' '+end)
   print(f"  {comparison} {end}: {delta:+.6f} pp, CI [{vv[0]:+.6f}, {vv[1]:+.6f}], +{g.sum()} / -{loss.sum()}")
  d=arr('joint_scale_sum_absolute_relative_error_pct')-arr(base+'_sum_absolute_relative_error_pct')
  expect=[q for q in pairexp if q['cohort']==c and q['comparison']==comparison and q['endpoint']=='common_MARE'];require(len(expect)==1,'expected-MARE key');s0=expect[0]
  eq([m.sum(),n_reports],[float(s0[k])for k in ('denominator','n_reports')],'MARE denominator')
  vv=ci(d,m);delta=d.sum()/m.sum();eq([delta,vv[0],vv[1]],[float(s0[k])for k in ('delta_pp','ci95_lower_pp','ci95_upper_pp')],c+' '+comparison+' MARE')
  print(f"  {comparison} common MARE: {delta:+.6f} pp, CI [{vv[0]:+.6f}, {vv[1]:+.6f}]")
print(f"PASS | {checks} checks | 337 screened sources, 226 eligible figures, 70 report clusters, 6 arm totals, 12 paired effects | two cohorts not pooled")
print('Boundary: numeric recomputation conditional on provided summary export; not raw-image inference or independent truth adjudication.')

# V4 additions: verify the published first-series precision subgroups, descriptive
# tolerance transitions and external-study aggregates. Only aggregate input is used.
sub=read('aggregates/subgroups/report_sufficient_statistics.csv')
sub_exp=read('aggregates/subgroups/archived_relative_error.csv')
sub_rep=read('aggregates/subgroups/archived_report_mare.csv')
sub_tol=read('aggregates/subgroups/archived_relative_tolerance.csv')
require(len(sub)==192 and len(sub_exp)==6 and len(sub_rep)==41 and len(sub_tol)==2,'unexpected precision-stratum export shape')
require(min(int(q['matched'])for q in sub)>=4,'unexpected sparse precision stratum')
for expected in sub_exp:
 group=expected['group']; rr=sorted((q for q in sub if q['stratum']==group),key=lambda q:q['report'])
 def a(k,d=float):return np.array([d(q[k])for q in rr])
 n=a('matched',int);den=a('positions',int)
 eq([len(rr),a('charts',int).sum(),den.sum(),n.sum()],[float(expected[k])for k in ('reports','figures','positions','matched')],group+' denominators')
 for a_name in ARMS:
  eq(a(a_name+'_sum_ape_pct').sum()/n.sum(),float(expected[a_name+'_mare_pct']),group+' '+a_name+' MARE')
  eq(a(a_name+'_n_within_10pct',int).sum(),int(expected[a_name+'_correct10']),group+' '+a_name+' correct10')
 draw=np.random.default_rng(18471).integers(0,len(rr),size=(10000,len(rr)))
 def sci(d,w):return np.quantile(d[draw].sum(1)/w[draw].sum(1),[.025,.975])
 for base in ARMS[:2]:
  d=a('joint_scale_sum_ape_pct')-a(base+'_sum_ape_pct'); st='joint_minus_'+base+'_'
  eq(d.sum()/n.sum(),float(expected[st+'mare_pct']),group+' '+st+'MARE delta')
  eq(sci(d,n),[float(expected[st+s])for s in ('ci95_lo_pct','ci95_hi_pct')],group+' '+st+'MARE CI')
 if group=='All figures':
  for t in sub_tol:
   v=t['relative_tolerance_pct']
   eq([den.sum(),n.sum()],[int(t['N_disclosed']),int(t['N_matched_each'])],'subgroup all denominators')
   for a_name in ARMS:
    x=a(a_name+'_n_within_'+v+'pct',int).sum()
    eq([x,100*x/den.sum()],[int(t[a_name+'_correct']),float(t[a_name+'_accuracy_pct'])],'subgroup all tolerance')
   for base in ARMS[:2]:
    d=a('joint_scale_n_within_'+v+'pct',int)-a(base+'_n_within_'+v+'pct',int)
    st='joint_minus_'+base+'_'
    eq([d.sum(),100*d.sum()/den.sum()],[int(t[st+'net_correct']),float(t[st+'delta_pp'])],'subgroup all net delta')
    eq(100*sci(d,den),[float(t[st+s])for s in ('ci95_lo_pp','ci95_hi_pp')],'subgroup all tolerance CI')
  byrep={q['report']:q for q in sub_rep}
  for q in rr:
   for arm in ARMS: eq(float(q[arm+'_sum_ape_pct'])/int(q['matched']),float(byrep[q['report']][arm+'_mare_pct']),'report MARE')
  d=(a('joint_scale_sum_ape_pct')-a('tick_only_sum_ape_pct'))/n
  eq([sum(d<-1e-12),sum(abs(d)<=1e-12),sum(d>1e-12)],[32,8,1],'report improvement direction')
# The published fixed tolerance counts and aggregate band transitions are validated
# without individual errors. An exact empirical step curve is deliberately NOT exported.
tol=read('aggregates/tolerance_counts.csv')
band_rows=read('aggregates/error_band_transitions.csv')
directions=read('aggregates/continuous_directions.csv')
band_names=['0_to_1','over_1_to_5','over_5_to_10','over_10','no_read']
require(len(tol)==6 and len(band_rows)==50 and len(directions)==2,'tolerance export shape')
expected_numbers={
 'original_351_400':([1189,1271,1291],[1198,1281,1301],[1247,1293,1306],[49,12,5],55,32,189,1087),
 'later_551_581':([911,969,977],[918,970,978],[967,984,984],[49,14,6],51,34,218,732)}
for cohort,expected in expected_numbers.items():
 m=np.zeros((5,5),dtype=int);rr=[q for q in band_rows if q['cohort']==cohort]
 require(len(rr)==25 and len({(q['tick_band'],q['joint_band'])for q in rr})==25,'matrix keys')
 for q in rr:
  m[band_names.index(q['tick_band']),band_names.index(q['joint_band'])]=int(q['count'])
 require(np.all(m>=0)and m[4,4]==18 and m[4,:4].sum()==m[:4,4].sum()==0,'unreturned masks')
 N,mcount=SPECS[cohort][-2:]
 eq([m.sum(),m[:4,:4].sum()],[N,mcount],'band denominators')
 lower=sum(m[i,j]for i in range(4)for j in range(i));higher=sum(m[i,j]for i in range(4)for j in range(i+1,4))
 eq([lower,higher],[expected[4],0],'band transition lower/higher')
 for i,t in enumerate([1,5,10]):
  q=next(q for q in tol if q['cohort']==cohort and int(q['tolerance_pct'])==t)
  gain=m[i+1:4,:i+1].sum();loss=m[:i+1,i+1:4].sum()
  eq([int(q['disclosed']),int(q['matched']),int(q['withheld_excluded'])],[N,mcount,1],'cohort denominators')
  eq([m[:i+1,:4].sum(),m[:4,:i+1].sum(),gain,loss],[int(q[k])for k in ('tick_only_correct','joint_correct','newly_within','crossed_out')],'band -> threshold counts')
  eq([int(q[k])for k in ('original_correct','tick_only_correct','joint_correct','newly_within','crossed_out')],[expected[0][i],expected[1][i],expected[2][i],expected[3][i],0],'published threshold counts')
  if t in (5,10):
   for a,key in zip(ARMS,['original_correct','tick_only_correct','joint_correct']):
    ex=next(x for x in armexp if x['cohort']==cohort and x['arm']==a)
    eq(int(q[key]),int(ex['correct'+str(t)]),'paired tolerance crosscheck')
 q=next(q for q in directions if q['cohort']==cohort)
 eq([int(q[k])for k in ('disclosed','lower_continuous','same_continuous','higher_continuous','no_read','higher_within_band')],[N,expected[6],expected[7],expected[5],18,expected[5]],'continuous direction totals')
 eq(int(q['lower_continuous'])+int(q['same_continuous'])+int(q['higher_continuous'])+int(q['no_read']),N,'continuous total')
# Auxiliary full-cohort comparator/safety counts from the frozen summary.
aux=read('aggregates/initial_cohort_auxiliary.csv')
require(len(aux)==5,'five first-series comparators')
for a,actual in {'geometry':(1308,1308,1276,0,0),'original':(1308,1308,1291,0,0),'tick_only':(1308,1308,1301,0,0),'joint_scale':(1308,1308,1306,0,0),'joint_plus_slot':(1321,1315,1308,5,6)}.items():
 q=next(q for q in aux if q['arm']==a)
 eq([int(q[k])for k in ('issued','matched_return','correct','severe','unsupported_positions')],actual,'published auxiliary outcomes')
 eq(100*int(q['correct'])/int(q['truth_cells']),float(q['within_10p_pct']),'auxiliary accuracy')
# External transfer: source-level arithmetic and agreement with the frozen published summary.
ext=read('aggregates/external_transfer_summary.csv')
expected_ext={
 'oecd_2025':(1,6,442,307,283,295,288,273,285,256,2.357,3.123),
 'scotland_2024':(1,21,278,275,274,275,275,271,272,273,.583,.492),
 'scotland_2025':(1,22,279,254,248,248,253,247,247,253,.774,.373),
 'canada_2025_2026':(12,19,336,318,306,314,314,291,305,305,1.006,1.004),
 'wales_2025_2026':(1,1,10,10,10,10,10,10,10,10,.194,.194),
 'hse_2022_2024':(3,104,988,925,876,912,912,812,875,875,1.043,1.043),
 'ukhsa_2024_2026':(3,52,407,359,333,336,335,310,319,318,5.917,5.891)}
require({q['source']for q in ext}==set(expected_ext)and len(ext)==7,'external source set')
count_keys=('releases_or_articles','figures','disclosed','matched_nonzero','original_correct10','ticks_correct10','joint_correct10','original_correct5','ticks_correct5','joint_correct5')
for q in ext:
 expected=expected_ext[q['source']];eq([int(q[k])for k in count_keys],expected[:10],'external published counts')
 eq([round(float(q['ticks_mare_pct']),3),round(float(q['joint_mare_pct']),3)],expected[10:],'external published MARE rounding')
 for a in ('original','ticks','joint'):require(0<=int(q[a+'_correct5'])<=int(q[a+'_correct10'])<=int(q['disclosed']),'external correct counts')
 eq(100*(int(q['joint_correct10'])-int(q['ticks_correct10']))/int(q['disclosed']),float(q['joint_minus_ticks10_pp']),'external 10% change arithmetic')
# Safe, official source metadata only. Hashes of unavailable private inputs are recorded
# as fingerprints, not checked against bytes not supplied.
release=read('sources/external_public_releases.csv')
assets=read('sources/external_public_asset_hashes.csv')
fingers=read('sources/private_input_fingerprints.csv')
require(len(release)==11 and len(assets)==219 and len(fingers)==15,'provenance catalogue row counts')
require({q['source']for q in release}=={q['source']for q in assets}==set(expected_ext),'external provenance groups')
for q in release+assets:
 u=urlparse(q['public_url']);require(u.scheme=='https'and u.hostname and not u.username and not u.password,'public metadata URL')
 require(not re.search(r'(token|signature|credential|password|apikey|access_key)=',u.query,re.I),'public URL has restricted query string')
for q in assets:
 require(re.fullmatch('[0-9a-f]{64}',q['sha256'])is not None,'invalid official asset hash')
 if q['bytes']:require(int(q['bytes'])>0,'invalid official byte count')
require(len({q['input_id']for q in fingers})==15,'duplicate private fingerprint ID')
for q in fingers:require(q['distributed']=='no'and re.fullmatch('[0-9a-f]{64}',q['sha256'])is not None and int(q['bytes'])>0,'invalid withheld input fingerprint')
print(f'PASS | {checks} total checks | 6 precision strata, 2 tolerance/count matrices, 7 external transfer summaries, 219 external official asset fingerprints, 15 withheld input fingerprints')
print('External source-level arithmetic is checked. Independent source annotation and all raw image predictions remain excluded. The added main verifier reconstructs the exact Fig 4 marginal curves.')



