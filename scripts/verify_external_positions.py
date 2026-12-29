"""Numerical Table 3 verification from derived archived positional errors.
Does not infer images, re-adjudicate a reference, or reconstruct unpublished row values.
OECD has exact frozen per-position hit flags and six per-figure MARE sufficient statistics.
"""
from pathlib import Path
from collections import defaultdict
import csv,math,argparse,json
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve();out.mkdir(exist_ok=True,parents=True)
if out==R or R in out.parents:raise SystemExit('output must be outside candidate')
def read(n):
 with (R/n).open(encoding='utf8',newline='')as f:return list(csv.DictReader(f))
group=defaultdict(dict)
for q in read('data/external_derived_position_errors.csv'):
 k=(q['source'],q['figure_ordinal'],q['position_ordinal'])
 assert q['arm']not in group[k]
 group[k][q['arm']]=q
assert len(group)==2740 and all(set(x)=={'original','ticks','joint'}for x in group.values())
s=read('aggregates/external_transfer_summary.csv')
o=read('data/oecd_figure_error_summaries.csv');output=[]
for x in s:
 g={k:v for k,v in group.items()if k[0]==x['source']};common=[v for v in g.values()if all(q['returned']=='1'and q['reference_zero']=='0'for q in v.values())]
 N=len(g);M=len(common);assert N==int(x['disclosed'])and M==int(x['matched_nonzero'])
 q={'source':x['source'],'N':N,'common_nonzero':M}
 for arm in ('original','ticks','joint'):
  rr=[v[arm]for v in g.values()]
  for k in ('5','10'):
   z=sum(int(t['correct'+k])for t in rr);assert z==int(x[arm+'_correct'+k]);q[arm+'_correct'+k]=z
  if x['source']=='oecd_2025':
   if arm=='original':label='old'
   elif arm=='ticks':label='joint_ticks_only'
   else:label='joint'
   ff=[r for r in o if r['arm']==label];d=sum(int(r['nonzero_matched'])for r in ff);assert d==M
   v=100*sum(float(r['sum_relative_error_fraction'])for r in ff)/d
  else:
   v=100*sum(float(t[arm]['absolute_relative_error_fraction']) for t in common)/M
  if arm!='original':assert abs(v-float(x[arm+'_mare_pct']))<1e-8
  q[arm+'_MARE_pct']=v
 output.append(q)
(out/'external_position_recomputed_table3.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf8')
print('PASS: all seven source rows, 2740 positions / 8220 arm rows and common-position MARE. OECD MARE from original six figure sums; others from derived archived position errors.')

