"""Download only the officially sourced, frozen-hash NCHS raster inputs.
No account or credentials. A mismatching or inaccessible source is never silently substituted.
"""
import argparse,csv,hashlib,json,time
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.parse import urlparse
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--cohort',choices=['initial','later','all'],default='all');p.add_argument('--figure',default=None);a=p.parse_args()
out=a.out.resolve()
if out==R or R in out.parents:raise SystemExit('output must be outside release directory')
out.mkdir(parents=True,exist_ok=True)
rows=list(csv.DictReader((R/'sources/nchs_frozen_observation_and_output_receipts.csv').open(encoding='utf8')))
results=[]
for x in rows:
 c=x['cohort'];f=x['figure']
 if a.cohort!='all'and c!=a.cohort:continue
 if a.figure and f!=a.figure:continue
 u=x['public_native_image_url'];url=urlparse(u);assert url.scheme=='https'and url.hostname=='www.cdc.gov'
 ext=Path(url.path).suffix.lower();assert ext in ('.gif','.png','.jpg','.jpeg')
 dest=out/c/(f+ext);dest.parent.mkdir(exist_ok=True)
 expected=x['raster_sha256']
 if dest.is_file():
  ok=hashlib.sha256(dest.read_bytes()).hexdigest()==expected
  results.append(dict(figure=f,cohort=c,expected_sha256=expected,status='existing_exact'if ok else'existing_mismatch_not_replaced'));continue
 try:
  with urlopen(Request(u,headers={'User-Agent':'Research reproducibility check (official public data)'}),timeout=20)as resp:
   final=urlparse(resp.geturl());assert final.scheme=='https'and final.hostname in ('cdc.gov','www.cdc.gov')
   b=resp.read(25*1024*1024+1);assert len(b)<=25*1024*1024
  got=hashlib.sha256(b).hexdigest()
  if got==expected:dest.write_bytes(b);state='download_exact'
  else:state='mismatch_not_saved'
 except Exception as e:
  got=None;state='source_access_failed_'+type(e).__name__
 q=dict(figure=f,cohort=c,expected_sha256=expected,actual_sha256=got,status=state);results.append(q);print(q,flush=True);time.sleep(.2)
(out/'download_receipt.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf8')

