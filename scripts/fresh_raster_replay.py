"""Optional fresh replay from hash-matching public-source rasters; no bundled images or weights.
Run in a separate workspace. Does not overwrite historical results or selection.
"""
import argparse,csv,json,sys,os,hashlib,math,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
os.environ.update(OMP_NUM_THREADS='1',OMP_THREAD_LIMIT='1',OPENBLAS_NUM_THREADS='1')
R=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(R/'source'/r)for r in ('joint_round','publication_round','quantity_round')]
ARMS=('old','joint_ticks_only','joint')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def runner(item):
 c,f,path,expected,out=item
 # Set exact resource before inference. This is supplied by user via --tessdata.
 from mechanisms import run,get
 try:
  exp=json.loads(expected.read_text(encoding='utf8'));assert sha(path)==exp['source_sha256']
  im,ocr=get(path,out/'fresh_cache'/c)
  got=run(im,ocr,13);assert got['sha']==exp['source_sha256']
  results=[];maxdiff=0.
  for name in ARMS:
   a,b=got['arms'][name],exp['arms'][name]
   geo=(got['ori']==exp['orientation'] and len(a)==len(b) and all(all(x[k]==y[k]for k in ('along','x','y','box'))for x,y in zip(a,b)))
   eq=len(a)==len(b)
   for x,y in zip(a,b):
    for k in ('consensus','geometry','printed'):
     if (x[k] is None)!=(y[k]is None):eq=False
     elif x[k] is not None:
      d=abs(x[k]-y[k]);maxdiff=max(maxdiff,d);eq=eq and d<=1e-9
   results.append({'arm':name,'archived_marks':len(b),'fresh_marks':len(a),'geometry_parity':geo,'numeric_parity':eq})
  return dict(cohort=c,figure=f,source_sha256=exp['source_sha256'],state='fresh_replayed',max_abs_discrepancy=maxdiff,arms=results)
 except Exception as e:
  return dict(cohort=c,figure=f,state='error',exception_type=type(e).__name__,message=str(e)[:180])
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--rasters',type=Path,required=True,help='subdirs initial and later with original source files named by figure ID');p.add_argument('--tessdata',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=2);a=p.parse_args()
 t=a.tessdata.resolve();out=a.out.resolve()
 assert sha(t/'eng.traineddata')=='7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2','Tesseract language resource fingerprint mismatch'
 if out==R or R in out.parents:raise SystemExit('output must be outside published candidate')
 out.mkdir(parents=True,exist_ok=False)
 os.environ.update(TESSDIR=str(t),TESSDATA_PREFIX=str(t))
 jobs=[];missing=[]
 for c in ('initial','later'):
  for exp in sorted((R/'data/nchs_expected_marks'/c).glob('*.json')):
   cur=list((a.rasters/c).glob(exp.stem+'.*'))
   cur=[q for q in cur if q.suffix.lower() in ('.gif','.png','.jpg','.jpeg')]
   if len(cur)==1:jobs.append((c,exp.stem,cur[0].resolve(),exp,out))
   else:missing.append(dict(cohort=c,figure=exp.stem,state='matching official raster unavailable'))
 with (out/'fresh_results.jsonl').open('w',encoding='utf8')as f:
  for q in missing:f.write(json.dumps(q)+'\n')
  with ProcessPoolExecutor(max_workers=a.workers)as pool:
   for q in pool.map(runner,jobs):
    print(q['cohort'],q['figure'],q['state'],all(x['geometry_parity'] and x['numeric_parity'] for x in q.get('arms',[])),flush=True)
    f.write(json.dumps(q)+'\n');f.flush()

