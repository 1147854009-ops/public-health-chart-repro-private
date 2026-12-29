from pathlib import Path
import argparse,hashlib,subprocess,sys,time
r=Path(__file__).resolve().parent
a=argparse.ArgumentParser();a.add_argument('--out',type=Path,default=r.parent/'verification_outputs');p=a.parse_args();out=p.out.resolve()
if r==out or r in out.parents: a.error('output must be outside the candidate directory')
t=time.perf_counter()
for n,args in [('verify.py',[]),('verify_coverage_additions.py',[]),('scripts/verify_main.py',['--out',str(out)]),('scripts/plot_fig4.py',['--out',str(out)])]:
 subprocess.run([sys.executable,'-B',str(r/n),*args],cwd=r,check=True)
exp=r/'expected_outputs/OUTPUTS.sha256'
for line in exp.read_text(encoding='utf8').splitlines():
 digest,name=line.split('  ',1)
 actual=hashlib.sha256((out/name).read_bytes()).hexdigest()
 if actual!=digest:
  raise RuntimeError('unexpected output fingerprint: '+name)
print(f'PASS | output fingerprints match all expected numeric result files | elapsed {time.perf_counter()-t:.2f}s')

