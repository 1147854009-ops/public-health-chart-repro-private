"""Optional local-only comparison of a user-supplied official source file."""
import argparse,hashlib,re
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--file',required=True);p.add_argument('--sha256',required=True);a=p.parse_args()
if not re.fullmatch('[0-9a-fA-F]{64}',a.sha256):raise SystemExit('Invalid fingerprint')
h=hashlib.sha256()
with Path(a.file).open('rb') as f:
 for data in iter(lambda:f.read(1024*1024),b''):h.update(data)
ok=h.hexdigest().lower()==a.sha256.lower();print('MATCH' if ok else 'MISMATCH');raise SystemExit(0 if ok else 1)(0 if h.hexdigest().lower()==a.sha256.lower() else 1)


