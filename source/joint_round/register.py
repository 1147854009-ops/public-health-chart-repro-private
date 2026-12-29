"""One global read per raster per reader, shared (Tesseract, PP-OCRv4). No annotations loaded."""
from pathlib import Path as P
import sys,os,hashlib,json,time
ROOT=P(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'publication_round'))
import core
def get(p,cache):
 h=hashlib.sha256(p.read_bytes()).hexdigest()
 dst=P(cache)/(h+'.json')
 im=core.Image.open(p).convert('RGBA'); bg=core.Image.new('RGBA',im.size,'white');bg.alpha_composite(im); im=bg.convert('RGB')
 if not dst.exists():
  dst.parent.mkdir(parents=True,exist_ok=True); Q,tm=core.reads(im);L=core.locate(im,Q)
  dst.write_text(json.dumps({'id':p.stem,'sha256':h,'size':im.size,'tok':Q,'loc':L,'time':tm},allow_nan=False),encoding='utf8')
 return im,json.loads(dst.read_text(encoding='utf8'))
def images(path):
 return sorted(p for p in P(path).rglob('*') if p.suffix.lower() in {'.gif','.png','.jpg','.jpeg'})
if __name__=='__main__':
 for p in images(sys.argv[1]):get(p,sys.argv[2]);print(p.name,flush=True)
