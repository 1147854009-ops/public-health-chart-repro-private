import os
from pathlib import Path as P
os.environ.setdefault('OMP_THREAD_LIMIT','1')
import tesserocr as T
API=None
def read(im,psm):
 global API
 d=os.environ.get('TESSDIR',str(P(__file__).resolve().parent/'tessdata'))
 if API is None:API=T.PyTessBaseAPI(path=d,lang='eng')
 im=im.convert('L');API.ClearAdaptiveClassifier();API.SetPageSegMode(psm);API.SetImage(im);API.SetSourceResolution(180);API.Recognize();rec=[]
 for s in API.GetTSVText(0).splitlines():
  e=s.split('\t')
  if len(e)!=12 or e[0]!='5':continue
  st=e[11].strip().strip('|[]()_~;:');x,y,w,h=map(int,e[6:10]);rec.append([x,y,x+w,y+h,None,float(e[10])*.01,st])
 return rec
