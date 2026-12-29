"""Draw data-equivalent Fig 4 numeric curves from exported coordinates, not the original raster."""
import argparse,csv,math,json
from pathlib import Path
from collections import defaultdict
p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
rows=list(csv.DictReader((a.out/'fig4_curve_vertices_all.csv').open(encoding='utf8')))
metrics=json.loads((a.out/'summary_metrics_all.json').read_text(encoding='utf8'))
curves=defaultdict(list)
for q in rows:curves[(q['cohort'],q['method'])].append((float(q['threshold_pct']),float(q['outside_pct'])))
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="550" viewBox="0 0 900 550">','<rect width="900" height="550" fill="white"/>','<style>text{font-family:serif;fill:#252525;font-size:14px}.title{font-weight:bold;font-size:17px}.small{font-size:13px}</style>']
def line(x,y,x1,y1,c='#777',stroke=1,dash=''):
    svg.append(f'<line x1="{x:.4f}" y1="{y:.4f}" x2="{x1:.4f}" y2="{y1:.4f}" stroke="{c}" stroke-width="{stroke}"'+(f' stroke-dasharray="{dash}"'if dash else'')+'/>')
def text(x,y,s,attrs=''):
    svg.append(f'<text x="{x}" y="{y}" {attrs}>{s}</text>')
col={'original':'#4d86bb','tick_only':'#60be4f','joint_scale':'#ea2621'}
for ix,c in enumerate(['original_351_400','later_551_581']):
    x=(73,505)[ix]; y=55;w=335;h=288
    xf=lambda v:x+math.asinh(v/.2)/math.asinh(40/.2)*w
    yf=lambda v:y+h-(math.log(v)-math.log(1))/(math.log(45)-math.log(1))*h
    for n in [1,2,5,10,20,40]:
        line(x,yf(n),x+w,yf(n),'#ddd');text(x-8,yf(n)+4,str(n),'text-anchor="end" class="small"')
    for n in [0,.2,1,5,10,20,40]:
        line(xf(n),y+h,xf(n),y+h+5);text(xf(n),y+h+22,str(n),'text-anchor="middle" class="small"')
        if n in (1,5,10):line(xf(n),y,xf(n),y+h,'#bbbbbb',1,'3 4')
    line(x,y,x,y+h);line(x,y+h,x+w,y+h)
    text(x,y-17,('A. Original NCHS (1,326)' if ix==0 else 'B. Later NCHS (1,002)'),'class="title"')
    for method,cl in col.items():
        pts=' '.join(f'{xf(v):.5f},{yf(f):.5f}'for v,f in curves[(c,method)])
        svg.append(f'<polyline points="{pts}" fill="none" stroke="{cl}" stroke-width="1.55" />')
    text(x+w/2,y+h+45,'Relative error tolerance (%)','text-anchor="middle"')
    text(x,y+h+85,('C. Newly within tolerance' if ix==0 else 'D. Newly within tolerance'),'class="title"')
    labels=[(q['tolerance_pct'],q['newly_within']) for q in metrics['fig4_label_counts'] if q['cohort']==c]
    for j,(tau,n) in enumerate(labels):
        yy=y+h+96+j*24
        text(x+27,yy+11,str(tau)+'%','text-anchor="end" class="small"')
        svg.append(f'<rect x="{x+35}" y="{yy}" width="{(w-65)*n/55:.5f}" height="13" fill="{col["joint_scale"]}"/>')
        text(x+40+(w-65)*n/55,yy+11,str(n),'class="small"')
text(19,199,'Outside tolerance (%)','transform="rotate(-90,19,199)" text-anchor="middle"')
for i,(m,label) in enumerate([('original','Original'),('tick_only','Tick-only'),('joint_scale','Joint')]):
    x=290+125*i;line(x,523,x+23,523,col[m],2);text(x+28,528,label,'class="small"')
svg.append('</svg>')
(a.out/'Fig4_numerical_reconstruction.svg').write_text('\n'.join(svg)+'\n',encoding='utf8')
print('Fig 4 numerical reconstruction SVG: exact empirical step vertices at supplied marginal frequencies.')


