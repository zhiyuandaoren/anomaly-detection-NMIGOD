"""Illustrate actual radius calculation and neighborhood membership on rare Iris."""
from pathlib import Path
import json
import shutil
import subprocess
import numpy as np
import pandas as pd
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor

ROOT = Path(__file__).resolve().parents[1]
raw=pd.read_csv(ROOT/"datasets_rare10/iris.csv")["sepal_length_in_cm"].to_numpy(dtype=float)
values=np.sort((raw-raw.min())/(raw.max()-raw.min()))
gaps=np.diff(values)
sigma=float(np.std(values))
sizes=np.diff(np.r_[0,np.flatnonzero(gaps>sigma)+1,len(values)])
p=sizes/len(values)
entropy=float(-np.sum(p*np.log2(p)))
rho=float(1-entropy/np.log2(len(values)))
epsilon=sigma/(1+rho)
center_index=len(values)//2
center=float(values[center_index])
PDF=ROOT/"images/NE_GCN_rare10_radius.pdf"
c=canvas.Canvas(str(PDF),pagesize=(420,402))
c.setTitle("Neighborhood construction on the prepared Iris task")
INK,BLUE,RED,GRAY,TEAL=map(HexColor,["#253545","#315b85","#c94d3f","#adb8c0","#14848a"])
PALE=HexColor("#e9f4f1")


def text(x,y,s,size=10,align="left",color=INK,bold=False):
    c.setFillColor(color)
    c.setFont("Helvetica-Bold" if bold else "Helvetica",size)
    getattr(c,"drawCentredString" if align=="center" else "drawString")(x,y,s)


def value_x(v):
    return 42+v*338


def value_axis(y):
    c.setStrokeColor(INK)
    c.setLineWidth(.6)
    c.line(42,y,380,y)
    for v in (0,.25,.5,.75,1):
        x=value_x(v)
        c.line(x,y,x,y-3)
        text(x,y-14,f"{v:g}",9,"center")


text(24,382,"(a) Gap partition and adaptive radius",11,bold=True)
x0,y0,w,h=42,312,338,48
c.setStrokeColor(INK)
c.setLineWidth(.6)
c.line(x0,y0,x0+w,y0)
c.line(x0,y0,x0,y0+h)
for i,gap in enumerate(gaps):
    x=x0+i/(len(gaps)-1)*w
    c.setStrokeColor(BLUE)
    c.line(x,y0,x,y0+gap/(sigma*1.12)*h)
yy=y0+sigma/(sigma*1.12)*h
c.setStrokeColor(RED)
c.setDash(3,2)
c.line(x0,yy,x0+w,yy)
c.setDash()
text(297,yy+5,f"cut = std(a) = {sigma:.3f}",9,"center",RED)
text(32,y0-3,"0",9,"center")
text(42,300,"1",8,"center")
text(380,300,str(len(gaps)),8,"center")
text(211,293,"Gap index in sorted normalized values",9,"center")
text(211,277,f"max gap = {gaps.max():.3f} < cut; 1 component; rho = {rho:.3f}",10,"center")
text(211,260,f"radius = std(a) / (1 + rho) = {epsilon:.3f}",10,"center",TEAL,True)

text(24,237,"(b) Base-radius neighborhood of one object",11,bold=True)
lo,hi=max(0,center-epsilon),min(1,center+epsilon)
c.setFillColor(PALE)
c.rect(value_x(lo),173,value_x(hi)-value_x(lo),48,fill=1,stroke=0)
c.setStrokeColor(TEAL)
c.setDash(3,2)
for v in [lo,hi]:
    c.line(value_x(v),173,value_x(v),221)
c.setDash()
unique,counts=np.unique(values,return_counts=True)
for v,count in zip(unique,counts):
    indices=np.flatnonzero(values==v)
    for j,index in enumerate(indices):
        c.setFillColor(RED if index==center_index else BLUE if abs(v-center)<=epsilon else GRAY)
        c.circle(value_x(float(v)),178+j*3,1.35,fill=1,stroke=0)
value_axis(170)
text(211,139,f"center = {center:.3f}; interval [{lo:.3f}, {hi:.3f}]; members = {int((abs(values-center)<=epsilon).sum())}",9.5,"center")

text(24,117,"(c) Nested neighborhoods for optional edge scales",11,bold=True)
scale_counts={}
for scale,y in [(.5,97),(1,77),(2,57)]:
    radius=scale*epsilon
    lower,upper=max(0,center-radius),min(1,center+radius)
    n=int((abs(values-center)<=radius).sum())
    scale_counts[str(scale)]=n
    c.setStrokeColor(GRAY)
    c.setLineWidth(.5)
    c.line(42,y,380,y)
    c.setStrokeColor(TEAL)
    c.setLineWidth(5)
    c.line(value_x(lower),y,value_x(upper),y)
    c.setFillColor(RED)
    c.circle(value_x(center),y,2.5,fill=1,stroke=0)
    text(24,y-3,f"{scale:g}x",9)
    text(389,y-3,str(n),9)
text(394,108,"n",9,"center")
text(211,33,"Normalized sepal length; all 111 prepared Iris objects",10,"center")
text(211,15,"Base radii define node descriptors; scales change edge associations",9,"center",TEAL)
c.showPage()
c.save()
result={"objects":len(values),"components":len(sizes),"sigma":sigma,"rho":rho,"epsilon":epsilon,
        "center":center,"interval":[lo,hi],"scale_members":scale_counts}
(ROOT/"results_rare10/radius_illustration.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
if shutil.which("pdftoppm"):
    subprocess.run(["pdftoppm","-singlefile","-r","160","-png",str(PDF),str(PDF.with_suffix(""))],check=True)
print(json.dumps(result))
