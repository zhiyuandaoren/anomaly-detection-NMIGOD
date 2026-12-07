"""Draw the current NE-GCN procedure as a standalone vector schematic."""
from pathlib import Path
import math
import shutil
import subprocess
from reportlab.lib import colors
from reportlab.pdfgen import canvas
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "images/NE_GCN_rare10_framework.pdf"
PDF.parent.mkdir(parents=True, exist_ok=True)
c = canvas.Canvas(str(PDF), pagesize=(900, 470))
c.setTitle("NE-GCN framework")
INK, MUTED, TEAL, BLUE, RED, GRAY = map(colors.HexColor,
    ["#20384b", "#536a7b", "#14848a", "#3974a5", "#c54b43", "#afbdc7"])
PALE = colors.HexColor("#e9f4f1")


def text(x, y, value, size=14, color=INK, bold=False):
    c.setFillColor(color)
    c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    c.drawCentredString(x, y, value)


def rich(x, y, value, size=14, color=INK, bold=False):
    style = ParagraphStyle("label", fontName="Helvetica-Bold" if bold else "Helvetica",
                           fontSize=size, leading=size*1.2, textColor=color, alignment=1)
    p = Paragraph(value, style)
    p.wrap(410, 40)
    p.drawOn(c, x-205, y-3)


def arrow(x1, y1, x2, y2, color=MUTED, dashed=False):
    c.setStrokeColor(color)
    c.setFillColor(color)
    c.setLineWidth(1.6)
    c.setDash(4, 3) if dashed else c.setDash()
    angle = math.atan2(y2-y1, x2-x1)
    ux, uy = math.cos(angle), math.sin(angle)
    c.line(x1, y1, x2-7*ux, y2-7*uy)
    c.setDash()
    p=c.beginPath()
    p.moveTo(x2,y2)
    p.lineTo(x2-8*ux-4*uy,y2-8*uy+4*ux)
    p.lineTo(x2-8*ux+4*uy,y2-8*uy-4*ux)
    p.close()
    c.drawPath(p,fill=1,stroke=0)


def stage(x, y, w, number, title):
    c.setFillColor(colors.HexColor("#fafcfd"))
    c.setStrokeColor(colors.HexColor("#8ea7b7"))
    c.setLineWidth(1.2)
    c.setDash(6,4)
    c.roundRect(x,y,w,207,10,fill=1,stroke=1)
    c.setDash()
    c.setFillColor(TEAL)
    c.circle(x+22,y+184,11,fill=1,stroke=0)
    text(x+22,y+180,str(number),12,colors.white,True)
    c.setFont("Helvetica-Bold",17)
    c.setFillColor(INK)
    c.drawString(x+40,y+178,title)
    c.setStrokeColor(colors.HexColor("#d9e4ea"))
    c.line(x+12,y+167,x+w-12,y+167)


def node(x,y,fill=colors.white,r=6):
    c.setFillColor(fill)
    c.setStrokeColor(INK)
    c.setLineWidth(1)
    c.circle(x,y,r,fill=1,stroke=1)


def graph(cx,cy,kind="weighted",scale=1):
    points=[(-25,14),(0,32),(27,12),(-18,-23),(22,-24)]
    pts=[(cx+x*scale,cy+y*scale) for x,y in points]
    edges=[(0,1),(1,2),(0,3),(1,3),(2,4),(3,4)]
    if kind=="candidate":
        edges += [(0,2),(1,4)]
        c.setDash(3,2)
    for k,(i,j) in enumerate(edges):
        c.setStrokeColor(GRAY if kind=="candidate" else TEAL)
        c.setLineWidth(1.1 if kind=="candidate" else [1,2.6,1.8][k%3])
        c.line(*pts[i],*pts[j])
    c.setDash()
    for i,(x,y) in enumerate(pts):
        node(x,y,([colors.HexColor("#dceaf4"),PALE,BLUE,PALE,TEAL][i]
                  if kind=="hidden" else colors.white),5.5*scale)
    return pts


stage(10,253,415,1,"Mixed-attribute neighborhoods")
stage(455,253,435,2,"Node features and weighted graph")
stage(455,10,435,3,"Validated propagation")
stage(10,10,415,4,"GCN scoring")

# Stage 1: numerical and categorical views define attribute neighborhoods.
x0,y0=32,313
c.setStrokeColor(GRAY)
for row in range(4):
    for col in range(2):
        c.setFillColor(PALE if row==3 else colors.white)
        c.rect(x0+col*32,y0+row*20,32,20,fill=1,stroke=1)
for row,pair in enumerate([("a","b"),(".2","A"),(".3","A"),(".8","B")]):
    for col,v in enumerate(pair):
        text(x0+16+col*32,y0+65-20*row,v,12,bold=row==0)
text(64,298,"Mixed X",14,bold=True)
arrow(109,350,155,350)
c.setFillColor(PALE)
c.setStrokeColor(TEAL)
c.setDash(3,2)
c.roundRect(187,330,46,40,4,fill=1,stroke=1)
c.setDash()
c.setStrokeColor(MUTED)
c.line(169,350,257,350)
for i,x in enumerate([175,192,209,228,250]):
    node(x,350,TEAL if i==2 else colors.white,4.5)
text(210,387,"Radius",14,TEAL,True)
rich(330,365,"N<sub>a</sub>(x)",16,bold=True)
text(330,341,"Attribute context",14,MUTED)
rich(217,283,"Numerical: |x<sub>a</sub> - y<sub>a</sub>| &lt;= radius",14)
text(217,264,"Categorical: equal attribute values",14)

# Stage 2: feature augmentation and candidate weighting are parallel outputs.
text(540,398,"Node features",14,TEAL,True)
for row in range(3):
    for col in range(5):
        c.setFillColor(PALE if col==4 else colors.HexColor("#e8f0f7"))
        c.setStrokeColor(GRAY)
        c.rect(495+col*18,336+row*16,18,16,fill=1,stroke=1)
text(540,314,"X' = [X | e]",14,bold=True)
graph(660,361,"candidate",.7)
arrow(685,361,712,361)
graph(738,361,"weighted",.7)
arrow(766,361,796,361)
for dy in [8,0,-8]:
    c.setStrokeColor(TEAL)
    c.setFillColor(colors.white)
    c.roundRect(803+dy*.45,340+dy,49,46,3,fill=1,stroke=1)
rich(827,358,"S<sub>s</sub>",14,TEAL,True)
text(660,314,"HEOM kNN",13,bold=True)
text(748,314,"NSA weights",13,bold=True)
text(841,314,"Normalize",13,bold=True)
text(672,284,"Edge scales: {1} or {0.5, 1, 2}",14,MUTED)
text(672,264,"Base-scale descriptor e is shared by all candidates",14,MUTED)

# Stage 3: explicit node contribution and the complete selection loop.
graph(504,123,"weighted",.8)
c.setStrokeColor(RED)
c.setLineWidth(1.8)
c.arc(477,140,495,159,15,310)
text(711,151,"Weighted messages + self retention R",15,RED,True)
text(711,125,"7 fixed scale / retention candidates",14)
c.setStrokeColor(TEAL)
c.setFillColor(PALE)
c.roundRect(565,62,309,47,5,fill=1,stroke=1)
text(719,91,"2-fold validation within labeled 20%",14)
text(719,72,"Select by mean validation AP",14)
arrow(719,60,719,45,TEAL)
text(672,25,"Freeze operator; refit on all labeled objects",14,TEAL,True)

# Stage 4: two transforms on a fixed operator, then one probability score.
graph(63,118,"weighted",.8)
arrow(92,118,133,118)
graph(165,118,"hidden",.8)
arrow(197,118,239,118)
text(112,144,"GCN 1",13,MUTED,True)
text(218,144,"GCN 2",13,MUTED,True)
c.setStrokeColor(MUTED)
c.line(249,94,377,94)
for i,v in enumerate([.14,.28,.18,.85,.12]):
    c.setFillColor(RED if i==3 else BLUE)
    c.rect(259+i*24,94,12,v*64,fill=1,stroke=0)
text(63,74,"Input X'",14,bold=True)
text(165,74,"Hidden",14,bold=True)
text(313,74,"Softmax scores",14,bold=True)
text(217,48,"Selected P; masked loss on labeled nodes",14,MUTED)
text(217,25,"s(x) = Z(x, anomaly); score held-out objects",14,RED,True)

arrow(429,350,451,350)
arrow(672,249,672,221)
arrow(451,118,429,118)
c.showPage()
c.save()
if shutil.which("pdftoppm"):
    subprocess.run(["pdftoppm","-singlefile","-r","160","-png",str(PDF),str(PDF.with_suffix(""))],check=True)
print(PDF)
