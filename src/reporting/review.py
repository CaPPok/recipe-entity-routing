"""Offline reading proof of this manuscript. Only the LaTeX build is an LNCS submission."""
import re
from html import escape
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import CondPageBreak, Image, KeepTogether, Paragraph, SimpleDocTemplate, Table, TableStyle

ROOT = Path(__file__).resolve().parents[2] / "reports/lncs"
INK = "#163248"
TEAL = "#00685C"


def proof():
    for font, file in [("Body", "times"), ("Strong", "timesbd")]:
        pdfmetrics.registerFont(TTFont(font, f"C:/Windows/Fonts/{file}.ttf"))
    doc = SimpleDocTemplate(str(ROOT / "heldout_review.pdf"), pagesize=A4, topMargin=62, bottomMargin=54,
                            leftMargin=67, rightMargin=67, title="Evaluating Adaptive Routing for Recipe Entity Extraction")
    text = (ROOT / "main.tex").read_text(encoding="utf-8")
    for name in ("dataset_and_preprocessing", "results", "heldout"):
        tag = r"\input{"+name+"}"
        if tag in text:
            text = text.replace(tag, (ROOT / f"{name}.tex").read_text(encoding="utf-8"))
    text = re.sub(r"(?m)^%.*$", "", text)
    bibliography = {}
    for file in ("dataset_sources.bib","research.bib"):
        for entry in (ROOT/file).read_text(encoding="utf-8").split("@")[1:]:
            key = entry.split("{",1)[1].split(",")[0]
            fields = dict(re.findall(r"(\w+)\s*=\s*\{(.*?)\}(?=,|\s*\n)",entry))
            bibliography[key] = (fields["author"].replace(" and ", " • ") + ". " + fields["title"] + ". "
                                 + fields.get("booktitle",fields.get("howpublished","")) + " (" + fields["year"] + ").")
    keys = list(bibliography)
    def clean(t):
        t = re.sub(r"\\cite\{([^}]+)\}",lambda m:"["+", ".join(str(keys.index(k)+1) for k in m[1].split(","))+"]",t)
        t = re.sub(r"\\ref\{[^}]+\}",lambda m:str(refs[m[0][5:-1]]),t)
        t = re.sub(r"\\(?:textsc|textbf|emph|texttt|mathrm|mathit)\{([^}]+)\}",r"\1",t)
        for a,b in [(r"\%","%"),(r"\_","_"),(r"\lambda","λ"),(r"\sigma","σ"),(r"\tau","τ"),
                    (r"\geq","≥"),(r"\cdot","·"),(r"\log","log"),(r"\exp","exp"),(r"\pm","±"),
                    ("---","—"),("--","–"),("~"," "),("$",""),(r"\{","["),(r"\}","]"),
                    ("^{-5}","⁻⁵"),("{",""),("}",""),(r"\,"," ")]:
            t = t.replace(a,b)
        return re.sub(r"([A-Za-z])_(ij|p|r|j)\b",r"\1<sub>\2</sub>",escape(t.strip()))
    def para(s, size=11, face="Body", color="#202D36", heading=False):
        style = ParagraphStyle("body",fontName=face,fontSize=size,leading=size*1.22,textColor=colors.HexColor(color),
                               spaceBefore=6 if heading else 0,spaceAfter=3 if size<10 else 6,keepWithNext=heading)
        return Paragraph(clean(s),style)
    def footer(canvas, do):
        canvas.setFillColor(colors.HexColor(TEAL))
        canvas.setFont("Helvetica-Bold",8.5)
        canvas.drawString(67,804,"CO3133     /     RECIPE ENTITY EXTRACTION")
        canvas.drawRightString(528,804,"READING PROOF     /     NOT THE LNCS SUBMISSION")
        canvas.setStrokeColor(colors.HexColor("#B9CDCE"))
        canvas.line(67,796,528,796)
        canvas.setFont("Helvetica",8)
        canvas.drawString(67,33,"Adaptive routing     /     Validation and held-out evaluation")
        canvas.drawRightString(528,33,str(do.page))
    refs = {}
    for kind in ["figure","table"]:
        for i,obj in enumerate(re.findall(r"\\begin\{"+kind+r"\}(.*?)\\end\{"+kind+r"\}",text,re.S),1):
            for k in re.findall(r"\\label\{([^}]+)\}",obj):
                refs[k]=i
    story = [para("Evaluating Adaptive Routing for Recipe Entity Extraction",23,"Strong",INK),
             para("Member A and Member B   /   CO3133   /   Deep Learning and Applications",10,"Helvetica",TEAL),
             para("Abstract",14,"Strong",INK,True)]
    text = text.split(r"\begin{abstract}")[1].split(r"\bibliographystyle")[0]
    text = re.sub(r"\\begin\{align\}.*?\\end\{align\}",
                  "L_p = Σ M_ij [w_j y_ij sp(−z_ij) + (1−y_ij) sp(z_ij)] / Σ M_ij\\n"
                  "L_r = L_p + λ Σ p_ij / (N K)",text,flags=re.S)
    count = {"figure":0,"table":0}
    number = 0
    for block in re.split(r"(\\begin\{(?:figure|table)\}.*?\\end\{(?:figure|table)\})",text,flags=re.S):
        if block.startswith(r"\begin"):
            kind = block.split("}")[0][7:]
            count[kind]+=1
            cap = re.search(r"\\caption\{(.*)\}",block).group(1)
            caption = para(f"{kind.title()} {count[kind]}. {cap}",9.3,"Body",INK)
            if kind=="figure":
                name = re.search(r"\\includegraphics\[.*?\]\{(.*?)\}",block)[1]
                image = Image(str(ROOT/name))
                image._restrictSize(doc.width-18,245)
                story.append(KeepTogether([image,caption]))
            else:
                source = re.search(r"\\input\{(.*?)\}",block)
                data = (ROOT/source[1]).read_text(encoding="utf-8") if source else block
                rows = [[clean(x) for x in line.split("\\\\")[0].split("&")] for line in data.splitlines() if "&" in line]
                t = Table(rows,repeatRows=1)
                t.setStyle(TableStyle([("FONTNAME",(0,0),(-1,-1),"Body"),("FONTSIZE",(0,0),(-1,-1),9.5),
                            ("ALIGN",(1,0),(-1,-1),"RIGHT"),("BACKGROUND",(0,0),(-1,0),colors.HexColor(INK)),
                            ("TEXTCOLOR",(0,0),(-1,0),colors.white),("ROWBACKGROUNDS",(0,1),(-1,-1),
                             [colors.HexColor("#edf5f4"),colors.white]),("BOTTOMPADDING",(0,0),(-1,-1),2)]))
                story.append(KeepTogether([caption,t]))
            continue
        for line in block.splitlines():
            line = line.strip()
            if not line or line.startswith((r"\label",r"\keywords",r"\end")):
                continue
            m = re.match(r"\\(section|subsection|paragraph)\{(.+?)\}",line)
            if m:
                top = m[1]=="section"
                if top:
                    story.append(CondPageBreak(98))
                elif m[2].startswith("RQ4."):
                    story.append(CondPageBreak(260))
                number+=int(top)
                story.append(para((f"{number}    " if top else "")+m[2],15 if top else 12,
                                  "Strong",INK if top else TEAL,True))
            else:
                p = para(line)
                story.append(KeepTogether([p]) if line.startswith("For the author-written") else p)
    story.append(CondPageBreak(185))
    story.append(para("References",15,"Strong",INK,True))
    for i,key in enumerate(keys,1):
        story.append(para(f"[{i}] "+bibliography[key],9))
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
