from reportlab.platypus import *
from reportlab.lib import colors
from reportlab.lib import styles
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import inch

doc=SimpleDocTemplate(
    "BrainTumorReport.pdf"
)

styles=getSampleStyleSheet()

content=[]

title=ParagraphStyle(
    "title",
    parent=styles["Heading1"],
    alignment=TA_CENTER
)

content.append(
Paragraph(
"Brain Tumor AI Diagnostic Report",
title
)
)

content.append(
Spacer(
1,
0.3*inch
)
)

content.append(
Paragraph(
"""
<b>Prediction:</b> Pituitary Tumor
<br/><br/>

<b>Confidence:</b> 59.02%
<br/><br/>

<b>Risk Level:</b> Moderate
<br/><br/>

<b>Clinical Observation:</b>

AI model identified MRI features consistent with pituitary tumor characteristics.

This prediction is generated using deep learning and explainable AI analysis.

""",
styles["BodyText"]
)
)

content.append(
Spacer(
1,
0.2*inch
)
)

content.append(
Image(
"gradcam_output.jpg",
width=4*inch,
height=4*inch
)
)

content.append(
Spacer(
1,
0.2*inch
)
)

content.append(
Paragraph(
"""
<b>Explainable AI Analysis:</b>

Red/Yellow regions indicate image regions that strongly influenced prediction.

Blue regions indicate low influence.

Grad-CAM improves transparency and assists clinicians in understanding AI decisions.

""",
styles["BodyText"]
)
)

doc.build(content)

print("BrainTumorReport.pdf generated")