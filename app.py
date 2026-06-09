import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image as PDFImage
)
from reportlab.lib.styles import getSampleStyleSheet

# ======================================
# PAGE
# ======================================

st.set_page_config(
    page_title="Brain Tumor AI Clinical Dashboard",
    page_icon="🧠",
    layout="wide"
)

st.markdown("""
<h1 style='text-align:center;color:#0E7490'>
🧠 Brain Tumor AI Clinical Dashboard
</h1>

<h4 style='text-align:center;color:gray'>
MRI Analysis • Explainable AI • Risk Assessment
</h4>
<hr>
""", unsafe_allow_html=True)


# ======================================
# MODEL
# ======================================

@st.cache_resource
def load_model():

    return tf.keras.models.load_model(
        "save_models/best_classifier.keras"
    )

model=load_model()

classes=[
    "Glioma",
    "Meningioma",
    "No Tumor",
    "Pituitary"
]


# ======================================
# SIDEBAR
# ======================================

st.sidebar.header(
    "Patient Information"
)

patient=st.sidebar.text_input(
    "Patient Name"
)

scanid=st.sidebar.text_input(
    "Scan ID"
)


# ======================================
# FILE
# ======================================

uploaded=st.file_uploader(
    "Upload MRI Image",
    type=["jpg","jpeg","png"]
)

if uploaded:

    left,right=st.columns([1,1])

    image=Image.open(uploaded)

    with left:

        st.subheader(
            "MRI Scan"
        )

        st.image(
            image,
            width=350
        )

    img=np.array(image)

    if len(img.shape)==2:

        img=cv2.cvtColor(
            img,
            cv2.COLOR_GRAY2RGB
        )

    elif len(img.shape)==3 and img.shape[2]==4:

        img=cv2.cvtColor(
            img,
            cv2.COLOR_RGBA2RGB
        )

    original=img.copy()

    img=cv2.resize(
        img,
        (224,224)
    )

    x=img.astype(
        "float32"
    )/255.0

    x=np.expand_dims(
        x,
        axis=0
    )

    with st.spinner(
        "Analyzing MRI..."
    ):

        pred=model.predict(
            x,
            verbose=0
        )

    idx=np.argmax(pred)

    confidence=round(
        float(np.max(pred))*100,
        2
    )


    # ======================================
    # RESULTS
    # ======================================

    with right:

        st.subheader(
            "AI Diagnosis"
        )

        st.success(
            f"Prediction: {classes[idx]}"
        )

        st.info(
            f"Confidence: {confidence}%"
        )

        st.subheader(
            "Class Probabilities"
        )

        for i,c in enumerate(classes):

            st.write(
                f"{c}: {pred[0][i]*100:.2f}%"
            )

        st.subheader(
            "Risk Analysis"
        )

        if classes[idx]=="No Tumor":

            st.success(
                "No tumor detected"
            )

        elif confidence>85:

            st.error(
                "High confidence tumor detection"
            )

        elif confidence>60:

            st.warning(
                "Moderate confidence detection"
            )

        else:

            st.info(
                "Low confidence prediction"
            )


    # ======================================
    # GRADCAM
    # ======================================

    try:

        st.subheader(
            "Explainable AI (Grad-CAM)"
        )

        last_conv="conv5_block3_out"

        grad_model=tf.keras.models.Model(
            model.inputs,
            [
                model.get_layer(
                    last_conv
                ).output,
                model.output
            ]
        )

        with tf.GradientTape() as tape:

            conv,preds=grad_model([x])

            loss=preds[:,idx]

        grads=tape.gradient(
            loss,
            conv
        )

        pooled=tf.reduce_mean(
            grads,
            axis=(0,1,2)
        )

        conv=conv[0]

        heatmap=tf.reduce_sum(
            pooled*conv,
            axis=-1
        )

        heatmap=np.maximum(
            heatmap,
            0
        )

        if np.max(heatmap)!=0:

            heatmap=heatmap/np.max(
                heatmap
            )

        heatmap=cv2.resize(
            heatmap,
            (224,224)
        )

        heatmap=np.uint8(
            heatmap*255
        )

        heatmap=cv2.applyColorMap(
            heatmap,
            cv2.COLORMAP_JET
        )

        original=cv2.resize(
            original,
            (224,224)
        )

        overlay=cv2.addWeighted(
            original,
            0.6,
            heatmap,
            0.4,
            0
        )

        cv2.imwrite(
            "gradcam_output.jpg",
            overlay
        )

        st.image(
            overlay,
            width=450,
            caption="AI Focus Region"
        )

    except:

        st.warning(
            "Grad-CAM unavailable"
        )


    # ======================================
    # DYNAMIC PDF
    # ======================================

    styles=getSampleStyleSheet()

    doc=SimpleDocTemplate(
        "CurrentReport.pdf"
    )

    story=[]

    story.append(
        Paragraph(
            "Brain Tumor AI Diagnostic Report",
            styles["Title"]
        )
    )

    story.append(
        Spacer(1,20)
    )

    story.append(
        Paragraph(
            f"Patient Name: {patient}",
            styles["BodyText"]
        )
    )

    story.append(
        Paragraph(
            f"Scan ID: {scanid}",
            styles["BodyText"]
        )
    )

    story.append(
        Paragraph(
            f"Prediction: {classes[idx]}",
            styles["BodyText"]
        )
    )

    story.append(
        Paragraph(
            f"Confidence: {confidence}%",
            styles["BodyText"]
        )
    )

    story.append(
        Spacer(1,20)
    )

    story.append(
        PDFImage(
            "gradcam_output.jpg",
            width=250,
            height=250
        )
    )

    doc.build(
        story
    )

    st.subheader(
        "AI Report"
    )

    with open(
        "CurrentReport.pdf",
        "rb"
    ) as pdf:

        st.download_button(
            "📄 Download Diagnostic Report",
            pdf,
            "CurrentReport.pdf"
        )


st.markdown("---")

st.caption(
"""
AI-assisted system.
Not intended for clinical diagnosis.
"""
)