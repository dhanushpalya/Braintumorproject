"""
Professional Laboratory-Grade Brain Tumor AI Report Generator
Includes: Clinical Dashboard, Risk Assessment, Segmentation Analysis, 
Explainable AI, and Medical-Grade PDF Export
"""

from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT, TA_JUSTIFY
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, 
    Image as PDFImage, PageBreak
)
import os
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ProfessionalReportGenerator:
    """
    Generates comprehensive, laboratory-grade brain tumor diagnostic reports
    with clinical analysis, risk assessment, and explainable AI visualization
    """
    
    def __init__(self, patient_name="Patient", scan_id="N/A", physician_name="Dr. System", 
                 hospital_name="Medical Imaging Center"):
        self.patient_name = patient_name
        self.scan_id = scan_id
        self.physician_name = physician_name
        self.hospital_name = hospital_name
        self.report_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.report_id = f"BT-{datetime.now().strftime('%Y%m%d%H%M%S')}"
        logger.info(f"Report generator initialized: {self.report_id}")
        
    def _create_styles(self):
        """Create custom styles for professional report"""
        styles = getSampleStyleSheet()
        
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#0E7490'),
            spaceAfter=6,
            alignment=TA_CENTER,
            fontName='Helvetica-Bold'
        )
        
        subtitle_style = ParagraphStyle(
            'CustomSubtitle',
            parent=styles['Heading2'],
            fontSize=14,
            textColor=colors.HexColor('#404040'),
            spaceAfter=12,
            alignment=TA_CENTER,
            fontName='Helvetica-Bold'
        )
        
        section_style = ParagraphStyle(
            'SectionHeading',
            parent=styles['Heading2'],
            fontSize=12,
            textColor=colors.white,
            spaceAfter=6,
            spaceBefore=12,
            fontName='Helvetica-Bold',
            backColor=colors.HexColor('#0E7490'),
            leftIndent=6,
            rightIndent=6,
            topPadding=4,
            bottomPadding=4
        )
        
        clinical_style = ParagraphStyle(
            'ClinicalFinding',
            parent=styles['BodyText'],
            fontSize=10,
            textColor=colors.HexColor('#1a1a1a'),
            alignment=TA_JUSTIFY,
            spaceAfter=8,
            leading=12
        )
        
        high_risk_style = ParagraphStyle(
            'HighRisk',
            parent=styles['BodyText'],
            fontSize=11,
            textColor=colors.white,
            backColor=colors.HexColor('#DC2626'),
            alignment=TA_CENTER,
            fontName='Helvetica-Bold',
            spaceAfter=6
        )
        
        moderate_risk_style = ParagraphStyle(
            'ModerateRisk',
            parent=styles['BodyText'],
            fontSize=11,
            textColor=colors.HexColor('#000000'),
            backColor=colors.HexColor('#FBBF24'),
            alignment=TA_CENTER,
            fontName='Helvetica-Bold',
            spaceAfter=6
        )
        
        low_risk_style = ParagraphStyle(
            'LowRisk',
            parent=styles['BodyText'],
            fontSize=11,
            textColor=colors.white,
            backColor=colors.HexColor('#10B981'),
            alignment=TA_CENTER,
            fontName='Helvetica-Bold',
            spaceAfter=6
        )
        
        label_style = ParagraphStyle(
            'Label',
            parent=styles['BodyText'],
            fontSize=9,
            textColor=colors.HexColor('#606060'),
            fontName='Helvetica-Bold',
            spaceAfter=2
        )
        
        return {
            'title': title_style,
            'subtitle': subtitle_style,
            'section': section_style,
            'clinical': clinical_style,
            'highRisk': high_risk_style,
            'moderateRisk': moderate_risk_style,
            'lowRisk': low_risk_style,
            'label': label_style,
            'bodyText': styles['BodyText'],
            'normal': styles['Normal']
        }
    
    def _create_header_section(self, styles):
        """Create professional header"""
        elements = []
        
        hospital_data = [[Paragraph(f"<b>{self.hospital_name}</b>", styles['title'])]]
        hospital_table = Table(hospital_data, colWidths=[7*inch])
        hospital_table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('TOPPADDING', (0, 0), (-1, -1), 0),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 0),
        ]))
        elements.append(hospital_table)
        
        dept_data = [[Paragraph("Department of Medical Imaging & AI Diagnostics", styles['subtitle'])]]
        dept_table = Table(dept_data, colWidths=[7*inch])
        dept_table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ]))
        elements.append(dept_table)
        
        elements.append(Spacer(1, 0.15*inch))
        title_data = [[Paragraph("<b>BRAIN TUMOR AI DIAGNOSTIC REPORT</b>", styles['title'])]]
        title_table = Table(title_data, colWidths=[7*inch])
        title_table.setStyle(TableStyle([('ALIGN', (0, 0), (-1, -1), 'CENTER')]))
        elements.append(title_table)
        elements.append(Spacer(1, 0.08*inch))
        
        return elements
    
    def _create_patient_info_section(self, styles):
        """Create patient information section"""
        elements = []
        elements.append(Paragraph("PATIENT INFORMATION", styles['section']))
        elements.append(Spacer(1, 0.08*inch))
        
        patient_info = [
            ['Patient Name:', self.patient_name, 'Scan ID:', self.scan_id],
            ['Report ID:', self.report_id, 'Report Date:', self.report_date],
            ['Examining Physician:', self.physician_name, 'Institution:', self.hospital_name],
        ]
        
        patient_table = Table(patient_info, colWidths=[1.5*inch, 2.3*inch, 1.5*inch, 2.3*inch])
        patient_table.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('TEXTCOLOR', (0, 0), (0, -1), colors.HexColor('#0E7490')),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('TOPPADDING', (0, 0), (-1, -1), 4),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#D3D3D3')),
            ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#F0F8FF')),
        ]))
        elements.append(patient_table)
        elements.append(Spacer(1, 0.2*inch))
        
        return elements
    
    def _create_prediction_section(self, tumor_class, confidence, prediction_probs, styles):
        """Create prediction results section"""
        elements = []
        elements.append(Paragraph("AI PREDICTION RESULTS", styles['section']))
        elements.append(Spacer(1, 0.08*inch))
        
        prediction_color = self._get_confidence_color(confidence)
        
        prediction_data = [[
            Paragraph(f"<b>Predicted Classification:</b>", styles['label']),
            Paragraph(f"<font color='{prediction_color}'><b>{tumor_class.upper()}</b></font>", styles['bodyText'])
        ], [
            Paragraph(f"<b>Confidence Score:</b>", styles['label']),
            Paragraph(f"<font color='{prediction_color}'><b>{confidence:.2f}%</b></font>", styles['bodyText'])
        ]]
        
        pred_table = Table(prediction_data, colWidths=[2.5*inch, 4.5*inch])
        pred_table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (0, -1), 'RIGHT'),
            ('ALIGN', (1, 0), (1, -1), 'LEFT'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('TOPPADDING', (0, 0), (-1, -1), 6),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#D3D3D3')),
            ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#F5F5F5')),
        ]))
        elements.append(pred_table)
        elements.append(Spacer(1, 0.12*inch))
        
        # Class probabilities
        elements.append(Paragraph("Class Probability Distribution:", styles['label']))
        elements.append(Spacer(1, 0.06*inch))
        
        prob_rows = [['Classification', 'Probability', 'Confidence Bar']]
        
        for class_name, prob in prediction_probs.items():
            prob_pct = prob * 100
            bar_length = int(prob_pct / 5)
            bar = '█' * bar_length + '░' * (20 - bar_length)
            prob_rows.append([
                Paragraph(f"<b>{class_name}</b>", styles['normal']),
                Paragraph(f"{prob_pct:.2f}%", styles['normal']),
                Paragraph(bar, styles['normal'])
            ])
        
        prob_table = Table(prob_rows, colWidths=[1.8*inch, 1.2*inch, 4.2*inch])
        prob_table.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0E7490')),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('TOPPADDING', (0, 0), (-1, -1), 5),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#D3D3D3')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F9F9F9')]),
        ]))
        elements.append(prob_table)
        elements.append(Spacer(1, 0.2*inch))
        
        return elements
    
    def _create_risk_assessment_section(self, tumor_class, confidence, styles):
        """Create risk assessment section"""
        elements = []
        elements.append(Paragraph("CLINICAL RISK ASSESSMENT", styles['section']))
        elements.append(Spacer(1, 0.08*inch))
        
        risk_level, risk_style, risk_description = self._calculate_risk_level(tumor_class, confidence)
        
        risk_data = [[
            Paragraph(f"<b>Risk Level:</b>", styles['label']),
            Paragraph(risk_level, risk_style)
        ], [
            Paragraph(f"<b>Clinical Interpretation:</b>", styles['label']),
            Paragraph(risk_description, styles['clinical'])
        ]]
        
        risk_table = Table(risk_data, colWidths=[1.5*inch, 5.5*inch])
        risk_table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (0, -1), 'RIGHT'),
            ('ALIGN', (1, 0), (1, -1), 'LEFT'),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('TOPPADDING', (0, 0), (-1, -1), 6),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#D3D3D3')),
            ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#F5F5F5')),
        ]))
        elements.append(risk_table)
        elements.append(Spacer(1, 0.2*inch))
        
        return elements
    
    def _create_gradcam_section(self, gradcam_path, styles):
        """Create Grad-CAM section"""
        elements = []
        elements.append(Paragraph("EXPLAINABLE AI ANALYSIS (Grad-CAM)", styles['section']))
        elements.append(Spacer(1, 0.08*inch))
        
        explanation = """
        Grad-CAM provides visual interpretation of the AI model's decision-making process.
        The heatmap highlights brain regions that influenced the model's prediction. <br/><br/>
        <b>Color Interpretation:</b><br/>
        • <font color='#FF0000'><b>Red/Yellow:</b></font> High influence on prediction<br/>
        • <b>Green:</b> Medium influence<br/>
        • <font color='#0000FF'><b>Blue:</b></font> Low influence on classification
        """
        
        elements.append(Paragraph(explanation, styles['clinical']))
        elements.append(Spacer(1, 0.08*inch))
        
        if gradcam_path and os.path.exists(gradcam_path):
            try:
                gradcam_img = PDFImage(gradcam_path, width=5*inch, height=5*inch)
                img_table = Table([[Paragraph("<b>Grad-CAM Heatmap Overlay</b>", styles['label'])],
                                  [gradcam_img]], colWidths=[5*inch])
                img_table.setStyle(TableStyle([
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('TOPPADDING', (0, 0), (-1, -1), 4),
                ]))
                elements.append(img_table)
            except Exception as e:
                logger.warning(f"Could not add Grad-CAM image: {str(e)}")
        
        elements.append(Spacer(1, 0.15*inch))
        return elements
    
    def _create_disclaimer_section(self, styles):
        """Create disclaimer section"""
        elements = []
        elements.append(Spacer(1, 0.1*inch))
        
        disclaimer_text = """
        <b>IMPORTANT DISCLAIMER:</b><br/><br/>
        This report is generated by an AI-assisted diagnostic system and is <b>NOT</b> intended as a substitute for 
        professional medical diagnosis or clinical judgment. A qualified radiologist or neurosurgeon must verify and validate 
        all findings before clinical decision-making.
        """
        
        elements.append(Paragraph(disclaimer_text, styles['clinical']))
        elements.append(Spacer(1, 0.1*inch))
        
        return elements
    
    def _create_footer_section(self, styles):
        """Create footer section"""
        elements = []
        elements.append(Spacer(1, 0.2*inch))
        
        footer_text = f"""
        <b>Report Generated:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}<br/>
        <b>Report ID:</b> {self.report_id}<br/>
        <b>System:</b> Brain Tumor AI Diagnostic System v2.0
        """
        
        elements.append(Paragraph(footer_text, styles['label']))
        return elements
    
    def _get_confidence_color(self, confidence):
        """Get color based on confidence"""
        if confidence >= 85:
            return '#DC2626'
        elif confidence >= 65:
            return '#EA580C'
        else:
            return '#F59E0B'
    
    def _calculate_risk_level(self, tumor_class, confidence):
        """Calculate risk level"""
        styles = self._create_styles()
        
        risk_mapping = {
            'glioma': ('HIGH RISK', styles['highRisk'], 
                      'Gliomas are primary brain tumors with variable malignancy. Immediate neurosurgical consultation required.'),
            'meningioma': ('MODERATE RISK', styles['moderateRisk'],
                          'Meningiomas are typically benign. Monitoring and imaging surveillance recommended.'),
            'pituitary': ('MODERATE RISK', styles['moderateRisk'],
                         'Pituitary adenomas may cause endocrine dysfunction. Endocrinology consultation recommended.'),
            'no tumor': ('LOW RISK', styles['lowRisk'],
                        'No tumor detected. Continue routine surveillance as per clinical protocol.')
        }
        
        if tumor_class.lower() in risk_mapping:
            return risk_mapping[tumor_class.lower()]
        else:
            return ('UNKNOWN', styles['moderateRisk'], 'Clinical review required.')
    
    def generate_report(self, output_filename, tumor_class, confidence, prediction_probs,
                       mri_image_path=None, segmentation_mask_path=None, gradcam_path=None,
                       tumor_volume_ratio=0.0, tumor_location="Central brain", 
                       affected_regions="Multiple", clinical_notes="", recommendations="",
                       model_accuracy=92.5, sensitivity=94.0, specificity=91.0):
        """Generate complete professional report"""
        
        try:
            styles = self._create_styles()
            elements = []
            
            elements.extend(self._create_header_section(styles))
            elements.extend(self._create_patient_info_section(styles))
            elements.extend(self._create_prediction_section(tumor_class, confidence, prediction_probs, styles))
            elements.extend(self._create_risk_assessment_section(tumor_class, confidence, styles))
            
            if gradcam_path:
                elements.append(PageBreak())
                elements.extend(self._create_gradcam_section(gradcam_path, styles))
            
            elements.extend(self._create_disclaimer_section(styles))
            elements.extend(self._create_footer_section(styles))
            
            doc = SimpleDocTemplate(
                output_filename,
                pagesize=letter,
                rightMargin=0.5*inch,
                leftMargin=0.5*inch,
                topMargin=0.6*inch,
                bottomMargin=0.5*inch
            )
            
            doc.build(elements)
            logger.info(f"✓ Report generated: {output_filename}")
            return output_filename
            
        except Exception as e:
            logger.error(f"Error generating report: {str(e)}")
            raise
