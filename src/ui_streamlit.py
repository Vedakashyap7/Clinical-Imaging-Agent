import streamlit as st
import asyncio
import json
import os
import tempfile
import base64
from io import BytesIO
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY

# Load environment variables
load_dotenv()

# Set SSL certificate for CIGNA environment (if needed)
if os.path.exists(r"SSL-CERT-PATH"):
    os.environ["SSL_CERT_FILE"] = r"SSL-CERT-PATH"

from src.medical_ai_agent import MedicalAIAgent
from config.settings import AzureOpenAIConfig

# Page configuration
st.set_page_config(
    page_title="Medical AI Agent",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<​style>
.main-header {
 font-size: 2.5rem;
 font-weight: bold;
 color: hashtag#1f77b4;
 text-align: center;
 margin-bottom: 2rem;
}

.section-header {
 font-size: 1.5rem;
 font-weight: bold;
 color: hashtag#2c3e50;
 margin-top: 2rem;
 margin-bottom: 1rem;
}

.info-box {
 background-color: hashtag#f8f9fa;
 padding: 1rem;
 border-radius: 0.5rem;
 border-left: 4px solid hashtag#1f77b4;
 margin: 1rem 0;
}

.success-box {
 background-color: hashtag#d4edda;
 color: #155724;
 padding: 1rem;
 border-radius: 0.5rem;
 border-left: 4px solid hashtag#28a745;
 margin: 1rem 0;
}

.error-box {
 background-color: hashtag#f8d7da;
 color: hashtag#721c24;
 padding: 1rem;
 border-radius: 0.5rem;
 border-left: 4px solid hashtag#dc3545;
 margin: 1rem 0;
}

.warning-box {
 background-color: hashtag#fff3cd;
 color: #856404;
 padding: 1rem;
 border-radius: 0.5rem;
 border-left: 4px solid hashtag#ffc107;
 margin: 1rem 0;
}
<​/style>
""", unsafe_allow_html=True)

def check_environment():
    """Check if required environment variables are set"""
    required_vars = ["AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY"]
    missing_vars = [var for var in required_vars if not os.getenv(var)]
    return len(missing_vars) == 0, missing_vars

def initialize_agent():
    """Initialize the medical AI agent"""
    if 'agent' not in st.session_state:
        try:
            st.session_state.agent = MedicalAIAgent()
            st.session_state.agent_initialized = True
        except Exception as e:
            st.session_state.agent = None
            st.session_state.agent_initialized = False
            st.session_state.init_error = str(e)

def save_uploaded_file(uploaded_file):
    """Save uploaded file to temporary location"""
    if uploaded_file is not None:
        temp_dir = tempfile.mkdtemp()
        file_path = os.path.join(temp_dir, uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        return file_path
    return None

async def run_analysis(image_path, document_path, additional_context):
    """Run the medical AI analysis"""
    if st.session_state.agent is None:
        return {"status": "error", "error": "Agent not initialized"}
    
    results = await st.session_state.agent.run(
        image_file_path=image_path,
        document_file_path=document_path,
        additional_context=additional_context
    )
    
    # Clean results to ensure JSON serializability
    return clean_results_for_json(results)

def clean_results_for_json(obj):
    """
    Recursively clean an object to ensure it's JSON serializable.
    Removes or converts non-serializable objects like LangChain messages.
    """
    if obj is None:
        return None
    elif isinstance(obj, (str, int, float, bool)):
        return obj
    elif isinstance(obj, list):
        return [clean_results_for_json(item) for item in obj]
    elif isinstance(obj, dict):
        cleaned = {}
        for key, value in obj.items():
            # Skip non-serializable keys or convert them
            if key == "messages":
                # Convert messages to simple string representation
                if isinstance(value, list):
                    cleaned[key] = [str(msg) for msg in value if msg is not None]
                else:
                    cleaned[key] = str(value) if value is not None else None
            else:
                cleaned[key] = clean_results_for_json(value)
        return cleaned
    else:
        # For any other type (like LangChain objects), convert to string
        try:
            # Try to convert to dict first if it has __dict__
            if hasattr(obj, '__dict__'):
                return clean_results_for_json(obj.__dict__)
            else:
                return str(obj)
        except:
            return str(type(obj).__name__)

def display_results(results):
    """Display analysis results in a formatted way"""
    if results["status"] in ["completed", "completed_with_errors"]:
        
        # Display status
        if results["status"] == "completed":
            st.markdown('<div class="success-box">✅ Analysis completed successfully!</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="warning-box">⚠️ Analysis completed with some errors.</div>', unsafe_allow_html=True)
        
        # Display errors if any
        if results.get("errors"):
            st.markdown('<div class="section-header">Errors:</div>', unsafe_allow_html=True)
            for error in results["errors"]:
                st.markdown(f'<div class="error-box">❌ {error}</div>', unsafe_allow_html=True)
        
        # Display consolidated report
        consolidated_report = results["results"].get("consolidated_report")
        if consolidated_report and consolidated_report.get("status") == "success":
            st.markdown('<div class="section-header">🏥 Consolidated Medical Report</div>', unsafe_allow_html=True)
            
            consolidated_analysis = consolidated_report.get("consolidated_analysis")
            
            if isinstance(consolidated_analysis, dict):
                # Display structured JSON report
                display_structured_report(consolidated_analysis)
            else:
                # Display text report
                st.text_area("Report", consolidated_analysis, height=400)
        
        # Display metadata
        with st.expander("📊 Analysis Metadata"):
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Image Metadata")
                st.json(results["metadata"].get("image_metadata", {}))
            
            with col2:
                st.subheader("Document Metadata")
                st.json(results["metadata"].get("document_metadata", {}))
        
        # Display individual analyses
        with st.expander("🖼️ Image Analysis Details"):
            image_analysis = results["results"].get("image_analysis")
            if image_analysis:
                if image_analysis.get("status") == "success":
                    st.text_area("Image Analysis", image_analysis.get("analysis"), height=300)
                    st.write(f"**Tokens used:** {image_analysis.get('tokens_used')}")
                else:
                    st.error(f"Image analysis failed: {image_analysis.get('error')}")
            else:
                st.info("No image analysis results")
        
        with st.expander("📄 Document Analysis Details"):
            text_analysis = results["results"].get("text_analysis")
            if text_analysis:
                if text_analysis.get("status") == "success":
                    st.text_area("Document Analysis", text_analysis.get("analysis"), height=300)
                    st.write(f"**Analysis type:** {text_analysis.get('analysis_type')}")
                    st.write(f"**Tokens used:** {text_analysis.get('tokens_used')}")
                else:
                    st.error(f"Document analysis failed: {text_analysis.get('error')}")
            else:
                st.info("No document analysis results")
        
    else:
        st.markdown(f'<div class="error-box">❌ Analysis failed: {results.get("error", "Unknown error")}</div>', unsafe_allow_html=True)

def display_structured_report(report_data):
    """Display structured JSON report in a user-friendly format"""
    
    # Summary section
    if "summary" in report_data:
        st.subheader("📋 Summary")
        summary = report_data["summary"]
        
        col1, col2 = st.columns(2)
        with col1:
            if "patient_context" in summary:
                st.write(f"**Patient Context:** {summary['patient_context']}")
            if "examination_type" in summary:
                st.write(f"**Examination Type:** {summary['examination_type']}")
        with col2:
            if "key_correlation" in summary:
                st.write(f"**Key Correlation:** {summary['key_correlation']}")
    
    # Findings section
    if "findings" in report_data:
        st.subheader("🔍 Findings")
        findings = report_data["findings"]
        
        col1, col2 = st.columns(2)
        
        with col1:
            if "concordant_findings" in findings and findings["concordant_findings"]:
                st.write("**✅ Concordant Findings:**")
                for finding in findings["concordant_findings"]:
                    st.write(f"• {finding}")
            
            if "additional_image_findings" in findings and findings["additional_image_findings"]:
                st.write("**🖼️ Additional Image Findings:**")
                for finding in findings["additional_image_findings"]:
                    st.write(f"• {finding}")
        
        with col2:
            if "discordant_findings" in findings and findings["discordant_findings"]:
                st.write("**⚠️ Discordant Findings:**")
                for finding in findings["discordant_findings"]:
                    st.write(f"• {finding}")
            
            if "additional_text_findings" in findings and findings["additional_text_findings"]:
                st.write("**📄 Additional Text Findings:**")
                for finding in findings["additional_text_findings"]:
                    st.write(f"• {finding}")
    
    # Clinical Assessment
    if "clinical_assessment" in report_data:
        st.subheader("🩺 Clinical Assessment")
        assessment = report_data["clinical_assessment"]
        
        col1, col2 = st.columns(2)
        
        with col1:
            if "primary_diagnoses" in assessment and assessment["primary_diagnoses"]:
                st.write("**🎯 Primary Diagnoses:**")
                for diagnosis in assessment["primary_diagnoses"]:
                    st.write(f"• {diagnosis}")
            
            if "confidence_level" in assessment:
                confidence = assessment["confidence_level"]
                if confidence.lower() == "high":
                    st.write(f"**Confidence Level:** 🟢 {confidence}")

                elif confidence.lower() == "medium":
                    st.write(f"**Confidence Level:** 🟡 {confidence}")
                else:
                    st.write(f"**Confidence Level:** 🔴 {confidence}")
        
        with col2:
            if "differential_diagnoses" in assessment and assessment["differential_diagnoses"]:
                st.write("**🤔 Differential Diagnoses:**")
                for diagnosis in assessment["differential_diagnoses"]:
                    st.write(f"• {diagnosis}")
            
            if "critical_findings" in assessment and assessment["critical_findings"]:
                st.write("**🚨 Critical Findings:**")
                for finding in assessment["critical_findings"]:
                    st.write(f"• {finding}")
    
    # Recommendations
    if "recommendations" in report_data:
        st.subheader("📝 Recommendations")
        recommendations = report_data["recommendations"]
        
        col1, col2 = st.columns(2)
        
        with col1:
            if "immediate_actions" in recommendations and recommendations["immediate_actions"]:
                st.write("**⚡ Immediate Actions:**")
                for action in recommendations["immediate_actions"]:
                    st.write(f"• {action}")
            
            if "follow_up_imaging" in recommendations and recommendations["follow_up_imaging"]:
                st.write("**🔍 Follow-up Imaging:**")
                for imaging in recommendations["follow_up_imaging"]:
                    st.write(f"• {imaging}")
        
        with col2:
            if "clinical_correlation" in recommendations and recommendations["clinical_correlation"]:
                st.write("**🔗 Clinical Correlation:**")
                for correlation in recommendations["clinical_correlation"]:
                    st.write(f"• {correlation}")
            
            if "specialist_referral" in recommendations and recommendations["specialist_referral"]:
                st.write("**👨‍⚕️ Specialist Referral:**")
                for referral in recommendations["specialist_referral"]:
                    st.write(f"• {referral}")
    
    # Limitations and Next Steps
    col1, col2 = st.columns(2)
    
    with col1:
        if "limitations" in report_data and report_data["limitations"]:
            st.subheader("⚠️ Limitations")
            for limitation in report_data["limitations"]:
                st.write(f"• {limitation}")
    
    with col2:
        if "next_steps" in report_data and report_data["next_steps"]:
            st.subheader("➡️ Next Steps")
            for step in report_data["next_steps"]:
                st.write(f"• {step}")

def generate_pdf_report(results, image_file_name=None, document_file_name=None):
    """Generate a PDF report from analysis results"""
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, topMargin=1*inch, bottomMargin=1*inch)
    
    # Get styles
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=18,
        textColor=colors.darkblue,
        alignment=TA_CENTER,
        spaceAfter=30
    )
    
    header_style = ParagraphStyle(
        'CustomHeader',
        parent=styles['Heading2'],
        fontSize=14,
        textColor=colors.darkblue,
        spaceBefore=20,
        spaceAfter=10
    )
    
    subheader_style = ParagraphStyle(
        'CustomSubHeader',
        parent=styles['Heading3'],
        fontSize=12,
        textColor=colors.black,
        spaceBefore=15,
        spaceAfter=8
    )
    
    normal_style = styles['Normal']
    normal_style.alignment = TA_JUSTIFY
    
    # Build the PDF content
    story = []

    # Title
    story.append(Paragraph("🏥 Medical AI Analysis Report", title_style))
    story.append(Spacer(1, 20))
    
    # Report metadata
    timestamp = datetime.now().strftime("%B %d, %Y at %H:%M:%S")
    story.append(Paragraph(f"<b>Generated:</b> {timestamp}", normal_style))
    if image_file_name:
        story.append(Paragraph(f"<b>Image File:</b> {image_file_name}", normal_style))
    if document_file_name:
        story.append(Paragraph(f"<b>Document File:</b> {document_file_name}", normal_style))
    story.append(Paragraph(f"<b>Status:</b> {results.get('status', 'Unknown')}", normal_style))
    story.append(Spacer(1, 20))
    
    # Analysis Results
    if results.get("results"):
        analysis_results = results["results"]
        
        # Image Analysis Section
        if analysis_results.get("image_analysis"):
            story.append(Paragraph("🖼️ Medical Image Analysis", header_style))
            image_analysis = analysis_results["image_analysis"]
            
            if image_analysis.get("status") == "success":
                # Image metadata
                if image_analysis.get("metadata"):
                    story.append(Paragraph("<b>Image Information:</b>", subheader_style))
                    metadata = image_analysis["metadata"]
                    for key, value in metadata.items():
                        if key != "file_name": # Already shown above
                            story.append(Paragraph(f"• <b>{key.replace('_', ' ').title()}:</b> {value}", normal_style))
                    story.append(Spacer(1, 10))
                
                # Analysis content
                story.append(Paragraph("<b>Analysis Results:</b>", subheader_style))
                analysis_text = image_analysis.get("analysis", "No analysis available")
                
                # Split long text into paragraphs
                paragraphs = analysis_text.split('\n')
                for para in paragraphs:
                    if para.strip():
                        story.append(Paragraph(para.strip(), normal_style))
                        story.append(Spacer(1, 6))
            else:
                story.append(Paragraph(f"❌ Image analysis failed: {image_analysis.get('error', 'Unknown error')}", normal_style))
            
            story.append(Spacer(1, 20))
        
        # Document Analysis Section 
        if analysis_results.get("text_analysis"):
            story.append(Paragraph("📄 Clinical Document Analysis", header_style))
            text_analysis = analysis_results["text_analysis"]
            
            if text_analysis.get("status") == "success":
                # Document metadata
                if text_analysis.get("metadata"):
                    story.append(Paragraph("<b>Document Information:</b>", subheader_style))
                    metadata = text_analysis["metadata"]
                    for key, value in metadata.items():
                        if key != "file_name": # Already shown above
                            story.append(Paragraph(f"• <b>{key.replace('_', ' ').title()}:</b> {value}", normal_style))
                    story.append(Spacer(1, 10))
                
                # Analysis type
                analysis_type = text_analysis.get("analysis_type", "Unknown")
                story.append(Paragraph(f"<b>Analysis Type:</b> {analysis_type.replace('_', ' ').title()}", normal_style))
                story.append(Spacer(1, 10))
                
                # Analysis content
                story.append(Paragraph("<b>Analysis Results:</b>", subheader_style))
                analysis_text = text_analysis.get("analysis", "No analysis available")
                
                # Split long text into paragraphs
                paragraphs = analysis_text.split('\n')
                for para in paragraphs:
                    if para.strip():
                        story.append(Paragraph(para.strip(), normal_style))
                        story.append(Spacer(1, 6))
            else:
                story.append(Paragraph(f"❌ Document analysis failed: {text_analysis.get('error', 'Unknown error')}", normal_style))
            
            story.append(PageBreak())
        
        # Consolidated Report Section
        if analysis_results.get("consolidated_report"):
            story.append(Paragraph("🏥 Consolidated Medical Report", header_style))
            consolidated = analysis_results["consolidated_report"]
            
            if consolidated.get("status") == "success":
                consolidated_analysis = consolidated.get("consolidated_analysis")
                
                if isinstance(consolidated_analysis, dict):
                    # Structured report
                    if "summary" in consolidated_analysis:
                        story.append(Paragraph("<b>Summary</b>", subheader_style))
                        summary = consolidated_analysis["summary"]
                        for key, value in summary.items():
                            story.append(Paragraph(f"• <b>{key.replace('_', ' ').title()}:</b> {value}", normal_style))
                        story.append(Spacer(1, 15))

                    if "findings" in consolidated_analysis:
                        story.append(Paragraph("<b>Findings</b>", subheader_style))
                        findings = consolidated_analysis["findings"]
                        
                        for finding_type, finding_list in findings.items():
                            if finding_list:
                                story.append(Paragraph(f"<b>{finding_type.replace('_', ' ').title()}:</b>", normal_style))
                                for finding in finding_list:
                                    story.append(Paragraph(f"• {finding}", normal_style))
                                story.append(Spacer(1, 8))
                        story.append(Spacer(1, 10))
                    
                    if "clinical_assessment" in consolidated_analysis:
                        story.append(Paragraph("<b>Clinical Assessment</b>", subheader_style))
                        assessment = consolidated_analysis["clinical_assessment"]
                        for key, value in assessment.items():
                            if isinstance(value, list):
                                if value:
                                    story.append(Paragraph(f"<b>{key.replace('_', ' ').title()}:</b>", normal_style))
                                    for item in value:
                                        story.append(Paragraph(f"• {item}", normal_style))
                            else:
                                story.append(Paragraph(f"• <b>{key.replace('_', ' ').title()}:</b> {value}", normal_style))
                        story.append(Spacer(1, 15))
                    
                    if "recommendations" in consolidated_analysis:
                        story.append(Paragraph("<b>Recommendations</b>", subheader_style))
                        recommendations = consolidated_analysis["recommendations"]
                        
                        for rec_type, rec_list in recommendations.items():
                            if rec_list:
                                story.append(Paragraph(f"<b>{rec_type.replace('_', ' ').title()}:</b>", normal_style))
                                for rec in rec_list:
                                    story.append(Paragraph(f"• {rec}", normal_style))
                                story.append(Spacer(1, 8))
                        story.append(Spacer(1, 10))
                    
                    # Limitations and Next Steps
                    if "limitations" in consolidated_analysis and consolidated_analysis["limitations"]:
                        story.append(Paragraph("<b>Limitations</b>", subheader_style))
                        for limitation in consolidated_analysis["limitations"]:
                            story.append(Paragraph(f"• {limitation}", normal_style))
                        story.append(Spacer(1, 10))
                    
                    if "next_steps" in consolidated_analysis and consolidated_analysis["next_steps"]:
                        story.append(Paragraph("<b>Next Steps</b>", subheader_style))
                        for step in consolidated_analysis["next_steps"]:
                            story.append(Paragraph(f"• {step}", normal_style))
                
                else:
                    # Text report
                    story.append(Paragraph("<b>Consolidated Analysis:</b>", subheader_style))
                    paragraphs = str(consolidated_analysis).split('\n')
                    for para in paragraphs:
                        if para.strip():
                            story.append(Paragraph(para.strip(), normal_style))
                            story.append(Spacer(1, 6))
            else:
                story.append(Paragraph(f"❌ Consolidation failed: {consolidated.get('error', 'Unknown error')}", normal_style))
        
        # Errors section (if any)
        if results.get("errors"):
            story.append(Spacer(1, 20))
            story.append(Paragraph("⚠️ Errors and Warnings", header_style))
            for error in results["errors"]:
                story.append(Paragraph(f"• {error}", normal_style))
    
    # Footer
    story.append(Spacer(1, 30))
    footer_style = ParagraphStyle(
        'Footer',
        parent=styles['Normal'],
        fontSize=8,
        textColor=colors.gray,
        alignment=TA_CENTER
    )
    story.append(Paragraph("This report was generated by the Medical AI Agent. This is for research purposes only and should not replace professional medical advice.", footer_style))
    
    # Build PDF
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()

# Main application
def main():
    st.markdown('<div class="main-header">🏥 Medical AI Agent</div>', unsafe_allow_html=True)
    st.markdown('<div class="info-box">Multi-modal medical analysis using Azure OpenAI GPT-4o and LangGraph</div>', unsafe_allow_html=True)
    
    # Check environment and initialize agent
    env_ok, missing_vars = check_environment()
    
    if not env_ok:
        st.markdown(f'<div class="error-box">❌ Missing environment variables: {", ".join(missing_vars)}</div>', unsafe_allow_html=True)
        st.info("""
        Please set the following environment variables:
        - **AZURE_OPENAI_ENDPOINT**: Your Azure OpenAI endpoint URL
        - **AZURE_OPENAI_API_KEY**: Your Azure OpenAI API key
        - **AZURE_OPENAI_DEPLOYMENT**: Your GPT-4o deployment name (optional, defaults to 'gpt-4o')
        """)
        return

    # Initialize agent
    initialize_agent()
    
    if not st.session_state.get('agent_initialized', False):
        st.markdown(f'<div class="error-box">❌ Failed to initialize agent: {st.session_state.get("init_error", "Unknown error")}</div>', unsafe_allow_html=True)
        return
    
    st.markdown('<div class="success-box">✅ Medical AI Agent initialized successfully!</div>', unsafe_allow_html=True)
    
    # Sidebar configuration
    with st.sidebar:
        st.header("📋 Configuration")
        
        # Azure OpenAI info
        try:
            config = AzureOpenAIConfig.from_env()
            st.info(f"""
            **Azure OpenAI Configuration:**
            - Endpoint: {config.endpoint}
            - Deployment: {config.deployment_name}
            - API Version: {config.api_version}
            """)
        except Exception as e:
            st.error(f"Configuration error: {e}")
        
        st.header("ℹ️ Supported Formats")
        st.info("""
        **Image Files:**
        - DICOM (.dcm)
        - JPEG (.jpg, .jpeg)
        - PNG (.png)
        - PDF (.pdf)
        
        **Document Files:**
        - Text (.txt)
        - Word (.docx)
        - PDF (.pdf)
        """)
    
    # Main interface
    st.markdown('<div class="section-header">📁 Upload Files</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🖼️ Medical Image")
        image_file = st.file_uploader(
            "Upload medical image",
            type=['dcm', 'jpg', 'jpeg', 'png', 'pdf'],
            help="Upload a medical image file (DICOM, JPEG, PNG, or PDF)"
        )
    
    with col2:
        st.subheader("📄 Clinical Document")
        document_file = st.file_uploader(
            "Upload clinical document",
            type=['txt', 'docx', 'pdf'],
            help="Upload a clinical document (Text, Word, or PDF)"
        )
    
    # Additional context
    st.markdown('<div class="section-header">📝 Additional Context</div>', unsafe_allow_html=True)
    additional_context = st.text_area(
        "Provide additional context for analysis (optional)",
        placeholder="Enter any additional clinical context, patient history, or specific questions...",
        height=100
    )
    
    # Analysis button
    if st.button("🔬 Run Analysis", type="primary", use_container_width=True):
        if image_file is None or document_file is None:
            st.markdown('<div class="warning-box">⚠️ Please upload both an image file and a document file.</div>', unsafe_allow_html=True)
        else:
            with st.spinner("Running medical AI analysis..."):
                # Save uploaded files
                image_path = save_uploaded_file(image_file)
                document_path = save_uploaded_file(document_file)
                
                try:
                    # Run analysis
                    results = asyncio.run(run_analysis(
                        image_path, 
                        document_path, 
                        additional_context if additional_context else None
                    ))
                    
                    # Store results in session state so they persist across reruns
                    st.session_state.analysis_results = results
                    st.session_state.analysis_image_file = image_file
                    st.session_state.analysis_document_file = document_file
                    st.session_state.analysis_completed = True
                    
                except Exception as e:
                    st.markdown(f'<div class="error-box">❌ Analysis failed: {str(e)}</div>', unsafe_allow_html=True)
                    st.session_state.analysis_completed = False
                
                finally:
                    # Clean up temporary files
                    try:
                        if image_path and os.path.exists(image_path):
                            os.remove(image_path)
                        if document_path and os.path.exists(document_path):
                            os.remove(document_path)
                    except Exception as e:
                        st.warning(f"Warning: Could not clean up temporary files: {e}")

    # Display results if available in session state
    if st.session_state.get('analysis_completed', False) and 'analysis_results' in st.session_state:
        results = st.session_state.analysis_results
        image_file = st.session_state.analysis_image_file
        document_file = st.session_state.analysis_document_file
        
        # Display results
        st.markdown('<div class="section-header">� Analysis Results</div>', unsafe_allow_html=True)
        display_results(results)
        
        # Download results
        st.markdown('<div class="section-header">📥 Download Options</div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # JSON download
            try:
                json_str = json.dumps(results, indent=2, ensure_ascii=False)
                st.download_button(
                    label="📄 Download JSON Report",
                    data=json_str,
                    file_name=f"medical_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    help="Download the complete analysis results as a JSON file"
                )
            except TypeError as e:
                # If JSON serialization fails, clean the results more aggressively
                st.warning("JSON serialization issue detected, cleaning results...")
                cleaned_results = clean_results_for_json(results)
                json_str = json.dumps(cleaned_results, indent=2, ensure_ascii=False)
                st.download_button(
                    label="📄 Download JSON Report (Cleaned)",
                    data=json_str,
                    file_name=f"medical_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                    help="Download the complete analysis results as a JSON file (cleaned)"
                )
        
        with col2:
            # PDF download
            try:
                image_name = image_file.name if image_file else None
                doc_name = document_file.name if document_file else None
                
                pdf_data = generate_pdf_report(results, image_name, doc_name)
                st.download_button(
                    label="📑 Download PDF Report", 
                    data=pdf_data,
                    file_name=f"medical_analysis_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                    mime="application/pdf",
                    help="Download a formatted PDF report with image and document analysis"
                )
            except Exception as e:
                st.error(f"Error generating PDF: {str(e)}")
                st.info("PDF generation failed, but JSON download is still available.")
        
        # Add a button to clear results and start over
        st.markdown("---")
        if st.button("🔄 Start New Analysis", type="secondary"):
            # Clear session state
            for key in ['analysis_results', 'analysis_image_file', 'analysis_document_file', 'analysis_completed']:
                if key in st.session_state:
                    del st.session_state[key]
            st.rerun()

if __name__ == "__main__":
    main()

