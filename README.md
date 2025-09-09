# Clinical Imaging AI Agent

## Overview
This project implements a sophisticated **LangGraph-based clinical imaging AI agent** that analyzes clinical imaging data alongside clinical text documents using **Azure OpenAI GPT-4o via LangChain**. The agent provides comprehensive multi-modal medical analysis through a structured workflow with three specialized nodes.

## Features

### 🔬 **Multi-Modal Analysis**
- **Image Processing Node**: Analyzes medical images (DICOM, JPEG, PNG, PDF)
- **Document Processing Node**: Processes clinical documents (TXT, DOCX, PDF) 
- **Consolidation Node**: Correlates findings and generates structured reports

### 🏥 **Supported File Formats**
- **Medical Images**: DICOM (.dcm), JPEG (.jpg, .jpeg), PNG (.png), PDF (.pdf)
- **Clinical Documents**: Text (.txt), Word (.docx), PDF (.pdf)

### 🤖 **LangGraph Workflow**
- **Node 1**: Clinical image analysis with metadata extraction
- **Node 2**: Clinical text processing and classification
- **Node 3**: Multi-modal findings consolidation and structured reporting

### 📊 **Structured Output**
- JSON-formatted reports with findings, assessments, and recommendations
- Correlation analysis between image and text findings
- Clinical confidence levels and critical finding identification

### 🔗 **LangChain Integration**
- Uses `AzureChatOpenAI` from `langchain-openai` for all Azure OpenAI interactions
- Async message processing with structured prompts
- Seamless integration with LangGraph workflow

## Architecture

```
┌─────────────────┐ ┌──────────────────┐ ┌─────────────────────┐
│ Image │ │ Document │ │ Consolidation │
│ Processing │────│ Processing │────│ Node │
│ Node │ │ Node │ │ │
└─────────────────┘ └──────────────────┘ └─────────────────────┘
 │ │ │
 ▼ ▼ ▼
┌─────────────────┐ ┌──────────────────┐ ┌─────────────────────┐
│ Azure OpenAI │ │ Azure OpenAI │ │ Azure OpenAI │
│ Image Analysis │ │ Text Analysis │ │ Multi-Modal │
│ │ │ │ │ Consolidation │
└─────────────────┘ └──────────────────┘ └─────────────────────┘
```

## Quick Start

### 🚀 **Easy Launch (Recommended)**
Use the unified application launcher that starts both API server and Streamlit UI:

```bash
# Start the complete Clinical Imaging AI Agent stack
python app.py
```

### 🔧 **Individual Components**
Start components separately if needed:

```bash
# API server only (port 8000)
python app.py --api-only

# Streamlit UI only (port 8501) 
python app.py --ui-only

# Custom ports
python app.py --api-port 8080 --ui-port 8502

# Don't open browser automatically
python app.py --no-browser
```

### 📱 **Access Points**
Once running, access the application:
- **Streamlit UI**: http://localhost:8501 (Interactive interface)
- **FastAPI Server**: http://localhost:8000 (Programmatic access)
- **API Documentation**: http://localhost:8000/docs (Swagger UI)

## Installation and Setup

### Prerequisites
- Python 3.8 or later
- Azure OpenAI GPT-4o deployment
- Required environment variables

### Setup Steps
1. Create virtual environment:
 ```bash
 python -m venv venv
 source venv/Scripts/activate # Windows
 # or
 source venv/bin/activate # Linux/Mac
 ```

2. Install dependencies:
 ```bash
 pip install -r requirements.txt
 ```

3. Set environment variables in `.env` file:
 ```bash
 # Required
 AZURE_OPENAI_ENDPOINT=your-azure-openai-endpoint
 AZURE_OPENAI_API_KEY=your-azure-openai-api-key
 
 # Optional (defaults to 'gpt-4o')
 AZURE_OPENAI_DEPLOYMENT=your-deployment-name
 ```

## Usage

### 🖥️ **Streamlit Web Interface**
Launch the interactive web interface:
```bash
# Using the app launcher (recommended)
python app.py --ui-only

# Or directly
streamlit run src/ui_streamlit.py
```

### 🚀 **FastAPI REST API**
Start the REST API server:
```bash
# Using the app launcher (recommended)
python app.py --api-only

# Or directly
uvicorn src.agent_api:app --reload
```

API Documentation: `http://localhost:8000/docs`

### 📝 **Python Script**
Direct usage in Python:
```python
import asyncio
from src.medical_ai_agent import MedicalAIAgent

async def main():
 agent = MedicalAIAgent()
 results = await agent.run(
 image_file_path="path/to/medical_image.dcm",
 document_file_path="path/to/clinical_report.txt",
 additional_context="45-year-old male with chest pain"
 )
 print(results)

asyncio.run(main())
```

## API Endpoints

### POST `/analyze`
Upload and analyze medical files:
- **image_file**: Medical image file (multipart/form-data)
- **document_file**: Clinical document file (multipart/form-data) 
- **additional_context**: Optional context string

### POST `/analyze-files`
Analyze local files by path:
- **image_file_path**: Path to medical image
- **document_file_path**: Path to clinical document
- **additional_context**: Optional context string

### GET `/health`
Health check endpoint

### GET `/config`
Configuration status

## File Structure
```
Medical AI/
├── src/
│ ├── __init__.py
│ ├── medical_ai_agent.py        # Main LangGraph agent
│ ├── azure_openai_client.py     # Azure OpenAI wrapper
│ ├── file_processor.py          # File processing utilities
│ ├── agent_api.py               # FastAPI server
│ └── ui_streamlit.py            # Streamlit interface
├── config/
│ ├── __init__.py
│ └── settings.py                # Configuration classes
├── data/
│ └── sample/                    # Sample data files
├── venv/                        # Virtual environment
├── app.py                       # Application launcher
├── requirements.txt             # Python dependencies
├── .env                         # Environment variables
└── README.md                    # This file
```

## Sample Output

### Structured JSON Report
```json
{
    "status": "completed",
    "results": {
        "consolidated_report": {
            "summary": {
                "patient_context": "45-year-old male with acute chest pain",
                "examination_type": "Chest X-ray with clinical correlation",
                "key_correlation": "Normal chest X-ray correlates with clinical presentation"
            },
            "findings": {
                "concordant_findings": [
                    "Normal heart size on both image and clinical assessment",
                    "No acute cardiopulmonary abnormalities identified"
                ],
                "discordant_findings": [],
                "additional_image_findings": [
                    "Clear bilateral lung fields"
                ],
                "additional_text_findings": [
                    "Elevated D-dimer requiring investigation"
                ]
            },
            "clinical_assessment": {
                "primary_diagnoses": [
                    "Atypical chest pain"
                ],
                "differential_diagnoses": [
                    "Pulmonary embolism",
                    "Cardiac etiology"
                ],
                "confidence_level": "Medium",
                "critical_findings": []
            },
            "recommendations": {
                "immediate_actions": [
                    "Serial troponins",
                    "ECG monitoring"
                ],
                "follow_up_imaging": [
                    "CT pulmonary angiogram if symptoms persist"
                ],
                "clinical_correlation": [
                    "Cardiology consultation if troponins elevated"
                ],
                "specialist_referral": [
                    "Consider cardiology if workup positive"
                ]
            }
        }
    }
}
```

## Configuration

### Azure OpenAI Settings
```bash
# Environment Variables (set in .env file)
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_KEY=your-api-key
AZURE_OPENAI_DEPLOYMENT=gpt-4o # Optional, defaults to 'gpt-4o'
```

### Agent Configuration
- **Max Image Size**: 20MB default
- **Supported Formats**: Configurable in `config/settings.py`
- **Model Parameters**: Temperature, max tokens, etc.

## Dependencies
- **langgraph**: Workflow orchestration
- **langchain-openai**: Azure OpenAI integration via LangChain
- **langchain-core**: Core LangChain components
- **pydicom**: DICOM file processing
- **Pillow**: Image processing
- **python-docx**: Word document processing
- **PyMuPDF**: PDF processing
- **fastapi**: REST API framework
- **streamlit**: Web interface
- **uvicorn**: ASGI server
- **python-dotenv**: Environment variable management

### Common Issues
1. **Environment Variables**: Ensure all required variables are set
2. **File Formats**: Verify supported file extensions
3. **File Size**: Check file size limits (20MB default)
4. **Azure OpenAI**: Verify deployment name and permissions

### Logs
- Check console output for detailed error messages
- FastAPI logs available at server startup
- Streamlit logs in web interface

---

**Note**: This is a proof-of-concept system. Clinical decisions should always involve qualified healthcare professionals.

