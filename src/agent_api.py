from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import asyncio
import os
import tempfile
import json
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Set SSL certificate for CIGNA environment (if needed)
if os.path.exists(r"C:\Users\C8M3WW\AppData\Local\anaconda3\envs\langgraph\Lib\site-packages\certifi\cacert.pem"):
    os.environ["SSL_CERT_FILE"] = r"C:\Users\C8M3WW\AppData\Local\anaconda3\envs\langgraph\Lib\site-packages\certifi\cacert.pem"

from src.medical_ai_agent import MedicalAIAgent
from config.settings import AzureOpenAIConfig

# Initialize FastAPI app
app = FastAPI(
    title="Medical AI Agent API",
    description="LangGraph-based medical AI agent for multi-modal analysis using Azure OpenAI GPT-4o",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global agent instance
agent = None

@app.on_event("startup")
async def startup_event():
    """Initialize the medical AI agent on startup"""
    global agent
    try:
        # Verify Azure OpenAI configuration
        config = AzureOpenAIConfig.from_env()
        agent = MedicalAIAgent()
        print("Medical AI Agent initialized successfully")
    except Exception as e:
        print(f"Failed to initialize Medical AI Agent: {e}")
        raise

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Medical AI Agent API",
        "version": "1.0.0",
        "description": "Multi-modal medical analysis using Azure OpenAI GPT-4o",
        "endpoints": {
            "analyze": "/analyze - POST endpoint for medical analysis",
            "health": "/health - Health check endpoint",
            "config": "/config - Configuration status"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    if agent is None:
        raise HTTPException(status_code=503, detail="Medical AI Agent not initialized")

    return {
        "status": "healthy",
        "agent_initialized": agent is not None,
        "timestamp": agent._get_timestamp() if agent else None
    }

@app.get("/config")
async def config_status():
    """Get configuration status"""
    try:
        config = AzureOpenAIConfig.from_env()
        return {
            "azure_openai_configured": True,
            "endpoint": config.endpoint,
            "deployment_name": config.deployment_name,
            "api_version": config.api_version
        }
    except Exception as e:
        return {
            "azure_openai_configured": False,
            "error": str(e)
        }

@app.post("/analyze")
async def analyze_medical_data(
    image_file: UploadFile = File(...),
    document_file: UploadFile = File(...),
    additional_context: Optional[str] = Form(None)
):
    """
    Analyze medical image and clinical document

    Parameters:
    - image_file: Medical image file (DICOM, JPG, PNG, PDF)
    - document_file: Clinical document (TXT, DOCX, PDF)
    - additional_context: Optional additional context for analysis

    Returns:
    - Comprehensive analysis results in JSON format
    """

    if agent is None:
        raise HTTPException(status_code=503, detail="Medical AI Agent not initialized")

    # Validate file types
    image_extensions = ['.dcm', '.jpg', '.jpeg', '.png', '.pdf']
    document_extensions = ['.txt', '.docx', '.pdf']

    image_ext = Path(image_file.filename).suffix.lower()
    doc_ext = Path(document_file.filename).suffix.lower()

    if image_ext not in image_extensions:
        raise HTTPException(
            status_code=400, 
            detail=f"Unsupported image file type: {image_ext}. Supported types: {image_extensions}"
        )

    if doc_ext not in document_extensions:
        raise HTTPException(
            status_code=400, 
            detail=f"Unsupported document file type: {doc_ext}. Supported types: {document_extensions}"
        )

    # Save uploaded files temporarily
    temp_dir = tempfile.mkdtemp()
    image_path = None
    document_path = None

    try:
        # Save image file
        image_path = os.path.join(temp_dir, f"image_{image_file.filename}")
        with open(image_path, "wb") as f:
            content = await image_file.read()
            f.write(content)

        # Save document file
        document_path = os.path.join(temp_dir, f"document_{document_file.filename}")
        with open(document_path, "wb") as f:
            content = await document_file.read()
            f.write(content)

        # Run the analysis
        results = await agent.run(
            image_file_path=image_path,
            document_file_path=document_path,
            additional_context=additional_context
        )

        return JSONResponse(content=results)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

    finally:
        # Clean up temporary files
        try:
            if image_path and os.path.exists(image_path):
                os.remove(image_path)
            if document_path and os.path.exists(document_path):
                os.remove(document_path)
            os.rmdir(temp_dir)
        except Exception as e:
            print(f"Warning: Failed to clean up temporary files: {e}")

@app.post("/analyze-files")
async def analyze_local_files(
    image_file_path: str = Form(...),
    document_file_path: str = Form(...),
    additional_context: Optional[str] = Form(None)
):
    """
    Analyze local medical files by file paths

    Parameters:
    - image_file_path: Path to medical image file
    - document_file_path: Path to clinical document
    - additional_context: Optional additional context

    Returns:
    - Comprehensive analysis results in JSON format
    """

    if agent is None:
        raise HTTPException(status_code=503, detail="Medical AI Agent not initialized")

    # Validate files exist
    if not os.path.exists(image_file_path):
        raise HTTPException(status_code=404, detail=f"Image file not found: {image_file_path}")

    if not os.path.exists(document_file_path):
        raise HTTPException(status_code=404, detail=f"Document file not found: {document_file_path}")

    try:
        # Run the analysis
        results = await agent.run(
            image_file_path=image_file_path,
            document_file_path=document_file_path,
            additional_context=additional_context
        )

        return JSONResponse(content=results)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn

    # Check environment variables
    required_env_vars = ["AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY"]
    missing_vars = [var for var in required_env_vars if not os.getenv(var)]

    if missing_vars:
        print(f"Error: Missing required environment variables: {missing_vars}")
        print("Please set the following environment variables:")
        print("- AZURE_OPENAI_ENDPOINT")
        print("- AZURE_OPENAI_API_KEY") 
        print("- AZURE_OPENAI_DEPLOYMENT ")
        exit(1)

    print("Starting Medical AI Agent API...")
    print("API Documentation will be available at: http://localhost:8000/docs")

    uvicorn.run(app, host="0.0.0.0", port=8000)

