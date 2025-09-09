import asyncio
import json
import os
from typing import Dict, Any, List, Optional, TypedDict, Annotated
from pathlib import Path
import logging
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

from src.file_processor import FileProcessor
from src.azure_openai_client import AzureOpenAIClient
from config.settings import AzureOpenAIConfig, AgentConfig

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AgentState(TypedDict):
    """State object for the LangGraph agent"""
    # Input files
    image_file_path: Optional[str]
    document_file_path: Optional[str]
    additional_context: Optional[str]

    # Processed data
    image_data: Optional[Dict[str, Any]]
    document_data: Optional[Dict[str, Any]]

    # Analysis results
    image_analysis: Optional[Dict[str, Any]]
    text_analysis: Optional[Dict[str, Any]]
    consolidated_report: Optional[Dict[str, Any]]

    # Messages and errors
    messages: Annotated[List[Dict[str, Any]], add_messages]
    errors: List[str]

    # Status
    current_node: str
    completed_nodes: List[str]


class MedicalAIAgent:
    """LangGraph agent for multi-modal medical analysis"""

    def __init__(self):
        self.azure_config = AzureOpenAIConfig.from_env()
        self.agent_config = AgentConfig()
        self.openai_client = AzureOpenAIClient(self.azure_config)
        self.file_processor = FileProcessor()

        # Build the graph
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow"""

        # Create the state graph
        workflow = StateGraph(AgentState)

        # Add nodes
        workflow.add_node("image_processing_node", self.image_processing_node)
        workflow.add_node("document_processing_node", self.document_processing_node)
        workflow.add_node("consolidation_node", self.consolidation_node)

        # Define the flow
        workflow.set_entry_point("image_processing_node")

        # Add edges
        workflow.add_edge("image_processing_node", "document_processing_node")
        workflow.add_edge("document_processing_node", "consolidation_node")
        workflow.add_edge("consolidation_node", END)

        return workflow.compile()

    async def image_processing_node(self, state: AgentState) -> AgentState:
        """
        First node: Process clinical image files (DICOM, JPG, PNG, PDF)
        """
        logger.info("Starting image processing node")

        state["current_node"] = "image_processing_node"
        state["messages"].append({
            "role": "system",
            "content": "Starting image processing...",
            "timestamp": self._get_timestamp()
        })

        try:
            image_file_path = state.get("image_file_path")

            if not image_file_path:
                error_msg = "No image file path provided"
                state["errors"].append(error_msg)
                state["messages"].append({
                    "role": "error",
                    "content": error_msg,
                    "timestamp": self._get_timestamp()
                })
                return state

            # Validate file exists
            if not Path(image_file_path).exists():
                error_msg = f"Image file not found: {image_file_path}"
                state["errors"].append(error_msg)
                state["messages"].append({
                    "role": "error",
                    "content": error_msg,
                    "timestamp": self._get_timestamp()
                })
                return state

            # Validate file size
            if not self.file_processor.validate_file_size(image_file_path, 
                self.agent_config.max_image_size // (1024*1024)):
                error_msg = f"Image file too large: {image_file_path}"
                state["errors"].append(error_msg)
                state["messages"].append({
                    "role": "error",
                    "content": error_msg,
                    "timestamp": self._get_timestamp()
                })
                return state

            # Process the image file
            image_base64, image_metadata = self.file_processor.process_image(image_file_path)

            state["image_data"] = {
                "base64": image_base64,
                "metadata": image_metadata
            }

            # Analyze the image using Azure OpenAI
            context = state.get("additional_context", "")
            image_analysis = await self.openai_client.analyze_medical_image(
                image_base64, 
                image_metadata, 
                context
            )

            state["image_analysis"] = image_analysis

            success_msg = f"Successfully processed image: {Path(image_file_path).name}"
            state["messages"].append({
                "role": "system",
                "content": success_msg,
                "timestamp": self._get_timestamp()
            })

            state["completed_nodes"].append("image_processing_node")
            logger.info(f"Completed image processing for: {image_file_path}")

        except Exception as e:
            error_msg = f"Error in image processing: {str(e)}"
            state["errors"].append(error_msg)
            state["messages"].append({
                "role": "error",
                "content": error_msg,
                "timestamp": self._get_timestamp()
            })
            logger.error(error_msg)

        return state

    async def document_processing_node(self, state: AgentState) -> AgentState:
        """
        Second node: Process clinical documents (TXT, DOCX, PDF)
        """
        logger.info("Starting document processing node")

        state["current_node"] = "document_processing_node"
        state["messages"].append({
            "role": "system",
            "content": "Starting document processing...",
            "timestamp": self._get_timestamp()
        })

        try:
            document_file_path = state.get("document_file_path")

            if not document_file_path:
                error_msg = "No document file path provided"
                state["errors"].append(error_msg)
                state["messages"].append({
                    "role": "error",
                    "content": error_msg,
                    "timestamp": self._get_timestamp()
                })
                return state

            # Validate file exists
            if not Path(document_file_path).exists():
                error_msg = f"Document file not found: {document_file_path}"
                state["errors"].append(error_msg)
                state["messages"].append({
                    "role": "error",
                    "content": error_msg,
                    "timestamp": self._get_timestamp()
                })
                return state

            # Process the document file
            document_text, document_metadata = self.file_processor.process_document(document_file_path)

            state["document_data"] = {
                "text": document_text,
                "metadata": document_metadata
            }

            # Determine analysis type based on content
            analysis_type = self._determine_analysis_type(document_text, document_metadata)

            # Analyze the document using Azure OpenAI
            text_analysis = await self.openai_client.analyze_clinical_text(
                document_text,
                document_metadata,
                analysis_type
            )

            state["text_analysis"] = text_analysis

            success_msg = f"Successfully processed document: {Path(document_file_path).name}"
            state["messages"].append({
                "role": "system", 
                "content": success_msg,
                "timestamp": self._get_timestamp()
            })

            state["completed_nodes"].append("document_processing_node")
            logger.info(f"Completed document processing for: {document_file_path}")

        except Exception as e:
            error_msg = f"Error in document processing: {str(e)}"
            state["errors"].append(error_msg)
            state["messages"].append({
                "role": "error",
                "content": error_msg,
                "timestamp": self._get_timestamp()
            })
            logger.error(error_msg)

        return state

    async def consolidation_node(self, state: AgentState) -> AgentState:
        """
        Third node: Consolidate findings and generate structured report
        """
        logger.info("Starting consolidation node")

        state["current_node"] = "consolidation_node"
        state["messages"].append({
            "role": "system",
            "content": "Starting consolidation of findings...",
            "timestamp": self._get_timestamp()
        })

        try:
            image_analysis = state.get("image_analysis")
            text_analysis = state.get("text_analysis")

            # Check if both analyses are available
            if not image_analysis or not text_analysis:
                error_msg = "Both image and text analysis required for consolidation"
                state["errors"].append(error_msg)
                state["messages"].append({
                    "role": "error",
                    "content": error_msg,
                    "timestamp": self._get_timestamp()
                })
                return state

            # Check if analyses were successful
            if image_analysis.get("status") != "success":
                error_msg = f"Image analysis failed: {image_analysis.get('error', 'Unknown error')}"
                state["errors"].append(error_msg)
                state["messages"].append({
                    "role": "error",
                    "content": error_msg,
                    "timestamp": self._get_timestamp()
                })
                return state

            if text_analysis.get("status") != "success":
                error_msg = f"Text analysis failed: {text_analysis.get('error', 'Unknown error')}"
                state["errors"].append(error_msg)
                state["messages"].append({
                    "role": "error",
                    "content": error_msg,
                    "timestamp": self._get_timestamp()
                })
                return state

            # Consolidate findings
            additional_context = state.get("additional_context")
            consolidated_report = await self.openai_client.consolidate_findings(
                image_analysis,
                text_analysis,
                additional_context
            )

            state["consolidated_report"] = consolidated_report

            success_msg = "Successfully consolidated findings into structured report"
            state["messages"].append({
                "role": "system",
                "content": success_msg,
                "timestamp": self._get_timestamp()
            })

            state["completed_nodes"].append("consolidation_node")
            logger.info("Completed consolidation of findings")

        except Exception as e:
            error_msg = f"Error in consolidation: {str(e)}"
            state["errors"].append(error_msg)
            state["messages"].append({
                "role": "error",
                "content": error_msg,
                "timestamp": self._get_timestamp()
            })
            logger.error(error_msg)

        return state

    def _determine_analysis_type(self, text: str, metadata: Dict[str, Any]) -> str:
        """Determine the type of clinical text for appropriate analysis"""
        text_lower = text.lower()
        
        # Look for radiology report indicators
        radiology_keywords = [
            'findings:', 'impression:', 'technique:', 'comparison:', 
            'contrast:', 'ct scan', 'mri', 'x-ray', 'ultrasound',
            'radiologic', 'imaging', 'scan shows', 'visualized'
        ]
        
        if any(keyword in text_lower for keyword in radiology_keywords):
            return "radiology_report"
        
        # Look for EHR indicators
        ehr_keywords = [
            'chief complaint:', 'history of present illness:', 
            'past medical history:', 'medications:', 'allergies:',
            'vital signs:', 'physical exam:', 'assessment and plan:'
        ]
        
        if any(keyword in text_lower for keyword in ehr_keywords):
            return "ehr_data"
        
        # Default to general clinical text
        return "clinical_text"
    
    def _get_timestamp(self) -> str:
        """Get current timestamp"""
        from datetime import datetime
        return datetime.now().isoformat()
    
    async def run(self, 
        image_file_path: str,
        document_file_path: str,
        additional_context: Optional[str] = None) -> Dict[str, Any]:
        """
        Run the complete medical AI analysis workflow
        
        Args:
            image_file_path: Path to the medical image file
            document_file_path: Path to the clinical document
            additional_context: Optional additional context
        
        Returns:
            Complete analysis results
        """
        
        # Initialize state
        initial_state = AgentState(
            image_file_path=image_file_path,
            document_file_path=document_file_path,
            additional_context=additional_context,
            image_data=None,
            document_data=None,
            image_analysis=None,
            text_analysis=None,
            consolidated_report=None,
            messages=[],
            errors=[],
            current_node="",
            completed_nodes=[]
        )
        
        logger.info(f"Starting medical AI analysis workflow")
        logger.info(f"Image file: {image_file_path}")
        logger.info(f"Document file: {document_file_path}")
        
        try:
            # Run the graph
            final_state = await self.graph.ainvoke(initial_state)
            
            # Prepare the response
            response = {
                "status": "completed" if not final_state["errors"] else "completed_with_errors",
                "completed_nodes": final_state["completed_nodes"],
                "errors": final_state["errors"],
                "messages": final_state["messages"],
                "results": {
                    "image_analysis": final_state.get("image_analysis"),
                    "text_analysis": final_state.get("text_analysis"),
                    "consolidated_report": final_state.get("consolidated_report")
                },
                "metadata": {
                    "image_metadata": final_state.get("image_data", {}).get("metadata"),
                    "document_metadata": final_state.get("document_data", {}).get("metadata")
                }
            }
            
            logger.info(f"Workflow completed. Status: {response['status']}")
            return response
        
        except Exception as e:
            error_msg = f"Workflow execution failed: {str(e)}"
            logger.error(error_msg)
            
            return {
                "status": "failed",
                "error": error_msg,
                "completed_nodes": initial_state["completed_nodes"],
                "errors": initial_state["errors"] + [error_msg],
                "messages": initial_state["messages"]
            }


# Utility function to create and run the agent
async def run_medical_analysis(image_file_path: str,
    document_file_path: str,
    additional_context: Optional[str] = None) -> Dict[str, Any]:
    """
    Convenience function to run medical analysis
    
    Args:
        image_file_path: Path to medical image
        document_file_path: Path to clinical document 
        additional_context: Optional additional context
    
    Returns:
        Analysis results
    """
    agent = MedicalAIAgent()
    return await agent.run(image_file_path, document_file_path, additional_context)

