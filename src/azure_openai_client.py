import json
import base64
from typing import Dict, Any, List, Optional, Tuple
import asyncio
from langchain_openai import AzureChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser

from config.settings import AzureOpenAIConfig


class AzureOpenAIClient:
    """Azure OpenAI client wrapper for medical AI analysis using LangChain"""

    def __init__(self, config: AzureOpenAIConfig):
        self.config = config
        self.client = AzureChatOpenAI(
            deployment_name=config.deployment_name,
            api_key=config.api_key,
            azure_endpoint=config.endpoint,
            api_version=config.api_version,
            temperature=0.3,
            max_tokens=2000
        )
        self.parser = StrOutputParser()

    async def analyze_medical_image(self, 
                                    image_base64: str, 
                                    image_metadata: Dict[str, Any],
                                    context: Optional[str] = None) -> Dict[str, Any]:
        """
        Analyze medical images using Azure OpenAI GPT-4o via LangChain

        Args:
            image_base64: Base64 encoded image
            image_metadata: Metadata about the image
            context: Optional context for analysis

        Returns:
            Dictionary containing analysis results
        """

        # Prepare the system prompt for medical image analysis
        system_prompt = """You are an expert medical AI assistant specializing in medical image analysis. 
        Analyze the provided medical image and provide detailed observations following these guidelines:

        1. Identify the type of medical imaging (X-ray, CT, MRI, ultrasound, etc.)
        2. Describe anatomical structures visible in the image
        3. Identify any abnormalities, pathologies, or concerning findings
        4. Assess image quality and technical factors
        5. Provide differential diagnoses if abnormalities are present
        6. Note any limitations in the analysis

        Provide your analysis in a structured format focusing on:
        - Image Quality
        - Anatomical Structures
        - Abnormal Findings
        - Impressions
        - Recommendations for further evaluation (if applicable)

        Be thorough but concise. If you're uncertain about any findings, clearly state the limitations."""

        # Prepare the user message with image
        user_text = f"Please analyze this medical image. Image metadata: {json.dumps(image_metadata, indent=2)}"
        if context:
            user_text += f"\n\nAdditional context: {context}"

        # Create messages for LangChain
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=[
                {
                    "type": "text",
                    "text": user_text
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{image_base64}"
                    }
                }
            ])
        ]

        try:
            # Use LangChain's async invoke
            response = await self.client.ainvoke(messages)
            analysis = response.content

            return {
                "status": "success",
                "analysis": analysis,
                "metadata": image_metadata,
                "model_used": self.config.deployment_name,
                "tokens_used": None # LangChain doesn't expose token usage directly
            }

        except Exception as e:
            return {
                "status": "error",
                "error": str(e),
                "metadata": image_metadata
            }

    async def analyze_clinical_text(self, 
                                    text_content: str, 
                                    text_metadata: Dict[str, Any],
                                    analysis_type: str = "radiology_report") -> Dict[str, Any]:
        """
        Analyze clinical text documents using Azure OpenAI GPT-4o

        Args:
            text_content: The text content to analyze
            text_metadata: Metadata about the text document
            analysis_type: Type of analysis (radiology_report, ehr_data, etc.)

        Returns:
            Dictionary containing analysis results
        """

        # Prepare system prompt based on analysis type
        if analysis_type == "radiology_report":
            system_prompt = """You are an expert medical AI assistant specializing in radiology report analysis.
            Analyze the provided radiology report and extract key information in a structured format.

            Focus on:
            1. Clinical History and Indication
            2. Examination Type and Technique
            3. Key Findings (normal and abnormal)
            4. Impressions and Diagnoses
            5. Recommendations for follow-up
            6. Critical or urgent findings

            Structure your analysis clearly and highlight any concerning findings."""

        elif analysis_type == "ehr_data":
            system_prompt = """You are an expert medical AI assistant specializing in electronic health record analysis.
            Analyze the provided EHR data and extract relevant clinical information.

            Focus on:
            1. Patient demographics and visit information
            2. Chief complaints and presenting symptoms
            3. Medical history and comorbidities
            4. Current medications and treatments
            5. Vital signs and clinical measurements
            6. Assessment and plan
            7. Any red flags or critical information

            Provide a clear, structured summary of the clinical information."""

        else:
            system_prompt = """You are an expert medical AI assistant. 
            Analyze the provided clinical text document and extract relevant medical information.
            Provide a clear, structured analysis focusing on clinical significance."""

        try:
            # Create messages for LangChain
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=f"Please analyze this clinical text:\n\n{text_content}")
            ]

            # Use LangChain's async invoke
            response = await self.client.ainvoke(messages)
            analysis = response.content

            return {
                "status": "success",
                "analysis": analysis,
                "metadata": text_metadata,
                "analysis_type": analysis_type,
                "model_used": self.config.deployment_name,
                "tokens_used": None # LangChain doesn't expose token usage directly
            }

        except Exception as e:
            return {
                "status": "error",
                "error": str(e),
                "metadata": text_metadata,
                "analysis_type": analysis_type
            }

    async def consolidate_findings(self, 
                                   image_analysis: Dict[str, Any],
                                   text_analysis: Dict[str, Any],
                                   additional_context: Optional[str] = None) -> Dict[str, Any]:
        """
        Consolidate findings from image and text analysis into a structured report

        Args:
            image_analysis: Results from image analysis
            text_analysis: Results from text analysis
            additional_context: Any additional context

        Returns:
            Consolidated analysis report in structured JSON format
        """

        system_prompt = """You are an expert medical AI assistant specializing in multi-modal clinical data analysis.
        You will be provided with results from medical image analysis and clinical text analysis.
        
        Your task is to:
        1. Correlate findings between the image and text data
        2. Identify concordant and discordant findings
        3. Synthesize a comprehensive clinical assessment
        4. Provide structured recommendations
        5. Highlight any critical or urgent findings
        
        Provide your consolidated analysis in the following JSON structure:
        {
            "summary": {
                "patient_context": "Brief patient context if available",
                "examination_type": "Type of examination/study",
                "key_correlation": "How image and text findings relate"
            },
            "findings": {
                "concordant_findings": ["Findings that agree between image and text"],
                "discordant_findings": ["Findings that differ between sources"],
                "additional_image_findings": ["Findings only seen in image"],
                "additional_text_findings": ["Findings only mentioned in text"]
            },
            "clinical_assessment": {
                "primary_diagnoses": ["Most likely diagnoses"],
                "differential_diagnoses": ["Alternative diagnoses to consider"],
                "confidence_level": "High/Medium/Low",
                "critical_findings": ["Any urgent or critical findings"]
            },
            "recommendations": {
                "immediate_actions": ["Actions needed immediately"],
                "follow_up_imaging": ["Recommended follow-up imaging"],
                "clinical_correlation": ["Need for clinical correlation"],
                "specialist_referral": ["Specialist referrals if needed"]
            },
            "limitations": ["Any limitations in the analysis"],
            "next_steps": ["Recommended next steps"]
        }
        
        Be thorough, accurate, and highlight any uncertainties or limitations."""
        
        # Prepare the consolidated input
        user_message = f"""Please consolidate and analyze the following medical data:

IMAGE ANALYSIS RESULTS:
{json.dumps(image_analysis, indent=2)}

CLINICAL TEXT ANALYSIS RESULTS:
{json.dumps(text_analysis, indent=2)}
"""
        
        if additional_context:
            user_message += f"\n\nADDITIONAL CONTEXT:\n{additional_context}"
        
        try:
            # Create messages for LangChain
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_message)
            ]
            
            # Use LangChain's async invoke with higher max_tokens for consolidation
            consolidation_client = AzureChatOpenAI(
                deployment_name=self.config.deployment_name,
                api_key=self.config.api_key,
                azure_endpoint=self.config.endpoint,
                api_version=self.config.api_version,
                temperature=0.2,
                max_tokens=3000
            )
            
            response = await consolidation_client.ainvoke(messages)
            consolidated_analysis = response.content
            
            # Try to parse as JSON, fallback to text if parsing fails
            try:
                consolidated_json = json.loads(consolidated_analysis)
                analysis_format = "json"
            except json.JSONDecodeError:
                consolidated_json = consolidated_analysis
                analysis_format = "text"
            
            return {
                "status": "success",
                "consolidated_analysis": consolidated_json,
                "format": analysis_format,
                "image_metadata": image_analysis.get("metadata", {}),
                "text_metadata": text_analysis.get("metadata", {}),
                "model_used": self.config.deployment_name,
                "tokens_used": None # LangChain doesn't expose token usage directly
            }
            
        except Exception as e:
            return {
                "status": "error",
                "error": str(e),
                "image_metadata": image_analysis.get("metadata", {}),
                "text_metadata": text_analysis.get("metadata", {})
            }