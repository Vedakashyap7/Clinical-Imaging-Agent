import os
from dataclasses import dataclass
from typing import Optional
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI
# Load environment variables from .env file
load_dotenv()

@dataclass
class AzureOpenAIConfig:
    """Configuration for Azure OpenAI"""
    endpoint: str
    api_key: str
    deployment_name: str
    api_version: str 

    @classmethod
    def from_env(cls) -> "AzureOpenAIConfig":
        """Load configuration from environment variables"""
        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        api_key = os.getenv("AZURE_OPENAI_API_KEY") 
        deployment_name = os.getenv("AZURE_OPENAI_DEPLOYMENT")
        api_version = os.getenv("AZURE_OPENAI_API_VERSION")

        if not endpoint:
            raise ValueError("AZURE_OPENAI_ENDPOINT environment variable is required")
        if not api_key:
            raise ValueError("AZURE_OPENAI_API_KEY environment variable is required")

        return cls(
            endpoint=endpoint,
            api_key=api_key,
            deployment_name=deployment_name,
            api_version=api_version
        )

@dataclass
class AgentConfig:
    """Configuration for the Medical AI Agent"""
    max_image_size: int = 20 * 1024 * 1024 # 20MB
    supported_image_formats: list = None
    supported_document_formats: list = None

    def __post_init__(self):
        if self.supported_image_formats is None:
            self.supported_image_formats = ['.dcm', '.jpg', '.jpeg', '.png', '.pdf']
        if self.supported_document_formats is None:
            self.supported_document_formats = ['.txt', '.docx', '.pdf']

