import base64
import io
import os
from typing import Union, Tuple, Optional, Dict, Any
from pathlib import Path

import pydicom
from PIL import Image
import cv2
import numpy as np
from docx import Document
import PyPDF2
import fitz # PyMuPDF for better PDF handling


class FileProcessor:
    """Utility class for processing different file formats"""
    
    @staticmethod
    def process_image(file_path: Union[str, Path]) -> Tuple[str, Dict[str, Any]]:
        """
        Process image files (DICOM, JPG, PNG, PDF) and return base64 encoded image with metadata
        
        Args:
            file_path: Path to the image file
        
        Returns:
            Tuple of (base64_encoded_image, metadata_dict)
        """
        file_path = Path(file_path)
        file_extension = file_path.suffix.lower()
        metadata = {"file_type": file_extension, "file_name": file_path.name}
        
        try:
            if file_extension == '.dcm':
                return FileProcessor._process_dicom(file_path, metadata)
            elif file_extension in ['.jpg', '.jpeg', '.png']:
                return FileProcessor._process_standard_image(file_path, metadata)
            elif file_extension == '.pdf':
                return FileProcessor._process_pdf_as_image(file_path, metadata)
            else:
                raise ValueError(f"Unsupported image format: {file_extension}")
        
        except Exception as e:
            raise RuntimeError(f"Error processing image file {file_path}: {str(e)}")
    
    @staticmethod
    def _process_dicom(file_path: Path, metadata: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        """Process DICOM files"""
        dicom_data = pydicom.dcmread(file_path)
        
        # Extract DICOM metadata
        metadata.update({
            "patient_id": getattr(dicom_data, 'PatientID', 'Unknown'),
            "study_date": getattr(dicom_data, 'StudyDate', 'Unknown'),
            "modality": getattr(dicom_data, 'Modality', 'Unknown'),
            "study_description": getattr(dicom_data, 'StudyDescription', 'Unknown'),
            "body_part": getattr(dicom_data, 'BodyPartExamined', 'Unknown')
        })
        
        # Convert DICOM pixel data to image
        pixel_array = dicom_data.pixel_array
        
        # Normalize pixel values to 0-255
        if pixel_array.dtype != np.uint8:
            pixel_array = ((pixel_array - pixel_array.min()) / 
                           (pixel_array.max() - pixel_array.min()) * 255).astype(np.uint8)
        
        # Convert to PIL Image
        if len(pixel_array.shape) == 2: # Grayscale
            image = Image.fromarray(pixel_array, mode='L')
        else: # RGB
            image = Image.fromarray(pixel_array)
        
        # Convert to base64
        buffered = io.BytesIO()
        image.save(buffered, format="PNG")
        image_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
        
        return image_base64, metadata
    
    @staticmethod
    def _process_standard_image(file_path: Path, metadata: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        """Process standard image formats (JPG, PNG)"""
        with Image.open(file_path) as image:
            # Get image metadata
            metadata.update({
                "dimensions": f"{image.width}x{image.height}",
                "mode": image.mode,
                "format": image.format
            })
            
            # Convert to base64
            buffered = io.BytesIO()
            image.save(buffered, format="PNG")
            image_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
            
            return image_base64, metadata
    
    @staticmethod
    def _process_pdf_as_image(file_path: Path, metadata: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        """Process PDF files and convert first page to image"""
        doc = fitz.open(file_path)
        
        if len(doc) == 0:
            raise ValueError("PDF file contains no pages")
        
        # Get first page as image
        page = doc[0]
        pix = page.get_pixmap()
        img_data = pix.tobytes("png")
        
        # Convert to base64
        image_base64 = base64.b64encode(img_data).decode('utf-8')
        
        metadata.update({
            "total_pages": len(doc),
            "page_processed": 1
        })
        
        doc.close()
        return image_base64, metadata
    
    @staticmethod
    def process_document(file_path: Union[str, Path]) -> Tuple[str, Dict[str, Any]]:
        """
        Process document files (TXT, DOCX, PDF) and extract text content
        
        Args:
            file_path: Path to the document file
        
        Returns:
            Tuple of (extracted_text, metadata_dict)
        """
        file_path = Path(file_path)
        file_extension = file_path.suffix.lower()
        metadata = {"file_type": file_extension, "file_name": file_path.name}
        
        try:
            if file_extension == '.txt':
                return FileProcessor._process_text_file(file_path, metadata)
            elif file_extension == '.docx':
                return FileProcessor._process_docx_file(file_path, metadata)
            elif file_extension == '.pdf':
                return FileProcessor._process_pdf_text(file_path, metadata)
            else:
                raise ValueError(f"Unsupported document format: {file_extension}")
        
        except Exception as e:
            raise RuntimeError(f"Error processing document file {file_path}: {str(e)}")
    
    @staticmethod
    def _process_text_file(file_path: Path, metadata: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        """Process plain text files"""
        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.read()
        
        metadata.update({
            "character_count": len(content),
            "word_count": len(content.split())
        })
        
        return content, metadata
    
    @staticmethod
    def _process_docx_file(file_path: Path, metadata: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        """Process Microsoft Word documents"""
        doc = Document(file_path)
        
        # Extract text from all paragraphs
        content = '\n'.join([paragraph.text for paragraph in doc.paragraphs])
        
        metadata.update({
            "paragraph_count": len(doc.paragraphs),
            "character_count": len(content),
            "word_count": len(content.split())
        })
        
        return content, metadata
    
    @staticmethod
    def _process_pdf_text(file_path: Path, metadata: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        """Process PDF files and extract text content"""
        doc = fitz.open(file_path)
        
        # Extract text from all pages
        content = ""
        for page_num in range(len(doc)):
            page = doc[page_num]
            content += page.get_text() + "\n"
        
        metadata.update({
            "total_pages": len(doc),
            "character_count": len(content),
            "word_count": len(content.split())
        })
        
        doc.close()
        return content, metadata
    
    @staticmethod
    def validate_file_size(file_path: Union[str, Path], max_size_mb: int = 20) -> bool:
        """Validate file size is within limits"""
        file_size = os.path.getsize(file_path)
        max_size_bytes = max_size_mb * 1024

