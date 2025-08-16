import os
import PyPDF2
from docx import Document
import pandas as pd
from typing import Dict, List, Optional, Tuple
import re

class MultiLanguageFileHandler:
    """Handles different file formats for multi-language document processing"""
    
    def __init__(self):
        self.supported_formats = {
            '.pdf': self._extract_pdf_text,
            '.docx': self._extract_docx_text,
            '.doc': self._extract_docx_text,  # Will try to convert
            '.txt': self._extract_txt_text,
            '.csv': self._extract_csv_text,
            '.xlsx': self._extract_excel_text,
            '.xls': self._extract_excel_text
        }
    
    def process_file(self, file_path: str, language: str = None) -> Dict:
        """
        Process a file and extract text content
        
        Args:
            file_path: Path to the file
            language: Expected language of the document
            
        Returns:
            Dictionary with extracted text and metadata
        """
        if not os.path.exists(file_path):
            return {'error': f'File not found: {file_path}'}
        
        file_extension = os.path.splitext(file_path)[1].lower()
        
        if file_extension not in self.supported_formats:
            return {'error': f'Unsupported file format: {file_extension}'}
        
        try:
            # Extract text using appropriate handler
            extractor = self.supported_formats[file_extension]
            text_content = extractor(file_path)
            
            if not text_content or not text_content.strip():
                return {'error': f'No text content extracted from: {file_path}'}
            
            # Get file metadata
            file_metadata = self._get_file_metadata(file_path)
            
            return {
                'text': text_content,
                'language': language,
                'file_path': file_path,
                'file_name': os.path.basename(file_path),
                'file_extension': file_extension,
                'file_size': file_metadata['size'],
                'created_date': file_metadata['created'],
                'modified_date': file_metadata['modified'],
                'metadata': file_metadata
            }
            
        except Exception as e:
            return {'error': f'Error processing file {file_path}: {str(e)}'}
    
    def _extract_pdf_text(self, file_path: str) -> str:
        """Extract text from PDF file"""
        text_content = ""
        
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                for page_num, page in enumerate(pdf_reader.pages):
                    page_text = page.extract_text()
                    if page_text:
                        text_content += f"\n--- Page {page_num + 1} ---\n"
                        text_content += page_text
                        text_content += "\n"
                
                return text_content.strip()
                
        except Exception as e:
            print(f"Error extracting PDF text: {e}")
            return ""
    
    def _extract_docx_text(self, file_path: str) -> str:
        """Extract text from DOCX file"""
        try:
            doc = Document(file_path)
            text_content = ""
            
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    text_content += paragraph.text + "\n"
            
            # Extract text from tables
            for table in doc.tables:
                for row in table.rows:
                    row_text = " | ".join([cell.text for cell in row.cells if cell.text.strip()])
                    if row_text:
                        text_content += row_text + "\n"
            
            return text_content.strip()
            
        except Exception as e:
            print(f"Error extracting DOCX text: {e}")
            return ""
    
    def _extract_txt_text(self, file_path: str) -> str:
        """Extract text from TXT file"""
        try:
            # Try different encodings
            encodings = ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252', 'iso-8859-1']
            
            for encoding in encodings:
                try:
                    with open(file_path, 'r', encoding=encoding) as file:
                        content = file.read()
                        return content.strip()
                except UnicodeDecodeError:
                    continue
            
            # If all encodings fail, try with error handling
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as file:
                return file.read().strip()
                
        except Exception as e:
            print(f"Error extracting TXT text: {e}")
            return ""
    
    def _extract_csv_text(self, file_path: str) -> str:
        """Extract text from CSV file"""
        try:
            # Try to read CSV with different encodings
            encodings = ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252']
            
            for encoding in encodings:
                try:
                    df = pd.read_csv(file_path, encoding=encoding)
                    break
                except UnicodeDecodeError:
                    continue
            else:
                # If all encodings fail, use error handling
                df = pd.read_csv(file_path, encoding='utf-8', errors='ignore')
            
            # Convert DataFrame to text
            text_content = ""
            
            # Add column headers
            text_content += "Columns: " + ", ".join(df.columns.tolist()) + "\n\n"
            
            # Add data (limit to first 1000 rows to avoid very large files)
            for index, row in df.head(1000).iterrows():
                row_text = " | ".join([str(val) for val in row.values if pd.notna(val)])
                if row_text:
                    text_content += f"Row {index + 1}: {row_text}\n"
            
            if len(df) > 1000:
                text_content += f"\n... and {len(df) - 1000} more rows\n"
            
            return text_content.strip()
            
        except Exception as e:
            print(f"Error extracting CSV text: {e}")
            return ""
    
    def _extract_excel_text(self, file_path: str) -> str:
        """Extract text from Excel file"""
        try:
            # Read all sheets
            excel_file = pd.ExcelFile(file_path)
            text_content = ""
            
            for sheet_name in excel_file.sheet_names:
                df = pd.read_excel(file_path, sheet_name=sheet_name)
                
                text_content += f"\n--- Sheet: {sheet_name} ---\n"
                
                # Add column headers
                text_content += "Columns: " + ", ".join(df.columns.tolist()) + "\n\n"
                
                # Add data (limit to first 500 rows per sheet)
                for index, row in df.head(500).iterrows():
                    row_text = " | ".join([str(val) for val in row.values if pd.notna(val)])
                    if row_text:
                        text_content += f"Row {index + 1}: {row_text}\n"
                
                if len(df) > 500:
                    text_content += f"\n... and {len(df) - 500} more rows\n"
                
                text_content += "\n"
            
            return text_content.strip()
            
        except Exception as e:
            print(f"Error extracting Excel text: {e}")
            return ""
    
    def _get_file_metadata(self, file_path: str) -> Dict:
        """Get file metadata"""
        try:
            stat = os.stat(file_path)
            return {
                'size': stat.st_size,
                'created': stat.st_ctime,
                'modified': stat.st_mtime,
                'accessed': stat.st_atime
            }
        except Exception as e:
            print(f"Error getting file metadata: {e}")
            return {
                'size': 0,
                'created': 0,
                'modified': 0,
                'accessed': 0
            }
    
    def process_directory(self, directory_path: str, 
                         file_extensions: List[str] = None) -> List[Dict]:
        """
        Process all supported files in a directory
        
        Args:
            directory_path: Path to directory
            file_extensions: List of file extensions to process (None for all supported)
            
        Returns:
            List of processed file results
        """
        if not os.path.exists(directory_path):
            return [{'error': f'Directory not found: {directory_path}'}]
        
        results = []
        
        for root, dirs, files in os.walk(directory_path):
            for file in files:
                file_path = os.path.join(root, file)
                file_extension = os.path.splitext(file)[1].lower()
                
                # Check if file extension is supported
                if file_extensions and file_extension not in file_extensions:
                    continue
                
                if file_extension in self.supported_formats:
                    result = self.process_file(file_path)
                    results.append(result)
        
        return results
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize extracted text"""
        if not text:
            return ""
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove excessive newlines
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        
        # Remove special characters that might cause issues
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', '', text)
        
        # Normalize quotes and dashes
        text = text.replace('"', '"').replace('"', '"')
        text = text.replace(''', "'").replace(''', "'")
        text = text.replace('–', '-').replace('—', '-')
        
        return text.strip()
    
    def detect_document_language(self, text: str) -> str:
        """Simple language detection based on character patterns"""
        # This is a basic implementation - in practice, you'd use a proper language detection library
        
        # Count different character types
        latin_chars = len(re.findall(r'[a-zA-Z]', text))
        cyrillic_chars = len(re.findall(r'[а-яА-ЯёЁ]', text))
        cjk_chars = len(re.findall(r'[\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff]', text))
        arabic_chars = len(re.findall(r'[\u0600-\u06ff\u0750-\u077f]', text))
        
        total_chars = len(text)
        
        if total_chars == 0:
            return 'en'  # Default
        
        # Calculate ratios
        latin_ratio = latin_chars / total_chars
        cyrillic_ratio = cyrillic_chars / total_chars
        cjk_ratio = cjk_chars / total_chars
        arabic_ratio = arabic_chars / total_chars
        
        # Determine language based on highest ratio
        if cjk_ratio > 0.3:
            return 'zh'  # Chinese (simplified)
        elif arabic_ratio > 0.3:
            return 'ar'  # Arabic
        elif cyrillic_ratio > 0.3:
            return 'ru'  # Russian
        elif latin_ratio > 0.5:
            return 'en'  # English (default for Latin scripts)
        else:
            return 'en'  # Default fallback
    
    def get_supported_formats(self) -> List[str]:
        """Get list of supported file formats"""
        return list(self.supported_formats.keys())
    
    def validate_file(self, file_path: str) -> Dict:
        """Validate if a file can be processed"""
        if not os.path.exists(file_path):
            return {'valid': False, 'error': 'File does not exist'}
        
        file_extension = os.path.splitext(file_path)[1].lower()
        
        if file_extension not in self.supported_formats:
            return {
                'valid': False, 
                'error': f'Unsupported format: {file_extension}',
                'supported_formats': self.get_supported_formats()
            }
        
        # Check file size (limit to 100MB)
        file_size = os.path.getsize(file_path)
        if file_size > 100 * 1024 * 1024:  # 100MB
            return {
                'valid': False,
                'error': f'File too large: {file_size / (1024*1024):.1f}MB (max 100MB)'
            }
        
        return {'valid': True, 'file_size': file_size}



