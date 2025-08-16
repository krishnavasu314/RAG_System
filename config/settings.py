import os
from typing import Dict, List, Optional
from dotenv import load_dotenv

load_dotenv()

class Config:
    # API Keys
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    HUGGINGFACE_API_KEY = os.getenv("HUGGINGFACE_API_KEY")
    
    # Vector Database
    VECTOR_DB_TYPE = os.getenv("VECTOR_DB_TYPE", "chroma")
    CHROMA_PERSIST_DIRECTORY = os.getenv("CHROMA_PERSIST_DIRECTORY", "./data/embeddings")
    
    # Pinecone
    PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
    PINECONE_ENVIRONMENT = os.getenv("PINECONE_ENVIRONMENT")
    PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "multilingual-rag")
    
    # Weaviate
    WEAVIATE_URL = os.getenv("WEAVIATE_URL")
    WEAVIATE_API_KEY = os.getenv("WEAVIATE_API_KEY")
    
    # Application
    APP_TITLE = os.getenv("APP_TITLE", "Multi-Language RAG System")
    APP_DESCRIPTION = os.getenv("APP_DESCRIPTION", "Educational content retrieval across multiple languages")
    DEBUG_MODE = os.getenv("DEBUG_MODE", "False").lower() == "true"
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    
    # Models
    DEFAULT_EMBEDDING_MODEL = os.getenv("DEFAULT_EMBEDDING_MODEL", 
                                       "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    FALLBACK_EMBEDDING_MODEL = os.getenv("FALLBACK_EMBEDDING_MODEL", "sentence-transformers/LaBSE")
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
    
    # Translation
    TRANSLATION_SERVICE = os.getenv("TRANSLATION_SERVICE", "googletrans")
    ENABLE_CULTURAL_CONTEXT = os.getenv("ENABLE_CULTURAL_CONTEXT", "True").lower() == "true"
    PRESERVE_CULTURAL_REFERENCES = os.getenv("PRESERVE_CULTURAL_REFERENCES", "True").lower() == "true"
    
    # Evaluation
    ENABLE_RAGAS_EVALUATION = os.getenv("ENABLE_RAGAS_EVALUATION", "True").lower() == "true"
    EVALUATION_DATASET_SIZE = int(os.getenv("EVALUATION_DATASET_SIZE", "100"))

class LanguageConfig:
    """Language-specific configurations and mappings"""
    
    SUPPORTED_LANGUAGES = {
        "en": {"name": "English", "script": "latin", "chunk_size": 1000},
        "es": {"name": "Spanish", "script": "latin", "chunk_size": 1000},
        "fr": {"name": "French", "script": "latin", "chunk_size": 1000},
        "de": {"name": "German", "script": "latin", "chunk_size": 1000},
        "zh": {"name": "Chinese", "script": "cjk", "chunk_size": 800},
        "ja": {"name": "Japanese", "script": "cjk", "chunk_size": 800},
        "ko": {"name": "Korean", "script": "cjk", "chunk_size": 800},
        "ar": {"name": "Arabic", "script": "arabic", "chunk_size": 900},
        "ru": {"name": "Russian", "script": "cyrillic", "chunk_size": 1000},
        "hi": {"name": "Hindi", "script": "devanagari", "chunk_size": 900},
        "pt": {"name": "Portuguese", "script": "latin", "chunk_size": 1000},
        "it": {"name": "Italian", "script": "latin", "chunk_size": 1000}
    }
    
    CULTURAL_CONTEXT_MAPPINGS = {
        "en": {
            "education_terms": ["university", "college", "school", "academic", "research"],
            "cultural_references": ["American education system", "Western academic traditions"]
        },
        "es": {
            "education_terms": ["universidad", "colegio", "escuela", "académico", "investigación"],
            "cultural_references": ["Sistema educativo español", "Tradiciones académicas latinas"]
        },
        "fr": {
            "education_terms": ["université", "collège", "école", "académique", "recherche"],
            "cultural_references": ["Système éducatif français", "Traditions académiques européennes"]
        },
        "zh": {
            "education_terms": ["大学", "学院", "学校", "学术", "研究"],
            "cultural_references": ["中国教育体系", "东方学术传统"]
        }
    }
    
    @classmethod
    def get_language_info(cls, lang_code: str) -> Optional[Dict]:
        """Get language configuration information"""
        return cls.SUPPORTED_LANGUAGES.get(lang_code.lower())
    
    @classmethod
    def get_cultural_context(cls, lang_code: str) -> Optional[Dict]:
        """Get cultural context for a language"""
        return cls.CULTURAL_CONTEXT_MAPPINGS.get(lang_code.lower())
    
    @classmethod
    def get_supported_languages(cls) -> List[str]:
        """Get list of supported language codes"""
        return list(cls.SUPPORTED_LANGUAGES.keys())
    
    @classmethod
    def get_language_name(cls, lang_code: str) -> str:
        """Get language name from code"""
        info = cls.get_language_info(lang_code)
        return info["name"] if info else lang_code



