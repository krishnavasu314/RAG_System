import os
import json
from typing import List, Dict, Optional, Tuple
import chromadb
from chromadb.config import Settings
import numpy as np
from datetime import datetime

from config.settings import Config, LanguageConfig
from core.embedding_manager import CrossLingualEmbeddingManager
from core.translation_service import CulturalTranslationService
from utils.language_detector import LanguageDetector
from utils.chunking_strategies import LanguageSpecificChunker

class MultiLanguageRAG:
    """Main RAG system for multi-language document processing and retrieval"""
    
    def __init__(self, vector_db_path: str = None):
        """
        Initialize the multi-language RAG system
        
        Args:
            vector_db_path: Path to store vector database
        """
        self.vector_db_path = vector_db_path or Config.CHROMA_PERSIST_DIRECTORY
        self.embedding_manager = CrossLingualEmbeddingManager()
        self.translation_service = CulturalTranslationService()
        self.language_detector = LanguageDetector()
        self.chunker = LanguageSpecificChunker()
        
        # Initialize vector database
        self._initialize_vector_db()
        
        # Statistics
        self.stats = {
            'documents_processed': 0,
            'chunks_created': 0,
            'queries_processed': 0,
            'languages_supported': len(LanguageConfig.get_supported_languages())
        }
    
    def _initialize_vector_db(self):
        """Initialize the vector database"""
        try:
            # Ensure directory exists
            os.makedirs(self.vector_db_path, exist_ok=True)
            
            # Initialize ChromaDB
            self.vector_db = chromadb.PersistentClient(
                path=self.vector_db_path,
                settings=Settings(
                    anonymized_telemetry=False,
                    allow_reset=True
                )
            )
            
            # Create or get collection
            self.collection = self.vector_db.get_or_create_collection(
                name="multilingual_documents",
                metadata={"description": "Multi-language educational documents"}
            )
            
            print(f"Vector database initialized at: {self.vector_db_path}")
            
        except Exception as e:
            print(f"Error initializing vector database: {e}")
            raise
    
    def add_documents(self, documents: List[Dict], chunk_size: int = None, 
                     chunk_overlap: int = None) -> Dict:
        """
        Add documents to the RAG system
        
        Args:
            documents: List of document dictionaries with 'text', 'language', 'metadata'
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
            
        Returns:
            Processing statistics
        """
        if not documents:
            return {'status': 'no_documents', 'processed': 0}
        
        processed_docs = 0
        total_chunks = 0
        
        for doc in documents:
            try:
                # Detect language if not provided
                if 'language' not in doc or not doc['language']:
                    detected_lang, confidence = self.language_detector.detect_language(doc['text'])
                    doc['language'] = detected_lang
                    doc['language_confidence'] = confidence
                
                # Chunk the document
                chunks = self.chunker.chunk_text(
                    doc['text'], 
                    doc['language'], 
                    chunk_size, 
                    chunk_overlap
                )
                
                if not chunks:
                    continue
                
                # Add metadata to chunks
                chunks = self.chunker.add_chunk_metadata(chunks)
                
                # Merge small chunks
                chunks = self.chunker.merge_small_chunks(chunks, min_size=50)
                
                # Create embeddings for chunks
                chunk_texts = [chunk['text'] for chunk in chunks]
                embeddings = self.embedding_manager.encode_texts(
                    chunk_texts, 
                    doc['language']
                )
                
                # Validate embeddings
                embedding_quality = self.embedding_manager.validate_embedding_quality(embeddings)
                if not embedding_quality['valid']:
                    print(f"Warning: Poor embedding quality for document: {embedding_quality['reason']}")
                
                # Prepare documents for vector database
                doc_ids = []
                doc_texts = []
                doc_metadatas = []
                
                for i, chunk in enumerate(chunks):
                    doc_id = f"doc_{processed_docs}_chunk_{i}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                    
                    # Combine document metadata with chunk metadata
                    chunk_metadata = {
                        'document_id': doc.get('id', f'doc_{processed_docs}'),
                        'language': doc['language'],
                        'language_confidence': doc.get('language_confidence', 1.0),
                        'chunk_index': i,
                        'total_chunks': len(chunks),
                        'chunk_type': chunk.get('chunk_type', 'unknown'),
                        'quality_score': chunk.get('quality_score', 0.0),
                        'word_count': chunk.get('word_count', 0),
                        'char_count': chunk.get('char_count', 0),
                        'created_at': chunk.get('created_at', datetime.now().isoformat())
                    }
                    
                    # Add original document metadata
                    if 'metadata' in doc:
                        chunk_metadata.update(doc['metadata'])
                    
                    doc_ids.append(doc_id)
                    doc_texts.append(chunk['text'])
                    doc_metadatas.append(chunk_metadata)
                
                # Add to vector database
                self.collection.add(
                    documents=doc_texts,
                    embeddings=embeddings.tolist(),
                    metadatas=doc_metadatas,
                    ids=doc_ids
                )
                
                processed_docs += 1
                total_chunks += len(chunks)
                
                print(f"Processed document {processed_docs}: {len(chunks)} chunks, language: {doc['language']}")
                
            except Exception as e:
                print(f"Error processing document: {e}")
                continue
        
        # Update statistics
        self.stats['documents_processed'] += processed_docs
        self.stats['chunks_created'] += total_chunks
        
        return {
            'status': 'success',
            'documents_processed': processed_docs,
            'total_chunks': total_chunks,
            'embedding_quality': embedding_quality if 'embedding_quality' in locals() else None
        }
    
    def query(self, query_text: str, target_language: str = 'en', 
              top_k: int = 5, similarity_threshold: float = 0.5,
              include_metadata: bool = True) -> Dict:
        """
        Query the RAG system
        
        Args:
            query_text: Query text
            target_language: Language for response
            top_k: Number of top results
            similarity_threshold: Minimum similarity score
            include_metadata: Whether to include metadata in response
            
        Returns:
            Query results with retrieved documents and generated response
        """
        try:
            # Detect query language
            query_lang, confidence = self.language_detector.detect_language(query_text)
            
            # Create query embedding
            query_embedding = self.embedding_manager.encode_single_text(query_text, query_lang)
            
            # Search in vector database
            search_results = self.collection.query(
                query_embeddings=query_embedding.tolist(),
                n_results=top_k,
                include=['documents', 'metadatas', 'distances']
            )
            
            # Process results
            retrieved_docs = []
            for i in range(len(search_results['documents'][0])):
                doc_text = search_results['documents'][0][i]
                metadata = search_results['metadatas'][0][i]
                distance = search_results['distances'][0][i]
                
                # Convert distance to similarity score
                similarity = 1 / (1 + distance)
                
                if similarity >= similarity_threshold:
                    doc_result = {
                        'text': doc_text,
                        'similarity': similarity,
                        'language': metadata.get('language', 'unknown')
                    }
                    
                    if include_metadata:
                        doc_result['metadata'] = metadata
                    
                    retrieved_docs.append(doc_result)
            
            # Generate response
            response = self._generate_response(query_text, retrieved_docs, target_language, query_lang)
            
            # Update statistics
            self.stats['queries_processed'] += 1
            
            return {
                'query': query_text,
                'query_language': query_lang,
                'target_language': target_language,
                'retrieved_documents': retrieved_docs,
                'response': response,
                'total_results': len(retrieved_docs),
                'query_confidence': confidence
            }
            
        except Exception as e:
            print(f"Error processing query: {e}")
            return {
                'query': query_text,
                'error': str(e),
                'retrieved_documents': [],
                'response': f"Error processing query: {str(e)}"
            }
    
    def _generate_response(self, query: str, retrieved_docs: List[Dict], 
                          target_language: str, query_language: str) -> str:
        """Generate response based on retrieved documents"""
        if not retrieved_docs:
            return f"No relevant documents found for your query: '{query}'"
        
        # Prepare context from retrieved documents
        context_parts = []
        for doc in retrieved_docs:
            doc_text = doc['text']
            doc_lang = doc['language']
            
            # Translate document to target language if needed
            if doc_lang != target_language:
                translation = self.translation_service.translate_text(
                    doc_text, target_language, doc_lang
                )
                if 'translated_text' in translation:
                    doc_text = translation['translated_text']
            
            context_parts.append(doc_text)
        
        # Combine context
        context = "\n\n".join(context_parts)
        
        # Generate response using simple template-based approach
        # In a production system, you'd use a more sophisticated LLM here
        response_templates = {
            'en': "Based on the retrieved documents, here's what I found:\n\n{context}\n\nThis information addresses your question: '{query}'",
            'es': "Basándome en los documentos recuperados, esto es lo que encontré:\n\n{context}\n\nEsta información responde a tu pregunta: '{query}'",
            'fr': "Basé sur les documents récupérés, voici ce que j'ai trouvé:\n\n{context}\n\nCette information répond à votre question: '{query}'",
            'de': "Basierend auf den abgerufenen Dokumenten habe ich Folgendes gefunden:\n\n{context}\n\nDiese Informationen beantworten Ihre Frage: '{query}'",
            'zh': "根据检索到的文档，我找到了以下信息：\n\n{context}\n\n这些信息回答了您的问题：'{query}'"
        }
        
        template = response_templates.get(target_language, response_templates['en'])
        
        # Translate query if needed
        if query_language != target_language:
            query_translation = self.translation_service.translate_text(
                query, target_language, query_language
            )
            if 'translated_text' in query_translation:
                query = query_translation['translated_text']
        
        response = template.format(context=context, query=query)
        
        return response
    
    def get_statistics(self) -> Dict:
        """Get system statistics"""
        # Get collection statistics
        collection_count = self.collection.count()
        
        stats = self.stats.copy()
        stats.update({
            'total_documents_in_db': collection_count,
            'embedding_model': self.embedding_manager.get_model_info(),
            'supported_languages': LanguageConfig.get_supported_languages(),
            'vector_db_path': self.vector_db_path
        })
        
        return stats
    
    def delete_documents(self, document_ids: List[str]) -> Dict:
        """Delete documents from the system"""
        try:
            # Get all documents with matching document_ids
            results = self.collection.get(
                where={"document_id": {"$in": document_ids}}
            )
            
            if results['ids']:
                self.collection.delete(ids=results['ids'])
                deleted_count = len(results['ids'])
                print(f"Deleted {deleted_count} chunks for documents: {document_ids}")
                return {'status': 'success', 'deleted_chunks': deleted_count}
            else:
                return {'status': 'not_found', 'deleted_chunks': 0}
                
        except Exception as e:
            print(f"Error deleting documents: {e}")
            return {'status': 'error', 'error': str(e)}
    
    def search_by_language(self, query: str, language: str, top_k: int = 5) -> Dict:
        """Search for documents in a specific language"""
        try:
            query_embedding = self.embedding_manager.encode_single_text(query, language)
            
            results = self.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=top_k,
                where={"language": language},
                include=['documents', 'metadatas', 'distances']
            )
            
            return {
                'query': query,
                'language': language,
                'results': results
            }
            
        except Exception as e:
            print(f"Error in language-specific search: {e}")
            return {'error': str(e)}
    
    def export_database_info(self, filepath: str) -> bool:
        """Export database information to JSON file"""
        try:
            # Get all documents
            all_docs = self.collection.get(include=['documents', 'metadatas'])
            
            # Prepare export data
            export_data = {
                'export_timestamp': datetime.now().isoformat(),
                'total_documents': len(all_docs['ids']),
                'statistics': self.get_statistics(),
                'documents': []
            }
            
            for i in range(len(all_docs['ids'])):
                doc_info = {
                    'id': all_docs['ids'][i],
                    'metadata': all_docs['metadatas'][i],
                    'text_preview': all_docs['documents'][i][:200] + "..." if len(all_docs['documents'][i]) > 200 else all_docs['documents'][i]
                }
                export_data['documents'].append(doc_info)
            
            # Save to file
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, indent=2, ensure_ascii=False)
            
            print(f"Database information exported to: {filepath}")
            return True
            
        except Exception as e:
            print(f"Error exporting database info: {e}")
            return False
