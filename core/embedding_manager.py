import numpy as np
from typing import List, Dict, Optional, Union
from sentence_transformers import SentenceTransformer
import torch
from config.settings import Config, LanguageConfig

class CrossLingualEmbeddingManager:
    """Manages cross-lingual embeddings for multi-language RAG system"""
    
    def __init__(self, model_name: str = None, device: str = None):
        """
        Initialize the embedding manager
        
        Args:
            model_name: Name of the sentence transformer model
            device: Device to run the model on ('cpu', 'cuda', etc.)
        """
        self.model_name = model_name or Config.DEFAULT_EMBEDDING_MODEL
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.embedding_dim = None
        self._load_model()
    
    def _load_model(self):
        """Load the sentence transformer model"""
        try:
            print(f"Loading embedding model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name, device=self.device)
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            print(f"Model loaded successfully. Embedding dimension: {self.embedding_dim}")
        except Exception as e:
            print(f"Failed to load {self.model_name}: {e}")
            print(f"Falling back to: {Config.FALLBACK_EMBEDDING_MODEL}")
            self.model_name = Config.FALLBACK_EMBEDDING_MODEL
            self.model = SentenceTransformer(self.model_name, device=self.device)
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
    
    def encode_texts(self, texts: List[str], language_code: str = None, 
                    batch_size: int = 32) -> np.ndarray:
        """
        Encode texts to embeddings
        
        Args:
            texts: List of texts to encode
            language_code: Language code for context
            batch_size: Batch size for processing
            
        Returns:
            numpy array of embeddings
        """
        if not texts:
            return np.array([])
        
        try:
            # Add language context if provided
            if language_code and Config.ENABLE_CULTURAL_CONTEXT:
                texts = self._add_language_context(texts, language_code)
            
            # Encode in batches
            embeddings = []
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                batch_embeddings = self.model.encode(batch, convert_to_numpy=True)
                embeddings.append(batch_embeddings)
            
            return np.vstack(embeddings)
        
        except Exception as e:
            print(f"Error encoding texts: {e}")
            # Return zero embeddings as fallback
            return np.zeros((len(texts), self.embedding_dim))
    
    def encode_single_text(self, text: str, language_code: str = None) -> np.ndarray:
        """
        Encode a single text to embedding
        
        Args:
            text: Text to encode
            language_code: Language code for context
            
        Returns:
            numpy array of embedding
        """
        return self.encode_texts([text], language_code, batch_size=1)
    
    def _add_language_context(self, texts: List[str], language_code: str) -> List[str]:
        """Add language-specific context to texts for better cross-lingual alignment"""
        cultural_context = LanguageConfig.get_cultural_context(language_code)
        if not cultural_context:
            return texts
        
        # Add educational domain context
        education_terms = cultural_context.get('education_terms', [])
        if education_terms:
            context_prefix = f"[{', '.join(education_terms[:3])}] "
            return [context_prefix + text for text in texts]
        
        return texts
    
    def compute_similarity(self, embeddings1: np.ndarray, embeddings2: np.ndarray, 
                          metric: str = 'cosine') -> np.ndarray:
        """
        Compute similarity between two sets of embeddings
        
        Args:
            embeddings1: First set of embeddings
            embeddings2: Second set of embeddings
            metric: Similarity metric ('cosine', 'euclidean', 'dot')
            
        Returns:
            Similarity matrix
        """
        if metric == 'cosine':
            # Normalize embeddings
            emb1_norm = embeddings1 / np.linalg.norm(embeddings1, axis=1, keepdims=True)
            emb2_norm = embeddings2 / np.linalg.norm(embeddings2, axis=1, keepdims=True)
            return np.dot(emb1_norm, emb2_norm.T)
        
        elif metric == 'euclidean':
            # Compute pairwise euclidean distances
            distances = np.zeros((embeddings1.shape[0], embeddings2.shape[0]))
            for i, emb1 in enumerate(embeddings1):
                for j, emb2 in enumerate(embeddings2):
                    distances[i, j] = np.linalg.norm(emb1 - emb2)
            # Convert to similarity (1 / (1 + distance))
            return 1 / (1 + distances)
        
        elif metric == 'dot':
            return np.dot(embeddings1, embeddings2.T)
        
        else:
            raise ValueError(f"Unsupported similarity metric: {metric}")
    
    def find_most_similar(self, query_embedding: np.ndarray, 
                         candidate_embeddings: np.ndarray, 
                         top_k: int = 5, 
                         threshold: float = 0.5) -> List[Dict]:
        """
        Find most similar embeddings to query
        
        Args:
            query_embedding: Query embedding
            candidate_embeddings: Candidate embeddings
            top_k: Number of top results to return
            threshold: Minimum similarity threshold
            
        Returns:
            List of dictionaries with index and similarity score
        """
        similarities = self.compute_similarity(query_embedding.reshape(1, -1), 
                                             candidate_embeddings, metric='cosine')[0]
        
        # Get top-k indices
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            similarity = similarities[idx]
            if similarity >= threshold:
                results.append({
                    'index': int(idx),
                    'similarity': float(similarity)
                })
        
        return results
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings"""
        return self.embedding_dim
    
    def get_model_info(self) -> Dict:
        """Get information about the current model"""
        return {
            'model_name': self.model_name,
            'embedding_dimension': self.embedding_dim,
            'device': self.device,
            'max_sequence_length': self.model.max_seq_length if hasattr(self.model, 'max_seq_length') else 512
        }
    
    def validate_embedding_quality(self, embeddings: np.ndarray) -> Dict:
        """
        Validate the quality of embeddings
        
        Args:
            embeddings: Embeddings to validate
            
        Returns:
            Dictionary with quality metrics
        """
        if len(embeddings) == 0:
            return {'valid': False, 'reason': 'Empty embeddings'}
        
        # Check for NaN values
        if np.isnan(embeddings).any():
            return {'valid': False, 'reason': 'Contains NaN values'}
        
        # Check for zero embeddings
        zero_embeddings = np.all(embeddings == 0, axis=1)
        zero_count = np.sum(zero_embeddings)
        
        # Check embedding norms
        norms = np.linalg.norm(embeddings, axis=1)
        mean_norm = np.mean(norms)
        std_norm = np.std(norms)
        
        return {
            'valid': True,
            'total_embeddings': len(embeddings),
            'zero_embeddings': int(zero_count),
            'mean_norm': float(mean_norm),
            'std_norm': float(std_norm),
            'min_norm': float(np.min(norms)),
            'max_norm': float(np.max(norms))
        }
    
    def save_embeddings(self, embeddings: np.ndarray, filepath: str):
        """Save embeddings to file"""
        np.save(filepath, embeddings)
    
    def load_embeddings(self, filepath: str) -> np.ndarray:
        """Load embeddings from file"""
        return np.load(filepath)
    
    def __del__(self):
        """Cleanup when object is destroyed"""
        if hasattr(self, 'model') and self.model is not None:
            del self.model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()



