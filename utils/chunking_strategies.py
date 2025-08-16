import re
from typing import List, Dict, Optional
from config.settings import LanguageConfig

class LanguageSpecificChunker:
    """Language-specific text chunking strategies for optimal RAG performance"""
    
    def __init__(self):
        self.chunking_strategies = {
            'latin': self._chunk_latin_text,
            'cyrillic': self._chunk_cyrillic_text,
            'cjk': self._chunk_cjk_text,
            'arabic': self._chunk_arabic_text,
            'devanagari': self._chunk_devanagari_text
        }
        
        # Language-specific sentence boundaries
        self.sentence_boundaries = {
            'latin': r'[.!?]\s+',
            'cyrillic': r'[.!?]\s+',
            'cjk': r'[。！？]\s*',
            'arabic': r'[.!?]\s+',
            'devanagari': r'[.!?]\s+'
        }
        
        # Language-specific paragraph boundaries
        self.paragraph_boundaries = {
            'latin': r'\n\s*\n',
            'cyrillic': r'\n\s*\n',
            'cjk': r'\n\s*\n',
            'arabic': r'\n\s*\n',
            'devanagari': r'\n\s*\n'
        }
    
    def chunk_text(self, text: str, language_code: str, chunk_size: int = None, 
                   chunk_overlap: int = None) -> List[Dict]:
        """
        Chunk text using language-specific strategies
        
        Args:
            text: Input text to chunk
            language_code: Language code (e.g., 'en', 'zh', 'ar')
            chunk_size: Maximum chunk size in characters
            chunk_overlap: Overlap between chunks
            
        Returns:
            List of chunks with metadata
        """
        if not text.strip():
            return []
        
        # Get language configuration
        lang_info = LanguageConfig.get_language_info(language_code)
        if not lang_info:
            # Fallback to Latin strategy
            lang_info = {'script': 'latin', 'chunk_size': 1000}
        
        # Use provided parameters or defaults
        chunk_size = chunk_size or lang_info.get('chunk_size', 1000)
        chunk_overlap = chunk_overlap or 200
        
        script = lang_info['script']
        chunking_func = self.chunking_strategies.get(script, self._chunk_latin_text)
        
        return chunking_func(text, chunk_size, chunk_overlap, language_code)
    
    def _chunk_latin_text(self, text: str, chunk_size: int, chunk_overlap: int, 
                         language_code: str) -> List[Dict]:
        """Chunk Latin script text (English, Spanish, French, etc.)"""
        chunks = []
        
        # Split into sentences first
        sentences = re.split(self.sentence_boundaries['latin'], text)
        current_chunk = ""
        chunk_start = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            # Check if adding this sentence would exceed chunk size
            if len(current_chunk) + len(sentence) + 1 > chunk_size and current_chunk:
                # Save current chunk
                chunks.append({
                    'text': current_chunk.strip(),
                    'language': language_code,
                    'script': 'latin',
                    'start': chunk_start,
                    'end': chunk_start + len(current_chunk),
                    'chunk_type': 'sentence_based'
                })
                
                # Start new chunk with overlap
                overlap_start = max(0, len(current_chunk) - chunk_overlap)
                current_chunk = current_chunk[overlap_start:] + " " + sentence
                chunk_start = chunk_start + overlap_start
            else:
                current_chunk += (" " + sentence) if current_chunk else sentence
        
        # Add final chunk
        if current_chunk:
            chunks.append({
                'text': current_chunk.strip(),
                'language': language_code,
                'script': 'latin',
                'start': chunk_start,
                'end': chunk_start + len(current_chunk),
                'chunk_type': 'sentence_based'
            })
        
        return chunks
    
    def _chunk_cjk_text(self, text: str, chunk_size: int, chunk_overlap: int, 
                       language_code: str) -> List[Dict]:
        """Chunk CJK text (Chinese, Japanese, Korean)"""
        chunks = []
        
        # CJK text doesn't use spaces, so we chunk by character count
        # but try to break at sentence boundaries when possible
        sentences = re.split(self.sentence_boundaries['cjk'], text)
        current_chunk = ""
        chunk_start = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            # For CJK, we need to be more careful about chunk size
            # since characters are more information-dense
            if len(current_chunk) + len(sentence) > chunk_size and current_chunk:
                # Try to break at a natural boundary within the sentence
                if len(sentence) > chunk_size:
                    # Sentence is too long, break it into smaller pieces
                    sub_chunks = self._break_cjk_sentence(sentence, chunk_size)
                    for sub_chunk in sub_chunks:
                        if len(current_chunk) + len(sub_chunk) > chunk_size and current_chunk:
                            chunks.append({
                                'text': current_chunk.strip(),
                                'language': language_code,
                                'script': 'cjk',
                                'start': chunk_start,
                                'end': chunk_start + len(current_chunk),
                                'chunk_type': 'character_based'
                            })
                            current_chunk = sub_chunk
                            chunk_start = chunk_start + len(current_chunk) - chunk_overlap
                        else:
                            current_chunk += sub_chunk
                else:
                    chunks.append({
                        'text': current_chunk.strip(),
                        'language': language_code,
                        'script': 'cjk',
                        'start': chunk_start,
                        'end': chunk_start + len(current_chunk),
                        'chunk_type': 'sentence_based'
                    })
                    current_chunk = sentence
                    chunk_start = chunk_start + len(current_chunk) - chunk_overlap
            else:
                current_chunk += sentence
        
        # Add final chunk
        if current_chunk:
            chunks.append({
                'text': current_chunk.strip(),
                'language': language_code,
                'script': 'cjk',
                'start': chunk_start,
                'end': chunk_start + len(current_chunk),
                'chunk_type': 'sentence_based'
            })
        
        return chunks
    
    def _break_cjk_sentence(self, sentence: str, max_length: int) -> List[str]:
        """Break a long CJK sentence into smaller chunks"""
        chunks = []
        current_chunk = ""
        
        for char in sentence:
            if len(current_chunk) >= max_length:
                chunks.append(current_chunk)
                current_chunk = char
            else:
                current_chunk += char
        
        if current_chunk:
            chunks.append(current_chunk)
        
        return chunks
    
    def _chunk_arabic_text(self, text: str, chunk_size: int, chunk_overlap: int, 
                          language_code: str) -> List[Dict]:
        """Chunk Arabic text with right-to-left consideration"""
        chunks = []
        
        # Arabic text can be chunked similarly to Latin, but we need to
        # consider the right-to-left reading direction
        sentences = re.split(self.sentence_boundaries['arabic'], text)
        current_chunk = ""
        chunk_start = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            if len(current_chunk) + len(sentence) + 1 > chunk_size and current_chunk:
                chunks.append({
                    'text': current_chunk.strip(),
                    'language': language_code,
                    'script': 'arabic',
                    'start': chunk_start,
                    'end': chunk_start + len(current_chunk),
                    'chunk_type': 'sentence_based',
                    'direction': 'rtl'
                })
                
                overlap_start = max(0, len(current_chunk) - chunk_overlap)
                current_chunk = current_chunk[overlap_start:] + " " + sentence
                chunk_start = chunk_start + overlap_start
            else:
                current_chunk += (" " + sentence) if current_chunk else sentence
        
        if current_chunk:
            chunks.append({
                'text': current_chunk.strip(),
                'language': language_code,
                'script': 'arabic',
                'start': chunk_start,
                'end': chunk_start + len(current_chunk),
                'chunk_type': 'sentence_based',
                'direction': 'rtl'
            })
        
        return chunks
    
    def _chunk_cyrillic_text(self, text: str, chunk_size: int, chunk_overlap: int, 
                            language_code: str) -> List[Dict]:
        """Chunk Cyrillic text (Russian, Ukrainian, etc.)"""
        # Cyrillic can use the same strategy as Latin
        return self._chunk_latin_text(text, chunk_size, chunk_overlap, language_code)
    
    def _chunk_devanagari_text(self, text: str, chunk_size: int, chunk_overlap: int, 
                              language_code: str) -> List[Dict]:
        """Chunk Devanagari text (Hindi, Nepali, etc.)"""
        # Devanagari can use the same strategy as Latin
        return self._chunk_latin_text(text, chunk_size, chunk_overlap, language_code)
    
    def merge_small_chunks(self, chunks: List[Dict], min_size: int = 100) -> List[Dict]:
        """Merge chunks that are too small"""
        if not chunks:
            return chunks
        
        merged_chunks = []
        current_chunk = chunks[0].copy()
        
        for chunk in chunks[1:]:
            if len(current_chunk['text']) < min_size:
                # Merge with next chunk
                current_chunk['text'] += " " + chunk['text']
                current_chunk['end'] = chunk['end']
            else:
                merged_chunks.append(current_chunk)
                current_chunk = chunk.copy()
        
        merged_chunks.append(current_chunk)
        return merged_chunks
    
    def add_chunk_metadata(self, chunks: List[Dict]) -> List[Dict]:
        """Add additional metadata to chunks"""
        for chunk in chunks:
            # Add word count
            chunk['word_count'] = len(chunk['text'].split())
            
            # Add character count
            chunk['char_count'] = len(chunk['text'])
            
            # Add chunk quality score
            chunk['quality_score'] = self._calculate_chunk_quality(chunk)
            
            # Add timestamp
            import datetime
            chunk['created_at'] = datetime.datetime.now().isoformat()
        
        return chunks
    
    def _calculate_chunk_quality(self, chunk: Dict) -> float:
        """Calculate quality score for a chunk"""
        score = 1.0
        
        # Penalize very short chunks
        if chunk['char_count'] < 50:
            score -= 0.3
        
        # Penalize very long chunks
        if chunk['char_count'] > 2000:
            score -= 0.2
        
        # Bonus for complete sentences
        if chunk['text'].strip().endswith(('.', '!', '?', '。', '！', '？')):
            score += 0.1
        
        # Penalize chunks with too many special characters
        special_char_ratio = len(re.findall(r'[^\w\s]', chunk['text'])) / chunk['char_count']
        if special_char_ratio > 0.3:
            score -= 0.2
        
        return max(0.0, min(1.0, score))



