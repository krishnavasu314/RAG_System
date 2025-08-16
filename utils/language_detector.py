import re
from typing import Optional, Tuple
from langdetect import detect, DetectorFactory
from langdetect.lang_detect_exception import LangDetectException
from config.settings import LanguageConfig

# Set seed for consistent language detection
DetectorFactory.seed = 0

class LanguageDetector:
    """Advanced language detection with script recognition and cultural context"""
    
    def __init__(self):
        self.script_patterns = {
            'latin': re.compile(r'[a-zA-Z]'),
            'cyrillic': re.compile(r'[а-яА-ЯёЁ]'),
            'cjk': re.compile(r'[\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff]'),
            'arabic': re.compile(r'[\u0600-\u06ff\u0750-\u077f]'),
            'devanagari': re.compile(r'[\u0900-\u097f]'),
            'thai': re.compile(r'[\u0e00-\u0e7f]'),
            'hebrew': re.compile(r'[\u0590-\u05ff]'),
            'greek': re.compile(r'[\u0370-\u03ff]')
        }
        
        self.language_script_mapping = {
            'en': 'latin', 'es': 'latin', 'fr': 'latin', 'de': 'latin',
            'pt': 'latin', 'it': 'latin', 'nl': 'latin', 'sv': 'latin',
            'ru': 'cyrillic', 'uk': 'cyrillic', 'bg': 'cyrillic',
            'zh': 'cjk', 'ja': 'cjk', 'ko': 'cjk',
            'ar': 'arabic', 'fa': 'arabic', 'ur': 'arabic',
            'hi': 'devanagari', 'ne': 'devanagari', 'mr': 'devanagari',
            'th': 'thai', 'he': 'hebrew', 'el': 'greek'
        }
    
    def detect_language(self, text: str) -> Tuple[str, float]:
        """
        Detect language with confidence score
        
        Args:
            text: Input text to analyze
            
        Returns:
            Tuple of (language_code, confidence_score)
        """
        if not text or len(text.strip()) < 10:
            return 'en', 0.5  # Default fallback
        
        try:
            # Use langdetect for primary detection
            detected_lang = detect(text)
            confidence = self._calculate_confidence(text, detected_lang)
            
            # Validate against script patterns
            script = self._detect_script(text)
            expected_script = self.language_script_mapping.get(detected_lang)
            
            if script and expected_script and script != expected_script:
                # Script mismatch, try alternative detection
                alternative_lang = self._detect_by_script(script)
                if alternative_lang:
                    detected_lang = alternative_lang
                    confidence = max(confidence, 0.7)
            
            return detected_lang, confidence
            
        except LangDetectException:
            # Fallback to script-based detection
            script = self._detect_script(text)
            if script:
                lang = self._detect_by_script(script)
                return lang, 0.6 if lang else ('en', 0.3)
            return 'en', 0.3
    
    def _detect_script(self, text: str) -> Optional[str]:
        """Detect the writing script of the text"""
        script_scores = {}
        
        for script_name, pattern in self.script_patterns.items():
            matches = pattern.findall(text)
            if matches:
                script_scores[script_name] = len(matches) / len(text)
        
        if script_scores:
            return max(script_scores, key=script_scores.get)
        return None
    
    def _detect_by_script(self, script: str) -> Optional[str]:
        """Detect language based on script"""
        script_languages = {
            'latin': ['en', 'es', 'fr', 'de', 'pt', 'it'],
            'cyrillic': ['ru', 'uk', 'bg'],
            'cjk': ['zh', 'ja', 'ko'],
            'arabic': ['ar', 'fa', 'ur'],
            'devanagari': ['hi', 'ne', 'mr'],
            'thai': ['th'],
            'hebrew': ['he'],
            'greek': ['el']
        }
        
        candidates = script_languages.get(script, [])
        return candidates[0] if candidates else None
    
    def _calculate_confidence(self, text: str, detected_lang: str) -> float:
        """Calculate confidence score for language detection"""
        # Base confidence
        confidence = 0.8
        
        # Adjust based on text length
        if len(text) < 50:
            confidence -= 0.2
        elif len(text) > 500:
            confidence += 0.1
        
        # Adjust based on script consistency
        script = self._detect_script(text)
        expected_script = self.language_script_mapping.get(detected_lang)
        
        if script == expected_script:
            confidence += 0.1
        elif script and expected_script and script != expected_script:
            confidence -= 0.3
        
        # Adjust for mixed scripts
        script_count = sum(1 for pattern in self.script_patterns.values() 
                          if pattern.findall(text))
        if script_count > 1:
            confidence -= 0.2
        
        return max(0.1, min(1.0, confidence))
    
    def is_supported_language(self, lang_code: str) -> bool:
        """Check if language is supported by the system"""
        return lang_code.lower() in LanguageConfig.get_supported_languages()
    
    def get_language_info(self, lang_code: str) -> Optional[dict]:
        """Get detailed language information"""
        return LanguageConfig.get_language_info(lang_code.lower())
    
    def detect_multilingual_text(self, text: str) -> list:
        """
        Detect multiple languages in mixed text
        
        Args:
            text: Text that may contain multiple languages
            
        Returns:
            List of detected language segments with positions
        """
        segments = []
        current_lang = None
        current_start = 0
        current_text = ""
        
        # Split by sentences or paragraphs
        sentences = re.split(r'[.!?]\s+', text)
        
        for sentence in sentences:
            if not sentence.strip():
                continue
                
            lang, confidence = self.detect_language(sentence)
            
            if current_lang is None:
                current_lang = lang
                current_text = sentence
            elif lang == current_lang:
                current_text += ". " + sentence
            else:
                # Language changed, save current segment
                if current_text:
                    segments.append({
                        'language': current_lang,
                        'text': current_text,
                        'start': current_start,
                        'end': current_start + len(current_text)
                    })
                
                current_lang = lang
                current_text = sentence
                current_start += len(current_text) + 2
        
        # Add final segment
        if current_text:
            segments.append({
                'language': current_lang,
                'text': current_text,
                'start': current_start,
                'end': current_start + len(current_text)
            })
        
        return segments



