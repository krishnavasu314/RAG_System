import re
from typing import Dict, List, Optional, Tuple
from googletrans import Translator
from config.settings import Config, LanguageConfig

class CulturalTranslationService:
    """Advanced translation service with cultural context preservation"""
    
    def __init__(self, translation_service: str = None):
        """
        Initialize the translation service
        
        Args:
            translation_service: Translation service to use ('googletrans', 'openai')
        """
        self.translation_service = translation_service or Config.TRANSLATION_SERVICE
        self.translator = None
        self._initialize_translator()
        
        # Cultural context patterns
        self.cultural_patterns = {
            'education_terms': {
                'en': r'\b(university|college|school|academic|research|study|learning|education)\b',
                'es': r'\b(universidad|colegio|escuela|académico|investigación|estudio|aprendizaje|educación)\b',
                'fr': r'\b(université|collège|école|académique|recherche|étude|apprentissage|éducation)\b',
                'zh': r'(大学|学院|学校|学术|研究|学习|教育)'
            },
            'cultural_references': {
                'en': r'\b(American|Western|European|British|traditional|modern)\b',
                'es': r'\b(americano|occidental|europeo|británico|tradicional|moderno)\b',
                'fr': r'\b(américain|occidental|européen|britannique|traditionnel|moderne)\b',
                'zh': r'(美国|西方|欧洲|英国|传统|现代)'
            }
        }
    
    def _initialize_translator(self):
        """Initialize the translation service"""
        if self.translation_service == 'googletrans':
            try:
                self.translator = Translator()
                print("Google Translate service initialized")
            except Exception as e:
                print(f"Failed to initialize Google Translate: {e}")
                self.translation_service = 'fallback'
        elif self.translation_service == 'openai':
            # OpenAI translation would be implemented here
            print("OpenAI translation service not yet implemented, using fallback")
            self.translation_service = 'fallback'
        else:
            self.translation_service = 'fallback'
    
    def translate_text(self, text: str, target_language: str, 
                      source_language: str = 'auto', 
                      preserve_cultural_context: bool = True) -> Dict:
        """
        Translate text with cultural context preservation
        
        Args:
            text: Text to translate
            target_language: Target language code
            source_language: Source language code (auto-detect if 'auto')
            preserve_cultural_context: Whether to preserve cultural context
            
        Returns:
            Dictionary with translation and metadata
        """
        if not text.strip():
            return {
                'translated_text': '',
                'source_language': source_language,
                'target_language': target_language,
                'confidence': 0.0,
                'cultural_context_preserved': False
            }
        
        try:
            # Detect source language if not provided
            if source_language == 'auto':
                detected_lang = self._detect_language(text)
                source_language = detected_lang['language']
            
            # Extract cultural context before translation
            cultural_context = None
            if preserve_cultural_context and Config.PRESERVE_CULTURAL_REFERENCES:
                cultural_context = self._extract_cultural_context(text, source_language)
            
            # Perform translation
            if self.translation_service == 'googletrans':
                translation_result = self._translate_with_google(text, target_language, source_language)
            else:
                translation_result = self._translate_fallback(text, target_language, source_language)
            
            # Restore cultural context
            if cultural_context and preserve_cultural_context:
                translation_result['translated_text'] = self._restore_cultural_context(
                    translation_result['translated_text'], 
                    cultural_context, 
                    target_language
                )
                translation_result['cultural_context_preserved'] = True
            
            return translation_result
            
        except Exception as e:
            print(f"Translation error: {e}")
            return {
                'translated_text': text,  # Return original text as fallback
                'source_language': source_language,
                'target_language': target_language,
                'confidence': 0.0,
                'error': str(e),
                'cultural_context_preserved': False
            }
    
    def _translate_with_google(self, text: str, target_language: str, 
                              source_language: str) -> Dict:
        """Translate using Google Translate"""
        try:
            result = self.translator.translate(
                text, 
                dest=target_language, 
                src=source_language
            )
            
            return {
                'translated_text': result.text,
                'source_language': result.src,
                'target_language': result.dest,
                'confidence': 0.8,  # Google doesn't provide confidence scores
                'translation_service': 'googletrans'
            }
        except Exception as e:
            print(f"Google Translate error: {e}")
            return self._translate_fallback(text, target_language, source_language)
    
    def _translate_fallback(self, text: str, target_language: str, 
                           source_language: str) -> Dict:
        """Fallback translation method"""
        # Simple word-by-word translation for common terms
        common_translations = {
            'en': {
                'hello': {'es': 'hola', 'fr': 'bonjour', 'de': 'hallo'},
                'world': {'es': 'mundo', 'fr': 'monde', 'de': 'welt'},
                'education': {'es': 'educación', 'fr': 'éducation', 'de': 'bildung'},
                'university': {'es': 'universidad', 'fr': 'université', 'de': 'universität'},
                'research': {'es': 'investigación', 'fr': 'recherche', 'de': 'forschung'}
            }
        }
        
        # This is a very basic fallback - in practice, you'd want a more sophisticated approach
        translated_text = text
        
        return {
            'translated_text': translated_text,
            'source_language': source_language,
            'target_language': target_language,
            'confidence': 0.3,
            'translation_service': 'fallback'
        }
    
    def _detect_language(self, text: str) -> Dict:
        """Detect the language of the text"""
        try:
            if self.translator:
                result = self.translator.detect(text)
                return {
                    'language': result.lang,
                    'confidence': result.confidence
                }
            else:
                return {'language': 'en', 'confidence': 0.5}
        except Exception as e:
            print(f"Language detection error: {e}")
            return {'language': 'en', 'confidence': 0.3}
    
    def _extract_cultural_context(self, text: str, source_language: str) -> Dict:
        """Extract cultural context from text"""
        context = {
            'education_terms': [],
            'cultural_references': [],
            'domain_specific_terms': []
        }
        
        # Extract education terms
        education_pattern = self.cultural_patterns['education_terms'].get(source_language)
        if education_pattern:
            matches = re.findall(education_pattern, text, re.IGNORECASE)
            context['education_terms'] = list(set(matches))
        
        # Extract cultural references
        cultural_pattern = self.cultural_patterns['cultural_references'].get(source_language)
        if cultural_pattern:
            matches = re.findall(cultural_pattern, text, re.IGNORECASE)
            context['cultural_references'] = list(set(matches))
        
        return context
    
    def _restore_cultural_context(self, translated_text: str, 
                                 cultural_context: Dict, 
                                 target_language: str) -> str:
        """Restore cultural context in translated text"""
        # This is a simplified version - in practice, you'd want more sophisticated
        # cultural context restoration based on the target language
        
        # Add cultural context markers if significant context was found
        if cultural_context['education_terms'] or cultural_context['cultural_references']:
            context_marker = self._get_cultural_context_marker(target_language)
            if context_marker:
                translated_text = f"{context_marker} {translated_text}"
        
        return translated_text
    
    def _get_cultural_context_marker(self, target_language: str) -> Optional[str]:
        """Get cultural context marker for target language"""
        markers = {
            'es': '[Contexto educativo]',
            'fr': '[Contexte éducatif]',
            'de': '[Bildungskontext]',
            'zh': '[教育背景]',
            'ja': '[教育コンテキスト]',
            'ar': '[سياق تعليمي]'
        }
        return markers.get(target_language)
    
    def translate_batch(self, texts: List[str], target_language: str, 
                       source_language: str = 'auto') -> List[Dict]:
        """Translate a batch of texts"""
        results = []
        for text in texts:
            result = self.translate_text(text, target_language, source_language)
            results.append(result)
        return results
    
    def validate_translation(self, original_text: str, translated_text: str, 
                           target_language: str) -> Dict:
        """Validate translation quality"""
        validation = {
            'length_ratio': len(translated_text) / max(len(original_text), 1),
            'has_content': bool(translated_text.strip()),
            'language_appropriate': True,  # Would need more sophisticated checking
            'cultural_context_preserved': False
        }
        
        # Check if translation is too short or too long
        if validation['length_ratio'] < 0.3 or validation['length_ratio'] > 3.0:
            validation['quality_warning'] = 'Length ratio outside normal range'
        
        # Check for cultural context preservation
        if Config.PRESERVE_CULTURAL_REFERENCES:
            original_context = self._extract_cultural_context(original_text, 'auto')
            translated_context = self._extract_cultural_context(translated_text, target_language)
            
            if original_context['education_terms'] or original_context['cultural_references']:
                validation['cultural_context_preserved'] = True
        
        return validation
    
    def get_supported_languages(self) -> List[str]:
        """Get list of supported languages for translation"""
        return LanguageConfig.get_supported_languages()
    
    def get_translation_quality_metrics(self, translations: List[Dict]) -> Dict:
        """Calculate quality metrics for a set of translations"""
        if not translations:
            return {}
        
        total_translations = len(translations)
        successful_translations = sum(1 for t in translations if 'error' not in t)
        avg_confidence = sum(t.get('confidence', 0) for t in translations) / total_translations
        cultural_context_preserved = sum(1 for t in translations if t.get('cultural_context_preserved', False))
        
        return {
            'total_translations': total_translations,
            'successful_translations': successful_translations,
            'success_rate': successful_translations / total_translations,
            'average_confidence': avg_confidence,
            'cultural_context_preserved_count': cultural_context_preserved,
            'cultural_context_preservation_rate': cultural_context_preserved / total_translations
        }



