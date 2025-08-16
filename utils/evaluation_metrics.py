import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from datetime import datetime
import json

try:
    from ragas import evaluate
    from ragas.metrics import (
        context_relevancy,
        answer_relevancy,
        faithfulness,
        answer_correctness
    )
    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False
    print("RAGAS not available. Install with: pip install ragas")

class RAGEvaluator:
    """Evaluator for Multi-Language RAG system using RAGAS metrics"""
    
    def __init__(self):
        self.metrics = {}
        self.evaluation_history = []
    
    def evaluate_rag_system(self, queries: List[str], 
                           contexts: List[List[str]], 
                           answers: List[str],
                           ground_truths: Optional[List[str]] = None) -> Dict:
        """
        Evaluate RAG system using RAGAS metrics
        
        Args:
            queries: List of query texts
            contexts: List of context lists for each query
            answers: List of generated answers
            ground_truths: Optional list of ground truth answers
            
        Returns:
            Dictionary with evaluation results
        """
        if not RAGAS_AVAILABLE:
            return self._fallback_evaluation(queries, contexts, answers, ground_truths)
        
        try:
            # Prepare data for RAGAS
            data = {
                'question': queries,
                'contexts': contexts,
                'answer': answers
            }
            
            if ground_truths:
                data['ground_truth'] = ground_truths
            
            # Convert to DataFrame
            df = pd.DataFrame(data)
            
            # Define metrics
            metrics_to_evaluate = [
                context_relevancy,
                answer_relevancy,
                faithfulness
            ]
            
            if ground_truths:
                metrics_to_evaluate.append(answer_correctness)
            
            # Run evaluation
            results = evaluate(df, metrics_to_evaluate)
            
            # Extract scores
            evaluation_results = {
                'timestamp': datetime.now().isoformat(),
                'total_queries': len(queries),
                'metrics': {}
            }
            
            for metric_name, score in results.items():
                evaluation_results['metrics'][metric_name] = float(score)
            
            # Store in history
            self.evaluation_history.append(evaluation_results)
            
            return evaluation_results
            
        except Exception as e:
            print(f"Error in RAGAS evaluation: {e}")
            return self._fallback_evaluation(queries, contexts, answers, ground_truths)
    
    def _fallback_evaluation(self, queries: List[str], 
                           contexts: List[List[str]], 
                           answers: List[str],
                           ground_truths: Optional[List[str]] = None) -> Dict:
        """Fallback evaluation when RAGAS is not available"""
        
        evaluation_results = {
            'timestamp': datetime.now().isoformat(),
            'total_queries': len(queries),
            'metrics': {},
            'method': 'fallback'
        }
        
        # Simple context relevancy (keyword overlap)
        context_scores = []
        for i, query in enumerate(queries):
            query_words = set(query.lower().split())
            context_text = ' '.join(contexts[i]).lower()
            context_words = set(context_text.split())
            
            if query_words:
                overlap = len(query_words.intersection(context_words)) / len(query_words)
                context_scores.append(overlap)
            else:
                context_scores.append(0.0)
        
        evaluation_results['metrics']['context_relevancy'] = np.mean(context_scores)
        
        # Simple answer relevancy (length and completeness)
        answer_scores = []
        for answer in answers:
            # Score based on answer length (not too short, not too long)
            length_score = min(len(answer.split()) / 20, 1.0)  # Normalize to 20 words
            answer_scores.append(length_score)
        
        evaluation_results['metrics']['answer_relevancy'] = np.mean(answer_scores)
        
        # Simple faithfulness (answer contains context words)
        faithfulness_scores = []
        for i, answer in enumerate(answers):
            context_text = ' '.join(contexts[i]).lower()
            context_words = set(context_text.split())
            answer_words = set(answer.lower().split())
            
            if context_words:
                faithfulness = len(answer_words.intersection(context_words)) / len(context_words)
                faithfulness_scores.append(faithfulness)
            else:
                faithfulness_scores.append(0.0)
        
        evaluation_results['metrics']['faithfulness'] = np.mean(faithfulness_scores)
        
        # Store in history
        self.evaluation_history.append(evaluation_results)
        
        return evaluation_results
    
    def evaluate_cross_language_performance(self, 
                                          queries_by_language: Dict[str, List[str]],
                                          contexts_by_language: Dict[str, List[List[str]]],
                                          answers_by_language: Dict[str, List[str]]) -> Dict:
        """
        Evaluate performance across different languages
        
        Args:
            queries_by_language: Dictionary with language codes as keys and query lists as values
            contexts_by_language: Dictionary with language codes as keys and context lists as values
            answers_by_language: Dictionary with language codes as keys and answer lists as values
            
        Returns:
            Dictionary with language-specific evaluation results
        """
        results = {}
        
        for language in queries_by_language.keys():
            if (language in contexts_by_language and 
                language in answers_by_language):
                
                queries = queries_by_language[language]
                contexts = contexts_by_language[language]
                answers = answers_by_language[language]
                
                # Ensure all lists have the same length
                min_length = min(len(queries), len(contexts), len(answers))
                queries = queries[:min_length]
                contexts = contexts[:min_length]
                answers = answers[:min_length]
                
                if queries:
                    language_results = self.evaluate_rag_system(queries, contexts, answers)
                    results[language] = language_results
        
        return results
    
    def calculate_retrieval_metrics(self, 
                                  query_embeddings: List,
                                  retrieved_docs: List[List],
                                  relevant_docs: List[List],
                                  k: int = 5) -> Dict:
        """
        Calculate retrieval-specific metrics
        
        Args:
            query_embeddings: List of query embeddings
            retrieved_docs: List of retrieved document lists for each query
            relevant_docs: List of relevant document lists for each query
            k: Number of top results to consider
            
        Returns:
            Dictionary with retrieval metrics
        """
        precision_at_k = []
        recall_at_k = []
        f1_at_k = []
        
        for i, (retrieved, relevant) in enumerate(zip(retrieved_docs, relevant_docs)):
            # Get top-k retrieved documents
            top_k_retrieved = retrieved[:k]
            
            # Calculate precision@k
            relevant_retrieved = len(set(top_k_retrieved).intersection(set(relevant)))
            precision = relevant_retrieved / len(top_k_retrieved) if top_k_retrieved else 0
            precision_at_k.append(precision)
            
            # Calculate recall@k
            recall = relevant_retrieved / len(relevant) if relevant else 0
            recall_at_k.append(recall)
            
            # Calculate F1@k
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            f1_at_k.append(f1)
        
        return {
            'precision_at_k': np.mean(precision_at_k),
            'recall_at_k': np.mean(recall_at_k),
            'f1_at_k': np.mean(f1_at_k),
            'total_queries': len(query_embeddings)
        }
    
    def evaluate_translation_quality(self, 
                                   original_texts: List[str],
                                   translated_texts: List[str],
                                   target_language: str) -> Dict:
        """
        Evaluate translation quality
        
        Args:
            original_texts: List of original texts
            translated_texts: List of translated texts
            target_language: Target language code
            
        Returns:
            Dictionary with translation quality metrics
        """
        if len(original_texts) != len(translated_texts):
            return {'error': 'Mismatched number of original and translated texts'}
        
        metrics = {
            'total_texts': len(original_texts),
            'target_language': target_language,
            'length_ratios': [],
            'content_preservation': [],
            'translation_errors': 0
        }
        
        for original, translated in zip(original_texts, translated_texts):
            # Length ratio
            length_ratio = len(translated) / max(len(original), 1)
            metrics['length_ratios'].append(length_ratio)
            
            # Simple content preservation (word overlap)
            original_words = set(original.lower().split())
            translated_words = set(translated.lower().split())
            
            if original_words:
                overlap = len(original_words.intersection(translated_words)) / len(original_words)
                metrics['content_preservation'].append(overlap)
            else:
                metrics['content_preservation'].append(0.0)
            
            # Count obvious translation errors (empty or very short translations)
            if len(translated.strip()) < 5:
                metrics['translation_errors'] += 1
        
        # Calculate averages
        metrics['avg_length_ratio'] = np.mean(metrics['length_ratios'])
        metrics['avg_content_preservation'] = np.mean(metrics['content_preservation'])
        metrics['error_rate'] = metrics['translation_errors'] / metrics['total_texts']
        
        return metrics
    
    def generate_evaluation_report(self, evaluation_results: Dict) -> str:
        """Generate a human-readable evaluation report"""
        report = f"""
# RAG System Evaluation Report
Generated: {evaluation_results.get('timestamp', 'Unknown')}

## Summary
- Total Queries: {evaluation_results.get('total_queries', 0)}
- Evaluation Method: {evaluation_results.get('method', 'RAGAS')}

## Metrics
"""
        
        metrics = evaluation_results.get('metrics', {})
        for metric_name, score in metrics.items():
            report += f"- **{metric_name.replace('_', ' ').title()}**: {score:.3f}\n"
        
        # Add interpretation
        report += "\n## Interpretation\n"
        
        if 'context_relevancy' in metrics:
            context_score = metrics['context_relevancy']
            if context_score > 0.8:
                report += "- Context relevancy is excellent\n"
            elif context_score > 0.6:
                report += "- Context relevancy is good\n"
            else:
                report += "- Context relevancy needs improvement\n"
        
        if 'answer_relevancy' in metrics:
            answer_score = metrics['answer_relevancy']
            if answer_score > 0.8:
                report += "- Answer relevancy is excellent\n"
            elif answer_score > 0.6:
                report += "- Answer relevancy is good\n"
            else:
                report += "- Answer relevancy needs improvement\n"
        
        if 'faithfulness' in metrics:
            faithfulness_score = metrics['faithfulness']
            if faithfulness_score > 0.8:
                report += "- Faithfulness is excellent\n"
            elif faithfulness_score > 0.6:
                report += "- Faithfulness is good\n"
            else:
                report += "- Faithfulness needs improvement\n"
        
        return report
    
    def save_evaluation_results(self, results: Dict, filepath: str) -> bool:
        """Save evaluation results to JSON file"""
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            return True
        except Exception as e:
            print(f"Error saving evaluation results: {e}")
            return False
    
    def load_evaluation_results(self, filepath: str) -> Optional[Dict]:
        """Load evaluation results from JSON file"""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading evaluation results: {e}")
            return None
    
    def get_evaluation_history(self) -> List[Dict]:
        """Get evaluation history"""
        return self.evaluation_history
    
    def compare_evaluations(self, evaluation1: Dict, evaluation2: Dict) -> Dict:
        """Compare two evaluation results"""
        comparison = {
            'evaluation1_timestamp': evaluation1.get('timestamp'),
            'evaluation2_timestamp': evaluation2.get('timestamp'),
            'metric_comparisons': {}
        }
        
        metrics1 = evaluation1.get('metrics', {})
        metrics2 = evaluation2.get('metrics', {})
        
        all_metrics = set(metrics1.keys()) | set(metrics2.keys())
        
        for metric in all_metrics:
            score1 = metrics1.get(metric, 0)
            score2 = metrics2.get(metric, 0)
            
            comparison['metric_comparisons'][metric] = {
                'evaluation1_score': score1,
                'evaluation2_score': score2,
                'difference': score2 - score1,
                'improvement': score2 > score1
            }
        
        return comparison



