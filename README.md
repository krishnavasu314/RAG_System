# Multi-Language RAG System

A comprehensive Retrieval-Augmented Generation (RAG) system that can process documents in multiple languages and provide answers in the user's preferred language, with special focus on educational content and cultural context preservation.

## 🌟 Features

### Core Capabilities
- **Multi-language Document Processing**: Support for documents in English, Spanish, French, German, Chinese, Japanese, Arabic, and more
- **Cross-language Information Retrieval**: Find relevant information regardless of the document's original language
- **Intelligent Translation**: Maintains accuracy and cultural context during translation
- **User Preference-based Responses**: Answers in the user's preferred language
- **Language Detection**: Automatic detection of input language and routing

### Technical Features
- **Cross-lingual Embedding Alignment**: Uses multilingual sentence transformers for consistent vector representations
- **Advanced Chunking Strategies**: Language-specific text segmentation for optimal retrieval
- **Vector Database Integration**: ChromaDB for efficient similarity search
- **Cultural Context Preservation**: Maintains cultural nuances in translations
- **Multi-script Text Processing**: Handles various writing systems (Latin, Cyrillic, CJK, Arabic, etc.)

### Domain Focus: Education
This RAG system is specifically designed for educational content, including:
- Academic papers and research documents
- Educational materials and textbooks
- Course content and syllabi
- Student resources and study guides
- Multilingual learning materials

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- OpenAI API key (for advanced features)

### Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd multi-language-rag-system
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Set up environment variables**
```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

4. **Run the application**
```bash
streamlit run app.py
```

## 📁 Project Structure

```
multi-language-rag-system/
├── app.py                          # Main Streamlit application
├── core/
│   ├── __init__.py
│   ├── document_processor.py       # Multi-language document processing
│   ├── embedding_manager.py        # Cross-lingual embedding management
│   ├── retrieval_engine.py         # Information retrieval logic
│   ├── translation_service.py      # Translation and cultural context
│   └── language_detector.py        # Language detection utilities
├── data/
│   ├── sample_documents/           # Sample educational documents
│   └── embeddings/                 # Pre-computed embeddings
├── utils/
│   ├── __init__.py
│   ├── file_handlers.py            # Document format handlers
│   ├── chunking_strategies.py      # Language-specific chunking
│   └── evaluation_metrics.py       # RAGAS evaluation metrics
├── config/
│   └── settings.py                 # Configuration settings
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment variables template
└── README.md                       # This file
```

## 🎯 Usage

### Web Interface
1. Open the Streamlit app in your browser
2. Upload documents in any supported language
3. Select your preferred response language
4. Ask questions and receive answers in your chosen language

### API Usage
```python
from core.retrieval_engine import MultiLanguageRAG

# Initialize the RAG system
rag = MultiLanguageRAG()

# Add documents
rag.add_documents(["path/to/document1.pdf", "path/to/document2.docx"])

# Query in any language
response = rag.query("What is machine learning?", target_language="Spanish")
print(response)
```

## 🔧 Configuration

### Supported Languages
- **Primary**: English, Spanish, French, German
- **Extended**: Chinese (Simplified/Traditional), Japanese, Korean, Arabic, Russian, Hindi, Portuguese, Italian

### Embedding Models
- **Default**: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- **Alternative**: `sentence-transformers/LaBSE` (for higher accuracy)

### Vector Database
- **Default**: ChromaDB (local)
- **Cloud Options**: Pinecone, Weaviate (configurable)

## 📊 Evaluation Metrics

The system includes comprehensive evaluation using RAGAS metrics:
- **Context Relevancy**: Measures how relevant retrieved context is to the query
- **Answer Relevancy**: Evaluates answer relevance to the query
- **Faithfulness**: Assesses if the answer is faithful to the retrieved context
- **Answer Correctness**: Measures factual accuracy of responses

## 🌍 Cultural Context Features

### Translation Quality
- **Context-Aware Translation**: Considers document context for better translations
- **Cultural Nuance Preservation**: Maintains cultural references and idioms
- **Domain-Specific Terminology**: Handles educational and technical terms appropriately

### Language-Specific Optimizations
- **Script-Specific Tokenization**: Optimized for different writing systems
- **Cultural Reference Mapping**: Maps cultural concepts across languages
- **Regional Variation Support**: Handles dialectal differences

## 🔒 Security & Privacy

- **Local Processing**: Document processing happens locally by default
- **API Key Security**: Secure handling of API keys and credentials
- **Data Privacy**: No data is stored or transmitted without user consent

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Hugging Face** for multilingual models and transformers
- **LangChain** for RAG framework and utilities
- **ChromaDB** for vector database capabilities
- **Streamlit** for the web interface framework

## 📞 Support

For questions, issues, or contributions, please:
- Open an issue on GitHub
- Check the documentation in the `/docs` folder
- Review the example notebooks in `/examples`

---

**Built with ❤️ for multilingual education and knowledge sharing**



