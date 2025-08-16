import streamlit as st
import os
import tempfile
import time
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

from config.settings import Config, LanguageConfig
from core.retrieval_engine import MultiLanguageRAG
from utils.file_handlers import MultiLanguageFileHandler
from utils.language_detector import LanguageDetector

# Page configuration
st.set_page_config(
    page_title="Multi-Language RAG System",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2c3e50;
        margin-bottom: 1rem;
    }
    .info-box {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #d4edda;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #28a745;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ffc107;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
        margin: 0.5rem;
    }
    .language-badge {
        display: inline-block;
        padding: 0.25rem 0.5rem;
        background-color: #e9ecef;
        border-radius: 0.25rem;
        font-size: 0.875rem;
        margin: 0.25rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'rag_system' not in st.session_state:
    st.session_state.rag_system = None
if 'documents_processed' not in st.session_state:
    st.session_state.documents_processed = []
if 'query_history' not in st.session_state:
    st.session_state.query_history = []

def initialize_rag_system():
    """Initialize the RAG system"""
    try:
        with st.spinner("Initializing Multi-Language RAG System..."):
            rag_system = MultiLanguageRAG()
            st.session_state.rag_system = rag_system
        st.success("RAG system initialized successfully!")
        return rag_system
    except Exception as e:
        st.error(f"Error initializing RAG system: {e}")
        return None

def process_uploaded_files(uploaded_files, language=None):
    """Process uploaded files"""
    if not uploaded_files:
        return []
    
    file_handler = MultiLanguageFileHandler()
    processed_docs = []
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i, uploaded_file in enumerate(uploaded_files):
        status_text.text(f"Processing {uploaded_file.name}...")
        
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_file_path = tmp_file.name
        
        try:
            # Process the file
            result = file_handler.process_file(tmp_file_path, language)
            
            if 'error' not in result:
                # Clean the extracted text
                result['text'] = file_handler.clean_text(result['text'])
                
                # Detect language if not provided
                if not result.get('language'):
                    detected_lang, confidence = LanguageDetector().detect_language(result['text'])
                    result['language'] = detected_lang
                    result['language_confidence'] = confidence
                
                processed_docs.append(result)
                st.session_state.documents_processed.append(result)
            else:
                st.warning(f"Error processing {uploaded_file.name}: {result['error']}")
        
        finally:
            # Clean up temporary file
            os.unlink(tmp_file_path)
        
        progress_bar.progress((i + 1) / len(uploaded_files))
    
    status_text.text("Processing complete!")
    time.sleep(1)
    progress_bar.empty()
    status_text.empty()
    
    return processed_docs

def display_statistics():
    """Display system statistics"""
    if not st.session_state.rag_system:
        return
    
    stats = st.session_state.rag_system.get_statistics()
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Documents Processed", stats['documents_processed'])
    
    with col2:
        st.metric("Total Chunks", stats['chunks_created'])
    
    with col3:
        st.metric("Queries Processed", stats['queries_processed'])
    
    with col4:
        st.metric("Languages Supported", stats['languages_supported'])

def create_language_distribution_chart():
    """Create language distribution chart"""
    if not st.session_state.documents_processed:
        return None
    
    # Count documents by language
    language_counts = {}
    for doc in st.session_state.documents_processed:
        lang = doc.get('language', 'unknown')
        language_counts[lang] = language_counts.get(lang, 0) + 1
    
    if not language_counts:
        return None
    
    # Create DataFrame
    df = pd.DataFrame(list(language_counts.items()), columns=['Language', 'Count'])
    
    # Get language names
    df['Language_Name'] = df['Language'].apply(lambda x: LanguageConfig.get_language_name(x))
    
    # Create pie chart
    fig = px.pie(df, values='Count', names='Language_Name', 
                 title='Document Distribution by Language',
                 color_discrete_sequence=px.colors.qualitative.Set3)
    
    fig.update_traces(textposition='inside', textinfo='percent+label')
    return fig

def main():
    # Main header
    st.markdown('<h1 class="main-header">🌍 Multi-Language RAG System</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">Educational Content Retrieval Across Multiple Languages</p>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("🔧 System Configuration")
        
        # Initialize system
        if st.button("🚀 Initialize RAG System", type="primary"):
            st.session_state.rag_system = initialize_rag_system()
        
        if st.session_state.rag_system:
            st.success("✅ System Ready")
            
            # System info
            st.subheader("System Information")
            stats = st.session_state.rag_system.get_statistics()
            st.write(f"**Embedding Model:** {stats['embedding_model']['model_name']}")
            st.write(f"**Vector DB:** ChromaDB")
            st.write(f"**Documents in DB:** {stats['total_documents_in_db']}")
        
        # Supported languages
        st.subheader("🌐 Supported Languages")
        supported_langs = LanguageConfig.get_supported_languages()
        for lang_code in supported_langs:
            lang_name = LanguageConfig.get_language_name(lang_code)
            st.write(f"• {lang_name} ({lang_code})")
    
    # Main content
    if not st.session_state.rag_system:
        st.info("👈 Please initialize the RAG system from the sidebar to get started.")
        return
    
    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📚 Document Upload", "🔍 Query System", "📊 Analytics", "⚙️ Settings"])
    
    with tab1:
        st.header("📚 Document Upload")
        
        # File upload section
        st.subheader("Upload Documents")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            uploaded_files = st.file_uploader(
                "Choose files to upload",
                type=['pdf', 'docx', 'txt', 'csv', 'xlsx'],
                accept_multiple_files=True,
                help="Supported formats: PDF, DOCX, TXT, CSV, XLSX"
            )
        
        with col2:
            st.subheader("Language Settings")
            language_option = st.selectbox(
                "Document Language",
                ["Auto-detect"] + [f"{LanguageConfig.get_language_name(lang)} ({lang})" for lang in LanguageConfig.get_supported_languages()]
            )
            
            selected_language = None
            if language_option != "Auto-detect":
                selected_language = language_option.split("(")[1].split(")")[0]
        
        # Process uploaded files
        if uploaded_files and st.button("📥 Process Documents", type="primary"):
            with st.spinner("Processing documents..."):
                processed_docs = process_uploaded_files(uploaded_files, selected_language)
                
                if processed_docs:
                    # Add documents to RAG system
                    documents_for_rag = []
                    for doc in processed_docs:
                        documents_for_rag.append({
                            'text': doc['text'],
                            'language': doc['language'],
                            'metadata': {
                                'file_name': doc['file_name'],
                                'file_size': doc['file_size'],
                                'language_confidence': doc.get('language_confidence', 1.0)
                            }
                        })
                    
                    # Add to RAG system
                    result = st.session_state.rag_system.add_documents(documents_for_rag)
                    
                    if result['status'] == 'success':
                        st.success(f"✅ Successfully processed {result['documents_processed']} documents with {result['total_chunks']} chunks!")
                    else:
                        st.error(f"❌ Error processing documents: {result}")
        
        # Display processed documents
        if st.session_state.documents_processed:
            st.subheader("📋 Processed Documents")
            
            for i, doc in enumerate(st.session_state.documents_processed):
                with st.expander(f"📄 {doc['file_name']} ({doc.get('language', 'unknown')})"):
                    col1, col2 = st.columns([1, 2])
                    
                    with col1:
                        st.write(f"**Language:** {doc.get('language', 'unknown')}")
                        st.write(f"**Size:** {doc['file_size']} bytes")
                        st.write(f"**Text Length:** {len(doc['text'])} characters")
                    
                    with col2:
                        st.text_area(f"Text Preview", doc['text'][:500] + "..." if len(doc['text']) > 500 else doc['text'], height=150, key=f"preview_{i}")
    
    with tab2:
        st.header("🔍 Query System")
        
        # Query interface
        col1, col2 = st.columns([3, 1])
        
        with col1:
            query_text = st.text_area(
                "Enter your question",
                placeholder="Ask a question in any supported language...",
                height=100
            )
        
        with col2:
            st.subheader("Response Language")
            target_language = st.selectbox(
                "Choose response language",
                [f"{LanguageConfig.get_language_name(lang)} ({lang})" for lang in LanguageConfig.get_supported_languages()],
                index=0
            )
            target_lang_code = target_language.split("(")[1].split(")")[0]
            
            top_k = st.slider("Number of results", 1, 10, 5)
            similarity_threshold = st.slider("Similarity threshold", 0.0, 1.0, 0.5, 0.1)
        
        # Execute query
        if query_text and st.button("🔍 Search", type="primary"):
            with st.spinner("Searching..."):
                result = st.session_state.rag_system.query(
                    query_text, 
                    target_lang_code, 
                    top_k, 
                    similarity_threshold
                )
                
                # Add to query history
                st.session_state.query_history.append({
                    'timestamp': datetime.now(),
                    'query': query_text,
                    'target_language': target_lang_code,
                    'result': result
                })
                
                # Display results
                if 'error' not in result:
                    st.subheader("📝 Response")
                    st.markdown(f"**Query Language:** {result['query_language']} (confidence: {result['query_confidence']:.2f})")
                    st.markdown(f"**Target Language:** {target_lang_code}")
                    
                    # Display response
                    st.markdown("### Answer")
                    st.write(result['response'])
                    
                    # Display retrieved documents
                    if result['retrieved_documents']:
                        st.subheader(f"📚 Retrieved Documents ({len(result['retrieved_documents'])})")
                        
                        for i, doc in enumerate(result['retrieved_documents']):
                            with st.expander(f"Document {i+1} (Similarity: {doc['similarity']:.3f})"):
                                st.write(f"**Language:** {doc['language']}")
                                st.write(f"**Similarity Score:** {doc['similarity']:.3f}")
                                st.text_area(f"Content", doc['text'], height=150, key=f"doc_{i}")
                else:
                    st.error(f"❌ Error: {result['error']}")
        
        # Query history
        if st.session_state.query_history:
            st.subheader("📜 Query History")
            
            for i, history_item in enumerate(reversed(st.session_state.query_history[-5:])):  # Show last 5
                with st.expander(f"Query {len(st.session_state.query_history) - i}: {history_item['query'][:50]}..."):
                    st.write(f"**Time:** {history_item['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}")
                    st.write(f"**Query:** {history_item['query']}")
                    st.write(f"**Target Language:** {history_item['target_language']}")
                    
                    if 'error' not in history_item['result']:
                        st.write(f"**Results Found:** {history_item['result']['total_results']}")
                        st.write("**Response:**")
                        st.write(history_item['result']['response'])
    
    with tab3:
        st.header("📊 Analytics")
        
        # System statistics
        st.subheader("📈 System Statistics")
        display_statistics()
        
        # Language distribution chart
        if st.session_state.documents_processed:
            st.subheader("🌍 Language Distribution")
            chart = create_language_distribution_chart()
            if chart:
                st.plotly_chart(chart, use_container_width=True)
        
        # Query analytics
        if st.session_state.query_history:
            st.subheader("🔍 Query Analytics")
            
            # Create query analytics
            query_df = pd.DataFrame([
                {
                    'timestamp': item['timestamp'],
                    'query_language': item['result'].get('query_language', 'unknown'),
                    'target_language': item['target_language'],
                    'results_count': item['result'].get('total_results', 0)
                }
                for item in st.session_state.query_history
            ])
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Query language distribution
                lang_counts = query_df['query_language'].value_counts()
                fig1 = px.bar(x=lang_counts.index, y=lang_counts.values, 
                             title="Query Language Distribution")
                st.plotly_chart(fig1, use_container_width=True)
            
            with col2:
                # Results count over time
                fig2 = px.line(query_df, x='timestamp', y='results_count', 
                              title="Results Count Over Time")
                st.plotly_chart(fig2, use_container_width=True)
    
    with tab4:
        st.header("⚙️ Settings")
        
        st.subheader("System Configuration")
        
        # Model information
        if st.session_state.rag_system:
            stats = st.session_state.rag_system.get_statistics()
            model_info = stats['embedding_model']
            
            st.write(f"**Embedding Model:** {model_info['model_name']}")
            st.write(f"**Embedding Dimension:** {model_info['embedding_dimension']}")
            st.write(f"**Device:** {model_info['device']}")
            st.write(f"**Vector Database Path:** {stats['vector_db_path']}")
        
        # Export functionality
        st.subheader("📤 Export Data")
        
        if st.button("Export Database Info"):
            if st.session_state.rag_system:
                export_path = f"database_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                success = st.session_state.rag_system.export_database_info(export_path)
                
                if success:
                    st.success(f"✅ Database exported to: {export_path}")
                    
                    # Offer download
                    with open(export_path, 'r', encoding='utf-8') as f:
                        st.download_button(
                            label="📥 Download Export",
                            data=f.read(),
                            file_name=export_path,
                            mime="application/json"
                        )
                else:
                    st.error("❌ Export failed")
        
        # System reset
        st.subheader("🔄 System Reset")
        
        if st.button("Reset System", type="secondary"):
            st.session_state.rag_system = None
            st.session_state.documents_processed = []
            st.session_state.query_history = []
            st.rerun()

if __name__ == "__main__":
    main()



