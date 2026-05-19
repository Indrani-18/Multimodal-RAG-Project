# Multimodal RAG AI System

This project is a complete Multimodal Retrieval-Augmented Generation (RAG) application that can understand and answer questions from PDFs containing:

- Text
- Images
- Charts
- Tables
- Diagrams

The system uses:
- PyMuPDF for PDF extraction
- LangChain for intelligent chunking
- BLIP for image captioning
- ChromaDB for persistent vector storage
- OpenAI GPT for answer generation
- Gradio for interactive UI

Users can upload PDFs and ask natural language questions about the document contents.