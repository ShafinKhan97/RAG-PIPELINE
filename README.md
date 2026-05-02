# RAG Document Q&A System

A web application that allows users to upload PDF documents and ask questions about their content. The system uses Retrieval-Augmented Generation (RAG) to ensure that the AI answers *only* from the provided document, complete with source citations.

## Features
- PDF Upload and Processing
- Chat interface for asking questions
- Source citations for every AI response
- Local vector database (ChromaDB)
- Conversation history tracking

## Setup Instructions

1. **Clone or Download the Repository**
2. **Create a Virtual Environment (Optional but Recommended)**
   ```bash
   python -m venv venv
   # On Windows use: venv\Scripts\activate
   # On macOS/Linux use: source venv/bin/activate
   ```
3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```
4. **Configuration**
   - Copy `.env.example` to `.env`:
     ```bash
     copy .env.example .env # On Windows
     # cp .env.example .env # On macOS/Linux
     ```
   - Edit the `.env` file and add your `OPENAI_API_KEY`. If you don't have one, you can adapt the code to use local LLMs via LangChain.

## Running the Application

1. **Start the Streamlit App**
   ```bash
   streamlit run app.py
   ```
2. **Access the App**
   - Open your web browser and navigate to `http://localhost:8501`.

## Usage
1. Upload a PDF file using the sidebar.
2. Wait for the processing to complete (the system will chunk and embed the document).
3. Start asking questions in the chat interface!
