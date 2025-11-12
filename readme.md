# 🤖 Gemini RAG + Vision Flask App

A simple **Flask web app** that combines **Google Gemini (Generative AI)** for both **text (RAG)** and **image understanding (Vision)**.  
It allows you to upload PDFs or text documents for knowledge extraction, upload images for OCR-like analysis, and ask intelligent questions from either source — or both!

---

## 🚀 Features

- 📄 Upload **PDF** or **text files** for document-based Q&A  
- 🧠 Uses **Gemini embeddings** + **FAISS** for semantic search  
- 🖼️ Upload images — Gemini extracts readable text  
- ❓ Ask questions using **document**, **image**, or **both**  
- 💾 Automatically saves and reloads local vector database  

---

## 🧰 Tech Stack

| Component | Description |
|------------|-------------|
| **Backend** | Flask |
| **AI Model** | `gemini-2.5-flash` |
| **Embeddings** | `models/text-embedding-004` |
| **Vector DB** | FAISS |
| **File Types** | PDF, TXT, JPG, PNG, WEBP |