# 🧠 Watsonx.ai RAG-based PDF Q&A Chatbot

This project is a Retrieval-Augmented Generation (RAG) chatbot built with:
- **IBM Watsonx.ai** (LLM & embeddings)
- **LangChain**
- **Gradio** for the UI

## 🚀 Features
- Upload a PDF and ask any question.
- Uses Watsonx.ai for context-aware answers.
- Simple Gradio interface.

## 🛠️ Setup
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
python -m venv myenv
myenv\Scripts\activate  # or source myenv/bin/activate
pip install -r requirements.txt
python qabot.py
