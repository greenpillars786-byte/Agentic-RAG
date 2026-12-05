# Agentic RAG (Autonomous ReAct Decision Loop)

## Overview
This repository implements **Approach 2: Agentic RAG**, an iterative tool-calling Retrieval-Augmented Generation system built with LangGraph, LangChain, ChromaDB, HuggingFace Embeddings, and Groq.

### Architecture
$$C_{t+1} = C_t \cup R(q_t), \quad t = 0, 1, \dots, T-1$$
1. **Indexing:** Documents are chunked via `RecursiveCharacterTextSplitter`, embedded with `sentence-transformers/all-MiniLM-L6-v2`, and indexed in `ChromaDB`.
2. **Retriever as a Tool:** The ChromaDB retriever is wrapped in a `@tool` function (`search_knowledge_base`) accessible to the LLM.
3. **Autonomous ReAct Agent:** Managed by LangGraph (`create_react_agent`) using `openai/gpt-oss-120b` via Groq. The agent decomposes multi-part questions, executes multiple targeted vector searches, and synthesizes a unified answer with source citations.

## Dependencies
- `langgraph`, `langchain`, `langchain-community`
- `langchain-chroma`, `chromadb`
- `langchain-huggingface`, `sentence-transformers`
- `langchain-groq`

## Setup & Execution Steps
1. Open `Agentic_RAG.ipynb` in **Google Colab**.
2. Run **Cell 1** to install `langgraph` and required RAG packages.
3. Run **Cell 2** and enter your **Groq API Key** (`gsk_...`) in the secure prompt box.
4. Inspect `=== AGENT EXECUTION TRACE ===` to observe autonomous multi-query tool invocations followed by `=== FINAL AGENTIC RESPONSE ===`.
