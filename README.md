# Client-Side Vector Search Engine

## 1. Project Overview

This project is a high-performance vector search engine that operates entirely on the **client-side** (in the browser). It showcases the power of modern web technologies like WebGPU, Web Workers, and IndexedDB to perform complex machine learning tasks without a server-side backend.

The repository includes two main demonstrations:

1.  **Image Similarity Search:** Find visually similar images from a large local folder based on their content.
2.  **RAG (Retrieval-Augmented Generation):** Perform question-answering on a large body of text by combining local vector search with a Large Language Model (LLM) like Gemini.

---

## 2. Demos

### Prerequisites

- Node.js (v20.13.1 or higher recommended) and npm must be installed.
- A modern web browser that supports WebGPU (e.g., Chrome, Edge).

### Initial Setup

All demos run from the `app` directory. First, install the necessary dependencies.

```bash
# Navigate to the app directory
cd app

# Install dependencies
npm install
```

### Demo 1: Image Similarity Search

This demo calculates feature vectors from a local image folder using the DINOv3 model and builds a searchable index in the browser. It uses a custom Approximate Nearest Neighbor (ANN) algorithm, **HAVI (Hybrid Approximate Vector Index)** – originally proposed by Gemini and developed collaboratively – to find similar images instantly.

#### Model Preparation

This demo requires a DINOv3 model in ONNX format.

1.  **Install Python Dependencies:**
    In the **project root** directory, install the required Python libraries.

    ```bash
    pip install -r requirements.txt
    ```

2.  **Download and Convert the Model:**
    Download the DINOv3 model from Hugging Face and run the conversion script.
    ```bash
    # Run from the project root directory
    python scripts/convert_to_onnx.py
    ```
    This will convert the model and save it as `app/model_fp16.onnx`.

#### Running the Demo

1.  **Build the Application:**
    Inside the `app` directory, run the build script. This bundles all necessary JavaScript and worker files.

    ```bash
    # Run inside the app directory
    npm run build
    ```

2.  **Start the Server:**
    Start the local web server.

    ```bash
    # Run inside the app directory
    npm start
    ```

3.  **Access the Application:**
    Open a web browser and navigate to:
    > `http://localhost:8000/`

---

### Demo 2: RAG (Retrieval-Augmented Generation)

This demo implements a full client-side RAG pipeline. It takes a large body of text, creates a vector index in the browser using a text embedding model, and uses it to find relevant context to answer user questions via the Gemini API.

#### Running the Demo

This demo shares the same build process and server as the Image Similarity Search demo.

1.  **Build and Start the Server:**
    If you haven't already, follow the "Initial Setup", "Build the Application", and "Start the Server" steps from Demo 1.

2.  **Access the Application:**
    Open a web browser and navigate to:
    > `http://localhost:8000/rag`

#### How to Use

1.  **Provide Knowledge Base:** Paste a large body of text (e.g., a Wikipedia article) into the first text area.
2.  **Create Index:** Click the "Create Index" button. The browser will download a text embedding model (`Xenova/all-MiniLM-L6-v2`), split your text into chunks, and create a searchable vector index in IndexedDB.
3.  **Provide API Key:** Enter your Google AI (Gemini) API key.
4.  **Ask a Question:** Ask a question related to the text you provided and click "Ask". The application will then find relevant chunks from your text, combine them with your question, and use the Gemini API to generate an answer.

---

## 3. Core Technologies & Architecture

- **Frontend:** Vanilla JavaScript, HTML, CSS
- **Build Tool:** `esbuild` (via `npm` scripts) for bundling modules.
- **Web Server:** Node.js + Express (serves static files with required security headers for WebGPU/WASM).
- **ML Models:**
  - **Image:** DINOv3-convnext-tiny (ONNX)
  - **Text:** `Xenova/all-MiniLM-L6-v2` (ONNX)
- **Inference Engine:** ONNX Runtime for Web (with WebGPU and WASM backends).
- **Storage:** IndexedDB for storing all feature vectors and the LSH index.

---

## 4. Key Features & Achievements

- **Efficient and Stable Indexing:** A crash-free, sequential batch processing method suitable for large datasets, enabling users to build and update their image index dynamically.
- **High-Performance ANN Search:** Implementation of the proprietary **HAVI (Hybrid Approximate Vector Index)** – an algorithm proposed by Gemini and developed collaboratively – which achieves a balance of high recall and speed through Multi-Probe LSH.
- **GPU-Accelerated Similarity Calculation:** The final ranking process is accelerated by offloading vector distance calculations to the GPU using WebGPU, with a fallback to CPU parallel computation via Web Workers.
- **Modern Development Environment:** A modern build pipeline using `npm` and `esbuild`, and a secure development server using `Express`.

---

## 5. Next Steps

- **UI/UX Improvements**: Detailed progress indicators during indexing, and improved display of search results. A resume function for interrupted indexing.
- **Further WebGPU Utilization**: Explore advanced memory management to handle the loading of candidate vectors from IndexedDB directly on the GPU.
- **Index Sharing Feature**: Further refinement of the functionality to export and import the created index as a file.
