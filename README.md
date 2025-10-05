# Client-Side Image Similarity Search Engine

## 1. Project Overview

This project is an advanced image similarity search engine that operates entirely on the client-side. It is designed for **efficient index building and dynamic updates** directly in the browser, minimizing user friction without any server-side processing.

When a user selects a local image folder, the browser reads the images, calculates feature vectors using the DINOv3 model, and builds an index in IndexedDB. For searching, it utilizes a proprietary Approximate Nearest Neighbor (ANN) search algorithm, **HAVI (Hybrid Approximate Vector Index)**, developed for this project to rapidly narrow down candidates. The final similarity scores are then computed in parallel on the GPU.

## 2. Architecture Overview

- **Frontend:** Vanilla JavaScript, HTML, CSS
  - The `app` directory is structured as a Node.js project managed with `npm`.
  - `esbuild` is used to bundle JavaScript modules and WGSL shaders.
- **Web Server:** Node.js + Express
  - A custom server that adds the necessary headers for WebGPU and serves only essential files like `index.html` and the `dist` folder.
- **Machine Learning Model:** DINOv3-convnext-tiny (ONNX format)
- **Inference Engine:** ONNX Runtime for Web (WebGPU / WASM)
- **Storage:** IndexedDB
  - Stores all feature vectors and the LSH index for HAVI.
- **Indexing Pipeline:**
  - **Sequential Batch Processing:** A stable, sequential batch processing method has been established that can handle large datasets without crashing, designed for a smooth user experience during dynamic updates.

---

### **Search Pipeline: HAVI (Hybrid Approximate Vector Index)**

This is a unique search architecture developed in collaboration with Gemini specifically for this project. It is designed to achieve a balance of speed, accuracy, and a flexible search experience on the client-side.

#### **Stage 1: Candidate Selection (Multi-Probe LSH)**

- **Algorithm:** Employs Multi-Probe Locality-Sensitive Hashing (LSH).
- **Operation:** It searches for candidates not only from buckets with hashes that perfectly match the query vector but also from buckets containing "neighboring hashes" within a Hamming distance of 1.
- **Advantage:** This approach maintains the high speed of LSH while achieving a comprehensive search that can retrieve "near-miss" similar images whose hashes are slightly different.

#### **Stage 2: Final Ranking (Hybrid Parallel Computation)**

This is the most computationally intensive part of the search, determining the final top-k items from the candidate vectors.

1.  **Load Candidate Vectors (CPU):** Vector data is loaded from IndexedDB into CPU memory based on candidate IDs.
2.  **Similarity Calculation (GPU / CPU):**
    - **WebGPU (Preferred):** Similarity calculation (Euclidean distance) is offloaded to the GPU. This allows for highly parallelized computation.
    - **Web Worker (Fallback):** In environments where WebGPU is unavailable, it automatically switches to parallel computation using Web Workers to leverage the CPU's multi-core capabilities, preventing the UI from freezing.

---

## 3. Setup and Execution

### Model Preparation

This project uses the DINOv3 model converted to ONNX format.

1.  **Install Python Dependencies:**
    In the project root directory, install the required Python libraries.

    ```bash
    pip install -r requirements.txt
    ```

2.  **Download and Convert the Model:**
    Manually download the DINOv3 model (https://huggingface.co/facebook/dinov3-convnext-tiny-pretrain-lvd1689m) from the Hugging Face Hub and convert it to ONNX format (FP16) for web use. Run the following script:

    ```bash
    python scripts/convert_to_onnx.py
    ```

    By default, the model placed under `./models/` will be converted and saved as `app/model_fp16.onnx`.

### Prerequisites

- Node.js (v20.13.1 or higher recommended) and npm must be installed.

### Execution Steps

1.  **Install Dependencies:**
    Navigate to the `app` directory and install the necessary libraries.

    ```bash
    cd app
    npm install
    ```

2.  **Build the Application:**
    Bundle the JavaScript, WGSL shaders, and Workers. If you modify the code, you will need to run this command again.

    ```bash
    # Run inside the app directory
    npm run build
    ```

3.  **Start the Server:**
    Start the Node.js server.

    ```bash
    # Run inside the app directory
    npm start
    ```

4.  **Access the Application:**
    Open a web browser and navigate to the following address:
    `http://localhost:8000/`

## 4. Achievements

- **Modern Frontend Development Environment:** A modern build pipeline was constructed using `npm` and `esbuild`.
- **Secure Local Server:** A secure development server was implemented using `Express` to serve only necessary files.
- **Efficient and Stable Indexing:** Established a crash-free, sequential batch processing method suitable for large datasets (e.g., 1 million items), enabling users to build and update their image index dynamically with less stress.
- **High-Performance Approximate Nearest Neighbor Search:** Implemented the proprietary **HAVI (Hybrid Approximate Vector Index)**, developed in collaboration with Gemini, which achieves a balance of high recall and speed through Multi-Probe LSH.
- **Accelerated Similarity Calculation:**
  - The similarity calculation for the final ranking process is accelerated by offloading it to WebGPU.
  - Achieved a robust design that falls back to CPU parallel computation via Web Workers in environments where WebGPU is not available.

## 5. Next Steps

- **UI/UX Improvements**: Detailed progress indicators during indexing, and improved display of search results. A resume function for interrupted indexing.
- **Further WebGPU Utilization**: Explore advanced memory management and data layout to handle the "loading of candidate vectors from IndexedDB" process, currently handled by the CPU, on the GPU as well.
- **Index Sharing Feature**: Further refinement of the functionality to export and import the created index as a file.
