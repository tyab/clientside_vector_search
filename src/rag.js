import { pipeline } from '@xenova/transformers';
import { GoogleGenerativeAI } from '@google/generative-ai';
import { VectorDatabase } from './index.js';

// --- DOM Elements ---
const knowledgeBaseInput = document.getElementById('knowledge-base');
const indexButton = document.getElementById('index-button');
const progressContainer = document.getElementById('progress-container');
const progressBarInner = document.getElementById('progress-bar-inner');
const searchSection = document.getElementById('search-section');
const apiKeyInput = document.getElementById('api-key');
const questionInput = document.getElementById('question');
const askButton = document.getElementById('ask-button');
const answerDiv = document.getElementById('answer');
const logsDiv = document.getElementById('logs');

// --- State & Logging ---
let vectorDb;

function log(message) {
    console.log(message);
    logsDiv.innerHTML += `<div>${new Date().toLocaleTimeString()}: ${message}</div>`;
    logsDiv.scrollTop = logsDiv.scrollHeight;
}

function updateProgress(value, max = 100, text = '') {
    const percent = Math.round((value / max) * 100);
    progressBarInner.style.width = `${percent}%`;
    progressBarInner.textContent = text || `${percent}%`;
}

// --- Core Classes ---

// Singleton class to manage the embedding pipeline
class EmbeddingPipeline {
    static task = 'feature-extraction';
    static model = 'Xenova/all-MiniLM-L6-v2'; // 384 dimensions
    static instance = null;

    static async getInstance(progress_callback = null) {
        if (this.instance === null) {
            log('Loading embedding model... (may take a while on first run)');
            this.instance = pipeline(this.task, this.model, { progress_callback });
        }
        const model = await this.instance;
        log('Embedding model loaded.');
        return model;
    }
}

// --- Main Functions ---

async function handleIndexing() {
    indexButton.disabled = true;
    log('Starting indexing process...');

    const knowledgeText = knowledgeBaseInput.value;
    if (!knowledgeText) {
        log('Error: Knowledge base is empty.');
        indexButton.disabled = false;
        return;
    }

    // 1. Chunk the text
    log('Splitting text into chunks...');
    const chunks = knowledgeText.split(/\n\s*\n/).filter(c => c.trim().length > 10);
    log(`Created ${chunks.length} chunks.`);
    if (chunks.length === 0) {
        log('Error: Could not create any text chunks. Try adding more text or checking the format.');
        indexButton.disabled = false;
        return;
    }

    progressContainer.classList.remove('hidden');
    updateProgress(0, 100, 'Loading model...');

    // 2. Embed the chunks
    const extractor = await EmbeddingPipeline.getInstance((progress) => {
        if (progress.status === 'progress') {
            const percent = Math.round(progress.progress);
            updateProgress(percent, 100, `Downloading model... ${percent}%`);
        }
    });

    log('Embedding text chunks...');
    const vectors = [];
    for (let i = 0; i < chunks.length; i++) {
        const chunk = chunks[i];
        const vector = await extractor(chunk, { pooling: 'mean', normalize: true });
        vectors.push({ id: i, vector: vector.data, text: chunk });
        updateProgress(i + 1, chunks.length, `Embedding chunk ${i + 1}/${chunks.length}`);
    }
    log('All chunks embedded.');

    // 3. Index the vectors
    log('Initializing VectorDatabase...');
    vectorDb = new VectorDatabase({
        vectorSize: 384,
        vectorDbName: 'RagVectorDB', // Use separate DB for RAG
        onLog: log,
        onProgress: (p) => {
            if (p.value && p.max) {
                updateProgress(p.value, p.max, `Indexing... ${p.value}/${p.max}`);
            }
        }
    });
    await vectorDb.init();

    log('Building vector index in IndexedDB...');
    await vectorDb.indexVectors(vectors);
    log('Indexing complete!');

    progressContainer.classList.add('hidden');
    searchSection.classList.remove('hidden');
    indexButton.disabled = false;
}

async function handleAskQuestion() {
    askButton.disabled = true;
    answerDiv.textContent = 'Thinking...';
    log('Asking question...');

    const apiKey = apiKeyInput.value;
    const question = questionInput.value;

    if (!apiKey) {
        log('Error: Gemini API Key is missing.');
        answerDiv.textContent = 'Please provide a Gemini API Key.';
        askButton.disabled = false;
        return;
    }
    if (!question) {
        log('Error: Question is empty.');
        answerDiv.textContent = 'Please ask a question.';
        askButton.disabled = false;
        return;
    }

    // 1. Embed the question
    log('Embedding question...');
    const extractor = await EmbeddingPipeline.getInstance();
    const queryEmbedding = await extractor(question, { pooling: 'mean', normalize: true });

    // 2. Search for relevant chunks
    log('Searching for relevant chunks...');
    // Use search() which handles hydration if available, or searchByVector and then format
    const results = await vectorDb.search(queryEmbedding.data, 5);
    log(`Found ${results.length} relevant chunks.`);

    // 3. Generate answer with LLM
    const context = results.map(r => r.text).join('\n\n---\n\n');
    const prompt = `Based on the following context, answer the user's question.\n\nContext:\n${context}\n\nQuestion: ${question}\n\nAnswer:`;

    log('Generating answer with Gemini...');
    try {
        const genAI = new GoogleGenerativeAI(apiKey);
        const model = genAI.getGenerativeModel({ model: "gemini-pro"});
        const result = await model.generateContent(prompt);
        const response = await result.response;
        const text = response.text();
        
        answerDiv.textContent = text;
        log('Answer generated.');
    } catch (error) {
        log(`Error during generation: ${error.message}`);
        answerDiv.textContent = `An error occurred: ${error.message}`;
        console.error(error);
    }

    askButton.disabled = false;
}

// --- Entry Point ---

document.addEventListener('DOMContentLoaded', () => {
    indexButton.addEventListener('click', handleIndexing);
    askButton.addEventListener('click', handleAskQuestion);
    log('RAG sample page initialized.');
});
