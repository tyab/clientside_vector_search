const express = require('express');
const path = require('path');
const app = express();
const port = 8000;

// Add COOP and COEP headers for WebGPU/WASM requirements
app.use((req, res, next) => {
    res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
    res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
    next();
});

// Serve the bundled javascript and wasm files from the 'dist' directory
app.use('/dist', express.static(path.join(__dirname, 'dist')));

// Serve the main page
app.get('/', (req, res) => {
    res.sendFile(path.join(__dirname, 'index.html'));
});

// Serve the RAG sample page
app.get('/rag', (req, res) => {
    res.sendFile(path.join(__dirname, 'rag.html'));
});

// Serve other required assets like css and models
app.get('/style.css', (req, res) => {
    res.sendFile(path.join(__dirname, 'style.css'));
});

app.get(/.+\.onnx$/, (req, res) => {
    // Basic security check to prevent directory traversal
    if (req.path.includes('..')) {
        return res.status(400).send('Invalid path');
    }
    res.sendFile(path.join(__dirname, req.path));
});


app.listen(port, () => {
    console.log(`Server running at http://localhost:${port}`);
    console.log('Serving only necessary files (index.html, style.css, .onnx models, and /dist content).');
    console.log('Source code is not exposed.');
});
