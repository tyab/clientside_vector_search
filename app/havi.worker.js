
const { parentPort, workerData } = require('worker_threads');
const { LSH } = require('./havi.js');

// Get data from the main thread
const { vectors, dim, numTables, numHashes } = workerData;

// Re-create the LSH instance with the same parameters
const lsh = new LSH(dim, numTables, numHashes);

// Process each vector and compute its hashes
const hashedVectors = vectors.map((vector, index) => ({
    id: index, // Keep track of the original vector index
    vector: vector,
    hashes: lsh.getHash(vector)
}));

// Send the result back to the main thread
parentPort.postMessage(hashedVectors);
