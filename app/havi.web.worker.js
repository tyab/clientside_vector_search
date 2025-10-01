import { LSH } from './havi.web.js';

self.onmessage = (event) => {
    const { vectors, lshParams } = event.data;

    // Pass LSH parameters from the main thread and reconstruct the LSH instance
    const lsh = LSH.fromJSON(lshParams);

    // Process each vector record and compute its hashes
    const hashedVectors = vectors.map(record => {
        return {
            id: record.id, // Pass through the original vector ID
            hashes: lsh.getHash(record.vector)
        };
    });

    // Send the result back to the main thread
    self.postMessage(hashedVectors);
};