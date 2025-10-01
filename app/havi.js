
const crypto = require('crypto');

// Helper function to generate random vectors for LSH planes
function generateRandomVector(dim) {
    const vec = new Array(dim);
    for (let i = 0; i < dim; i++) {
        // Generate random numbers from a standard normal distribution (mean 0, variance 1)
        // This is a common practice for LSH projection vectors
        let u = 0, v = 0;
        while (u === 0) u = Math.random(); //Converting [0,1) to (0,1)
        while (v === 0) v = Math.random();
        vec[i] = Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
    }
    return vec;
}

// Helper function to calculate dot product
function dot(v1, v2) {
    let sum = 0;
    for (let i = 0; i < v1.length; i++) {
        sum += v1[i] * v2[i];
    }
    return sum;
}

/**
 * LSH (Locality-Sensitive Hashing) class for generating hashes of vectors.
 */
class LSH {
    /**
     * @param {number} dim The dimension of the vectors.
     * @param {number} numTables The number of hash tables.
     * @param {number} numHashes The number of hash functions per table.
     */
    constructor(dim, numTables, numHashes) {
        this.dim = dim;
        this.numTables = numTables;
        this.numHashes = numHashes;
        this.projectionVectors = [];

        // Generate random projection vectors for each hash function in each table
        for (let i = 0; i < numTables; i++) {
            const tableHashes = [];
            for (let j = 0; j < numHashes; j++) {
                tableHashes.push(generateRandomVector(dim));
            }
            this.projectionVectors.push(tableHashes);
        }
    }

    /**
     * Computes the LSH hashes for a given vector across all hash tables.
     * @param {number[]} vector The input vector.
     * @returns {string[]} An array of hash strings, one for each hash table.
     */
    getHash(vector) {
        const hashes = [];
        for (let i = 0; i < this.numTables; i++) {
            let tableHash = '';
            for (let j = 0; j < this.numHashes; j++) {
                // The hash is '1' if the dot product is non-negative, and '0' otherwise.
                const hashBit = dot(vector, this.projectionVectors[i][j]) >= 0 ? '1' : '0';
                tableHash += hashBit;
            }
            hashes.push(tableHash);
        }
        return hashes;
    }
}

/**
 * Generates a specified number of random vectors.
 * @param {number} numVectors The number of vectors to generate.
 * @param {number} dim The dimension of each vector.
 * @returns {number[][]} An array of random vectors.
 */
function generateVectors(numVectors, dim) {
    const vectors = [];
    for (let i = 0; i < numVectors; i++) {
        const vector = [];
        for (let j = 0; j < dim; j++) {
            vector.push(Math.random());
        }
        vectors.push(vector);
    }
    return vectors;
}

const { Worker } = require('worker_threads');
const { openDB } = require('indexeddb-js');
const os = require('os');
const { LRUCache } = require('lru-cache');

// Helper function for Euclidean distance
function euclideanDistance(v1, v2) {
    let sum = 0;
    for (let i = 0; i < v1.length; i++) {
        sum += (v1[i] - v2[i]) ** 2;
    }
    return Math.sqrt(sum);
}

/**
 * Builds the LSH index asynchronously using worker threads and stores it in IndexedDB.
 * @param {number[][]} vectors The array of vectors to index.
 * @param {LSH} lsh The LSH instance.
 * @param {string} dbName The name of the IndexedDB database.
 * @returns {Promise<void>}
 */
async function buildAsyncBuckets(vectors, lsh, dbName = 'HAVI_DB') {
    const numWorkers = os.cpus().length;
    const numVectors = vectors.length;
    const chunkSize = Math.ceil(numVectors / numWorkers);
    const workerPromises = [];

    console.log(`Starting index build with ${numWorkers} workers...`);

    // 1. Setup IndexedDB
    const objectStoreNames = Array.from({ length: lsh.numTables }, (_, i) => `table_${i}`);
    const db = await openDB(dbName, 1, {
        upgrade(db) {
            console.log('Creating object stores...');
            for (const storeName of objectStoreNames) {
                if (!db.objectStoreNames.contains(storeName)) {
                    // The key will be the hash, and the value will be an array of vector IDs.
                    db.createObjectStore(storeName, { autoIncrement: false });
                }
            }
            if (!db.objectStoreNames.contains('vectors')) {
                 // Store original vectors with their IDs
                db.createObjectStore('vectors', { keyPath: 'id', autoIncrement: false });
            }
        },
    });

    // 2. Create and run workers
    for (let i = 0; i < numWorkers; i++) {
        const start = i * chunkSize;
        const end = Math.min(start + chunkSize, numVectors);
        if (start >= end) continue;

        const workerData = {
            vectors: vectors.slice(start, end),
            dim: lsh.dim,
            numTables: lsh.numTables,
            numHashes: lsh.numHashes,
        };

        const promise = new Promise((resolve, reject) => {
            const worker = new Worker('./havi.worker.js', { workerData });
            worker.on('message', resolve);
            worker.on('error', reject);
            worker.on('exit', (code) => {
                if (code !== 0) reject(new Error(`Worker stopped with exit code ${code}`));
            });
        });
        workerPromises.push(promise);
    }

    // 3. Collect results and write to IndexedDB
    const results = await Promise.all(workerPromises);
    const allHashedVectors = results.flat();

    console.log('Workers finished. Writing to IndexedDB...');

    const tx = db.transaction([...objectStoreNames, 'vectors'], 'readwrite');
    const bucketStores = objectStoreNames.map(name => tx.objectStore(name));
    const vectorStore = tx.objectStore('vectors');

    // Store the original vectors first
    for (let i = 0; i < vectors.length; i++) {
        await vectorStore.put({ id: i, vector: vectors[i] });
    }

    // Build the hash-to-vectorID mapping
    const hashToVectorIds = {}; // { "table_0_hash_..." : [id1, id2, ...] }

    for (let i = 0; i < allHashedVectors.length; i++) {
        const hashedVector = allHashedVectors[i];
        const vectorId = hashedVector.id + (i * chunkSize); // Adjust ID based on chunk

        for (let tableIndex = 0; tableIndex < lsh.numTables; tableIndex++) {
            const hash = hashedVector.hashes[tableIndex];
            const key = `table_${tableIndex}_${hash}`;
            if (!hashToVectorIds[key]) {
                hashToVectorIds[key] = [];
            }
            hashToVectorIds[key].push(vectorId);
        }
    }

    // Batch write to bucket stores
    for (const storeName of objectStoreNames) {
        const store = tx.objectStore(storeName);
        for (const key in hashToVectorIds) {
            if (key.startsWith(storeName)) {
                const hash = key.substring(storeName.length + 1);
                const ids = hashToVectorIds[key];
                // Append to existing IDs if any
                const existing = await store.get(hash) || [];
                await store.put([...existing, ...ids], hash);
            }
        }
    }

    await tx.done;
    console.log('Index build complete.');
    db.close();
}

/**
 * HAVI (Hierarchical Asynchronous Vector Index) for fast vector search.
 */
class HAVI {
    /**
     * @param {LSH} lsh The LSH instance used for indexing.
     * @param {string} dbName The name of the IndexedDB database.
     * @param {object} [cacheOptions] Options for the LRU cache.
     */
    constructor(lsh, dbName = 'HAVI_DB', cacheOptions = { max: 100 }) {
        this.lsh = lsh;
        this.dbName = dbName;
        this.cache = new LRUCache(cacheOptions);
        this.db = null; // DB connection will be managed internally
    }

    async _getDB() {
        if (!this.db) {
            const objectStoreNames = Array.from({ length: this.lsh.numTables }, (_, i) => `table_${i}`);
            this.db = await openDB(this.dbName, 1, {
                upgrade(db) {
                    // This assumes the DB is already created by buildAsyncBuckets
                    // If not, we could add creation logic here as a fallback.
                    console.log('Opening existing DB...');
                }
            });
        }
        return this.db;
    }

    /**
     * Searches for the k-nearest neighbors to a query vector.
     * @param {number[]} queryVector The vector to search for.
     * @param {number} k The number of nearest neighbors to return.
     * @returns {Promise<{id: number, vector: number[], distance: number}[]>}
     */
    async search(queryVector, k) {
        const queryHashes = this.lsh.getHash(queryVector);
        const cacheKey = queryHashes.join('|');

        // 1. Check cache first
        if (this.cache.has(cacheKey)) {
            console.log('Cache hit!');
            const candidates = this.cache.get(cacheKey);
            // We still need to sort by distance to the *current* query vector
            return this._findKnnFromCandidates(queryVector, k, candidates);
        }

        console.log('Cache miss. Fetching from DB...');

        // 2. Cache miss: fetch candidate vectors from IndexedDB
        const db = await this._getDB();
        const objectStoreNames = Array.from({ length: this.lsh.numTables }, (_, i) => `table_${i}`);
        const tx = db.transaction([...objectStoreNames, 'vectors'], 'readonly');
        
        const candidateIds = new Set();
        for (let i = 0; i < this.lsh.numTables; i++) {
            const store = tx.objectStore(`table_${i}`);
            const ids = await store.get(queryHashes[i]);
            if (ids) {
                ids.forEach(id => candidateIds.add(id));
            }
        }

        const vectorStore = tx.objectStore('vectors');
        const candidateVectors = [];
        for (const id of candidateIds) {
            const record = await vectorStore.get(id);
            if (record) {
                candidateVectors.push(record);
            }
        }

        await tx.done;

        if (candidateVectors.length === 0) {
            return [];
        }

        // 3. Dynamic Structure: For simplicity, we treat the combined bucket as the structure.
        // A more complex implementation would build a cluster tree or graph here.
        console.log(`Found ${candidateVectors.length} candidates. Performing k-NN search.`);

        // 4. Find k-NN from candidates and cache the result
        const nearest = this._findKnnFromCandidates(queryVector, k, candidateVectors);

        // Cache the candidates for future queries with the same hash pattern
        this.cache.set(cacheKey, candidateVectors);

        return nearest;
    }

    /**
     * Helper to perform exact k-NN search on a set of candidate vectors.
     * @private
     */
    _findKnnFromCandidates(queryVector, k, candidates) {
        const distances = candidates.map(candidate => ({
            ...candidate,
            distance: euclideanDistance(queryVector, candidate.vector),
        }));

        distances.sort((a, b) => a.distance - b.distance);

        return distances.slice(0, k);
    }

    close() {
        if (this.db) {
            this.db.close();
            this.db = null;
        }
    }
}

module.exports = { LSH, generateVectors, buildAsyncBuckets, HAVI, euclideanDistance };

