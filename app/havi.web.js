import { LRUCache } from 'lru-cache';
import distanceShader from './distance.wgsl';

// Helper function to generate random vectors for LSH planes
function generateRandomVector(dim) {
    const vec = new Array(dim);
    for (let i = 0; i < dim; i++) {
        let u = 0, v = 0;
        while (u === 0) u = Math.random();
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

// Helper function for Euclidean distance
export function euclideanDistance(v1, v2) {
    let sum = 0;
    for (let i = 0; i < v1.length; i++) {
        sum += (v1[i] - v2[i]) ** 2;
    }
    return Math.sqrt(sum);
}

/**
 * LSH (Locality-Sensitive Hashing) class for generating hashes of vectors.
 */
export class LSH {
    constructor(dim, numTables, numHashes) {
        this.dim = dim;
        this.numTables = numTables;
        this.numHashes = numHashes;
        this.projectionVectors = [];

        for (let i = 0; i < numTables; i++) {
            const tableHashes = [];
            for (let j = 0; j < numHashes; j++) {
                tableHashes.push(generateRandomVector(dim));
            }
            this.projectionVectors.push(tableHashes);
        }
    }

    getHash(vector) {
        const hashes = [];
        for (let i = 0; i < this.numTables; i++) {
            let tableHash = '';
            for (let j = 0; j < this.numHashes; j++) {
                const hashBit = dot(vector, this.projectionVectors[i][j]) >= 0 ? '1' : '0';
                tableHash += hashBit;
            }
            hashes.push(tableHash);
        }
        return hashes;
    }

    toJSON() {
        return {
            dim: this.dim,
            numTables: this.numTables,
            numHashes: this.numHashes,
            projectionVectors: this.projectionVectors
        };
    }

    static fromJSON(data) {
        const lsh = new LSH(data.dim, data.numTables, data.numHashes);
        lsh.projectionVectors = data.projectionVectors;
        return lsh;
    }
}

function openDB(dbName, version, upgradeCallback) {
    return new Promise((resolve, reject) => {
        const request = indexedDB.open(dbName, version);
        request.onerror = (event) => reject(`IndexedDB error: ${event.target.errorCode}`);
        request.onsuccess = (event) => resolve(event.target.result);
        if (upgradeCallback) {
            request.onupgradeneeded = (event) => upgradeCallback(event.target.result, event);
        }
    });
}

/**
 * Builds the LSH index asynchronously using web workers and stores it in IndexedDB.
 * @param {Array<{id: any, vector: number[]}>} vectors The array of vector records to index.
 * @param {LSH} lsh The LSH instance.
 * @param {string} dbName The name of the IndexedDB database.
 * @param {(progress: {processed: number, total: number}) => void} onProgress Callback for progress updates.
 * @returns {Promise<void>} 
 */
export async function buildAsyncBuckets(vectors, lsh, dbName = 'HAVI_DB', onProgress, append = false) {
    const numWorkers = navigator.hardwareConcurrency || 4;
    const numVectors = vectors.length;
    const chunkSize = Math.ceil(numVectors / numWorkers);
    const workerPromises = [];

    // 1. Setup IndexedDB
    const objectStoreNames = Array.from({ length: lsh.numTables }, (_, i) => `table_${i}`);
    const db = await openDB(dbName, 1, (db) => {
        console.log('Upgrading HAVI DB and creating object stores...');
        for (const storeName of objectStoreNames) {
            if (!db.objectStoreNames.contains(storeName)) {
                db.createObjectStore(storeName, { autoIncrement: false });
            }
        }
    });

    // 2. Create and run workers
    const lshParams = lsh.toJSON(); // Serialize LSH params for workers
    for (let i = 0; i < numWorkers; i++) {
        const start = i * chunkSize;
        const end = Math.min(start + chunkSize, numVectors);
        if (start >= end) continue;

        const promise = new Promise((resolve, reject) => {
            const worker = new Worker('dist/havi.web.worker.js', { type: 'module' });
            worker.onmessage = (event) => {
                resolve(event.data);
                worker.terminate();
            };
            worker.onerror = (err) => {
                reject(err);
                worker.terminate();
            };
            worker.postMessage({
                vectors: vectors.slice(start, end),
                lshParams
            });
        });
        workerPromises.push(promise);
    }

    // 3. Collect results and write to IndexedDB
    const results = await Promise.all(workerPromises);
    const allHashedVectors = results.flat();

    const tx = db.transaction(objectStoreNames, 'readwrite');
    const hashToVectorIds = {};

    for (const hashedVector of allHashedVectors) {
        for (let tableIndex = 0; tableIndex < lsh.numTables; tableIndex++) {
            const hash = hashedVector.hashes[tableIndex];
            const storeName = `table_${tableIndex}`;
            const key = `${storeName}_${hash}`;
            if (!hashToVectorIds[key]) {
                hashToVectorIds[key] = [];
            }
            hashToVectorIds[key].push(hashedVector.id);
        }
    }

    const writePromises = [];

    for (const storeName of objectStoreNames) {
        const store = tx.objectStore(storeName);
        for (const key in hashToVectorIds) {
            if (key.startsWith(storeName)) {
                const hash = key.substring(storeName.length + 1);
                const newIds = hashToVectorIds[key];

                if (append) {
                    const promise = new Promise((resolve, reject) => {
                        const getRequest = store.get(hash);
                        getRequest.onsuccess = () => {
                            const existingIds = getRequest.result || [];
                            const mergedIds = [...new Set([...existingIds, ...newIds])];
                            const putRequest = store.put(mergedIds, hash);
                            putRequest.onsuccess = resolve;
                            putRequest.onerror = reject;
                        };
                        getRequest.onerror = reject;
                    });
                    writePromises.push(promise);
                } else {
                    const promise = new Promise((resolve, reject) => {
                        const putRequest = store.put(newIds, hash);
                        putRequest.onsuccess = resolve;
                        putRequest.onerror = reject;
                    });
                    writePromises.push(promise);
                }
            }
        }
    }

    await Promise.all(writePromises);

    await new Promise((resolve, reject) => {
        tx.oncomplete = resolve;
        tx.onerror = reject;
    });

    db.close();
}

function getNeighboringHashes(hash, distance = 1) {
    // For now, only implement distance 1 for simplicity and performance.
    if (distance !== 1) {
        return [hash];
    }
    const neighbors = new Set([hash]);
    for (let i = 0; i < hash.length; i++) {
        const bit = hash[i] === '0' ? '1' : '0';
        neighbors.add(hash.substring(0, i) + bit + hash.substring(i + 1));
    }
    return Array.from(neighbors);
}

/**
 * HAVI for fast vector search in the browser.
 */
export class HAVI {
    constructor(lsh, vectorDbName, haviDbName = 'HAVI_DB') {
        this.lsh = lsh;
        this.vectorDbName = vectorDbName;
        this.haviDbName = haviDbName;
        this.haviDb = null;
        this.vectorDb = null;
        this.gpu = null; // To hold GPU device and pipeline
    }

    async _getHaviDB() {
        if (!this.haviDb) {
            this.haviDb = await openDB(this.haviDbName, 1);
        }
        return this.haviDb;
    }

    async _getVectorDB() {
        if (!this.vectorDb) {
            this.vectorDb = await openDB(this.vectorDbName, 1);
        }
        return this.vectorDb;
    }

    async search(queryVector, k, probeDistance = 1) {
        const queryHashes = this.lsh.getHash(queryVector);
        
        console.log('Executing multi-probe LSH search...');

        const haviDb = await this._getHaviDB();
        const vectorDb = await this._getVectorDB();

        const objectStoreNames = Array.from({ length: this.lsh.numTables }, (_, i) => `table_${i}`);
        const haviTx = haviDb.transaction(objectStoreNames, 'readonly');

        const candidateIds = new Set();
        const idPromises = [];

        for (let i = 0; i < this.lsh.numTables; i++) {
            const primaryHash = queryHashes[i];
            const hashesToProbe = getNeighboringHashes(primaryHash, probeDistance);
            
            const store = haviTx.objectStore(`table_${i}`);

            for (const hash of hashesToProbe) {
                idPromises.push(new Promise(resolve => {
                    const req = store.get(hash);
                    req.onsuccess = () => {
                        if (req.result) {
                            req.result.forEach(id => candidateIds.add(id));
                        }
                        resolve();
                    };
                    req.onerror = () => resolve(); // Continue on error
                }));
            }
        }
        await Promise.all(idPromises);

        if (candidateIds.size === 0) {
             console.log("Multi-probe search found no candidates.");
             return [];
        }
        console.log(`Multi-probe search found ${candidateIds.size} potential candidates.`);

        const vectorTx = vectorDb.transaction('vectors', 'readonly');
        const vectorStore = vectorTx.objectStore('vectors');
        const candidatePromises = [];
        for (const id of candidateIds) {
            candidatePromises.push(new Promise(resolve => {
                const req = vectorStore.get(id);
                req.onsuccess = () => resolve(req.result);
                req.onerror = () => resolve(null); // Continue on error
            }));
        }

        const candidateVectors = (await Promise.all(candidatePromises)).filter(Boolean);

        if (candidateVectors.length === 0) return [];

        console.log(`Found ${candidateVectors.length} full candidate vectors. Performing k-NN search.`);
        const nearest = await this._findKnnFromCandidates(queryVector, k, candidateVectors);

        return nearest;
    }

    // This method is now a router for CPU vs GPU execution.
    async _findKnnFromCandidates(queryVector, k, candidates) {
        if (navigator.gpu) {
            try {
                console.log("WebGPU detected. Attempting GPU-based distance calculation.");
                if (!this.gpu) await this._initGPU();
                return await this._findKnnFromCandidatesGPU(queryVector, k, candidates);
            } catch (error) {
                console.warn("WebGPU calculation failed, falling back to CPU workers.", error);
                return await this._findKnnFromCandidatesCPU(queryVector, k, candidates);
            }
        } else {
            console.log("WebGPU not supported. Falling back to CPU workers.");
            return await this._findKnnFromCandidatesCPU(queryVector, k, candidates);
        }
    }

    // The Web Worker (CPU) implementation
    async _findKnnFromCandidatesCPU(queryVector, k, candidates) {
        const numWorkers = navigator.hardwareConcurrency || 4;
        const chunkSize = Math.ceil(candidates.length / numWorkers);
        const workerPromises = [];

        console.log(`Using ${numWorkers} CPU workers for distance calculation.`);

        for (let i = 0; i < numWorkers; i++) {
            const start = i * chunkSize;
            const end = Math.min(start + chunkSize, candidates.length);
            if (start >= end) continue;

            const chunk = candidates.slice(start, end);

            const promise = new Promise((resolve, reject) => {
                const worker = new Worker('dist/distance.worker.js', { type: 'module' });
                worker.onmessage = (event) => {
                    resolve(event.data);
                    worker.terminate();
                };
                worker.onerror = (err) => {
                    reject(err);
                    worker.terminate();
                };
                worker.postMessage({
                    queryVector: queryVector,
                    candidates: chunk
                });
            });
            workerPromises.push(promise);
        }

        const resultsFromWorkers = await Promise.all(workerPromises);
        const allDistances = resultsFromWorkers.flat();

        allDistances.sort((a, b) => a.distance - b.distance);
        return allDistances.slice(0, k);
    }

    // Lazily initialize GPU device and pipeline
    async _initGPU() {
        if (this.gpu) return;
        const adapter = await navigator.gpu.requestAdapter();
        if (!adapter) throw new Error("No GPU adapter found.");
        const device = await adapter.requestDevice();
        
        const shaderModule = device.createShaderModule({
            code: distanceShader,
        });

        const pipeline = device.createComputePipeline({
            layout: 'auto',
            compute: {
                module: shaderModule,
                entryPoint: 'main',
            },
        });

        this.gpu = { device, pipeline };
    }

    // The new WebGPU implementation
    async _findKnnFromCandidatesGPU(queryVector, k, candidates) {
        const { device, pipeline } = this.gpu;

        const numCandidates = candidates.length;
        const VECTOR_SIZE = 384;

        // 1. Prepare and write data to GPU buffers
        const queryBuffer = device.createBuffer({
            size: queryVector.byteLength,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        device.queue.writeBuffer(queryBuffer, 0, queryVector);

        const candidateData = new Float32Array(numCandidates * VECTOR_SIZE);
        const candidateIds = candidates.map((c, i) => {
            candidateData.set(c.vector, i * VECTOR_SIZE);
            return c.id;
        });

        const candidatesBuffer = device.createBuffer({
            size: candidateData.byteLength,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        device.queue.writeBuffer(candidatesBuffer, 0, candidateData);

        const outputBufferSize = numCandidates * 4; // 4 bytes per f32
        const outputBuffer = device.createBuffer({
            size: outputBufferSize,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
        });

        // 2. Create Bind Group
        const bindGroup = device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: queryBuffer } },
                { binding: 1, resource: { buffer: candidatesBuffer } },
                { binding: 2, resource: { buffer: outputBuffer } },
            ],
        });

        // 3. Dispatch compute shader
        const commandEncoder = device.createCommandEncoder();
        const passEncoder = commandEncoder.beginComputePass();
        passEncoder.setPipeline(pipeline);
        passEncoder.setBindGroup(0, bindGroup);
        const workgroupCount = Math.ceil(numCandidates / 64); // 64 is workgroup_size in shader
        passEncoder.dispatchWorkgroups(workgroupCount);
        passEncoder.end();

        // 4. Read results back from GPU
        const stagingBuffer = device.createBuffer({
            size: outputBufferSize,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
        commandEncoder.copyBufferToBuffer(outputBuffer, 0, stagingBuffer, 0, outputBufferSize);
        device.queue.submit([commandEncoder.finish()]);

        await stagingBuffer.mapAsync(GPUMapMode.READ, 0, outputBufferSize);
        const resultsArray = new Float32Array(stagingBuffer.getMappedRange().slice(0));
        stagingBuffer.unmap();

        // 5. Combine IDs with distances and sort
        const distances = candidateIds.map((id, i) => ({
            id,
            distance: resultsArray[i],
        }));

        distances.sort((a, b) => a.distance - b.distance);
        return distances.slice(0, k);
    }

    close() {
        if (this.haviDb) this.haviDb.close();
        if (this.vectorDb) this.vectorDb.close();
    }
}
