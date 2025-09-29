// --- Constants ---
const TOP_K = 10;

// --- DB Config ---
const DB_NAME = "ImageVectorDB";
const DB_VERSION = 1;
const STORE_NAME = "vectors";
let db;

// --- WebGPU State ---
let device;
let pipeline;
let useF16 = false; // Flag to indicate if f16 is supported

// --- Logging ---
function log(message) {
  console.log(`[Search Worker] ${message}`);
}

// --- IndexedDB Functions ---
async function initDB() {
    if (db) return db;
    return new Promise((resolve, reject) => {
        const request = self.indexedDB.open(DB_NAME, DB_VERSION);
        request.onerror = (e) => reject("DB Error: " + e.target.errorCode);
        request.onsuccess = (e) => { db = e.target.result; resolve(db); };
    });
}

async function getVectorsByPartition(offset, count) {
    const db = await initDB();
    return new Promise((resolve, reject) => {
        const transaction = db.transaction([STORE_NAME], "readonly");
        const store = transaction.objectStore(STORE_NAME);
        const request = store.openCursor();
        const items = [];
        let advanced = offset === 0;
        let i = 0;

        request.onerror = (e) => reject("Cursor Error: " + e.target.error);
        request.onsuccess = (e) => {
            const cursor = e.target.result;
            if (!cursor) {
                resolve(items); // Cursor is exhausted
                return;
            }

            if (!advanced) {
                advanced = true;
                cursor.advance(offset);
                return;
            }

            if (i < count) {
                items.push(cursor.value);
                i++;
                cursor.continue();
            } else {
                resolve(items); // Reached count limit
            }
        };
    });
}


// --- WebGPU Functions ---

async function initGPU() {
    if (device) return;
    try {
        const adapter = await navigator.gpu.requestAdapter();
        if (!adapter) {
            throw new Error("No GPU adapter found");
        }

        const requiredFeatures = [];
        if (adapter.features.has('shader-f16')) {
            log("Adapter supports shader-f16. Enabling f16 mode.");
            requiredFeatures.push('shader-f16');
            useF16 = true;
        } else {
            log("Adapter does not support shader-f16. Falling back to f32 mode.");
            useF16 = false;
        }

        device = await adapter.requestDevice({ requiredFeatures });
        log("WebGPU device initialized");
    } catch (e) {
        log(`GPU initialization failed: ${e.message}`);
        throw e;
    }
}

function getSimilarityShader(vectorSize, isF16) {
    const type = isF16 ? 'f16' : 'f32';
    const header = isF16 ? 'enable f16;' : '';

    return `
        ${header}

        struct Vector {
            values: array<${type}, ${vectorSize}>,
        };
        struct Vectors {
            items: array<Vector>,
        };
        struct Results {
            values: array<f32>,
        };

        @group(0) @binding(0) var<storage, read> query_vector: Vector;
        @group(0) @binding(1) var<storage, read> db_vectors: Vectors;
        @group(0) @binding(2) var<storage, read_write> results: Results;

        fn dot_product(a: Vector, b: Vector) -> f32 {
            var result = 0.0;
            for (var i = 0u; i < ${vectorSize}u; i = i + 1u) {
                result = result + f32(a.values[i]) * f32(b.values[i]);
            }
            return result;
        }

        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
            let idx = global_id.x;
            if (idx >= arrayLength(&db_vectors.items)) { return; }
            results.values[idx] = dot_product(query_vector, db_vectors.items[idx]);
        }
    `;
}

async function createPipeline(vectorSize) {
    const shaderModule = device.createShaderModule({
        code: getSimilarityShader(vectorSize, useF16),
    });

    pipeline = device.createComputePipeline({
        layout: 'auto',
        compute: { module: shaderModule, entryPoint: "main" },
    });
}

// --- Main Handler ---

self.onmessage = async (event) => {
    const { type, payload } = event.data;

    if (type === 'start-search') {
        const { queryVector, partition, vectorSize } = payload;
        const { offset, count } = partition;
        log(`Received search task for offset ${offset}, count ${count}`);

        try {
            await initGPU();
            await createPipeline(vectorSize);

            log(`Fetching ${count} vectors from DB...`);
            const dbItems = await getVectorsByPartition(offset, count);
            log(`Worker for partition ${offset}-${offset+count} found ${dbItems.length} items in DB.`);
            if (dbItems.length === 0) {
                postMessage({ type: 'search-complete', payload: { results: [] } });
                return;
            }

            const numVectors = dbItems.length;
            let queryVectorData, dbVectorsData;

            if (useF16) {
                log("Using f16 data path.");
                queryVectorData = queryVector; // Is a Uint16Array
                dbVectorsData = new Uint16Array(numVectors * vectorSize);
                dbItems.forEach((item, i) => {
                    dbVectorsData.set(item.vector, i * vectorSize);
                });
            } else {
                log("Using f32 fallback data path.");
                queryVectorData = Float32Array.from(queryVector);
                dbVectorsData = new Float32Array(numVectors * vectorSize);
                dbItems.forEach((item, i) => {
                    const vectorF32 = Float32Array.from(item.vector);
                    dbVectorsData.set(vectorF32, i * vectorSize);
                });
            }

            const queryVectorBuffer = device.createBuffer({
                size: queryVectorData.byteLength,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            });
            device.queue.writeBuffer(queryVectorBuffer, 0, queryVectorData);

            const dbVectorsBuffer = device.createBuffer({
                size: dbVectorsData.byteLength,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            });
            device.queue.writeBuffer(dbVectorsBuffer, 0, dbVectorsData);

            const resultBuffer = device.createBuffer({
                size: Float32Array.BYTES_PER_ELEMENT * numVectors,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
            });

            const bindGroup = device.createBindGroup({
                layout: pipeline.getBindGroupLayout(0),
                entries: [
                    { binding: 0, resource: { buffer: queryVectorBuffer } },
                    { binding: 1, resource: { buffer: dbVectorsBuffer } },
                    { binding: 2, resource: { buffer: resultBuffer } },
                ],
            });

            const commandEncoder = device.createCommandEncoder();
            const passEncoder = commandEncoder.beginComputePass();
            passEncoder.setPipeline(pipeline);
            passEncoder.setBindGroup(0, bindGroup);
            passEncoder.dispatchWorkgroups(Math.ceil(numVectors / 64));
            passEncoder.end();

            const readbackBuffer = device.createBuffer({
                size: resultBuffer.size,
                usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
            });
            commandEncoder.copyBufferToBuffer(resultBuffer, 0, readbackBuffer, 0, resultBuffer.size);
            device.queue.submit([commandEncoder.finish()]);

            await readbackBuffer.mapAsync(GPUMapMode.READ);
            const similarities = new Float32Array(readbackBuffer.getMappedRange());

            const localResults = [];
            for (let i = 0; i < similarities.length; i++) {
                localResults.push({ fileName: dbItems[i].fileName, similarity: similarities[i] });
            }

            localResults.sort((a, b) => b.similarity - a.similarity);
            const topKResults = localResults.slice(0, TOP_K);

            log(`Found ${topKResults.length} results. Best similarity: ${topKResults[0]?.similarity.toFixed(4)}`);
            postMessage({ type: 'search-complete', payload: { results: topKResults } });

            readbackBuffer.unmap();
            queryVectorBuffer.destroy();
            dbVectorsBuffer.destroy();
            resultBuffer.destroy();
            readbackBuffer.destroy();

        } catch (err) {
            log(`Search worker error: ${err.message}`);
            console.error(err);
            postMessage({ type: 'search-error', message: err.message });
        }
    }
};