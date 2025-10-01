import ort from 'onnxruntime-web';

// --- ONNX Runtime Setup ---
ort.env.wasm.wasmPaths = '/dist/';

// --- LSH Logic (self-contained) ---
function dot(v1, v2) {
    let sum = 0;
    for (let i = 0; i < v1.length; i++) {
        sum += v1[i] * v2[i];
    }
    return sum;
}

class LSH {
    constructor(dim, numTables, numHashes, projectionVectors) {
        this.dim = dim;
        this.numTables = numTables;
        this.numHashes = numHashes;
        this.projectionVectors = projectionVectors;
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

    static fromJSON(data) {
        // The random vectors are generated on the main thread and passed in.
        return new LSH(data.dim, data.numTables, data.numHashes, data.projectionVectors);
    }
}

// --- Model Constants ---
const modelPath = "/model_fp16.onnx";
const modelInputSize = 224;
const mean = [0.485, 0.456, 0.406];
const std = [0.229, 0.224, 0.225];
const DINO_VECTOR_SIZE = 384;
const DINO_NUM_VECTORS = 100;

// --- Batching Config ---
const INFERENCE_BATCH_SIZE = 32;

// --- Worker State ---
let session;

// --- Utility Functions ---
function log(message) {
    postMessage({ type: "log", message });
}

// --- Main Worker Logic ---

self.onmessage = async (event) => {
    const { type, files, lshParams } = event.data;

    if (type === "start-indexing") {
        try {
            log("推論ワーカーを開始します...");
            const lsh = LSH.fromJSON(lshParams);

            await loadModel();

            await processFiles(files, lsh);

            log("ワーカーの処理が完了しました。");
            postMessage({ type: "inference-complete" });

        } catch (err) {
            log(`ワーカーでエラーが発生しました: ${err.message}`);
            console.error(err);
            postMessage({ type: "error", message: err.message });
        }
    }
};

async function loadModel() {
    if (session) return;
    log("モデルを読み込んでいます...");
    try {
        session = await ort.InferenceSession.create(modelPath, { executionProviders: ["webgpu"] });
        log("WebGPUでのモデル読み込みが完了しました。");
    } catch (e) {
        log(`WebGPUセッション作成失敗: ${e.message}。WASMにフォールバックします...`);
        session = await ort.InferenceSession.create(modelPath, { executionProviders: ["wasm"] });
        log("WASMでのモデル読み込みが完了しました。");
    }
}

async function processFiles(files, lsh) {
    const totalFileCount = files.length;
    let processedCount = 0;

    for (let i = 0; i < totalFileCount; i += INFERENCE_BATCH_SIZE) {
        const batchFiles = files.slice(i, i + INFERENCE_BATCH_SIZE);
        const batchSize = batchFiles.length;
        log(`[${processedCount}/${totalFileCount}] ${batchSize}枚の画像の推論バッチを開始...`);

        const tensorDataPromises = batchFiles.map(entry => imageToTensor(entry));
        const allTensorData = await Promise.all(tensorDataPromises);

        const inputTensor = collateTensors(allTensorData, batchSize);
        const feeds = { pixel_values: inputTensor };
        const results = await session.run(feeds);
        const outputData = results[session.outputNames[0]].data;

        const vectors = processInferenceOutput(outputData, batchSize, batchFiles);
        
        const resultsToSend = [];
        for (const vector of vectors) {
            const hashes = lsh.getHash(vector.vector);
            resultsToSend.push({ id: vector.id, vector: vector.vector, hashes });
        }

        // Send results for this batch back to the main thread
        postMessage({ type: 'result', payload: resultsToSend });

        processedCount += batchSize;
        postMessage({ type: "progress", current: processedCount, total: totalFileCount });
    }
}

// --- Image & Tensor Processing ---

async function imageToTensor(file) {
    const imageBitmap = await createImageBitmap(file);
    const canvas = new OffscreenCanvas(modelInputSize, modelInputSize);
    const ctx = canvas.getContext("2d");
    ctx.drawImage(imageBitmap, 0, 0, modelInputSize, modelInputSize);
    const imageData = ctx.getImageData(0, 0, modelInputSize, modelInputSize);
    const { data } = imageData;
    const tensorData = new Uint16Array(3 * modelInputSize * modelInputSize);

    const floatView = new Float32Array(1);
    const int32View = new Int32Array(floatView.buffer);
    function float32ToFloat16(val) {
        floatView[0] = val;
        const x = int32View[0];
        let bits = (x >> 16) & 0x8000; let m = (x >> 12) & 0x07ff; const e = (x >> 23) & 0xff;
        if (e < 103) return bits;
        if (e > 142) { bits |= 0x7c00; bits |= ((e == 255) ? 0 : 1) && (x & 0x007fffff); return bits; }
        if (e < 113) { m |= 0x0800; bits |= (m >> (114 - e)) + ((m >> (113 - e)) & 1); return bits; }
        bits |= ((e - 112) << 10) | (m >> 1); bits += (m & 1);
        return bits;
    }

    for (let i = 0; i < modelInputSize * modelInputSize; i++) {
        tensorData[i] = float32ToFloat16((data[i * 4 + 0] / 255 - mean[0]) / std[0]);
        tensorData[i + modelInputSize * modelInputSize] = float32ToFloat16((data[i * 4 + 1] / 255 - mean[1]) / std[1]);
        tensorData[i + 2 * modelInputSize * modelInputSize] = float32ToFloat16((data[i * 4 + 2] / 255 - mean[2]) / std[2]);
    }
    return {name: file.name, tensor: tensorData};
}

function collateTensors(allTensorData, batchSize) {
    const inputTensorData = new Uint16Array(batchSize * 3 * modelInputSize * modelInputSize);
    for (let j = 0; j < batchSize; j++) {
        inputTensorData.set(allTensorData[j].tensor, j * 3 * modelInputSize * modelInputSize);
    }
    return new ort.Tensor('float16', inputTensorData, [batchSize, 3, modelInputSize, modelInputSize]);
}

function processInferenceOutput(outputData, batchSize, batchFiles) {
    const averagedVectors = [];

    function normalize(v) {
        let mag = 0;
        for (let i = 0; i < v.length; i++) { mag += v[i] * v[i]; }
        mag = Math.sqrt(mag);
        if (mag === 0) return v;
        for (let i = 0; i < v.length; i++) { v[i] /= mag; }
        return v;
    }

    for (let i = 0; i < batchSize; i++) {
        const singleImageOutput = outputData.subarray(i * DINO_NUM_VECTORS * DINO_VECTOR_SIZE, (i + 1) * DINO_NUM_VECTORS * DINO_VECTOR_SIZE);
        const averaged = new Float32Array(DINO_VECTOR_SIZE).fill(0);

        for (let j = 0; j < DINO_NUM_VECTORS; j++) {
            for (let k = 0; k < DINO_VECTOR_SIZE; k++) {
                averaged[k] += singleImageOutput[j * DINO_VECTOR_SIZE + k];
            }
        }

        for (let k = 0; k < DINO_VECTOR_SIZE; k++) {
            averaged[k] /= DINO_NUM_VECTORS;
        }

        normalize(averaged);
        averagedVectors.push({ id: batchFiles[i].name, vector: averaged });
    }
    return averagedVectors;
}