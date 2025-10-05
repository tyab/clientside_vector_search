import ort from "onnxruntime-web";
import { float32ToFloat16 } from "./havi.web.js";

// --- ONNX Runtime Setup ---
ort.env.wasm.wasmPaths = "/dist/";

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
      let tableHash = "";
      for (let j = 0; j < this.numHashes; j++) {
        const hashBit =
          dot(vector, this.projectionVectors[i][j]) >= 0 ? "1" : "0";
        tableHash += hashBit;
      }
      hashes.push(tableHash);
    }
    return hashes;
  }

  static fromJSON(data) {
    // The random vectors are generated on the main thread and passed in.
    return new LSH(
      data.dim,
      data.numTables,
      data.numHashes,
      data.projectionVectors
    );
  }
}

// --- Model Constants ---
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
  const { type, files, lshParams, modelPath } = event.data;

  try {
    if (type === "start-indexing") {
        const lsh = LSH.fromJSON(lshParams);
        await loadModel(modelPath);
        await processFiles(files, lsh);
        postMessage({ type: "inference-complete" });

    } else if (type === "start-single-inference") {
        await loadModel(modelPath);
        // Process the single file (passed in an array)
        const vectors = await processFiles(files, null);
        // Send back only the vector data, no hashes needed
        postMessage({ type: "result", payload: vectors });
    }
  } catch (err) {
      console.error(err);
      postMessage({ type: "error", message: err.message });
  }
};

async function loadModel(modelPath) {
  if (session) return;
  try {
    session = await ort.InferenceSession.create(modelPath, {
      executionProviders: ["webgpu"],
    });
  } catch (e) {
    log(
      `WebGPUセッション作成失敗: ${e.message}。WASMにフォールバックします...`
    );
    session = await ort.InferenceSession.create(modelPath, {
      executionProviders: ["wasm"],
    });
  }
}

async function processFiles(files, lsh) {
  const totalFileCount = files.length;
  let processedCount = 0;
  const allVectors = []; // Collect all vectors if lsh is null

  for (let i = 0; i < totalFileCount; i += INFERENCE_BATCH_SIZE) {
    const batchFiles = files.slice(i, i + INFERENCE_BATCH_SIZE);
    const batchSize = batchFiles.length;

    const tensorDataPromises = batchFiles.map((file) => imageToTensor(file));
    const allTensorData = await Promise.all(tensorDataPromises);

    const inputTensor = collateTensors(allTensorData, batchSize);
    const feeds = { pixel_values: inputTensor };
    const results = await session.run(feeds);
    const outputData = results[session.outputNames[0]].data;

    const vectors = processInferenceOutput(outputData, batchSize, batchFiles);

    if (lsh) {
      const resultsToSend = [];
      for (const vector of vectors) {
        const hashes = lsh.getHash(vector.vector);
        resultsToSend.push({ id: vector.id, vector: vector.vector, hashes });
      }
      postMessage({ type: "result", payload: resultsToSend });
    } else {
      // If no LSH object, just collect the vectors
      allVectors.push(...vectors);
    }

    processedCount += batchSize;
    if (lsh) {
        postMessage({
          type: "progress",
          current: processedCount,
          total: totalFileCount,
        });
    }
  }
  // If we were collecting vectors (no lsh), return them now.
  if (!lsh) {
      return allVectors;
  }
}

// --- Image & Tensor Processing ---

async function imageToTensor(file) {
  // This function now correctly assumes 'file' is a File object, not a path string.
  const imageBitmap = await createImageBitmap(file);
  const canvas = new OffscreenCanvas(modelInputSize, modelInputSize);
  const ctx = canvas.getContext("2d");
  ctx.drawImage(imageBitmap, 0, 0, modelInputSize, modelInputSize);
  const imageData = ctx.getImageData(0, 0, modelInputSize, modelInputSize);
  const { data } = imageData;
  const tensorData = new Uint16Array(3 * modelInputSize * modelInputSize);

  for (let i = 0; i < modelInputSize * modelInputSize; i++) {
    tensorData[i] = float32ToFloat16(
      (data[i * 4 + 0] / 255 - mean[0]) / std[0]
    );
    tensorData[i + modelInputSize * modelInputSize] = float32ToFloat16(
      (data[i * 4 + 1] / 255 - mean[1]) / std[1]
    );
    tensorData[i + 2 * modelInputSize * modelInputSize] = float32ToFloat16(
      (data[i * 4 + 2] / 255 - mean[2]) / std[2]
    );
  }
  return { name: file.name, tensor: tensorData };
}

function collateTensors(allTensorData, batchSize) {
  const inputTensorData = new Uint16Array(
    batchSize * 3 * modelInputSize * modelInputSize
  );
  for (let j = 0; j < batchSize; j++) {
    inputTensorData.set(
      allTensorData[j].tensor,
      j * 3 * modelInputSize * modelInputSize
    );
  }
  return new ort.Tensor("float16", inputTensorData, [
    batchSize,
    3,
    modelInputSize,
    modelInputSize,
  ]);
}

function processInferenceOutput(outputData, batchSize, batchFiles) {
  const averagedVectors = [];

  function normalize(v) {
    let mag = 0;
    for (let i = 0; i < v.length; i++) {
      mag += v[i] * v[i];
    }
    mag = Math.sqrt(mag);
    if (mag === 0) return v;
    for (let i = 0; i < v.length; i++) {
      v[i] /= mag;
    }
    return v;
  }

  for (let i = 0; i < batchSize; i++) {
    const singleImageOutput = outputData.subarray(
      i * DINO_NUM_VECTORS * DINO_VECTOR_SIZE,
      (i + 1) * DINO_NUM_VECTORS * DINO_VECTOR_SIZE
    );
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
