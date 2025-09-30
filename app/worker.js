
import ort from 'onnxruntime-web';

// Set path to wasm files. The files are copied to the 'dist' directory by the build script.
ort.env.wasm.wasmPaths = '/dist/';

// --- DB Config ---
const DB_NAME = "ImageVectorDB";
const DB_VERSION = 1;
const STORE_NAME = "vectors";
let db;

// --- Worker State ---
let session;

// --- Constants ---
const modelType = "float16";
const modelPath =
  modelType === "float16" ? "/model_fp16.onnx" : "/model_fp32.onnx";
const modelInputSize = 224;
const mean = [0.485, 0.456, 0.406];
const std = [0.229, 0.224, 0.225];
const DINO_VECTOR_SIZE = 384;
const DINO_NUM_VECTORS = 100;

// --- Batching Config ---
const INFERENCE_BATCH_SIZE = 32; // Number of images to process in one inference run
const DB_WRITE_BATCH_SIZE = 512; // Number of vectors to save in one DB transaction

// --- Logging ---
function log(message) {
  postMessage({ type: "log", message });
}

// --- IndexedDB Functions ---
async function initDB() {
    if (db) return db;
    return new Promise((resolve, reject) => {
        const request = self.indexedDB.open(DB_NAME, DB_VERSION);
        request.onerror = (e) => reject("DB Error: " + e.target.errorCode);
        request.onsuccess = (e) => { db = e.target.result; resolve(db); };
        request.onupgradeneeded = (e) => {
            const tempDb = e.target.result;
            if (!tempDb.objectStoreNames.contains(STORE_NAME)) {
                tempDb.createObjectStore(STORE_NAME, { keyPath: 'id', autoIncrement: true });
            }
        };
    });
}

async function clearVectorStore() {
    if (!db) await initDB();
    return new Promise((resolve, reject) => {
        const tx = db.transaction([STORE_NAME], "readwrite");
        const store = tx.objectStore(STORE_NAME);
        const req = store.clear();
        req.onsuccess = () => resolve();
        req.onerror = (e) => reject(e.target.errorCode);
    });
}

async function saveBatchToDB(items) {
    if (!db) await initDB();
    return new Promise((resolve, reject) => {
        const transaction = db.transaction([STORE_NAME], "readwrite");
        transaction.oncomplete = () => resolve();
        transaction.onerror = (event) => reject(transaction.error);
        const store = transaction.objectStore(STORE_NAME);
        for (const item of items) {
            store.add(item);
        }
    });
}

// --- ONNX Model ---
async function loadModel() {
  if (session) return;
  log("モデルを読み込んでいます...");
  try {
    session = await ort.InferenceSession.create(modelPath, { executionProviders: ["webgpu"] });
    log("WebGPUでのモデル読み込みが完了しました。");
  } catch (e) {
    log(`WebGPUでのセッション作成に失敗: ${e.message}`);
    log("WASMにフォールバックします...");
    session = await ort.InferenceSession.create(modelPath, { executionProviders: ["wasm"] });
    log("WASMでのモデル読み込みが完了しました。");
  }
}

// --- Image Preprocessing ---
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
      let bits = (x >> 16) & 0x8000;
      let m = (x >> 12) & 0x07ff;
      const e = (x >> 23) & 0xff;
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
  return tensorData;
}

// --- Main Message Handler ---
self.onmessage = async (event) => {
  const { type, payload } = event.data;

  if (type === "start-indexing") {
    const { dirHandle } = event.data;
    log("ベクトル生成処理をワーカーで開始します。");

    try {
      await initDB();
      await loadModel();
      await clearVectorStore();

      log("ディレクトリ内の画像ファイルを収集しています...");
      const imageFiles = [];
      for await (const entry of dirHandle.values()) {
        if (entry.kind === "file" && entry.name.match(/\.(jpg|jpeg|png|webp)$/i)) {
          imageFiles.push(entry);
        }
      }
      const totalFileCount = imageFiles.length;
      log(`${totalFileCount}個の画像ファイルを検出しました。`);
      postMessage({ type: "progress", total: totalFileCount, current: 0 });

      let processedCount = 0;
      let itemsToSaveToDB = [];
      let dbSavePromise = Promise.resolve();

      for (let i = 0; i < totalFileCount; i += INFERENCE_BATCH_SIZE) {
        const batchFiles = imageFiles.slice(i, i + INFERENCE_BATCH_SIZE);
        const batchSize = batchFiles.length;
        log(`[${processedCount}/${totalFileCount}] ${batchSize}枚の画像の推論バッチを開始...`);

        const tensorDataPromises = batchFiles.map(entry => entry.getFile().then(file => imageToTensor(file)));
        const allTensorData = await Promise.all(tensorDataPromises);

        const inputTensorData = new Uint16Array(batchSize * 3 * modelInputSize * modelInputSize);
        for (let j = 0; j < batchSize; j++) {
          inputTensorData.set(allTensorData[j], j * 3 * modelInputSize * modelInputSize);
        }
        const inputTensor = new ort.Tensor('float16', inputTensorData, [batchSize, 3, modelInputSize, modelInputSize]);

        const feeds = { pixel_values: inputTensor };
        const results = await session.run(feeds);
        const outputData = results[session.outputNames[0]].data;

        const averagedVectors = processInferenceOutput(outputData, batchSize, batchFiles);
        itemsToSaveToDB.push(...averagedVectors);

        processedCount += batchSize;
        postMessage({ type: "progress", current: processedCount });

        if (itemsToSaveToDB.length >= DB_WRITE_BATCH_SIZE || processedCount >= totalFileCount) {
            await dbSavePromise;
            log(`${itemsToSaveToDB.length}件のベクトルをDBに保存します...`);
            dbSavePromise = saveBatchToDB(itemsToSaveToDB);
            itemsToSaveToDB = [];
        }
      }

      await dbSavePromise;
      log(`ベクトル生成完了。${processedCount}個のファイルを処理しました。`);
      postMessage({ type: "indexing-complete", count: processedCount });

    } catch (err) {
      log(`ベクトル生成中にエラーが発生しました: ${err.message}`);
      console.error(err);
      postMessage({ type: "error", message: err.message });
    }
  } else if (type === "import-index") {
    log("インデックスのインポート処理をワーカーで開始します。");
    try {
      await initDB();
      await clearVectorStore();
      log(`DBをクリアしました。${payload.length}件のベクトルを保存します...`);
      await saveBatchToDB(payload);
      log("インデックスのインポートが完了しました。");
      postMessage({ type: "indexing-complete", count: payload.length });
    } catch (err) {
      log(`インデックスのインポート中にエラーが発生しました: ${err.message}`);
      console.error(err);
      postMessage({ type: "error", message: err.message });
    }
  }
};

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

        averagedVectors.push({ fileName: batchFiles[i].name, vector: averaged });
    }
    return averagedVectors;
}
