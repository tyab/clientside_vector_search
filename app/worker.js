// Import ONNX Runtime for Web
try {
  importScripts(
    "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.0/dist/ort.webgpu.min.js"
  );
} catch (e) {
  console.error("Failed to import ort.webgpu.min.js from CDN", e);
  // Terminate the worker if the script fails to load
  self.close();
}

// Set path to wasm files at a global scope, right after import.
ort.env.wasm.wasmPaths =
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.0/dist/";

// --- Worker State ---
let db;
let session;

// --- Constants ---
const modelType = "float16";
const modelPath =
  modelType === "float16" ? "model_fp16.onnx" : "model_fp32.onnx";
const modelInputSize = 224;
const mean = [0.485, 0.456, 0.406];
const std = [0.229, 0.224, 0.225];
const DB_NAME = "VectorSearchDB";
const DB_VERSION = 1;

// --- Logging ---
function log(message) {
  postMessage({ type: "log", message });
}

// --- IndexedDB ---
function initDB() {
  return new Promise((resolve, reject) => {
    if (db) {
      resolve(db);
      return;
    }
    log("データベースを初期化しています...");
    const request = self.indexedDB.open(DB_NAME, DB_VERSION);

    request.onerror = (event) => {
      log(`データベースエラー: ${event.target.errorCode}`);
      reject(event.target.errorCode);
    };

    request.onsuccess = (event) => {
      db = event.target.result;
      log("データベースの初期化が完了しました。");
      resolve(db);
    };

    // Note: onupgradeneeded is handled by the main thread on initial setup
  });
}

// --- ONNX Model ---
async function loadModel() {
  if (session) {
    return;
  }
  log("モデルを読み込んでいます...");

  try {
    log("WebGPU実行プロバイダーでのセッション作成を試みます...");
    session = await ort.InferenceSession.create(modelPath, {
      executionProviders: ["webgpu"],
    });
    log("WebGPUでのモデル読み込みが完了しました。");
  } catch (webgpuError) {
    log(`WebGPUでのセッション作成に失敗しました: ${webgpuError.message}`);
    log("WebAssembly実行プロバイダーにフォールバックします...");
    try {
      session = await ort.InferenceSession.create(modelPath, {
        executionProviders: ["wasm"],
      });
      log("WebAssemblyでのモデル読み込みが完了しました。");
    } catch (wasmError) {
      log(
        `WebAssemblyでのセッション作成にも失敗しました: ${wasmError.message}`
      );
      console.error("WASM Error:", wasmError);
      throw wasmError;
    }
  }
}

// --- Image Preprocessing ---
async function imageToTensor(file, modelType = "float32") {
  const modelInputSize = 224; // DinoV3のデフォルト
  const mean = [0.485, 0.456, 0.406]; // ConvNextImageProcessorのデフォルト
  const std = [0.229, 0.224, 0.225];

  const imageBitmap = await createImageBitmap(file);
  const canvas = new OffscreenCanvas(modelInputSize, modelInputSize);
  const ctx = canvas.getContext("2d");
  ctx.drawImage(imageBitmap, 0, 0, modelInputSize, modelInputSize);
  const imageData = ctx.getImageData(0, 0, modelInputSize, modelInputSize);

  const { data } = imageData;
  let tensorData;
  let tensorType;

  if (modelType === "float16") {
    tensorData = new Float16Array(3 * modelInputSize * modelInputSize);
    tensorType = "float16";
  } else {
    tensorData = new Float32Array(3 * modelInputSize * modelInputSize);
    tensorType = "float32";
  }

  for (let i = 0; i < modelInputSize * modelInputSize; i++) {
    const r = data[i * 4 + 0] / 255;
    const g = data[i * 4 + 1] / 255;
    const b = data[i * 4 + 2] / 255;

    tensorData[i] = (r - mean[0]) / std[0];
    tensorData[i + modelInputSize * modelInputSize] = (g - mean[1]) / std[1];
    tensorData[i + 2 * modelInputSize * modelInputSize] =
      (b - mean[2]) / std[2];
  }

  return new ort.Tensor(tensorType, tensorData, [
    1,
    3,
    modelInputSize,
    modelInputSize,
  ]);
}

// --- Embedding Calculation ---
async function getEmbedding(file) {
  try {
    const tensor = await imageToTensor(file, modelType);
    const feeds = { pixel_values: tensor };
    const results = await session.run(feeds);
    const outputTensor = results[session.outputNames[0]];
    return outputTensor.data;
  } catch (err) {
    log(`ベクトル生成エラー for ${file.name}: ${err.message}`);
    console.error(err);
    return null;
  }
}

// --- Main Message Handler ---
self.onmessage = async (event) => {
  if (event.data.type === "start-indexing") {
    const { dirHandle } = event.data;
    log("インデックス作成処理をワーカーで開始します。");

    try {
      await initDB();
      await loadModel();

      log("古いインデックスをクリアしています...");
      const txClear = db.transaction("vectors", "readwrite");
      const storeClear = txClear.objectStore("vectors");
      storeClear.clear();
      await txClear.done;
      log("インデックスのクリアが完了しました。");

      log("ディレクトリ内のファイルの処理を開始します...");
      let processedCount = 0;
      let fileCount = 0;

      // First, count the files to provide progress
      for await (const entry of dirHandle.values()) {
        if (
          entry.kind === "file" &&
          entry.name.match(/\.(jpg|jpeg|png|webp)$/i)
        ) {
          fileCount++;
        }
      }
      log(`${fileCount}個の画像ファイルを検出しました。`);
      postMessage({ type: "progress", total: fileCount });

      for await (const entry of dirHandle.values()) {
        if (
          entry.kind !== "file" ||
          !entry.name.match(/\.(jpg|jpeg|png|webp)$/i)
        ) {
          continue;
        }

        const file = await entry.getFile();
        log(`ファイルを処理中: ${file.name}`);
        const embedding = await getEmbedding(file);

        if (embedding) {
          const txVec = db.transaction("vectors", "readwrite");
          const storeVec = txVec.objectStore("vectors");
          storeVec.add({ fileName: file.name, embedding: embedding });
          await txVec.done;
          log(`ベクトルの処理と保存に成功: ${file.name}`);
        }
        processedCount++;
        postMessage({
          type: "progress",
          current: processedCount,
          total: fileCount,
        });
      }

      log(
        `インデックス作成完了。${processedCount}個のファイルを処理しました。`
      );
      postMessage({ type: "indexing-complete", count: processedCount });
    } catch (err) {
      log(`インデックス作成中にエラーが発生しました: ${err.message}`);
      console.error(err);
      postMessage({ type: "error", message: err.message });
    }
  }
};
