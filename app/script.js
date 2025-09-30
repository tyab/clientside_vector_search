import ort from "onnxruntime-web";
import pako from "pako";

// Set path to wasm files. The files are copied to the 'dist' directory by the build script.
ort.env.wasm.wasmPaths = "/dist/";

// --- DOM Elements ---
const indexButton = document.getElementById("index-button");
const searchInput = document.getElementById("search-input");
const statusLog = document.getElementById("status-log");
const resultsContainer = document.getElementById("results-container");
const indexProgressContainer = document.getElementById(
  "index-progress-container"
);
const progressBar = document.getElementById("index-progress-bar");
const exportIndexButton = document.getElementById("export-index-button");
const importIndexButton = document.getElementById("import-index-button");
const importIndexInput = document.getElementById("import-index-input");

// --- Web Workers ---
let indexingWorker;
let searchWorkers = [];

// --- IndexedDB (for app config and vectors) ---
let configDb;
const CONFIG_DB_NAME = "VectorSearchConfigDB";
const CONFIG_DB_VERSION = 1;

const VECTOR_DB_NAME = "ImageVectorDB";
const VECTOR_DB_VERSION = 1;
const VECTOR_STORE_NAME = "vectors";

// --- ONNX Model & Session ---
let session;
const modelPath = "/model_fp16.onnx";

// Constants from preprocessor_config.json
const modelInputSize = 224;
const mean = [0.485, 0.456, 0.406];
const std = [0.229, 0.224, 0.225];
const DINO_VECTOR_SIZE = 384; // DINOv2-S/14 has 384 dimensions

/**
 * Initializes an IndexedDB database for storing application configuration.
 */
async function initConfigDB() {
  return new Promise((resolve, reject) => {
    if (configDb) {
      return resolve(configDb);
    }
    log("設定用データベースを初期化しています...");
    const request = indexedDB.open(CONFIG_DB_NAME, CONFIG_DB_VERSION);

    request.onerror = (event) => {
      log(`データベースエラー: ${event.target.errorCode}`);
      reject(event.target.errorCode);
    };

    request.onsuccess = (event) => {
      configDb = event.target.result;
      log("設定用データベースの初期化が完了しました。");
      resolve(configDb);
    };

    request.onupgradeneeded = (event) => {
      log("設定用データベースをアップグレードします。");
      const tempDb = event.target.result;
      if (!tempDb.objectStoreNames.contains("config")) {
        log('"config"オブジェクトストアを作成します。');
        tempDb.createObjectStore("config");
      }
    };
  });
}

/**
 * Gets the total number of vectors from the vector database.
 */
async function getVectorCount() {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(VECTOR_DB_NAME, VECTOR_DB_VERSION);
    request.onerror = (event) => reject(event.target.errorCode);
    request.onsuccess = (event) => {
      const db = event.target.result;
      if (!db.objectStoreNames.contains(VECTOR_STORE_NAME)) {
        db.close();
        return resolve(0);
      }
      const transaction = db.transaction([VECTOR_STORE_NAME], "readonly");
      const store = transaction.objectStore(VECTOR_STORE_NAME);
      const countRequest = store.count();
      countRequest.onsuccess = () => {
        resolve(countRequest.result);
        db.close();
      };
      countRequest.onerror = (event) => {
        reject(event.target.error);
        db.close();
      };
    };
    request.onupgradeneeded = (event) => {
      event.target.transaction.abort();
      resolve(0);
    };
  });
}

/**
 * Loads the ONNX model and creates an inference session.
 */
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

const float32ToFloat16 = (function () {
  const floatView = new Float32Array(1);
  const int32View = new Int32Array(floatView.buffer);

  return function (val) {
    floatView[0] = val;
    const x = int32View[0];

    let bits = (x >> 16) & 0x8000; // sign
    let m = (x >> 12) & 0x07ff; // mantissa
    const e = (x >> 23) & 0xff; // exponent

    if (e < 103) {
      // Underflow
      return bits;
    }

    if (e > 142) {
      // Overflow
      bits |= 0x7c00;
      bits |= (e == 255 ? 0 : 1) && x & 0x007fffff;
      return bits;
    }

    if (e < 113) {
      // Denormalized
      m |= 0x0800;
      bits |= (m >> (114 - e)) + ((m >> (113 - e)) & 1);
      return bits;
    }

    bits |= ((e - 112) << 10) | (m >> 1);
    bits += m & 1;
    return bits;
  };
})();

function imageToTensor_fp16(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = (e) => {
      const img = new Image();
      img.onload = () => {
        const canvas = document.createElement("canvas");
        canvas.width = modelInputSize;
        canvas.height = modelInputSize;
        const ctx = canvas.getContext("2d");
        ctx.drawImage(img, 0, 0, modelInputSize, modelInputSize);
        const imageData = ctx.getImageData(
          0,
          0,
          modelInputSize,
          modelInputSize
        );

        const { data } = imageData;
        const float16Data = new Uint16Array(
          3 * modelInputSize * modelInputSize
        );

        for (let i = 0; i < modelInputSize * modelInputSize; i++) {
          const r = data[i * 4 + 0] / 255;
          const g = data[i * 4 + 1] / 255;
          const b = data[i * 4 + 2] / 255;

          float16Data[i] = float32ToFloat16((r - mean[0]) / std[0]);
          float16Data[i + modelInputSize * modelInputSize] = float32ToFloat16(
            (g - mean[1]) / std[1]
          );
          float16Data[i + 2 * modelInputSize * modelInputSize] =
            float32ToFloat16((b - mean[2]) / std[2]);
        }

        const tensor = new ort.Tensor("float16", float16Data, [
          1,
          3,
          modelInputSize,
          modelInputSize,
        ]);
        resolve(tensor);
      };
      img.onerror = reject;
      img.src = e.target.result;
    };
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

/**
 * Calculates the embedding for a single image (for search).
 */
async function getEmbedding(file) {
  try {
    await loadModel();
    if (!session) return null;

    log("画像を前処理し、テンソルを作成しています...");
    const tensor = await imageToTensor_fp16(file);
    log("テンソルの作成が完了しました。");

    const feeds = { pixel_values: tensor };

    log("推論を実行しています...");
    const results = await session.run(feeds);
    log("推論が完了しました。");

    const outputTensor = results[session.outputNames[0]];

    const data = outputTensor.data;
    const numVectors = 100;
    const vectorSize = 384;
    const averaged = new Float16Array(vectorSize).fill(0);

    for (let i = 0; i < numVectors; i++) {
      for (let j = 0; j < vectorSize; j++) {
        averaged[j] += data[i * vectorSize + j];
      }
    }
    for (let j = 0; j < vectorSize; j++) {
      averaged[j] /= numVectors;
    }

    let mag = 0;
    for (let i = 0; i < averaged.length; i++) {
      mag += averaged[i] * averaged[i];
    }
    mag = Math.sqrt(mag);
    if (mag > 0) {
      for (let i = 0; i < averaged.length; i++) {
        averaged[i] /= mag;
      }
    }

    return averaged; // Return the Float32Array directly
  } catch (err) {
    log(`ベクトル生成エラー: ${err.message}`);
    console.error(err);
    return null;
  }
}

/**
 * Orchestrates the multi-worker GPU search.
 */
async function executeSearch(queryVector, searchStartTime) {
  const totalVectors = await getVectorCount();
  const useGPU = "gpu" in navigator;
  const workerScript = useGPU
    ? "dist/gpu-search.worker.js"
    : "dist/cpu-search.worker.js";
  const numWorkers = navigator.hardwareConcurrency || 4;

  log(
    `検索を開始します。総ベクトル数: ${totalVectors}, 使用ワーカー数: ${numWorkers}`
  );
  log(`検索パス: ${useGPU ? "WebGPU" : "CPU Fallback"}`);

  // Terminate any previous workers
  searchWorkers.forEach((w) => w.terminate());
  searchWorkers = [];

  const vectorsPerWorker = Math.ceil(totalVectors / numWorkers);
  const workerPromises = [];
  const searchWorkerStartTime = performance.now();

  for (let i = 0; i < numWorkers; i++) {
    if (i * vectorsPerWorker >= totalVectors) continue;

    const worker = new Worker(workerScript, { type: "module" });
    searchWorkers.push(worker);

    const promise = new Promise((resolve, reject) => {
      worker.onmessage = (event) => {
        const { type, payload, message } = event.data;
        if (type === "search-complete") {
          log(
            `ワーカー ${i} が完了しました。結果 ${payload.results.length} 件`
          );
          resolve(payload.results);
        } else if (type === "search-error") {
          reject(new Error(`ワーカー ${i} エラー: ${message}`));
        }
      };
      worker.onerror = (err) =>
        reject(new Error(`ワーカー ${i} で予期せぬエラー: ${err.message}`));
    });

    workerPromises.push(promise);

    const offset = i * vectorsPerWorker;
    const count = Math.min(vectorsPerWorker, totalVectors - offset);

    log(`ワーカー ${i} にオフセット ${offset}, ${count}件を割り当てます`);
    worker.postMessage({
      type: "start-search",
      payload: {
        queryVector,
        partition: { offset, count },
        vectorSize: DINO_VECTOR_SIZE,
      },
    });
  }

  try {
    const allPartialResults = await Promise.all(workerPromises);
    const workerSearchTime = performance.now() - searchWorkerStartTime;
    log(
      `すべてのワーカーから結果を受信しました。結果を統合します... (${workerSearchTime.toFixed(
        2
      )}ms)`
    );

    const finalResults = allPartialResults
      .flat()
      .sort((a, b) => b.similarity - a.similarity)
      .slice(0, 10);

    await displayResults(finalResults);
  } catch (err) {
    log(`検索処理中にエラーが発生しました: ${err.message}`);
    console.error(err);
  } finally {
    // Clean up workers after search is complete
    searchWorkers.forEach((w) => w.terminate());
    searchWorkers = [];
    log("検索ワーカーをクリーンアップしました。");
    if (searchStartTime) {
      const totalSearchTime = performance.now() - searchStartTime;
      log(`検索全体の処理が完了しました。(${totalSearchTime.toFixed(2)}ms)`);
    }
  }
}

/**
 * Displays the search results in the DOM.
 */
async function displayResults(results) {
  log("検索結果を表示しています...");
  resultsContainer.innerHTML = "";

  const tx = configDb.transaction("config", "readonly");
  const store = tx.objectStore("config");
  const dirHandle = await new Promise((resolve, reject) => {
    const req = store.get("directoryHandle");
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });

  if (!dirHandle) {
    log("エラー: ディレクトリハンドルがDBに見つかりません。");
    return;
  }

  if (results.length === 0) {
    resultsContainer.textContent = "類似する画像は見つかりませんでした。";
    return;
  }

  for (const result of results) {
    try {
      const fileHandle = await dirHandle.getFileHandle(result.fileName);
      const file = await fileHandle.getFile();
      const url = URL.createObjectURL(file);

      const resultEl = document.createElement("div");
      resultEl.className = "result-item";

      const img = document.createElement("img");
      img.src = url;
      img.width = modelInputSize;

      const p = document.createElement("p");
      p.textContent = `${result.fileName} (類似度: ${result.similarity.toFixed(
        4
      )})`;

      resultEl.appendChild(img);
      resultEl.appendChild(p);
      resultsContainer.appendChild(resultEl);
    } catch (err) {
      log(`結果の画像表示中にエラー: ${result.fileName} - ${err.message}`);
      console.error(err);
    }
  }
}

// --- Index Import/Export ---

async function getAllVectors() {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(VECTOR_DB_NAME, VECTOR_DB_VERSION);
    request.onerror = (event) => reject(event.target.errorCode);
    request.onsuccess = (event) => {
      const db = event.target.result;
      if (!db.objectStoreNames.contains(VECTOR_STORE_NAME)) {
        db.close();
        return resolve([]);
      }
      const transaction = db.transaction([VECTOR_STORE_NAME], "readonly");
      const store = transaction.objectStore(VECTOR_STORE_NAME);
      const getAllRequest = store.getAll();
      getAllRequest.onsuccess = () => {
        resolve(getAllRequest.result);
        db.close();
      };
      getAllRequest.onerror = (event) => {
        reject(event.target.error);
        db.close();
      };
    };
  });
}

// --- Main Event Listeners ---

indexButton.addEventListener("click", async () => {
  log("画像フォルダの選択を開始します...");
  try {
    const dirHandle = await window.showDirectoryPicker();
    log(`フォルダが選択されました: ${dirHandle.name}`);

    configDb = await initConfigDB();

    log("ディレクトリハンドルをDBに保存します...");
    const txConfig = configDb.transaction("config", "readwrite");
    const storeConfig = txConfig.objectStore("config");
    storeConfig.put(dirHandle, "directoryHandle");
    await txConfig.done;
    log("ディレクトリハンドルを保存しました。");

    resultsContainer.innerHTML = "";
    progressBar.value = 0;
    indexProgressContainer.style.display = "block";

    indexingWorker.postMessage({ type: "start-indexing", dirHandle });
  } catch (err) {
    if (err.name === "AbortError") {
      log("フォルダの選択がキャンセルされました。");
    } else {
      log(`エラーが発生しました: ${err.message}`);
      console.error(err);
    }
  }
});

searchInput.addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;

  log(`検索画像が選択されました: ${file.name}`);
  resultsContainer.innerHTML = "";

  const vectorCount = await getVectorCount();
  if (vectorCount === 0) {
    log(
      "エラー: 検索対象のベクトルがDBにありません。先にインデックスを構築してください。"
    );
    return;
  }

  const queryEmbedding = await getEmbedding(file);

  if (queryEmbedding) {
    log(`ベクトル計算完了。次元数: ${queryEmbedding.length}`);
    await executeSearch(queryEmbedding);
  }
});

exportIndexButton.addEventListener("click", async () => {
  log("インデックスのエクスポートを開始します...");
  try {
    const allVectors = await getAllVectors();
    if (allVectors.length === 0) {
      log("エクスポートするインデックスがありません。");
      return;
    }

    // Convert Float32Array to regular array for JSON serialization
    const serializableVectors = allVectors.map(item => ({
      ...item,
      vector: Array.from(item.vector)
    }));

    const jsonString = JSON.stringify(serializableVectors);
    const compressed = pako.gzip(jsonString);

    const blob = new Blob([compressed], { type: "application/gzip" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "vector-index.json.gz";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);

    log(`インデックスを vector-index.json.gz としてエクスポートしました。`);
  } catch (err) {
    log(`エクスポート中にエラーが発生しました: ${err.message}`);
    console.error(err);
  }
});

importIndexButton.addEventListener("click", () => {
  importIndexInput.click();
});

importIndexInput.addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;

  log(`インデックスファイル [${file.name}] のインポートを開始します...`);

  const reader = new FileReader();
  reader.onload = (e) => {
    try {
      const compressedData = new Uint8Array(e.target.result);
      const decompressed = pako.inflate(compressedData, { to: "string" });
      const vectors = JSON.parse(decompressed);
      
      // Convert vector arrays back to Float32Array
      const finalVectors = vectors.map(item => ({
        ...item,
        vector: new Float32Array(item.vector)
      }));

      indexingWorker.postMessage({ type: "import-index", payload: finalVectors });
      log(`${finalVectors.length}件のベクトルをインポートするためにワーカーに送信しました。`);

    } catch (err) {
      log(`インデックスのインポート中にエラーが発生しました: ${err.message}`);
      console.error(err);
    }
  };
  reader.onerror = (e) => {
      log(`ファイルの読み込み中にエラーが発生しました: ${e.target.error}`);
  };
  reader.readAsArrayBuffer(file);
});

// --- Utility Functions ---

function log(message) {
  console.log(message);
  statusLog.textContent =
    `${new Date().toISOString()}: ${message}\n` + statusLog.textContent;
}

function setupWorker() {
  // This worker is now only for indexing
  indexingWorker = new Worker("dist/worker.js", { type: "module" });

  indexingWorker.onmessage = async (event) => {
    const { type, message, current, total, count } = event.data;
    switch (type) {
      case "log":
        log(message);
        break;
      case "progress":
        if (total) {
          progressBar.max = total;
        }
        if (current !== undefined) {
          progressBar.value = current;
        }
        break;
      case "indexing-complete":
        log(
          `ベクトル生成が完了しました。合計${count}個のファイルが処理されました。`
        );
        indexProgressContainer.style.display = "none";
        const newSize = await getVectorCount();
        log(`現在のDB内のベクトル数: ${newSize}`);
        break;
      case "error":
        log(`ワーカーエラー: ${message}`);
        indexProgressContainer.style.display = "none";
        break;
    }
  };

  indexingWorker.onerror = (error) => {
    log(
      `インデックス作成ワーカーで予期せぬエラーが発生しました: ${error.message}`
    );
    console.error(error);
    indexProgressContainer.style.display = "none";
  };
}

// Initialize the app
(async () => {
  log("アプリケーションを初期化しています...");
  setupWorker();
  await initConfigDB(); // Init DB for config
  const vectorCount = await getVectorCount();
  log(`現在のDB内のベクトル数: ${vectorCount}`);

  // Check for saved directory handle
  try {
    const tx = configDb.transaction("config", "readonly");
    const store = tx.objectStore("config");
    const dirHandle = await new Promise((resolve, reject) => {
      const req = store.get("directoryHandle");
      req.onsuccess = () => resolve(req.result);
      req.onerror = (e) => reject(e.target.error);
    });

    if (dirHandle) {
      log(
        `保存されたディレクトリハンドルを再読み込みしました: ${dirHandle.name}`
      );
    }
  } catch (err) {
    log("保存されたディレクトリハンドルはありません。");
  }

  log("アプリケーションの準備ができました。");
})();
