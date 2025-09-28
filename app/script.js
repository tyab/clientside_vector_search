// DOM Elements
const indexButton = document.getElementById("index-button");
const searchInput = document.getElementById("search-input");
const statusLog = document.getElementById("status-log");
const resultsContainer = document.getElementById("results-container");
const indexProgressContainer = document.getElementById(
  "index-progress-container"
);
const progressBar = document.getElementById("index-progress-bar");

// --- Web Worker ---
let worker;

// --- IndexedDB ---
let db;
const DB_NAME = "VectorSearchDB";
const DB_VERSION = 2; // Incremented version to trigger onupgradeneeded

// --- ONNX Model & Session ---
let session;
const modelPath = "model_fp16.onnx";

// Constants from preprocessor_config.json
const modelInputSize = 224;
const mean = [0.485, 0.456, 0.406];
const std = [0.229, 0.224, 0.225];

/**
 * Initializes the IndexedDB database and object stores.
 */
async function initDB() {
  return new Promise((resolve, reject) => {
    if (db) {
      resolve(db);
      return;
    }
    log("データベースを初期化しています...");
    const request = indexedDB.open(DB_NAME, DB_VERSION);

    request.onerror = (event) => {
      log(`データベースエラー: ${event.target.errorCode}`);
      reject(event.target.errorCode);
    };

    request.onsuccess = (event) => {
      db = event.target.result;
      log("データベースの初期化が完了しました。");
      resolve(db);
    };

    request.onupgradeneeded = (event) => {
      log("データベースをアップグレードします。");
      const tempDb = event.target.result;
      const transaction = event.target.transaction;

      // configストアがなければ作成（新規インストール時）
      if (!tempDb.objectStoreNames.contains("config")) {
        log('"config"オブジェクトストアを作成します。');
        tempDb.createObjectStore("config");
      }

      // centroidsストアがなければ作成
      if (!tempDb.objectStoreNames.contains("centroids")) {
        log('"centroids"オブジェクトストアを作成します。');
        // id: 0-1023, centroid: a float array
        tempDb.createObjectStore("centroids", { keyPath: "id" });
      }

      // vectorsストアを作成または更新
      let vectorStore;
      if (tempDb.objectStoreNames.contains("vectors")) {
        log('"vectors"オブジェクトストアを更新します。');
        vectorStore = transaction.objectStore("vectors");
        if (vectorStore.indexNames.contains("fileName")) {
          vectorStore.deleteIndex("fileName");
          log("古い'fileName'インデックスを削除しました。");
        }
      } else {
        log('"vectors"オブジェクトストアを作成します。');
        vectorStore = tempDb.createObjectStore("vectors", {
          keyPath: "id",
          autoIncrement: true,
        });
      }

      if (!vectorStore.indexNames.contains("filePath")) {
        log("新しい'filePath'インデックスを作成します。");
        vectorStore.createIndex("filePath", "filePath", { unique: true });
      }
      if (!vectorStore.indexNames.contains("clusterId")) {
        log("新しい'clusterId'インデックスを作成します。");
        vectorStore.createIndex("clusterId", "clusterId", { unique: false });
      }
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
  // Set common paths
  ort.env.wasm.wasmPaths =
    "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.0/dist/";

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

/**
 * Preprocesses an image file into a tensor for the model.
 * This function is used for single-image search on the main thread.
 */
function imageToTensor(file) {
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
        const float32Data = new Float32Array(
          3 * modelInputSize * modelInputSize
        );

        for (let i = 0; i < modelInputSize * modelInputSize; i++) {
          const r = data[i * 4 + 0] / 255;
          const g = data[i * 4 + 1] / 255;
          const b = data[i * 4 + 2] / 255;

          float32Data[i] = (r - mean[0]) / std[0];
          float32Data[i + modelInputSize * modelInputSize] =
            (g - mean[1]) / std[1];
          float32Data[i + 2 * modelInputSize * modelInputSize] =
            (b - mean[2]) / std[2];
        }

        const tensor = new ort.Tensor("float32", float32Data, [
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
        const float16Data = new Float16Array(
          3 * modelInputSize * modelInputSize
        );

        for (let i = 0; i < modelInputSize * modelInputSize; i++) {
          const r = data[i * 4 + 0] / 255;
          const g = data[i * 4 + 1] / 255;
          const b = data[i * 4 + 2] / 255;

          float16Data[i] = (r - mean[0]) / std[0];
          float16Data[i + modelInputSize * modelInputSize] =
            (g - mean[1]) / std[1];
          float16Data[i + 2 * modelInputSize * modelInputSize] =
            (b - mean[2]) / std[2];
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
    return outputTensor.data;
  } catch (err) {
    log(`ベクトル生成エラー: ${err.message}`);
    console.error(err);
    return null;
  }
}

/**
 * Calculates the cosine similarity between two vectors.
 */
function cosineSimilarity(vecA, vecB) {
  let dotProduct = 0;
  let magA = 0;
  let magB = 0;
  for (let i = 0; i < vecA.length; i++) {
    dotProduct += vecA[i] * vecB[i];
    magA += vecA[i] * vecA[i];
    magB += vecB[i] * vecB[i];
  }
  magA = Math.sqrt(magA);
  magB = Math.sqrt(magB);
  if (magA === 0 || magB === 0) {
    return 0;
  }
  return dotProduct / (magA * magB);
}

/**
 * Traverses a directory structure to get a file handle from a relative path.
 * @param {FileSystemDirectoryHandle} rootDirHandle - The root directory.
 * @param {string} path - The relative path to the file (e.g., 'subdir/image.png').
 * @returns {Promise<FileSystemFileHandle|null>}
 */
async function getFileHandleByPath(rootDirHandle, path) {
  const parts = path.split("/");
  let currentHandle = rootDirHandle;
  try {
    for (let i = 0; i < parts.length - 1; i++) {
      currentHandle = await currentHandle.getDirectoryHandle(parts[i]);
    }
    return await currentHandle.getFileHandle(parts[parts.length - 1]);
  } catch (err) {
    console.error(`Error getting file handle for path: ${path}`, err);
    return null;
  }
}

/**
 * Displays the search results in the DOM.
 */
async function displayResults(results) {
  log("検索結果を表示しています...");
  resultsContainer.innerHTML = "";

  const tx = db.transaction("config", "readonly");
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
      // Use the new helper function to get file handle from relative path
      const fileHandle = await getFileHandleByPath(dirHandle, result.filePath);
      if (!fileHandle) {
        log(`ファイルハンドルが見つかりません: ${result.filePath}`);
        continue;
      }

      const file = await fileHandle.getFile();
      const url = URL.createObjectURL(file);

      const resultEl = document.createElement("div");
      resultEl.className = "result-item";

      const img = document.createElement("img");
      img.src = url;
      img.width = modelInputSize;

      const p = document.createElement("p");
      p.textContent = `${result.filePath} (類似度: ${result.similarity.toFixed(
        4
      )})`;

      resultEl.appendChild(img);
      resultEl.appendChild(p);
      resultsContainer.appendChild(resultEl);
    } catch (err) {
      log(`結果の画像表示中にエラー: ${result.filePath} - ${err.message}`);
      console.error(err);
    }
  }
}

// --- Main Event Listeners ---

indexButton.addEventListener("click", async () => {
  log("画像フォルダの選択を開始します...");
  try {
    const dirHandle = await window.showDirectoryPicker();
    log(`フォルダが選択されました: ${dirHandle.name}`);

    db = await initDB();

    log("ディレクトリハンドルをDBに保存します...");
    const txConfig = db.transaction("config", "readwrite");
    const storeConfig = txConfig.objectStore("config");
    storeConfig.put(dirHandle, "directoryHandle");
    await txConfig.done;
    log("ディレクトリハンドルを保存しました。");

    // Clear previous results and progress
    resultsContainer.innerHTML = "";
    progressBar.value = 0;
    indexProgressContainer.style.display = "block";

    // Start the worker
    worker.postMessage({ type: "start-indexing", dirHandle });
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

  const queryEmbedding = await getEmbedding(file);
  if (!queryEmbedding) return;

  log(`ベクトル計算完了。次元数: ${queryEmbedding.length}`);
  log("検索モードを確認しています...");

  const tx = db.transaction(["centroids", "vectors"], "readonly");
  const centroidStore = tx.objectStore("centroids");
  const vectorStore = tx.objectStore("vectors");

  const centroidCount = await new Promise((resolve, reject) => {
    const req = centroidStore.count();
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });

  let results = [];

  if (centroidCount > 0) {
    // --- Hierarchical Search Path ---
    log("階層インデックスを検出しました。高速検索を実行します。");

    const allCentroids = await new Promise((resolve, reject) => {
      const req = centroidStore.getAll();
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });

    let bestClusterId = -1;
    let maxSimilarity = -Infinity;
    for (const centroid of allCentroids) {
      const similarity = cosineSimilarity(queryEmbedding, centroid.centroid);
      if (similarity > maxSimilarity) {
        maxSimilarity = similarity;
        bestClusterId = centroid.id;
      }
    }
    log(`最も近いクラスタが見つかりました: ID ${bestClusterId}`);

    const clusterIndex = vectorStore.index("clusterId");
    const vectorsInCluster = await new Promise((resolve, reject) => {
      const req = clusterIndex.getAll(IDBKeyRange.only(bestClusterId));
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });

    if (vectorsInCluster.length === 0) {
      log("このクラスタには画像が見つかりませんでした。");
    } else {
      for (const item of vectorsInCluster) {
        const similarity = cosineSimilarity(queryEmbedding, item.embedding);
        results.push({ filePath: item.filePath, similarity: similarity });
      }
      log(
        `検索完了。${allCentroids.length}個のクラスタと${vectorsInCluster.length}個のアイテムを比較しました。`
      );
    }
  } else {
    // --- Linear Search Path (Fallback) ---
    log("線形インデックスを検出しました。総当たり検索を実行します。");

    const allVectors = await new Promise((resolve, reject) => {
      const req = vectorStore.getAll();
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });

    if (allVectors.length === 0) {
      log("インデックスにベクトルがありません。");
    } else {
      for (const item of allVectors) {
        const similarity = cosineSimilarity(queryEmbedding, item.embedding);
        results.push({ filePath: item.filePath, similarity: similarity });
      }
      log(`検索完了。${allVectors.length}個のアイテムと比較しました。`);
    }
  }

  if (results.length > 0) {
    results.sort((a, b) => b.similarity - a.similarity);
    await displayResults(results.slice(0, 10)); // Show top 10
  } else {
    resultsContainer.textContent = "類似する画像は見つかりませんでした。";
  }
});

// --- Utility Functions ---

function log(message) {
  console.log(message);
  statusLog.textContent = `${new Date().toISOString()}: ${message}\n${
    statusLog.textContent
  }`;
}

function setupWorker() {
  worker = new Worker("worker.js");

  worker.onmessage = (event) => {
    const { type, message, current, total, count } = event.data;
    switch (type) {
      case "log":
        log(message);
        break;
      case "progress":
        if (total) {
          progressBar.max = total;
        }
        if (current) {
          progressBar.value = current;
        }
        break;
      case "indexing-complete":
        log(
          `インデックス作成が完了しました。合計${count}個のファイルが処理されました。`
        );
        indexProgressContainer.style.display = "none";
        break;
      case "error":
        log(`ワーカーエラー: ${message}`);
        indexProgressContainer.style.display = "none";
        break;
    }
  };

  worker.onerror = (error) => {
    log(`ワーカーで予期せぬエラーが発生しました: ${error.message}`);
    console.error(error);
    indexProgressContainer.style.display = "none";
  };
}

// Initialize the app
(async () => {
  log("アプリケーションを初期化しています...");
  setupWorker();
  db = await initDB();

  // Check for saved directory handle
  try {
    const tx = db.transaction("config", "readonly");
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
