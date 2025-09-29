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
const DB_VERSION = 2; // Sync with main thread's DB version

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

// --- K-Means Clustering ---

/**
 * Calculates the cosine similarity between two vectors.
 */
function cosineSimilarity(vecA, vecB) {
  let dotProduct = 0;
  let magA = 0;
  let magB = 0;
  if (!vecA || !vecB) return 0;
  const len = Math.min(vecA.length, vecB.length);
  for (let i = 0; i < len; i++) {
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
 * Runs the Mini-Batch K-Means clustering algorithm for performance.
 * @param {Array<Float32Array>} data - The vector data to cluster.
 * @param {number} k - The number of clusters.
 * @param {number} batchSize - The size of each mini-batch.
 * @param {number} maxIterations - The maximum number of iterations over the data.
 * @returns {{centroids: Array<Float32Array>, assignments: Array<number>}}
 */
function runMiniBatchKMeans(data, k, batchSize = 1024, maxIterations = 10) {
  log("Mini-Batch K-Means を開始します...");

  // 1. Initialize centroids by randomly selecting k data points
  let centroids = [];
  const usedIndices = new Set();
  while (centroids.length < k) {
    const index = Math.floor(Math.random() * data.length);
    if (!usedIndices.has(index)) {
      centroids.push(new Float32Array(data[index]));
      usedIndices.add(index);
    }
  }

  const clusterCounts = new Array(k).fill(0);
  const totalIterations = Math.ceil(data.length / batchSize) * maxIterations;
  let currentIteration = 0;

  // 2. Iterate and update centroids with mini-batches
  for (let iter = 0; iter < maxIterations; iter++) {
    log(`K-Means エポック: ${iter + 1}/${maxIterations}`);
    const dataIndices = Array.from(data.keys()).sort(() => 0.5 - Math.random()); // Shuffle data

    for (let i = 0; i < data.length; i += batchSize) {
      const batchEnd = Math.min(i + batchSize, data.length);
      const miniBatchIndices = dataIndices.slice(i, batchEnd);

      currentIteration++;
      if (currentIteration % 20 === 0) {
        log(
          `Mini-Batch K-Means イテレーション: ${currentIteration}/${totalIterations}`
        );
      }

      const centroidUpdates = Array.from({ length: k }, () => []);

      // Assign points in mini-batch to nearest centroid
      for (const index of miniBatchIndices) {
        const point = data[index];
        let maxSimilarity = -Infinity;
        let bestCluster = -1;
        for (let j = 0; j < k; j++) {
          const similarity = cosineSimilarity(point, centroids[j]);
          if (similarity > maxSimilarity) {
            maxSimilarity = similarity;
            bestCluster = j;
          }
        }
        if (bestCluster !== -1) {
          centroidUpdates[bestCluster].push(point);
        }
      }

      // Update centroids using the online update rule
      for (let j = 0; j < k; j++) {
        if (centroidUpdates[j].length > 0) {
          for (const point of centroidUpdates[j]) {
            clusterCounts[j]++;
            const learningRate = 1 / (clusterCounts[j] + 10); // Add smoothing

            // Update centroid: c_new = (1 - learningRate) * c_old + learningRate * point
            for (let d = 0; d < centroids[j].length; d++) {
              centroids[j][d] =
                (1 - learningRate) * centroids[j][d] + learningRate * point[d];
            }
          }
        }
      }
    }
  }

  // Normalize all centroids after the final iteration
  for (let j = 0; j < k; j++) {
    let mag = 0;
    for (let d = 0; d < centroids[j].length; d++) {
      mag += centroids[j][d] * centroids[j][d];
    }
    mag = Math.sqrt(mag);
    if (mag > 0) {
      for (let d = 0; d < centroids[j][d]; d++) {
        centroids[j][d] /= mag;
      }
    }
  }

  log("クラスタリング完了。最終的な割り当てを計算しています...");

  // 3. Final assignment of all data points to the final centroids
  const assignments = new Array(data.length);
  for (let i = 0; i < data.length; i++) {
    let maxSimilarity = -Infinity;
    let bestCluster = -1;
    for (let j = 0; j < k; j++) {
      const similarity = cosineSimilarity(data[i], centroids[j]);
      if (similarity > maxSimilarity) {
        maxSimilarity = similarity;
        bestCluster = j;
      }
    }
    assignments[i] = bestCluster;
  }

  return { centroids, assignments };
}

// --- File System Traversal ---
/**
 * Recursively scans a directory and yields file information.
 * @param {FileSystemDirectoryHandle} dirHandle - The handle to the directory to scan.
 * @param {string} currentPath - The path of the current directory relative to the root.
 */
async function* getFilesRecursively(dirHandle, currentPath = "") {
  for await (const entry of dirHandle.values()) {
    const newPath = currentPath ? `${currentPath}/${entry.name}` : entry.name;
    if (entry.kind === "file") {
      if (entry.name.match(/\.(jpg|jpeg|png|webp)$/i)) {
        yield { path: newPath, fileHandle: entry };
      }
    } else if (entry.kind === "directory") {
      yield* getFilesRecursively(entry, newPath);
    }
  }
}

// --- Main Message Handler ---
self.onmessage = async (event) => {
  if (event.data.type === "start-indexing") {
    const { dirHandle } = event.data;
    const K = 1024; // Number of clusters for K-Means

    log("インデックス作成処理をワーカーで開始します。");

    try {
      await initDB();
      await loadModel();

      log("古いインデックスをクリアしています...");
      const txClear = db.transaction(["vectors", "centroids"], "readwrite");
      await Promise.all([
        txClear.objectStore("vectors").clear(),
        txClear.objectStore("centroids").clear(),
      ]);
      await txClear.done;
      log("インデックスのクリアが完了しました。");

      // 1. Recursively scan all files and get their embeddings
      log("ディレクトリをスキャンして全ファイルのベクトルを計算します...");
      const allFiles = [];
      for await (const fileInfo of getFilesRecursively(dirHandle)) {
        allFiles.push(fileInfo);
      }
      const fileCount = allFiles.length;
      log(`${fileCount}個の画像ファイルを検出しました。`);
      postMessage({ type: "progress", total: fileCount, current: 0 });

      const allEmbeddings = [];
      const allFilePaths = [];
      for (let i = 0; i < allFiles.length; i++) {
        const { path, fileHandle } = allFiles[i];
        try {
          const file = await fileHandle.getFile();
          log(`ベクトルを計算中 (${i + 1}/${fileCount}): ${path}`);
          const embedding = await getEmbedding(file);
          if (embedding) {
            allEmbeddings.push(embedding);
            allFilePaths.push(path);
          }
        } catch (fileError) {
          log(`ファイル処理中にエラー: ${path} - ${fileError.message}`);
        }
        postMessage({ type: "progress", current: i + 1 });
      }

      if (allEmbeddings.length < K) {
        // --- Linear Indexing Path (Small Dataset) ---
        log(
          `画像が${K}個未満のため、線形検索モードでインデックスを作成します。`
        );

        // Save vectors without cluster assignments
        log("ベクトルをデータベースに保存しています...");
        const txVectors = db.transaction("vectors", "readwrite");
        const vectorStore = txVectors.objectStore("vectors");
        for (let i = 0; i < allFilePaths.length; i++) {
          vectorStore.add({
            filePath: allFilePaths[i],
            embedding: allEmbeddings[i],
            // clusterId is intentionally omitted for linear search
          });
        }
        await txVectors.done;
        log(`${allFilePaths.length}個のベクトルを保存しました。`);
      } else {
        // --- Hierarchical Indexing Path (Large Dataset) ---

        // 2. Run K-Means clustering
        log("K-Meansクラスタリングを開始します...");
        const { centroids, assignments } = runMiniBatchKMeans(allEmbeddings, K);
        log("K-Meansクラスタリングが完了しました。");

        // 3. Save centroids to IndexedDB
        log("セントロイドをデータベースに保存しています...");
        const txCentroids = db.transaction("centroids", "readwrite");
        const centroidStore = txCentroids.objectStore("centroids");
        for (let i = 0; i < centroids.length; i++) {
          centroidStore.put({ id: i, centroid: centroids[i] });
        }
        await txCentroids.done;
        log(`${centroids.length}個のセントロイドを保存しました。`);

        // 4. Save vectors with their cluster assignments to IndexedDB
        log("ベクトルとクラスタ割り当てをデータベースに保存しています...");
        const txVectors = db.transaction("vectors", "readwrite");
        const vectorStore = txVectors.objectStore("vectors");
        for (let i = 0; i < allFilePaths.length; i++) {
          vectorStore.add({
            filePath: allFilePaths[i],
            embedding: allEmbeddings[i],
            clusterId: assignments[i],
          });
        }
        await txVectors.done;
        log(`${allFilePaths.length}個のベクトルを保存しました。`);
      }

      log(
        `インデックス作成完了。${allFilePaths.length}個のファイルを処理しました。`
      );
      postMessage({ type: "indexing-complete", count: allFilePaths.length });
    } catch (err) {
      // Ensure that any kind of thrown value is handled.
      const errorMessage =
        err instanceof Error ? err.message : String(err || "An unknown error occurred.");
      log(`インデックス作成中に致命的なエラーが発生しました: ${errorMessage}`);
      console.error("An error occurred in the worker:", err);
      postMessage({ type: "error", message: errorMessage });
    }
  }
};
