import ort from "onnxruntime-web";
import { LSH, HAVI } from "./havi.web.js";

// --- Utility Functions ---

function openDB(dbName, version, upgradeCallback) {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(dbName, version);
    request.onerror = (event) =>
      reject(`IndexedDB error: ${event.target.errorCode}`);
    request.onsuccess = (event) => resolve(event.target.result);
    if (upgradeCallback) {
      request.onupgradeneeded = (event) =>
        upgradeCallback(event.target.result, event);
    }
  });
}

function deleteDB(name) {
  return new Promise((resolve, reject) => {
    const request = indexedDB.deleteDatabase(name);
    request.onsuccess = () => resolve();
    request.onerror = (event) => reject(event.target.error);
  });
}

async function getFilesRecursively(dirHandle, path = "") {
  const files = [];
  for await (const entry of dirHandle.values()) {
    const newPath = path ? `${path}/${entry.name}` : entry.name;
    if (
      entry.kind === "file" &&
      (entry.name.endsWith(".jpg") ||
        entry.name.endsWith(".png") ||
        entry.name.endsWith(".jpeg") ||
        entry.name.endsWith(".webp"))
    ) {
      files.push(newPath);
    } else if (entry.kind === "directory") {
      files.push(...(await getFilesRecursively(entry, newPath)));
    }
  }
  return files;
}

async function getFileHandleByPath(dirHandle, path) {
  const parts = path.split("/");
  let currentHandle = dirHandle;
  for (let i = 0; i < parts.length - 1; i++) {
    currentHandle = await currentHandle.getDirectoryHandle(parts[i]);
  }
  return await currentHandle.getFileHandle(parts[parts.length - 1]);
}

// This is used by workers, but exported here to satisfy the main script's import.
async function imageToTensor_fp16(file, size) {
  // This function is not implemented in the main thread.
  return null;
}

export class VectorSearch {
  constructor(config = {}) {
    this.config = {
      modelPath: "/model_fp16.onnx",
      wasmPaths: "/dist/",
      modelInputSize: 224,
      dinoVectorSize: 384,
      lshTables: 8,
      lshHashes: 16,
      numInferenceWorkers: 2,
      dbWorkerPath: "dist/db.worker.js",
      inferenceWorkerPath: "dist/inference.worker.js",
      ...config,
    };

    this.onLog = config.onLog || console.log;
    this.onProgress = config.onProgress || ((p) => {});

    this.lsh = null;
    this.havi = null;
    this.searchSession = null;
    this.configDb = null;
    this.dirHandle = null; // To store the directory handle
    this.isInitialized = false;

    this.CONFIG_DB_NAME = "VectorSearchConfigDB";
    this.VECTOR_DB_NAME = "ImageVectorDB";
    this.HAVI_DB_NAME = "HAVI_DB";

    this.onLog("VectorSearch instance created.");
  }

  async init() {
    this.onLog("VectorSearch is initializing...");
    ort.env.wasm.wasmPaths = this.config.wasmPaths;
    await this._initConfigDB();

    try {
      const [lshConfig, dirHandle] = await Promise.all([
        this._getConfig("lshConfig"),
        this._getConfig("directoryHandle"),
      ]);

      if (dirHandle) {
        this.dirHandle = dirHandle;
        // Only query permission here, don't request it.
        const perm = await this.dirHandle.queryPermission({ mode: "read" });
        if (perm !== "granted") {
          this.onLog(
            "ファイルシステムへのアクセス権限がありません。検索時に権限が付与されます。"
          );
        }
      }

      if (lshConfig) {
        this.onLog("Found saved LSH config. Re-initializing index.");
        this.lsh = LSH.fromJSON(lshConfig);
        this.havi = new HAVI(this.lsh, this.VECTOR_DB_NAME, this.HAVI_DB_NAME);
        this.onLog("HAVI index is ready for search.");
      }
    } catch (err) {
      this.onLog(`Error during initialization: ${err.message}`);
    }
    this.isInitialized = true;
    this.onLog("VectorSearch initialized.");
  }

  async _verifyPermission() {
    if (!this.dirHandle) return false;
    const options = { mode: "read" };
    try {
      // Check if permission was already granted
      if ((await this.dirHandle.queryPermission(options)) === "granted") {
        return true;
      }
      // Request permission. If granted, return true.
      if ((await this.dirHandle.requestPermission(options)) === "granted") {
        return true;
      }
    } catch (error) {
      this.onLog(`Permission check failed: ${error.message}`);
      return false;
    }
    // Permission was denied.
    return false;
  }

  async startIndexing(dirHandle) {
    this.onLog("インデックス構築プロセスを開始します...");
    this.onProgress({
      show: true,
      value: 0,
      text: "インデックス構築を開始...",
    });
    this.dirHandle = dirHandle;

    try {
      this.onLog("古いデータベースを削除しています...");
      await Promise.all([
        deleteDB(this.HAVI_DB_NAME),
        deleteDB(this.VECTOR_DB_NAME),
        this._setConfig("directoryHandle", dirHandle),
      ]);
      this.onLog("古いデータベースの削除が完了しました。");

      this.lsh = new LSH(
        this.config.dinoVectorSize,
        this.config.lshTables,
        this.config.lshHashes
      );
      const lshParams = this.lsh.toJSON();
      await this._setConfig("lshConfig", lshParams);

      this.onLog("新しいデータベーススキーマを作成しています...");
      const haviDbPromise = openDB(this.HAVI_DB_NAME, 1, (db) => {
        for (let i = 0; i < this.config.lshTables; i++) {
          if (!db.objectStoreNames.contains(`table_${i}`)) {
            db.createObjectStore(`table_${i}`);
          }
        }
      });
      const vectorDbPromise = openDB(this.VECTOR_DB_NAME, 1, (db) => {
        if (!db.objectStoreNames.contains("vectors")) {
          db.createObjectStore("vectors", { keyPath: "id" });
        }
      });
      const [haviDbSchema, vectorDbSchema] = await Promise.all([
        haviDbPromise,
        vectorDbPromise,
      ]);
      haviDbSchema.close();
      const vectorDb = vectorDbSchema;

      this.onLog("画像ファイルを収集しています...");
      const imageFiles = await getFilesRecursively(dirHandle);
      this.onLog(`${imageFiles.length}個の画像ファイルを検出しました。`);
      if (imageFiles.length === 0) {
        this.onProgress({ hide: true });
        vectorDb.close();
        return;
      }
      this.onProgress({ max: imageFiles.length });

      const dbWorkers = this._startDbWorkers(this.config.lshTables);
      const inferenceWorkers = this._startInferenceWorkers(
        imageFiles,
        lshParams,
        vectorDb,
        dbWorkers
      );

      await Promise.all(inferenceWorkers.map((w) => w.completionPromise));
      this.onLog(
        "全ての推論ワーカーが完了しました。DBワーカーに最終書き込みを指示します..."
      );

      dbWorkers.forEach((w) => w.postMessage({ type: "flush" }));
      await Promise.all(dbWorkers.map((w) => w.completionPromise));
      this.onLog("全てのDBワーカーが書き込みを完了しました。");

      vectorDb.close();
      this.havi = new HAVI(this.lsh, this.VECTOR_DB_NAME, this.HAVI_DB_NAME);
      this.onLog("インデックス構築が成功しました！検索準備完了です。");
    } catch (err) {
      this.onLog(
        `インデックス構築プロセスでエラーが発生しました: ${err.message}`
      );
      console.error(err);
    } finally {
      this.onProgress({ hide: true });
    }
  }

  _startDbWorkers(numWorkers) {
    this.onLog(`${numWorkers}個のDB書き込みワーカーを起動します...`);
    const workers = [];
    for (let i = 0; i < numWorkers; i++) {
      const worker = new Worker(this.config.dbWorkerPath, { type: "module" });
      let readyResolve, flushedResolve;
      worker.readyPromise = new Promise((resolve) => (readyResolve = resolve));
      worker.completionPromise = new Promise(
        (resolve) => (flushedResolve = resolve)
      );

      worker.onmessage = (e) => {
        if (e.data.type === "ready") readyResolve();
        if (e.data.type === "flushed") flushedResolve();
        if (e.data.type === "log")
          this.onLog(`[DBワーカー ${i}] ${e.data.message}`);
      };
      worker.onerror = (e) =>
        this.onLog(`[DBワーカー ${i}] エラー: ${e.message}`);
      worker.postMessage({ type: "init", payload: { tableIndex: i } });
      workers.push(worker);
    }
    return workers;
  }

  _startInferenceWorkers(files, lshParams, vectorDb, dbWorkers) {
    this.onLog(
      `${this.config.numInferenceWorkers}個の推論ワーカーを起動します...`
    );
    const workers = [];
    const filesPerWorker = Math.ceil(
      files.length / this.config.numInferenceWorkers
    );
    let processedCount = 0;

    for (let i = 0; i < this.config.numInferenceWorkers; i++) {
      const worker = new Worker(this.config.inferenceWorkerPath, {
        type: "module",
      });
      let inferenceResolve;
      worker.completionPromise = new Promise(
        (resolve) => (inferenceResolve = resolve)
      );

      const workerFilePaths = files.slice(
        i * filesPerWorker,
        (i + 1) * filesPerWorker
      );

      worker.onmessage = async (e) => {
        const { type, payload, message } = e.data;
        switch (type) {
          case "log":
            this.onLog(`[推論ワーカー ${i}] ${message}`);
            break;
          case "result":
            const vectorTx = vectorDb.transaction(["vectors"], "readwrite");
            const vectorStore = vectorTx.objectStore("vectors");
            for (const item of payload) {
              vectorStore.put({ id: item.id, vector: item.vector });
              for (
                let tableIndex = 0;
                tableIndex < item.hashes.length;
                tableIndex++
              ) {
                dbWorkers[tableIndex].postMessage({
                  type: "add",
                  payload: { hash: item.hashes[tableIndex], id: item.id },
                });
              }
            }
            await vectorTx.done;
            processedCount += payload.length;
            this.onProgress({ value: processedCount });
            break;
          case "inference-complete":
            inferenceResolve();
            worker.terminate();
            break;
          case "error":
            this.onLog(`[推論ワーカー ${i}] エラー: ${message}`);
            inferenceResolve();
            break;
        }
      };

      worker.onerror = (e) =>
        this.onLog(`[推論ワーカー ${i}] エラー: ${e.message}`);

      // Convert file paths to File objects before sending to worker
      const getFileObjects = async () => {
        const fileObjects = [];
        for (const path of workerFilePaths) {
          try {
            const handle = await getFileHandleByPath(this.dirHandle, path);
            const file = await handle.getFile();
            // The worker needs the file object. The name is attached to the file object.
            fileObjects.push(file);
          } catch (err) {
            this.onLog(
              `インデックス作成中にファイルを取得できませんでした: ${path} - ${err.message}`
            );
          }
        }
        return fileObjects;
      };

      getFileObjects().then((fileObjects) => {
        if (fileObjects.length > 0) {
          worker.postMessage({
            type: "start-indexing",
            files: fileObjects,
            lshParams,
            modelPath: this.config.modelPath,
          });
        } else {
          // If no files could be retrieved, resolve the promise to not block the process
          inferenceResolve();
        }
      });

      workers.push(worker);
    }
    return workers;
  }

  async search(imageFile, topK = 10) {
    // Verify permissions at the beginning of a user-initiated action
    const hasPermission = await this._verifyPermission();
    if (!hasPermission) {
      const message =
        "エラー: ファイルシステムへのアクセス権限がありません。フォルダを再選択してください。";
      this.onLog(message);
      throw new Error(message);
    }

    if (!this.havi) {
      const message = "エラー: 検索インデックスが初期化されていません。";
      this.onLog(message);
      throw new Error(message);
    }

    const searchStartTime = performance.now();
    this.onLog(`検索画像: ${imageFile.name}`);

    try {
      const queryEmbedding = await this._getEmbedding(imageFile);
      if (!queryEmbedding) {
        throw new Error("画像のベクトル化に失敗しました。");
      }
      this.onLog(
        `クエリベクトルの生成が完了しました (${(
          performance.now() - searchStartTime
        ).toFixed(2)}ms)`
      );
      this.onLog(
        `  > クエリベクトル (最初の5次元): ${Array.from(
          queryEmbedding.slice(0, 5)
        )
          .map((v) => v.toFixed(4))
          .join(", ")}`
      );

      let results = [];
      let probeDistance = 1;
      const maxProbes = 3; // 最大試行回数

      while (results.length < topK && probeDistance <= maxProbes) {
        this.onLog(`HAVI検索中 (probeDistance: ${probeDistance})...`);
        const currentResults = await this.havi.search(
          queryEmbedding,
          topK,
          probeDistance
        );

        // 新しい結果を既存の結果セットに追加（重複を避ける）
        const existingIds = new Set(results.map((r) => r.id));
        for (const res of currentResults) {
          if (!existingIds.has(res.id)) {
            results.push(res);
          }
        }

        // 距離でソートし直す
        results.sort((a, b) => a.distance - b.distance);

        // topKを超えた場合は切り詰める
        if (results.length > topK) {
          results = results.slice(0, topK);
        }

        this.onLog(
          `検索結果: ${results.length}件 (probeDistance: ${probeDistance})`
        );

        if (results.length >= topK) {
          break; // 十分な結果が得られたらループを抜ける
        }

        probeDistance++;
      }

      this.onLog(
        `HAVI検索完了: ${results.length}件 (${(
          performance.now() - searchStartTime
        ).toFixed(2)}ms)`
      );
      if (results.length > 0) {
        this.onLog(
          `  > 最近傍の結果: id=${
            results[0].id
          }, distance=${results[0].distance.toFixed(4)}`
        );
      }

      const formattedResults = await this._formatResults(results);
      this.onLog(`フォーマットされた結果: ${formattedResults.length}件`);
      return formattedResults;
    } catch (err) {
      this.onLog(`検索中にエラーが発生しました: ${err.message}`);
      console.error(err);
      return []; // Return empty array on error
    }
  }

  async _formatResults(results) {
    if (!this.dirHandle) {
      this.onLog(
        "エラー: 結果の画像URLを生成できません。ディレクトリハンドルがありません。"
      );
      return [];
    }

    const formatted = [];
    for (const result of results) {
      try {
        const fileHandle = await getFileHandleByPath(this.dirHandle, result.id);
        const file = await fileHandle.getFile();
        const url = URL.createObjectURL(file);
        formatted.push({
          id: result.id,
          similarity: 1 / (1 + result.distance), // Convert distance to similarity
          objectURL: url,
        });
      } catch (err) {
        this.onLog(`結果の処理中にエラー: ${result.id} - ${err.message}`);
      }
    }
    return formatted;
  }

  async _getEmbedding(file) {
    return new Promise((resolve, reject) => {
      this.onLog("一時的な推論ワーカーを起動してベクトルを生成します...");
      const worker = new Worker(this.config.inferenceWorkerPath, {
        type: "module",
      });

      worker.onmessage = (e) => {
        const { type, payload, message } = e.data;
        if (type === "log") {
          this.onLog(`[一時ワーカー] ${message}`);
        }
        if (type === "result") {
          this.onLog("一時ワーカーからベクトルを受け取りました。");
          worker.terminate();
          // The worker sends back an array, we just need the first one.
          resolve(payload[0]?.vector);
        }
        if (type === "error") {
          this.onLog(`一時ワーカーでエラー: ${message}`);
          worker.terminate();
          reject(new Error(message));
        }
      };

      worker.onerror = (e) => {
        this.onLog(`一時ワーカーで致命的なエラー: ${e.message}`);
        worker.terminate();
        reject(e);
      };

      // Use a special type for single-file inference
      worker.postMessage({ type: "start-single-inference", files: [file], modelPath: this.config.modelPath });
    });
  }

  async _initSearchSession() {
    // This method is now obsolete, as session is managed by the worker.
    // Kept to avoid breaking calls, but it does nothing.
  }

  async _initConfigDB() {
    if (this.configDb) return;
    this.configDb = await openDB(this.CONFIG_DB_NAME, 1, (db) => {
      if (!db.objectStoreNames.contains("config"))
        db.createObjectStore("config");
    });
  }

  async _getConfig(key) {
    return new Promise((resolve, reject) => {
      const tx = this.configDb.transaction("config", "readonly");
      const req = tx.objectStore("config").get(key);
      req.onsuccess = () => resolve(req.result);
      req.onerror = (e) => reject(e.target.error);
    });
  }

  async _setConfig(key, value) {
    const tx = this.configDb.transaction("config", "readwrite");
    await tx.objectStore("config").put(value, key);
    return tx.done;
  }
}

// Export utilities that might be needed by the UI or workers
export {
  LSH,
  HAVI,
  getFilesRecursively,
  getFileHandleByPath,
  openDB,
  deleteDB,
  imageToTensor_fp16,
};
