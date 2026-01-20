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

export class VectorDatabase {
  constructor(config = {}) {
    this.config = {
      wasmPaths: "/dist/",
      vectorSize: 384, // Renamed from dinoVectorSize
      lshTables: 8,
      lshHashes: 16,
      dbWorkerPath: "dist/db.worker.js",
      ...config,
    };

    // Backward compatibility for dinoVectorSize
    if (config.dinoVectorSize) {
        this.config.vectorSize = config.dinoVectorSize;
    }

    this.onLog = config.onLog || console.log;
    this.onProgress = config.onProgress || ((p) => {});

    this.lsh = null;
    this.havi = null;
    this.configDb = null;
    this.isInitialized = false;

    this.CONFIG_DB_NAME = "VectorSearchConfigDB";
    this.VECTOR_DB_NAME = "ImageVectorDB"; // Keeping name for compatibility, or make configurable
    this.HAVI_DB_NAME = "HAVI_DB";

    if (config.vectorDbName) this.VECTOR_DB_NAME = config.vectorDbName;
    if (config.haviDbName) this.HAVI_DB_NAME = config.haviDbName;

    this.onLog("VectorDatabase instance created.");
  }

  async init() {
    this.onLog("VectorDatabase is initializing...");
    ort.env.wasm.wasmPaths = this.config.wasmPaths;
    await this._initConfigDB();

    try {
      const lshConfig = await this._getConfig("lshConfig");

      if (lshConfig && lshConfig.dim === this.config.vectorSize) {
        this.onLog("Found saved LSH config. Re-initializing index.");
        this.lsh = LSH.fromJSON(lshConfig);
        this.havi = new HAVI(this.lsh, this.VECTOR_DB_NAME, this.config.vectorSize, this.HAVI_DB_NAME);
        this.onLog("HAVI index is ready for search.");
      } else {
        this.onLog("No valid LSH config found. Index needs to be created.");
      }
    } catch (err) {
      this.onLog(`Error during initialization: ${err.message}`);
    }
    this.isInitialized = true;
    this.onLog("VectorDatabase initialized.");
  }

  async _setupDatabases() {
      this.onLog("Clearing old databases...");
      await Promise.all([
        deleteDB(this.HAVI_DB_NAME),
        deleteDB(this.VECTOR_DB_NAME),
      ]);
      this.onLog("Old databases cleared.");

      this.lsh = new LSH(
        this.config.vectorSize,
        this.config.lshTables,
        this.config.lshHashes
      );
      const lshParams = this.lsh.toJSON();
      await this._setConfig("lshConfig", lshParams);

      this.onLog("Creating new database schemas...");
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
      const [, vectorDb] = await Promise.all([haviDbPromise, vectorDbPromise]);
      this.onLog("Database schemas created.");
      return vectorDb;
  }

  async _buildIndexFromVectors(vectors, vectorDb) {
      this.onLog(`Building index from ${vectors.length} vectors...`);
      const dbWorkers = this._startDbWorkers(this.config.lshTables);

      const vectorTx = vectorDb.transaction(["vectors"], "readwrite");
      const vectorStore = vectorTx.objectStore("vectors");
      
      for (const item of vectors) {
          const lshHashes = this.lsh.getHash(item.vector);
          vectorStore.put(item);
          for (let tableIndex = 0; tableIndex < lshHashes.length; tableIndex++) {
              dbWorkers[tableIndex].postMessage({
                  type: "add",
                  payload: { hash: lshHashes[tableIndex], id: item.id },
              });
          }
          this.onProgress({ value: this.onProgress.value ? this.onProgress.value + 1 : 1 });
      }
      await vectorTx.done;

      this.onLog("All vectors processed. Finalizing database writes...");
      dbWorkers.forEach((w) => w.postMessage({ type: "flush" }));
      await Promise.all(dbWorkers.map((w) => w.completionPromise));
      this.onLog("All DB workers have finished writing.");

      vectorDb.close();
      this.havi = new HAVI(this.lsh, this.VECTOR_DB_NAME, this.config.vectorSize, this.HAVI_DB_NAME);
      this.onLog("Indexing successful! Ready to search.");
  }

  async indexVectors(vectors) {
      this.onLog("Starting direct vector indexing process...");
      this.onProgress({ show: true, value: 0, max: vectors.length, text: "Starting indexing..." });
      try {
          const vectorDb = await this._setupDatabases();
          await this._buildIndexFromVectors(vectors, vectorDb);
      } catch(err) {
          this.onLog(`Error during direct vector indexing: ${err.message}`);
          console.error(err);
      } finally {
          this.onProgress({ hide: true });
      }
  }

  async searchByVector(queryVector, topK = 10) {
    if (!this.havi) {
      const message = "Error: Search index is not initialized.";
      this.onLog(message);
      throw new Error(message);
    }

    const searchStartTime = performance.now();
    this.onLog(`Searching by vector...`);
    this.onLog(`  > Query vector (first 5 dims): ${Array.from(queryVector.slice(0, 5)).map(v => v.toFixed(4)).join(", ")}`);

    let results = [];
    let probeDistance = 1;
    const maxProbes = 3;

    while (results.length < topK && probeDistance <= maxProbes) {
      this.onLog(`Searching HAVI (probeDistance: ${probeDistance})...`);
      const currentResults = await this.havi.search(queryVector, topK, probeDistance);

      const existingIds = new Set(results.map(r => r.id));
      for (const res of currentResults) {
        if (!existingIds.has(res.id)) {
          results.push(res);
        }
      }
      results.sort((a, b) => a.distance - b.distance);
      if (results.length > topK) {
        results = results.slice(0, topK);
      }

      if (results.length >= topK) break;
      probeDistance++;
    }

    this.onLog(`HAVI search complete: ${results.length} results in ${(performance.now() - searchStartTime).toFixed(2)}ms`);
    return results;
  }

  // Generic search function that can be overridden or used with text hydration
  async search(query, topK = 10) {
      // If query is vector, call searchByVector
      if (Array.isArray(query) || query instanceof Float32Array) {
          const rawResults = await this.searchByVector(query, topK);
          return this._formatResults(rawResults);
      }
      throw new Error("Search query must be a vector in VectorDatabase.");
  }

  async _formatResults(results) {
        // Base implementation: try to fetch text if available
        this.onLog("Formatting results with text content if available.");
        const vectorTx = (await this.havi._getVectorDB()).transaction("vectors", "readonly");
        const vectorStore = vectorTx.objectStore("vectors");
        const promises = results.map(result => new Promise(resolve => {
            const req = vectorStore.get(result.id);
            req.onsuccess = () => resolve({ ...result, text: req.result?.text || '' });
            req.onerror = () => resolve({ ...result, text: '' });
        }));
        return Promise.all(promises);
  }

  _startDbWorkers(numWorkers) {
    this.onLog(`Starting ${numWorkers} DB write workers...`);
    const workers = [];
    for (let i = 0; i < numWorkers; i++) {
      const worker = new Worker(this.config.dbWorkerPath, { type: "module" });
      let readyResolve, flushedResolve;
      worker.readyPromise = new Promise((resolve) => (readyResolve = resolve));
      worker.completionPromise = new Promise((resolve) => (flushedResolve = resolve));

      worker.onmessage = (e) => {
        if (e.data.type === "ready") readyResolve();
        if (e.data.type === "flushed") flushedResolve();
        if (e.data.type === "log") this.onLog(`[DB Worker ${i}] ${e.data.message}`);
      };
      worker.onerror = (e) => this.onLog(`[DB Worker ${i}] Error: ${e.message}`);
      worker.postMessage({ type: "init", payload: { tableIndex: i } });
      workers.push(worker);
    }
    return workers;
  }

  async _initConfigDB() {
    if (this.configDb) return;
    this.configDb = await openDB(this.CONFIG_DB_NAME, 1, (db) => {
      if (!db.objectStoreNames.contains("config")) db.createObjectStore("config");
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

export class ImageVectorSearch extends VectorDatabase {
  constructor(config = {}) {
    super(config);
    this.config = {
        ...this.config,
        modelPath: "/model_fp16.onnx",
        modelInputSize: 224,
        numInferenceWorkers: 2,
        inferenceWorkerPath: "dist/inference.worker.js",
        ...config
    };
    this.dirHandle = null;
  }

  async init() {
      await super.init();
      const dirHandle = await this._getConfig("directoryHandle");
      if (dirHandle) {
        this.dirHandle = dirHandle;
        const perm = await this.dirHandle.queryPermission({ mode: "read" });
        if (perm !== "granted") {
          this.onLog(
            "File system access not granted. Permission will be requested on search."
          );
        }
      }
  }

  async startIndexing(dirHandle) {
    this.onLog("Starting image indexing process...");
    this.onProgress({ show: true, value: 0, text: "Starting indexing..." });
    this.dirHandle = dirHandle;

    // Save dirHandle to config
    await this._setConfig("directoryHandle", dirHandle);

    try {
      // Re-setup databases (clears old data)
      const vectorDb = await this._setupDatabases();

      this.onLog("Collecting image files...");
      const imageFiles = await getFilesRecursively(dirHandle);
      this.onLog(`Found ${imageFiles.length} image files.`);
      if (imageFiles.length === 0) {
        this.onProgress({ hide: true });
        vectorDb.close();
        return;
      }
      this.onProgress({ max: imageFiles.length });

      await this._calculateImageEmbeddings(imageFiles, vectorDb);

    } catch (err) {
      this.onLog(`Error during image indexing: ${err.message}`);
      console.error(err);
    } finally {
      this.onProgress({ hide: true });
    }
  }

  async _calculateImageEmbeddings(files, vectorDb) {
      return new Promise(async (resolve, reject) => {
        const lshParams = this.lsh.toJSON();
        const dbWorkers = this._startDbWorkers(this.config.lshTables);

        const inferenceWorkers = this._startInferenceWorkers(files, lshParams, vectorDb, dbWorkers);

        await Promise.all(inferenceWorkers.map((w) => w.completionPromise));
        this.onLog("All inference workers finished. Finalizing DB writes...");

        dbWorkers.forEach((w) => w.postMessage({ type: "flush" }));
        await Promise.all(dbWorkers.map((w) => w.completionPromise));
        this.onLog("All DB workers finished writing.");

        vectorDb.close();
        this.havi = new HAVI(this.lsh, this.VECTOR_DB_NAME, this.config.vectorSize, this.HAVI_DB_NAME);
        this.onLog("Indexing successful! Ready to search.");
        resolve();
      });
  }

  _startInferenceWorkers(files, lshParams, vectorDb, dbWorkers) {
    this.onLog(`Starting ${this.config.numInferenceWorkers} inference workers...`);
    const workers = [];
    const filesPerWorker = Math.ceil(files.length / this.config.numInferenceWorkers);
    let processedCount = 0;

    for (let i = 0; i < this.config.numInferenceWorkers; i++) {
      const worker = new Worker(this.config.inferenceWorkerPath, { type: "module" });
      let inferenceResolve;
      worker.completionPromise = new Promise((resolve) => (inferenceResolve = resolve));

      const workerFilePaths = files.slice(i * filesPerWorker, (i + 1) * filesPerWorker);

      worker.onmessage = async (e) => {
        const { type, payload, message } = e.data;
        switch (type) {
          case "log":
            this.onLog(`[Inference Worker ${i}] ${message}`);
            break;
          case "result":
            const vectorTx = vectorDb.transaction(["vectors"], "readwrite");
            const vectorStore = vectorTx.objectStore("vectors");
            for (const item of payload) {
              vectorStore.put({ id: item.id, vector: item.vector });
              for (let tableIndex = 0; tableIndex < item.hashes.length; tableIndex++) {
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
            this.onLog(`[Inference Worker ${i}] Error: ${message}`);
            inferenceResolve();
            break;
        }
      };

      worker.onerror = (e) => this.onLog(`[Inference Worker ${i}] Error: ${e.message}`);

      const getFileObjects = async () => {
        const fileObjects = [];
        for (const path of workerFilePaths) {
          try {
            const handle = await getFileHandleByPath(this.dirHandle, path);
            const file = await handle.getFile();
            fileObjects.push(file);
          } catch (err) {
            this.onLog(`Could not get file during indexing: ${path} - ${err.message}`);
          }
        }
        return fileObjects;
      };

      getFileObjects().then((fileObjects) => {
        if (fileObjects.length > 0) {
          worker.postMessage({ type: "start-indexing", files: fileObjects, lshParams, modelPath: this.config.modelPath });
        } else {
          inferenceResolve();
        }
      });

      workers.push(worker);
    }
    return workers;
  }

  async _verifyPermission() {
      if (!this.dirHandle) return false;
      if ((await this.dirHandle.queryPermission({ mode: "read" })) === "granted") {
        return true;
      }
      if ((await this.dirHandle.requestPermission({ mode: "read" })) === "granted") {
        return true;
      }
      return false;
  }

  async search(imageFile, topK = 10) {
    const hasPermission = await this._verifyPermission();
    if (!hasPermission) {
      const message = "Error: File system access not granted. Please re-select the folder.";
      this.onLog(message);
      throw new Error(message);
    }

    const searchStartTime = performance.now();
    this.onLog(`Searching for image: ${imageFile.name}`);

    try {
      const queryEmbedding = await this._getEmbedding(imageFile);
      if (!queryEmbedding) throw new Error("Failed to get embedding for the image.");
      this.onLog(`Query embedding generated in ${(performance.now() - searchStartTime).toFixed(2)}ms`);

      const results = await this.searchByVector(queryEmbedding, topK);

      const formattedResults = await this._formatResults(results);
      this.onLog(`Formatted ${formattedResults.length} results.`);
      return formattedResults;
    } catch (err) {
      this.onLog(`Error during search: ${err.message}`);
      console.error(err);
      return [];
    }
  }

  async _getEmbedding(file) {
    return new Promise((resolve, reject) => {
      this.onLog("Starting temporary inference worker to generate embedding...");
      const worker = new Worker(this.config.inferenceWorkerPath, { type: "module" });

      worker.onmessage = (e) => {
        const { type, payload, message } = e.data;
        if (type === "log") this.onLog(`[Temp Worker] ${message}`);
        if (type === "result") {
          this.onLog("Received embedding from temp worker.");
          worker.terminate();
          resolve(payload[0]?.vector);
        }
        if (type === "error") {
          this.onLog(`Error in temp worker: ${message}`);
          worker.terminate();
          reject(new Error(message));
        }
      };

      worker.onerror = (e) => {
        this.onLog(`Fatal error in temp worker: ${e.message}`);
        worker.terminate();
        reject(e);
      };

      worker.postMessage({ type: "start-single-inference", files: [file], modelPath: this.config.modelPath });
    });
  }

  async _formatResults(results) {
    const formatted = [];
    for (const result of results) {
      try {
        const fileHandle = await getFileHandleByPath(this.dirHandle, result.id);
        const file = await fileHandle.getFile();
        const url = URL.createObjectURL(file);
        formatted.push({ id: result.id, similarity: 1 / (1 + result.distance), objectURL: url });
      } catch (err) {
        this.onLog(`Error processing result: ${result.id} - ${err.message}`);
      }
    }
    return formatted;
  }
}

// For backward compatibility, we can export ImageVectorSearch as VectorSearch
// But for this refactor, let's be clean and export both, and aliasing is up to consumer if needed.
// Or we can assume existing code imports VectorSearch.
// To avoid breaking existing code immediately if I miss something, I can export ImageVectorSearch as VectorSearch as well?
// No, the plan says I will update rag.js and script.js. So I should export the new names.

export {
  LSH,
  HAVI,
  getFilesRecursively,
  getFileHandleByPath,
  openDB,
  deleteDB,
};
