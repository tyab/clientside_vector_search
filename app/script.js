import ort from "onnxruntime-web";
import pako from "pako";
import { LSH, HAVI } from "./havi.web.js";

// Set path to wasm files for the main thread's ONNX runtime
ort.env.wasm.wasmPaths = "/dist/";

// --- DOM Elements (initialized at the bottom) ---
let indexButton, searchInput, statusLog, resultsContainer, indexProgressContainer, progressBar;

// --- IndexedDB ---
let configDb;
const CONFIG_DB_NAME = "VectorSearchConfigDB";
const CONFIG_DB_VERSION = 1;
const VECTOR_DB_NAME = "ImageVectorDB";
const HAVI_DB_NAME = "HAVI_DB";

// --- ONNX Model & Session ---
let searchSession;

// --- HAVI/LSH Instances ---
let lsh;
let havi;

// --- Constants ---
const modelInputSize = 224;
const DINO_VECTOR_SIZE = 384;
const LSH_TABLES = 8;
const LSH_HASHES = 16;
const NUM_INFERENCE_WORKERS = 2;

// --- Core Indexing Orchestration ---

async function startIndexing(dirHandle) {
    log("インデックス構築プロセスを開始します...");
    indexProgressContainer.style.display = "block";
    progressBar.value = 0;

    try {
        // 1. Clear old databases
        log("古いデータベースを削除しています...");
        await Promise.all([deleteDB(HAVI_DB_NAME), deleteDB(VECTOR_DB_NAME)]);

        // 2. Create LSH config first, so we know how many tables to create
        lsh = new LSH(DINO_VECTOR_SIZE, LSH_TABLES, LSH_HASHES);
        const lshParams = lsh.toJSON();
        const txConfig = configDb.transaction("config", "readwrite");
        await txConfig.objectStore("config").put(lshParams, "lshConfig");
        await txConfig.done;

        // 3. Re-create DBs with correct schema before starting workers
        log("新しいデータベーススキーマを作成しています...");
        const haviDbPromise = openDB(HAVI_DB_NAME, 1, (db) => {
            for (let i = 0; i < LSH_TABLES; i++) {
                if (!db.objectStoreNames.contains(`table_${i}`)) {
                    db.createObjectStore(`table_${i}`);
                }
            }
        });
        const vectorDbPromise = openDB(VECTOR_DB_NAME, 1, (db) => {
            if (!db.objectStoreNames.contains("vectors")) {
                db.createObjectStore("vectors", { keyPath: 'id' });
            }
        });
        const [haviDbSchema, vectorDbSchema] = await Promise.all([haviDbPromise, vectorDbPromise]);
        haviDbSchema.close(); // Close schema connections, workers will use their own
        const vectorDb = vectorDbSchema; // Keep this connection for the main thread writer

        // 4. Collect files
        log("画像ファイルを収集しています...");
        const imageFiles = [];
        for await (const entry of dirHandle.values()) {
            if (entry.kind === "file" && entry.name.match(/\.(jpg|jpeg|png|webp)$/i)) {
                imageFiles.push(await entry.getFile());
            }
        }
        log(`${imageFiles.length}個の画像ファイルを検出しました。`);
        if (imageFiles.length === 0) {
            indexProgressContainer.style.display = "none";
            vectorDb.close();
            return;
        }
        progressBar.max = imageFiles.length;

        // 5. Start DB and Inference Workers
        const dbWorkers = await startDbWorkers(LSH_TABLES);
        const inferenceWorkers = startInferenceWorkers(imageFiles, lshParams, vectorDb, dbWorkers);

        // 6. Wait for completion
        await Promise.all(inferenceWorkers.map(w => w.completionPromise));
        log("全ての推論ワーカーが完了しました。DBワーカーに最終書き込みを指示します...");

        dbWorkers.forEach(w => w.postMessage({ type: 'flush' }));
        await Promise.all(dbWorkers.map(w => w.completionPromise));
        log("全てのDBワーカーが書き込みを完了しました。");

        // 7. Finalize
        vectorDb.close();
        havi = new HAVI(lsh, VECTOR_DB_NAME, HAVI_DB_NAME);
        log("インデックス構築が成功しました！検索準備完了です。");

    } catch (err) {
        log(`インデックス構築プロセスでエラーが発生しました: ${err.message}`);
        console.error(err);
    } finally {
        indexProgressContainer.style.display = "none";
    }
}

function startDbWorkers(numWorkers) {
    log(`${numWorkers}個のDB書き込みワーカーを起動します...`);
    const workers = [];
    for (let i = 0; i < numWorkers; i++) {
        const worker = new Worker("dist/db.worker.js", { type: "module" });
        let readyResolve, flushedResolve;
        worker.readyPromise = new Promise(resolve => readyResolve = resolve);
        worker.completionPromise = new Promise(resolve => flushedResolve = resolve);

        worker.onmessage = (e) => {
            if (e.data.type === 'ready') readyResolve();
            if (e.data.type === 'flushed') flushedResolve();
            if (e.data.type === 'log') log(`[DBワーカー ${i}] ${e.data.message}`);
        };
        worker.onerror = (e) => log(`[DBワーカー ${i}] エラー: ${e.message}`);
        worker.postMessage({ type: 'init', payload: { tableIndex: i } });
        workers.push(worker);
    }
    return workers;
}

function startInferenceWorkers(files, lshParams, vectorDb, dbWorkers) {
    log(`${NUM_INFERENCE_WORKERS}個の推論ワーカーを起動します...`);
    const workers = [];
    const filesPerWorker = Math.ceil(files.length / NUM_INFERENCE_WORKERS);
    let processedCount = 0;

    for (let i = 0; i < NUM_INFERENCE_WORKERS; i++) {
        const worker = new Worker("dist/inference.worker.js", { type: "module" });
        let inferenceResolve;
        worker.completionPromise = new Promise(resolve => inferenceResolve = resolve);

        const workerFiles = files.slice(i * filesPerWorker, (i + 1) * filesPerWorker);

        worker.onmessage = async (e) => {
            const { type, payload, message } = e.data;
            switch (type) {
                case 'log':
                    log(`[推論ワーカー ${i}] ${message}`);
                    break;
                case 'result':
                    const vectorTx = vectorDb.transaction(['vectors'], 'readwrite');
                    const vectorStore = vectorTx.objectStore('vectors');
                    for (const item of payload) {
                        vectorStore.put({ id: item.id, vector: item.vector });
                        for (let tableIndex = 0; tableIndex < item.hashes.length; tableIndex++) {
                            dbWorkers[tableIndex].postMessage({ type: 'add', payload: { hash: item.hashes[tableIndex], id: item.id } });
                        }
                    }
                    await vectorTx.done;
                    processedCount += payload.length;
                    progressBar.value = processedCount;
                    break;
                case 'inference-complete':
                    inferenceResolve();
                    worker.terminate();
                    break;
                case 'error':
                    log(`[推論ワーカー ${i}] エラー: ${message}`);
                    inferenceResolve(); // Resolve to not block other workers
                    break;
            }
        };

        worker.onerror = (e) => log(`[推論ワーカー ${i}] エラー: ${e.message}`);
        worker.postMessage({ type: 'start-indexing', files: workerFiles, lshParams });
        workers.push(worker);
    }
    return workers;
}

// --- DB Utility Functions ---
async function initConfigDB() {
    if (configDb) return;
    configDb = await openDB(CONFIG_DB_NAME, 1, (db) => {
        if (!db.objectStoreNames.contains("config")) db.createObjectStore("config");
    });
}

async function openDB(dbName, version, upgradeCallback) {
    return new Promise((resolve, reject) => {
        const request = indexedDB.open(dbName, version);
        request.onerror = (e) => reject(`DB Error: ${e.target.errorCode}`);
        request.onsuccess = (e) => resolve(e.target.result);
        if (upgradeCallback) request.onupgradeneeded = (e) => upgradeCallback(e.target.result);
    });
}

async function deleteDB(dbName) {
    return new Promise((resolve) => {
        const req = indexedDB.deleteDatabase(dbName);
        req.onsuccess = () => { log(`DB (${dbName}) deleted.`); resolve(); };
        req.onerror = () => { log(`Error deleting DB (${dbName}).`); resolve(); }; // Resolve anyway
        req.onblocked = () => { log(`DB (${dbName}) delete blocked.`); resolve(); }; // Resolve anyway
    });
}

// --- Search Functions (largely unchanged) ---
async function getEmbedding(file) {
    if (!searchSession) {
        log("ONNX検索セッションを初期化しています...");
        searchSession = await ort.InferenceSession.create("/model_fp16.onnx", { executionProviders: ["webgpu", "wasm"] });
        log("ONNX検索セッションの初期化が完了しました。");
    }
    log("画像をテンソルに変換しています...");
    const tensor = await imageToTensor_fp16(file);
    log("画像のテンソル変換が完了しました。モデルで推論を実行します...");
    const results = await searchSession.run({ pixel_values: tensor });
    log("モデルでの推論が完了しました。");
    const data = results[searchSession.outputNames[0]].data;
    const averaged = new Float32Array(DINO_VECTOR_SIZE).fill(0);
    for (let i = 0; i < 100; i++) {
        for (let j = 0; j < DINO_VECTOR_SIZE; j++) averaged[j] += data[i * DINO_VECTOR_SIZE + j];
    }
    for (let j = 0; j < DINO_VECTOR_SIZE; j++) averaged[j] /= 100;
    let mag = Math.sqrt(averaged.reduce((acc, val) => acc + val * val, 0));
    return averaged.map(val => val / mag);
}

async function executeSearch(queryVector, searchStartTime) {
    const results = await havi.search(queryVector, 10);
    log(`HAVI検索完了: ${results.length}件 (${(performance.now() - searchStartTime).toFixed(2)}ms)`);
    await displayResults(results.map(r => ({ fileName: r.id, similarity: 1 / (1 + r.distance) })));
}

async function displayResults(results) {
    resultsContainer.innerHTML = "";
    const tx = configDb.transaction("config", "readonly");
    const dirHandle = await new Promise((resolve, reject) => {
        const req = tx.objectStore("config").get("directoryHandle");
        req.onsuccess = () => resolve(req.result);
        req.onerror = (e) => reject(e.target.error);
    });
    if (!dirHandle) {
        log("エラー: 結果を表示できません。保存されたディレクトリ情報が見つかりません。");
        return;
    }
    if (results.length === 0) {
        resultsContainer.textContent = "類似する画像は見つかりませんでした。";
        return;
    }
    for (const result of results) {
        const file = await (await dirHandle.getFileHandle(result.fileName)).getFile();
        const url = URL.createObjectURL(file);
        const el = document.createElement("div");
        el.className = "result-item";
        el.innerHTML = `<img src="${url}" width="${modelInputSize}"><p>${result.fileName} (${result.similarity.toFixed(4)})</p>`;
        resultsContainer.appendChild(el);
    }
}

function imageToTensor_fp16(file) {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = (e) => {
            const img = new Image();
            img.onload = () => {
                const canvas = document.createElement("canvas");
                canvas.width = modelInputSize; canvas.height = modelInputSize;
                const ctx = canvas.getContext("2d");
                ctx.drawImage(img, 0, 0, modelInputSize, modelInputSize);
                const imageData = ctx.getImageData(0, 0, modelInputSize, modelInputSize);
                const float16Data = new Uint16Array(3 * modelInputSize * modelInputSize);
                const mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225];
                for (let i = 0; i < modelInputSize * modelInputSize; i++) {
                    float16Data[i] = float32ToFloat16((imageData.data[i * 4 + 0] / 255 - mean[0]) / std[0]);
                    float16Data[i + modelInputSize * modelInputSize] = float32ToFloat16((imageData.data[i * 4 + 1] / 255 - mean[1]) / std[1]);
                    float16Data[i + 2 * modelInputSize * modelInputSize] = float32ToFloat16((imageData.data[i * 4 + 2] / 255 - mean[2]) / std[2]);
                }
                resolve(new ort.Tensor("float16", float16Data, [1, 3, modelInputSize, modelInputSize]));
            };
            img.src = e.target.result;
        };
        reader.onerror = reject;
        reader.readAsDataURL(file);
    });
}

const float32ToFloat16 = (() => {
    const fv = new Float32Array(1), iv = new Int32Array(fv.buffer);
    return (v) => { fv[0] = v; const x = iv[0]; let b = (x >> 16) & 0x8000, m = (x >> 12) & 0x07ff, e = (x >> 23) & 0xff; if (e < 103) return b; if (e > 142) { b |= 0x7c00; b |= ((e == 255) ? 0 : 1) && (x & 0x007fffff); return b; } if (e < 113) { m |= 0x0800; b |= (m >> (114 - e)) + ((m >> (113 - e)) & 1); return b; } b |= ((e - 112) << 10) | (m >> 1); b += m & 1; return b; };
})();

function log(message) {
    console.log(message);
    if (statusLog) {
        statusLog.textContent = `${new Date().toISOString()}: ${message}\n` + statusLog.textContent;
    }
}

// --- App Initialization ---
(async () => {
    // Assign DOM elements safely
    indexButton = document.getElementById("index-button");
    searchInput = document.getElementById("search-input");
    statusLog = document.getElementById("status-log");
    resultsContainer = document.getElementById("results-container");
    indexProgressContainer = document.getElementById("index-progress-container");
    progressBar = document.getElementById("index-progress-bar");
    const inspectHaviDbButton = document.getElementById("inspect-havi-db-button");

    log("アプリケーションを初期化しています...");

    indexButton.addEventListener("click", async () => {
        log("画像フォルダの選択を開始します...");
        try {
            const dirHandle = await window.showDirectoryPicker();
            await initConfigDB();
            const tx = configDb.transaction("config", "readwrite");
            await tx.objectStore("config").put(dirHandle, "directoryHandle");
            await tx.done;
            log(`フォルダが選択されました: ${dirHandle.name}`);
            await startIndexing(dirHandle);
        } catch (err) {
            if (err.name !== "AbortError") {
                log(`エラーが発生しました: ${err.message}`);
                console.error(err);
            }
        }
    });

    searchInput.addEventListener("change", async (event) => {
        const file = event.target.files[0];
        if (!file) return;
        if (!havi) {
            log("エラー: 検索インデックスが初期化されていません。");
            return;
        }
        const searchStartTime = performance.now();
        log(`検索画像: ${file.name}`);
        resultsContainer.innerHTML = "";
        const queryEmbedding = await getEmbedding(file);
        if (queryEmbedding) {
            await executeSearch(queryEmbedding, searchStartTime);
        }
    });

    inspectHaviDbButton.addEventListener("click", async () => {
        log("HAVI DB の内容を確認します...");
        if (!lsh) {
            log("エラー: LSH設定が読み込まれていません。まずインデックスを作成してください。");
            return;
        }
        try {
            const db = await openDB(HAVI_DB_NAME, 1);
            if (db.objectStoreNames.length === 0) {
                log("HAVI DB にテーブルが見つかりませんでした。インデックスは空のようです。");
                db.close();
                return;
            }
            const tx = db.transaction(db.objectStoreNames, "readonly");
            let totalEntries = 0;
            const counts = [];

            for (const storeName of db.objectStoreNames) {
                if (storeName.startsWith("table_")) {
                    const store = tx.objectStore(storeName);
                    const count = await new Promise((resolve, reject) => {
                        const req = store.count();
                        req.onsuccess = () => resolve(req.result);
                        req.onerror = (e) => reject(e.target.error);
                    });
                    counts.push(`${storeName}: ${count} エントリ`);
                    totalEntries += count;
                }
            }
            await tx.done;
            db.close();

            if (counts.length > 0) {
                log(`HAVI DB の確認完了。合計 ${counts.length} 個のテーブル、総エントリ数 ${totalEntries}。`);
                log("テーブルごとのエントリ数:\n" + counts.join("\n"));
            } else {
                log("HAVI DB にテーブルが見つかりませんでした。インデックスは空のようです。");
            }
        } catch (err) {
            log(`HAVI DB の確認中にエラーが発生しました: ${err.message}`);
            console.error(err);
        }
    });

    await initConfigDB();
    try {
        const lshConfig = await new Promise((resolve, reject) => {
            const tx = configDb.transaction("config", "readonly");
            const req = tx.objectStore("config").get("lshConfig");
            req.onsuccess = () => resolve(req.result);
            req.onerror = (e) => reject(e.target.error);
        });

        if (lshConfig) {
            log("保存されたLSH設定を読み込みます。");
            lsh = LSH.fromJSON(lshConfig);
            havi = new HAVI(lsh, VECTOR_DB_NAME, HAVI_DB_NAME);
            log("HAVIインデックスが検索準備完了です。");
        }
    } catch (err) {
        log(`保存された設定の読み込み中にエラーが発生しました: ${err.message}`);
    }
    log("アプリケーションの準備ができました。");
})();