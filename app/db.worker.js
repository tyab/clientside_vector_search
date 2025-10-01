
// --- Constants ---
const HAVI_DB_NAME = "HAVI_DB";
const WRITE_THRESHOLD = 512; // How many IDs to buffer before writing to DB

// --- Worker State ---
let db;
let tableIndex; // e.g., 0 for 'table_0'
let storeName;
let buffer = {}; // { hash: [id1, id2, ...] }
let bufferedIds = 0;
let flushPromise = null;

// --- Utility Functions ---
function log(message) {
    postMessage({ type: "log", message });
}

function openDB(dbName, version) {
    return new Promise((resolve, reject) => {
        const request = indexedDB.open(dbName, version);
        request.onerror = (event) => reject(`DB error: ${event.target.errorCode}`);
        request.onsuccess = (event) => resolve(event.target.result);
    });
}

// --- Main Logic ---

self.onmessage = async (event) => {
    const { type, payload } = event.data;

    switch (type) {
        case 'init':
            tableIndex = payload.tableIndex;
            storeName = `table_${tableIndex}`;
            try {
                db = await openDB(HAVI_DB_NAME, 1);
                log(`DBワーカー ${tableIndex} が初期化されました。テーブル [${storeName}] を担当します。`);
                postMessage({ type: 'ready' });
            } catch (err) {
                log(`DBワーカー ${tableIndex} のDBオープン中にエラー: ${err.message}`);
                postMessage({ type: 'error', message: err.message });
            }
            break;

        case 'add':
            // Wait for any ongoing flush to complete before adding to buffer
            if (flushPromise) await flushPromise;
            
            const { hash, id } = payload;
            if (!buffer[hash]) {
                buffer[hash] = [];
            }
            buffer[hash].push(id);
            bufferedIds++;

            if (bufferedIds >= WRITE_THRESHOLD) {
                await flush();
            }
            break;

        case 'flush':
            await flush();
            log(`DBワーカー ${tableIndex} が最終書き込みを完了しました。`);
            postMessage({ type: 'flushed' });
            if (db) db.close();
            self.close(); // Worker is done
            break;
    }
};

async function flush() {
    if (bufferedIds === 0) return;

    // Prevent new items from being added during a flush
    flushPromise = new Promise(async (resolve, reject) => {
        const dataToWrite = buffer;
        const count = bufferedIds;
        buffer = {};
        bufferedIds = 0;

        log(`DBワーカー ${tableIndex}: キューに溜まった ${count} 件のIDをテーブル [${storeName}] に書き込みます...`);

        try {
            const tx = db.transaction([storeName], 'readwrite');
            const store = tx.objectStore(storeName);
            const writePromises = [];

            for (const hash in dataToWrite) {
                const newIds = dataToWrite[hash];
                const promise = new Promise((res, rej) => {
                    const getRequest = store.get(hash);
                    getRequest.onsuccess = () => {
                        const existingIds = getRequest.result || [];
                        // Use a Set for efficient merging and deduplication
                        const mergedIds = [...new Set([...existingIds, ...newIds])];
                        const putRequest = store.put(mergedIds, hash);
                        putRequest.onsuccess = res;
                        putRequest.onerror = rej;
                    };
                    getRequest.onerror = rej;
                });
                writePromises.push(promise);
            }

            await Promise.all(writePromises);

            await new Promise((res, rej) => {
                tx.oncomplete = res;
                tx.onerror = rej;
            });

            log(`DBワーカー ${tableIndex}: ${count} 件の書き込みが完了しました。`);
            resolve();
        } catch (err) {
            log(`DBワーカー ${tableIndex} の書き込み中にエラー: ${err.message}`);
            reject(err);
        }
    });

    await flushPromise;
    flushPromise = null;
}
