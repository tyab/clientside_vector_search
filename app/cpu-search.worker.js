
// --- Constants ---
const TOP_K = 10;

// --- DB Config ---
const DB_NAME = "ImageVectorDB";
const DB_VERSION = 1;
const STORE_NAME = "vectors";
let db;

// --- Logging ---
function log(message) {
  console.log(`[CPU Search Worker] ${message}`);
}

// --- IndexedDB Functions ---
async function initDB() {
    if (db) return db;
    return new Promise((resolve, reject) => {
        const request = self.indexedDB.open(DB_NAME, DB_VERSION);
        request.onerror = (e) => reject("DB Error: " + e.target.errorCode);
        request.onsuccess = (e) => {
            db = e.target.result;
            resolve(db);
        };
    });
}

async function getVectorsByPartition(offset, count) {
    const db = await initDB();
    return new Promise((resolve, reject) => {
        const transaction = db.transaction([STORE_NAME], "readonly");
        const store = transaction.objectStore(STORE_NAME);
        const request = store.openCursor();
        const items = [];
        let advanced = offset === 0;
        let i = 0;

        request.onerror = (e) => reject("Cursor Error: " + e.target.error);
        request.onsuccess = (e) => {
            const cursor = e.target.result;
            if (!cursor) {
                resolve(items); // Cursor is exhausted
                return;
            }

            if (!advanced) {
                advanced = true;
                cursor.advance(offset);
                return;
            }

            if (i < count) {
                items.push(cursor.value);
                i++;
                cursor.continue();
            } else {
                resolve(items); // Reached count limit
            }
        };
    });
}

// --- Similarity Function ---
function dot_product(a, b) {
    let result = 0.0;
    for (let i = 0; i < a.length; i++) {
        result += a[i] * b[i];
    }
    return result;
}

// --- Main Handler ---
self.onmessage = async (event) => {
    const { type, payload } = event.data;

    if (type === 'start-search') {
        const { queryVector, partition } = payload;
        const { offset, count } = partition;
        log(`Received search task for offset ${offset}, count ${count}`);

        try {
            // 1. Fetch data from IndexedDB
            log(`Fetching ${count} vectors from DB...`);
            const dbItems = await getVectorsByPartition(offset, count);
            log(`Worker for partition ${offset}-${offset+count} found ${dbItems.length} items in DB.`);
            if (dbItems.length === 0) {
                log("No vectors found in range.");
                postMessage({ type: 'search-complete', payload: { results: [] } });
                return;
            }

            // 2. Calculate similarities on CPU
            const localResults = [];
            for (const item of dbItems) {
                const similarity = dot_product(queryVector, item.vector);
                localResults.push({ 
                    fileName: item.fileName, 
                    similarity: similarity 
                });
            }

            // 3. Find top K results
            localResults.sort((a, b) => b.similarity - a.similarity);
            const topKResults = localResults.slice(0, TOP_K);

            log(`Found ${topKResults.length} results in range. Best similarity: ${topKResults[0]?.similarity.toFixed(4)}`);

            // 4. Send results back to main thread
            postMessage({ type: 'search-complete', payload: { results: topKResults } });

        } catch (err) {
            log(`Search worker error: ${err.message}`);
            console.error(err);
            postMessage({ type: 'search-error', message: err.message });
        }
    }
};
