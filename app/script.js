
import { ImageVectorSearch } from "../src/index.js";

// --- DOM Elements ---
const indexButton = document.getElementById("index-button");
const searchInput = document.getElementById("search-input");
const statusLog = document.getElementById("status-log");
const resultsContainer = document.getElementById("results-container");
const indexProgressContainer = document.getElementById("index-progress-container");
const progressBar = document.getElementById("index-progress-bar");
const inspectHaviDbButton = document.getElementById("inspect-havi-db-button");

// --- Logging and Progress Callbacks ---
function log(message) {
  console.log(message);
  if (statusLog) {
    statusLog.textContent =
      `${new Date().toISOString()}: ${message}\n` + statusLog.textContent;
  }
}

function updateProgress(progress) {
    if (progress.value !== undefined) progressBar.value = progress.value;
    if (progress.max !== undefined) progressBar.max = progress.max;
    if (progress.text) log(progress.text);

    if (progress.show) {
        indexProgressContainer.style.display = "block";
    } else if (progress.hide) {
        indexProgressContainer.style.display = "none";
    }
}

// --- Main App Logic ---
let vectorSearch;

async function main() {
    log("アプリケーションを初期化しています...");

    vectorSearch = new ImageVectorSearch({
        onLog: log,
        onProgress: updateProgress,
    });

    await vectorSearch.init();

    // Setup event listeners
    indexButton.addEventListener("click", async () => {
        log("画像フォルダの選択を開始します...");
        try {
            const dirHandle = await window.showDirectoryPicker();
            log(`フォルダが選択されました: ${dirHandle.name}`);
            // The VectorSearch class will now handle everything else
            await vectorSearch.startIndexing(dirHandle);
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

        if (!vectorSearch.isInitialized) {
            log("エラー: 検索エンジンが初期化されていません。");
            return;
        }

        log(`検索画像: ${file.name}`);
        resultsContainer.innerHTML = "検索中...";

        try {
            const results = await vectorSearch.search(file);
            await displayResults(results);
        } catch (err) {
            log(`検索中にエラーが発生しました: ${err.message}`);
            console.error(err);
        }
    });

    inspectHaviDbButton.addEventListener("click", () => {
        log("この機能はリファクタリング中です。VectorSearchクラスに移行されます。");
        // In the future, we could call a method like vectorSearch.inspectDB()
    });

    log("アプリケーションの準備ができました。");
}

async function displayResults(results) {
    resultsContainer.innerHTML = "";
    if (!results || results.length === 0) {
        resultsContainer.textContent = "類似する画像は見つかりませんでした。";
        return;
    }

    // The new result format from vectorSearch.search should be:
    // [{ id: "path/to/image.jpg", similarity: 0.98, objectURL: "blob:..." }]
    for (const result of results) {
        const el = document.createElement("div");
        el.className = "result-item";
        // Assuming the objectURL is provided directly by the search method
        el.innerHTML = `<img src="${result.objectURL}" width="224"><p>${result.id} (${result.similarity.toFixed(4)})</p>`;
        resultsContainer.appendChild(el);
    }
}

// --- Start the app ---
main().catch(err => {
    log(`アプリケーションの起動に失敗しました: ${err.message}`);
    console.error(err);
});
