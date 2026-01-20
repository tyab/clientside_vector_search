
import { test, expect, vi, describe, beforeEach } from 'vitest';
import { ImageVectorSearch as VectorSearch } from './index.js';
import ort from 'onnxruntime-web';

// Mock 'onnxruntime-web'
vi.mock('onnxruntime-web', async (importOriginal) => {
  const actual = await importOriginal();
  const mockModule = {
    ...actual,
    InferenceSession: {
      create: vi.fn().mockResolvedValue({
        run: vi.fn().mockResolvedValue({}),
        outputNames: ['output'],
      }),
    },
    env: {
        wasm: {},
    },
  };
  return {
    ...mockModule,
    default: mockModule,
  };
});

// Mock IndexedDB
const mockDb = {
    transaction: vi.fn().mockReturnValue({
        objectStore: vi.fn().mockReturnValue({
            get: vi.fn().mockReturnValue({
                set onsuccess(fn) { setTimeout(() => fn({ target: { result: undefined } }), 0); }, // Use timeout to mimic async/event loop if needed, but synchronous for now often works in simple mocks
                set onerror(fn) {},
                result: undefined
            }),
             put: vi.fn().mockReturnValue({
                set onsuccess(fn) { fn(); },
                set onerror(fn) {},
             })
        }),
        set oncomplete(fn) { fn(); },
        set onerror(fn) {},
    }),
    objectStoreNames: {
        contains: vi.fn().mockReturnValue(true)
    },
    createObjectStore: vi.fn(),
};

const mockIndexedDB = {
  open: vi.fn(() => ({
    set onsuccess(fn) {
      fn({ target: { result: mockDb } });
    },
    set onupgradeneeded(fn) {
        // Simulate upgrade needed if we want to test schema creation
        // fn({ target: { result: mockDb } });
    },
    set onerror(fn) {},
  })),
  deleteDatabase: vi.fn(() => ({
      set onsuccess(fn) { fn() }
  })),
};

vi.stubGlobal('indexedDB', mockIndexedDB);


describe('VectorSearch', () => {
  let vectorSearch;

  beforeEach(() => {
    // Clear all mocks before each test
    vi.clearAllMocks();
    vectorSearch = new VectorSearch();
  });

  test('should be instantiated', () => {
    expect(vectorSearch).toBeInstanceOf(VectorSearch);
    expect(vectorSearch.isInitialized).toBe(false);
  });

  test('init() should initialize the instance and set wasmPaths', async () => {
    await vectorSearch.init();

    // Check if wasmPaths is set
    expect(ort.env.wasm.wasmPaths).toBe('/dist/');

    // Check if config DB was opened
    expect(mockIndexedDB.open).toHaveBeenCalledWith('VectorSearchConfigDB', 1);
    
    // Check if it tried to get config
    // This is a bit complex due to the promise-based nature of indexedDB wrappers
    // A simple check that open was called is sufficient for this basic test.

    expect(vectorSearch.isInitialized).toBe(true);
  });
});
