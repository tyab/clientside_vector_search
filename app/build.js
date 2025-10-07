const esbuild = require('esbuild');
const fs = require('fs');
const path = require('path');

const projectRoot = path.resolve(__dirname, '..'); // Project root
const appDir = __dirname; // The 'app' directory
const srcDir = path.join(projectRoot, 'src'); // The 'src' directory
const outdir = path.join(appDir, 'dist');

// Create output directory if it doesn't exist
if (!fs.existsSync(outdir)) {
  fs.mkdirSync(outdir);
}

// Common build options
const commonOptions = {
  bundle: true,
  sourcemap: true,
  logLevel: 'info',
  target: 'es2020', // For modern features like top-level await
  format: 'esm', // ES Module format
  loader: { '.wgsl': 'text' },
};

async function build() {
  try {
    // Build the main script and worker scripts in parallel
    await Promise.all([
      // The main script's entry point is still in 'app', esbuild will resolve dependencies
      esbuild.build({
        ...commonOptions,
        entryPoints: [path.join(appDir, 'script.js')],
        outfile: path.join(outdir, 'script.js'),
      }),
      // Build script for the RAG sample
      esbuild.build({
        ...commonOptions,
        entryPoints: [path.join(srcDir, 'rag.js')],
        outfile: path.join(outdir, 'rag.bundle.js'),
      }),
      // Worker entry points are now in 'src'
      esbuild.build({
        ...commonOptions,
        entryPoints: [path.join(srcDir, 'inference.worker.js')],
        outfile: path.join(outdir, 'inference.worker.js'),
      }),
      esbuild.build({
        ...commonOptions,
        entryPoints: [path.join(srcDir, 'db.worker.js')],
        outfile: path.join(outdir, 'db.worker.js'),
      }),
      esbuild.build({
        ...commonOptions,
        entryPoints: [path.join(srcDir, 'distance.worker.js')],
        outfile: path.join(outdir, 'distance.worker.js'),
      }),
    ]);

    // --- Copy ONNX WASM files from the root node_modules ---
    const onnxDistPath = path.join(projectRoot, 'node_modules', 'onnxruntime-web', 'dist');
    const filesToCopy = fs.readdirSync(onnxDistPath).filter(
      f => f.endsWith('.wasm') || f.endsWith('.mjs')
    );

    filesToCopy.forEach(file => {
      const src = path.join(onnxDistPath, file);
      const dest = path.join(outdir, file);
      fs.copyFileSync(src, dest);
      console.log(`Copied ${file} to dist`);
    });

    console.log('\nBuild successful!');

  } catch (error) {
    console.error('\nBuild failed:', error);
    process.exit(1);
  }
}

build();