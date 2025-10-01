const esbuild = require('esbuild');
const fs = require('fs');
const path = require('path');

const appDir = __dirname; // The 'app' directory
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
      esbuild.build({
        ...commonOptions,
        entryPoints: [path.join(appDir, 'script.js')],
        outfile: path.join(outdir, 'script.js'),
      }),
      esbuild.build({
        ...commonOptions,
        entryPoints: [path.join(appDir, 'inference.worker.js')],
        outfile: path.join(outdir, 'inference.worker.js'),
      }),
      esbuild.build({
        ...commonOptions,
        entryPoints: [path.join(appDir, 'db.worker.js')],
        outfile: path.join(outdir, 'db.worker.js'),
      }),
      esbuild.build({
        ...commonOptions,
        entryPoints: [path.join(appDir, 'distance.worker.js')],
        outfile: path.join(outdir, 'distance.worker.js'),
      }),
    ]);

    // --- Copy ONNX WASM files ---
    const onnxDistPath = path.join(appDir, 'node_modules', 'onnxruntime-web', 'dist');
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