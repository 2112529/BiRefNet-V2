// Run a BiRefNet-V2 ONNX model in JavaScript on preprocessed inputs and save the logits for comparison in Python.
//
//   node check_onnx_js.mjs transformers <model folder> <dtype> <out dir> <input .npy> [...]
//   node check_onnx_js.mjs ort-web <model .onnx> - <out dir> <input .npy> [...]
//
// transformers: @huggingface/transformers in Node (onnxruntime-node, CPU), the model folder laid out as on the Hub
//               (config.json, preprocessor_config.json, onnx/model[_<dtype>].onnx); dtype as in transformers.js.
// ort-web:      onnxruntime-web with its WebAssembly backend, the runtime of transformers.js in browsers without WebGPU
//               (the copy transformers.js depends on).
// JS_THREADS sets the number of CPU threads of either runtime (default: 1 for ort-web, the runtime's own for transformers).
// Each input <name>.npy (1 x 3 x H x W float32) gives <out dir>/<name>.f32 (raw little-endian float32 logits) and a
// line of timing; a failure to load or run is printed and ends the process with code 1.
// Install the dependencies once with `npm install` in this folder.
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';

function readNpy(file) {
  const buf = fs.readFileSync(file);
  const headerLen = buf.readUInt16LE(8);
  const header = buf.subarray(10, 10 + headerLen).toString('latin1');
  if (!header.includes("'descr': '<f4'")) throw new Error(`${file}: not little-endian float32`);
  const shape = header.match(/'shape': \(([^)]*)\)/)[1].split(',').filter((s) => s.trim()).map(Number);
  const data = new Float32Array(buf.buffer.slice(buf.byteOffset + 10 + headerLen, buf.byteOffset + buf.length));
  return { data, shape };
}

const [runtime, modelPath, dtype, outDir, ...inputs] = process.argv.slice(2);
const threads = process.env.JS_THREADS ? Number(process.env.JS_THREADS) : undefined;
fs.mkdirSync(outDir, { recursive: true });

let run;
if (runtime === 'transformers') {
  const { env, AutoModel, Tensor } = await import('@huggingface/transformers');
  env.allowRemoteModels = false;
  env.localModelPath = path.dirname(path.resolve(modelPath)) + path.sep;
  const t0 = performance.now();
  const model = await AutoModel.from_pretrained(path.basename(path.resolve(modelPath)), {
    dtype, device: 'cpu', session_options: threads ? { intraOpNumThreads: threads } : {},
  });
  console.log(`loaded ${modelPath} dtype=${dtype} in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
  run = async ({ data, shape }) => {
    const { output_image } = await model({ input_image: new Tensor('float32', data, shape) });
    return output_image.data;
  };
} else if (runtime === 'ort-web') {
  const ort = createRequire(import.meta.resolve('@huggingface/transformers'))('onnxruntime-web');
  ort.env.wasm.numThreads = threads ?? 1;
  const t0 = performance.now();
  const session = await ort.InferenceSession.create(fs.readFileSync(modelPath), { executionProviders: ['wasm'] });
  console.log(`loaded ${modelPath} with onnxruntime-web (wasm) in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
  run = async ({ data, shape }) => {
    const out = await session.run({ input_image: new ort.Tensor('float32', data, shape) });
    return out.output_image.data;
  };
} else {
  throw new Error(`unknown runtime ${runtime}`);
}

for (const file of inputs) {
  const t0 = performance.now();
  const logits = await run(readNpy(file));
  const name = path.basename(file, '.npy');
  fs.writeFileSync(path.join(outDir, `${name}.f32`), Buffer.from(Float32Array.from(logits).buffer));
  console.log(`${name}: ${((performance.now() - t0) / 1000).toFixed(2)} s`);
}
