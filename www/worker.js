let wasmInstance;
let memory;

async function init() {
  console.log("Fetching Wasm binary...");

  // 1. instantiateStreaming is the fastest way to load Wasm.
  // It requires the server to send the 'application/wasm' MIME type.
  const wasmModule = await WebAssembly.instantiateStreaming(
    fetch("r3_engine.wasm"),
    {
      env: {
        memory: new WebAssembly.Memory({ initial: 256, maximum: 65536 }),
        console_log: (ptr, len) =>
          console.log(
            new TextDecoder().decode(new Uint8Array(memory.buffer, ptr, len)),
          ),
      },
    },
  );

  wasmInstance = wasmModule.instance;
  memory = wasmInstance.exports.memory;

  postMessage({ type: "ready" });
}

onmessage = (e) => {
  if (e.data.type === "generate") {
    const start = performance.now();

    for (let i = 0; i < 20; i++) {
      postMessage({ type: "token", value: 0 });
    }

    const duration = performance.now() - start;
    const tps = (20 / (duration / 1000)).toFixed(2);
    postMessage({ type: "done", speed: tps });
  }
};

init();
