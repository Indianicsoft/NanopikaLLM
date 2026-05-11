/**
 * trainer.worker.js - NanoPika LLM Training Worker
 * Offloads heavy matrix math and synchronous training loop from the Main Thread.
 */

importScripts('tensor.js', 'tokenizer.js', 'model.js');

// Global Error Catching
self.addEventListener('error', (err) => self.postMessage({ type: 'ERROR', message: 'CRITICAL WORKER CRASH: ' + err.message }));


class DataLoader {
    constructor(tokenBuffer, seqLen, batchSize = 1) {
        this.seqLen = seqLen;
        console.log("DataLoader: Preparing training data...");
        
        let rawTokens = Array.from(tokenBuffer);
        
        // 1. Circular Data Padding
        const minRequired = seqLen * batchSize * 2;
        if (rawTokens.length <= seqLen || rawTokens.length < minRequired) {
            console.warn(`DataLoader: Dataset too small (${rawTokens.length} tokens). Applying circular tiling...`);
            let tiled = [...rawTokens];
            if (tiled.length === 0) tiled = [0];
            
            while (tiled.length < minRequired) {
                tiled = tiled.concat(rawTokens.length > 0 ? rawTokens : [0]);
            }
            rawTokens = tiled;
        }

        this.tokens = new Int32Array(rawTokens);
        console.log(`DataLoader: Data ready. Total tokens: ${this.tokens.length}`);
    }

    getBatch(batchSize) {
        const X = [];
        const Y = [];
        const range = this.tokens.length - this.seqLen - 1;
        
        if (range < 0) {
            const padToken = 0;
            for (let i = 0; i < batchSize; i++) {
                X.push(new Array(this.seqLen).fill(padToken));
                Y.push(new Array(this.seqLen).fill(padToken));
            }
            return { X, Y };
        }
        
        for (let i = 0; i < batchSize; i++) {
            const start = Math.floor(Math.random() * range);
            const xSlice = this.tokens.slice(start, start + this.seqLen);
            const ySlice = this.tokens.slice(start + 1, start + this.seqLen + 1);
            
            X.push(Array.from(xSlice));
            Y.push(Array.from(ySlice));
        }

        return { X, Y };
    }
}

function crossEntropyLoss(logits, targets) {
    const [T, V] = logits.shape;
    let totalLoss = 0;
    const probs = new Float32Array(T * V);
    
    for (let t = 0; t < T; t++) {
        const offset = t * V;
        const targetId = targets[t];

        let maxVal = -Infinity;
        for (let v = 0; v < V; v++) {
            if (logits.data[offset + v] > maxVal) maxVal = logits.data[offset + v];
        }

        let sumExp = 0;
        for (let v = 0; v < V; v++) {
            const expVal = Math.exp(logits.data[offset + v] - maxVal);
            probs[offset + v] = expVal;
            sumExp += expVal;
        }

        const invSumExp = 1.0 / sumExp;
        for (let v = 0; v < V; v++) {
            probs[offset + v] *= invSumExp;
        }

        const probTarget = Math.max(probs[offset + targetId], 1e-12);
        totalLoss += -Math.log(probTarget);
    }

    const avgLoss = totalLoss / T;
    const lossTensor = new Tensor(new Float32Array([avgLoss]), [1], true);
    
    lossTensor.prev = [logits];
    lossTensor.op = 'cross_entropy';
    lossTensor._backward = () => {
        if (!logits || !logits.grad || !lossTensor.grad) return;
        const outGrad = lossTensor.grad[0];
        const invT = 1.0 / T;
        
        for (let t = 0; t < T; t++) {
            const offset = t * V;
            const targetId = targets[t];
            if (targetId === undefined || targetId === null || targetId < 0 || targetId >= V) continue; 

            for (let v = 0; v < V; v++) {
                const p = probs[offset + v];
                const grad = (v === targetId) ? (p - 1) : p;
                logits.grad[offset + v] += (grad * invT) * outGrad;
            }
        }
    };

    return lossTensor;
}

let model;
let optimizer;
let dataLoader;

async function train(epochs, batchSize, lr) {
    try {
        const uiUpdateInterval = 1; 
        let step = 0;
        let totalTokensProcessed = 0;
        const sessionStartTime = performance.now();

        console.log(`Worker: Starting Optimized Training: ${epochs} epochs, batch size ${batchSize}`);


        // Initial Progress to zero out UI
        self.postMessage({
            type: 'PROGRESS',
            step: 0,
            loss: 0,
            epoch: 1,
            totalEpochs: epochs,
            lr: lr,
            tps: 0
        });


        for (let epoch = 0; epoch < epochs; epoch++) {
            let stepsPerEpoch = Math.floor(dataLoader.tokens.length / (batchSize * dataLoader.seqLen));
            if (stepsPerEpoch === 0 && dataLoader.tokens.length > dataLoader.seqLen) stepsPerEpoch = 1;

            if (stepsPerEpoch === 0) {
                self.postMessage({ type: 'ERROR', message: "Insufficient training data." });
                return;
            }
            
            for (let i = 0; i < dataLoader.tokens.length; i += batchSize * dataLoader.seqLen) {
                // Strict Bounds Checking to prevent dimension mismatch at end of token array
                if (i + dataLoader.seqLen + 1 >= dataLoader.tokens.length) break;

                optimizer.zeroGrad();

                const X = [];
                const Y = [];
                
                for (let b = 0; b < batchSize; b++) {
                    const start = i + (b * dataLoader.seqLen);
                    // Secondary check for multi-batch alignment
                    if (start + dataLoader.seqLen + 1 > dataLoader.tokens.length) break;

                    const xSlice = dataLoader.tokens.slice(start, start + dataLoader.seqLen);
                    const ySlice = dataLoader.tokens.slice(start + 1, start + dataLoader.seqLen + 1);
                    
                    X.push(Array.from(xSlice));
                    Y.push(Array.from(ySlice));
                }

                if (X.length < batchSize) break; // Don't process partial batches

                let accumulatedLoss = 0;


                if (step % 1 === 0) {
                    self.postMessage({ type: 'INFO', message: `Neural Pass: Step ${step + 1} | Processing ${X.length} batches...` });
                }

                for (let b = 0; b < batchSize; b++) {
                    const logits = model.forward(X[b]);
                    const loss = crossEntropyLoss(logits, Y[b]);
                    accumulatedLoss += loss.data[0];
                    loss.backward();
                }

                optimizer.step();


                step++;
                const tokensInStep = batchSize * dataLoader.seqLen;
                totalTokensProcessed += tokensInStep;

                if (step % uiUpdateInterval === 0 || i + (batchSize * dataLoader.seqLen) >= dataLoader.tokens.length) {

                    const avgLoss = accumulatedLoss / batchSize;
                    const now = performance.now();
                    const elapsedTotal = (now - sessionStartTime) / 1000;
                    const tps = totalTokensProcessed / elapsedTotal;

                    // Send progress to main thread instead of direct DOM manipulation
                    self.postMessage({
                        type: 'PROGRESS',
                        step: step,
                        loss: avgLoss,
                        epoch: epoch + 1,
                        totalEpochs: epochs,
                        lr: optimizer.lr,
                        tps: tps
                    });
                    
                    // CRITICAL: Flush the worker's message queue so the UI receives the update
                    await new Promise(resolve => setTimeout(resolve, 0));
                }
            }
            console.log(`Worker: Epoch ${epoch + 1} complete.`);
        }

        console.log("Worker: Training complete! 🚀");
        exportModelWeights();
    } catch (err) {
        console.error("TRAINING CRASH:", err);
        self.postMessage({ type: 'ERROR', message: err.stack || err.message });
    }
}

function exportModelWeights() {
    console.log("Worker: Serializing model weights...");
    const params = model.getParameters();
    let totalSize = 0;
    for (const p of params) totalSize += p.size;

    const monolithicBuffer = new Float32Array(totalSize);
    let offset = 0;
    for (const p of params) {
        monolithicBuffer.set(p.data, offset);
        offset += p.size;
    }

    console.log(`Worker: Serialization complete. Sending ${(monolithicBuffer.byteLength / 1048576).toFixed(2)} MB to main thread.`);
    // Transfer buffer zero-copy
    self.postMessage({ type: 'COMPLETE', weights: monolithicBuffer }, [monolithicBuffer.buffer]);
}

self.onmessage = async (e) => {
    const { type, config, data, epochs, batchSize, lr } = e.data;

    if (type === 'START') {
        console.log("Worker: Received START command.");
        try {
            // 1. Initialize Model Architecture
            model = new NanoPikaLLM(config);

            // --- RESUME LOGIC (WEIGHT INJECTION) ---
            if (e.data.weights) {
                self.postMessage({ type: 'INFO', message: 'Baseline weights detected. Injecting into Neural Matrix...' });
                let offset = 0;
                const params = model.getParameters();
                for (let param of params) {
                    // Ensure we don't exceed bounds
                    if (offset + param.data.length <= e.data.weights.length) {
                        let chunk = e.data.weights.subarray(offset, offset + param.data.length);
                        param.data.set(chunk);
                        offset += param.data.length;
                    }
                }
                self.postMessage({ type: 'INFO', message: 'Injection complete. Resuming training.' });
            }
            
            // 2. Initialize DataLoader with Int32Array of tokens
            dataLoader = new DataLoader(data, config.max_seq_len, batchSize);
            
            // 3. Initialize Optimizer
            const params = model.getParameters();
            optimizer = new AdamOptimizer(params, lr);

            // 4. Start Training Loop
            await train(epochs, batchSize, lr);
        } catch (error) {
            console.error("Worker Initialization Error:", error);
            self.postMessage({ type: 'ERROR', message: error.message });
        }
    } else if (type === 'EXPORT') {
        if (model) {
            exportModelWeights();
        } else {
            self.postMessage({ type: 'ERROR', message: "Cannot export: Model not initialized in worker." });
        }
    }
};
