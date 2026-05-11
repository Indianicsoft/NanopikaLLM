/**
 * train.js - NanoPika LLM Main Thread UI Bridge
 * Orchestrates communication with the Web Worker to prevent UI blocking.
 */

let trainerWorker = null;

/**
 * Handles the exported weights from the worker.
 * @param {Float32Array} weightsBuffer 
 */
function handleModelExport(weightsBuffer) {
    const modelBlob = new Blob([weightsBuffer.buffer], { type: 'application/octet-stream' });
    const modelUrl = URL.createObjectURL(modelBlob);
    const modelAnchor = document.createElement('a');
    modelAnchor.href = modelUrl;
    modelAnchor.download = 'model.bin';
    document.body.appendChild(modelAnchor);
    modelAnchor.click();
    document.body.removeChild(modelAnchor);
    URL.revokeObjectURL(modelUrl);
    
    // Trigger Vocab Export
    if (window.tokenizer && typeof window.tokenizer.exportVocab === 'function') {
        // We'll use the manual export logic defined below for consistency
        const btnVocab = document.getElementById('btn-export-vocab');
        if (btnVocab) btnVocab.click();
    }

    const sizeMB = (weightsBuffer.byteLength / 1048576).toFixed(2);
    const successMsg = `Serialization Success: model.bin (${sizeMB} MB) and vocab.json exported.`;
    
    if (typeof logToTerminal === 'function') {
        logToTerminal(successMsg, "success");
    }
}

/**
 * Global Logger Utility
 */
function logToTerminal(message, type = 'info') {
    const output = document.getElementById('terminal-output');
    if (!output) return;

    const p = document.createElement('p');
    p.className = `log-${type}`;
    p.innerHTML = `> ${message}`;
    output.appendChild(p);
    output.scrollTop = output.scrollHeight;
}

/**
 * Overhauled initialization sequence for Neural Forge v2.0
 */
async function initializeNeuralPass() {
    const trainBtn = document.getElementById('trainBtn');
    if (!trainBtn) return;

    trainBtn.disabled = true;
    trainBtn.innerText = "PROCESSING MATRIX...";
    trainBtn.style.opacity = "0.5";

    // 1. Extract Config using v2.0 IDs
    const epochs = parseInt(document.getElementById('epochs-input').value) || 10;
    const batchSize = parseInt(document.getElementById('batch-input').value) || 2;
    const lr = parseFloat(document.getElementById('lr-input').value) || 0.0005;
    
    const textarea = document.getElementById('training-data');
    const textData = textarea ? textarea.value.trim() : "";

    if (!textData) {
        logToTerminal("ERROR: No training corpus detected.", "error");
        trainBtn.disabled = false;
        trainBtn.innerText = "INITIALIZE NEURAL PASS";
        trainBtn.style.opacity = "1";
        return;
    }

    logToTerminal("System v2.0 bridging to Neural Engine...");
    logToTerminal(`Config Locked: Epochs=${epochs}, Batch=${batchSize}, LR=${lr}`);

    // --- RESUME TRAINING PIPELINE (INJECTION) ---
    let weightBuffer = null;
    const vocabFile = document.getElementById('resume-vocab').files[0];
    const modelFile = document.getElementById('resume-model').files[0];

    try {
        // A. Vocab Injection
        if (vocabFile) {
            logToTerminal("Baseline Vocab detected. Injecting BPE Dictionary...");
            const vocabText = await vocabFile.text();
            const vocabData = JSON.parse(vocabText);
            
            if (!window.tokenizer) window.tokenizer = new BPETokenizer();
            window.tokenizer.idToToken = new Map(Object.entries(vocabData.idToToken).map(([k, v]) => [parseInt(k), v]));
            window.tokenizer.tokenToId = new Map(Object.entries(vocabData.tokenToId));
            window.tokenizer.mergeHistory = vocabData.merges || [];
            logToTerminal("BPE Dictionary Injected Successfully.");
        }

        // B. Model Injection
        if (modelFile) {
            logToTerminal("Baseline Weights detected. Preparing for Neural Injection...");
            const arrayBuffer = await modelFile.arrayBuffer();
            weightBuffer = new Float32Array(arrayBuffer);
            logToTerminal(`Weights loaded: ${weightBuffer.length} parameters ready.`);
        }
    } catch (e) {
        logToTerminal("RESUME_FILE_ERROR: Failed to parse uploaded artifacts.", "error");
        console.error(e);
        trainBtn.disabled = false;
        trainBtn.innerText = "INITIALIZE NEURAL PASS";
        trainBtn.style.opacity = "1";
        return;
    }

    try {
        // 2. Tokenize on Main Thread
        if (!window.tokenizer) {
            window.tokenizer = new BPETokenizer();
        }
        
        logToTerminal("Tokenizing dataset on main thread...");
        // Only train if we didn't inject a vocab
        if (!vocabFile) {
            window.tokenizer.train(textData, 16000);
        }
        
        const tokens = window.tokenizer.encode(textData); 
        logToTerminal(`Tokenization complete. Total tokens: ${tokens.length}`);

        // 3. Ensure Worker is initialized
        if (!trainerWorker) {
            logToTerminal("Initializing Neural Worker...");
            trainerWorker = new Worker('trainer.worker.js');
            
            trainerWorker.onmessage = (e) => {
                const msg = e.data;
                switch(msg.type) {


                    case 'PROGRESS':
                        const elLoss = document.getElementById('live-loss');
                        if (elLoss) elLoss.innerText = msg.loss !== undefined ? msg.loss.toFixed(4) : 'NaN';
                        
                        const elStep = document.getElementById('current-step');
                        if (elStep) elStep.innerText = msg.step || 0;
                        
                        const elEpoch = document.getElementById('epoch-progress');
                        if (elEpoch) elEpoch.innerText = `${msg.epoch || 0} / ${msg.totalEpochs || 0}`;
                        
                        const elLr = document.getElementById('learning-rate');
                        if (elLr) elLr.innerText = msg.lr !== undefined ? msg.lr.toFixed(6) : '0.0000';
                        
                        const elTps = document.getElementById('tps-stat');
                        if (elTps) elTps.innerText = msg.tps ? msg.tps.toFixed(1) : "0.0";

                        if (msg.step % 1 === 0) {
                            logToTerminal(`[SYNC] Step ${msg.step} | Loss: ${msg.loss.toFixed(4)} | TPS: ${msg.tps.toFixed(1)}`, 'info');
                        }
                        break;

                    case 'INFO':
                        logToTerminal(`[Worker]: ${msg.message}`);
                        break;

                    case 'COMPLETE':
                        logToTerminal('Neural Pass Complete. Artifacts ready for extraction.', 'success');
                        trainBtn.disabled = false;
                        trainBtn.innerText = "INITIALIZE NEURAL PASS";
                        trainBtn.style.opacity = "1";
                        
                        // Store weights globally for extraction
                        window.trainedWeights = msg.weights;
                        break;

                    case 'ERROR':
                        logToTerminal(`CRITICAL_KERNEL_ERROR: ${msg.message}`, "error");
                        trainBtn.disabled = false;
                        trainBtn.innerText = "INITIALIZE NEURAL PASS";
                        trainBtn.style.opacity = "1";
                        break;
                }
            };
        }

        // 4. Dispatch to Web Worker
        logToTerminal("Dispatching payload to Neural Forge (Web Worker)...");
        const tokenBuffer = new Int32Array(tokens); 
        
        const messagePayload = {
            type: 'START',
            config: { 
                epochs, 
                batchSize, 
                lr,
                vocabSize: 16000,
                d_model: 256,
                n_layers: 6,
                n_heads: 8,
                max_seq_len: 512
            },
            data: tokenBuffer,
            epochs: epochs,
            batchSize: batchSize,
            lr: lr
        };

        const transferables = [tokenBuffer.buffer];

        if (weightBuffer) {
            messagePayload.weights = weightBuffer;
            transferables.push(weightBuffer.buffer);
        }

        trainerWorker.postMessage(messagePayload, transferables); // Transferable objects

    } catch (err) {
        logToTerminal(`PIPELINE CRASH: ${err.message}`, "error");
        console.error(err);
        trainBtn.disabled = false;
        trainBtn.innerText = "INITIALIZE NEURAL PASS";
        trainBtn.style.opacity = "1";
    }
}

/**
 * Manually request model weights from the worker.
 */
function requestModelExport() {
    if (trainerWorker) {
        logToTerminal("Requesting manual export from Neural Forge...", "system");
        trainerWorker.postMessage({ type: 'EXPORT' });
    } else {
        logToTerminal("Export failed: Neural Forge not initialized.", "error");
    }
}

// Bind Listeners on Load
if (typeof document !== 'undefined') {
    document.addEventListener('DOMContentLoaded', () => {
        // Main Train Button
        const trainBtn = document.getElementById('trainBtn');
        if (trainBtn) {
            trainBtn.addEventListener('click', initializeNeuralPass);
        }

        // Export Listeners
        const btnExportModel = document.getElementById('btn-export-model');
        const btnExportVocab = document.getElementById('btn-export-vocab');

        if (btnExportModel) {
            btnExportModel.onclick = () => {
                if (!window.trainedWeights) {
                    logToTerminal("Export Error: No weights found in memory.", "error");
                    return;
                }
                logToTerminal("Extracting Model Matrix...", "system");
                const blob = new Blob([window.trainedWeights.buffer], { type: 'application/octet-stream' });
                const url = URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = 'model.bin';
                document.body.appendChild(a);
                a.click();
                document.body.removeChild(a);
                URL.revokeObjectURL(url);
            };
        }

        if (btnExportVocab) {
            btnExportVocab.onclick = () => {
                if (!window.tokenizer) {
                    logToTerminal("Export Error: Tokenizer not initialized.", "error");
                    return;
                }
                logToTerminal("Extracting Vocabulary Dictionary...", "system");
                const vocabData = {
                    idToToken: Object.fromEntries(window.tokenizer.idToToken),
                    tokenToId: Object.fromEntries(window.tokenizer.tokenToId),
                    merges: window.tokenizer.mergeHistory
                };
                const blob = new Blob([JSON.stringify(vocabData, null, 2)], { type: 'application/json' });
                const url = URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = 'vocab.json';
                document.body.appendChild(a);
                a.click();
                document.body.removeChild(a);
                URL.revokeObjectURL(url);
            };
        }
    });
}

// Global exports
if (typeof window !== 'undefined') {
    window.initializeNeuralPass = initializeNeuralPass;
    window.requestModelExport = requestModelExport;
}
