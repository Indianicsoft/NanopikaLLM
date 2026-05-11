/**
 * tensor.js - High-Performance Vanilla JS Tensor Library
 * Specifically engineered for Raspberry Pi 5 (ARM Cortex-A76) architecture.
 * 
 * Architectural Rules Applied:
 * 1. Global Scratchpad (GC Elimination)
 * 2. Transpose Trick (Sequential Cache Access)
 * 3. 4x Loop Unrolling (Instruction Level Parallelism)
 * 4. Property Hoisting (Minimized JS Engine Lookups)
 * 5. Branch Elimination (Split Broadcasting Loops)
 */

// Global High-Performance Scratchpad (64MB)
// Used for temporary transpositions to prevent GC pauses.
const WORKSPACE = new Float32Array(1024 * 1024 * 16);

function randn_bm() {
    let u = 0, v = 0;
    while (u === 0) u = Math.random();
    while (v === 0) v = Math.random();
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

class Tensor {
    constructor(data, shape, requiresGrad = false) {
        this.shape = shape || [1];
        this.size = this.shape.reduce((a, b) => a * b, 1);
        
        // V8 OPTIMIZATION: Use Float32Array.prototype.set() for native memcpy
        if (data instanceof Float32Array) {
            this.data = data;
        } else {
            this.data = new Float32Array(this.size);
            if (data) {
                this.data.set(data);
            }
        }
        
        this.requiresGrad = requiresGrad;
        this.grad = requiresGrad ? new Float32Array(this.size) : null;
        
        this.prev = [];
        this._backward = () => {};
        this.op = '';
    }

    zeroGrad() {
        if (this.grad) {
            this.grad.fill(0);
        }
    }

    backward() {
        const topo = [];
        const visited = new Set();
        const buildTopo = (v) => {
            if (!visited.has(v)) {
                visited.add(v);
                for (const child of v.prev) if (child instanceof Tensor) buildTopo(child);
                topo.push(v);
            }
        };
        buildTopo(this);
        if (this.grad) this.grad.fill(1.0);
        for (let i = topo.length - 1; i >= 0; i--) {
            topo[i]._backward();
        }
    }

    // --- Static Math Primitives (Compatibility Layer) ---

    static add(a, b) { return a.add(b); }
    static sub(a, b) { return a.sub(b); }
    static mul(a, b) { return a.mul(b); }
    static mulScalar(a, s) { return a.mulScalar(s); }
    static addScalar(a, s) { return a.addScalar(s); }
    static matmul(a, b) {
        const [M, K] = a.shape;
        const [K2, N] = b.shape;
        const out = new Tensor(new Float32Array(M * N), [M, N], a.requiresGrad || b.requiresGrad);
        const aData = a.data, bData = b.data, outData = out.data;
        const fround = Math.fround;

        // TRANSPOSE TRICK (FORWARD)
        const BT = WORKSPACE;
        for (let k = 0; k < K; k++) {
            const kN = k * N;
            for (let j = 0; j < N; j++) BT[j * K + k] = bData[kN + j];
        }

        for (let i = 0; i < M; i++) {
            const iK = i * K, iN = i * N;
            for (let j = 0; j < N; j++) {
                const jK = j * K;
                let sum = fround(0.0);
                let k = 0;
                // V8 HINT: Forced 32-bit SIMD paths via sequential Math.fround coercion
                for (; k <= K - 4; k += 4) {
                    sum = fround(sum + fround(aData[iK + k] * BT[jK + k]));
                    sum = fround(sum + fround(aData[iK + k + 1] * BT[jK + k + 1]));
                    sum = fround(sum + fround(aData[iK + k + 2] * BT[jK + k + 2]));
                    sum = fround(sum + fround(aData[iK + k + 3] * BT[jK + k + 3]));
                }
                for (; k < K; k++) sum = fround(sum + fround(aData[iK + k] * BT[jK + k]));
                outData[iN + j] = sum;
            }
        }

        if (out.requiresGrad) {
            out.prev = [a, b];
            out.op = 'matmul';
            out._backward = () => {
                const oGrad = out.grad;
                if (!oGrad) return;
                if (a.grad) {
                    const aGrad = a.grad;
                    for (let i = 0; i < M; i++) {
                        const iN = i * N, iK = i * K;
                        for (let k = 0; k < K; k++) {
                            const kN = k * N;
                            let sum = fround(0.0), j = 0;
                            for (; j <= N - 4; j += 4) {
                                sum = fround(sum + fround(oGrad[iN + j] * bData[kN + j]));
                                sum = fround(sum + fround(oGrad[iN + j + 1] * bData[kN + j + 1]));
                                sum = fround(sum + fround(oGrad[iN + j + 2] * bData[kN + j + 2]));
                                sum = fround(sum + fround(oGrad[iN + j + 3] * bData[kN + j + 3]));
                            }
                            for (; j < N; j++) sum = fround(sum + fround(oGrad[iN + j] * bData[kN + j]));
                            aGrad[iK + k] = fround(aGrad[iK + k] + sum);
                        }
                    }
                }
                if (b.grad) {
                    const bGrad = b.grad;
                    const AT = WORKSPACE, dOutT = WORKSPACE.subarray(K * M);
                    for (let i = 0; i < M; i++) {
                        const iK = i * K, iN = i * N;
                        for (let k = 0; k < K; k++) AT[k * M + i] = aData[iK + k];
                        for (let j = 0; j < N; j++) dOutT[j * M + i] = oGrad[iN + j];
                    }
                    for (let k = 0; k < K; k++) {
                        const kM = k * M, kN = k * N;
                        for (let j = 0; j < N; j++) {
                            const jM = j * M;
                            let sum = fround(0.0), i = 0;
                            for (; i <= M - 4; i += 4) {
                                sum = fround(sum + fround(AT[kM + i] * dOutT[jM + i]));
                                sum = fround(sum + fround(AT[kM + i + 1] * dOutT[jM + i + 1]));
                                sum = fround(sum + fround(AT[kM + i + 2] * dOutT[jM + i + 2]));
                                sum = fround(sum + fround(AT[kM + i + 3] * dOutT[jM + i + 3]));
                            }
                            for (; i < M; i++) sum = fround(sum + fround(AT[kM + i] * dOutT[jM + i]));
                            bGrad[kN + j] = fround(bGrad[kN + j] + sum);
                        }
                    }
                }
            };
        }
        return out;
    }

    static softmax(a) { return a.softmax(); }
    static relu(a) { return a.relu(); }
    static layerNorm(a, g, b, e) { return a.layerNorm(g, b, e); }

    // --- Instance Math Primitives (Hyper-Optimized) ---

    add(b) {
        if (typeof b === 'number') return this.addScalar(b);
        const aSize = this.size, bSize = b.size;
        const out = new Tensor(new Float32Array(aSize), this.shape, this.requiresGrad || b.requiresGrad);
        const aData = this.data, bData = b.data, outData = out.data;
        const fround = Math.fround;

        if (bSize === 1) {
            const valB = fround(bData[0]);
            let i = 0;
            for (; i <= aSize - 4; i += 4) {
                outData[i] = fround(aData[i] + valB);
                outData[i+1] = fround(aData[i+1] + valB);
                outData[i+2] = fround(aData[i+2] + valB);
                outData[i+3] = fround(aData[i+3] + valB);
            }
            for (; i < aSize; i++) outData[i] = fround(aData[i] + valB);
        } else {
            let i = 0;
            for (; i <= aSize - 4; i += 4) {
                outData[i] = fround(aData[i] + bData[i]);
                outData[i+1] = fround(aData[i+1] + bData[i+1]);
                outData[i+2] = fround(aData[i+2] + bData[i+2]);
                outData[i+3] = fround(aData[i+3] + bData[i+3]);
            }
            for (; i < aSize; i++) outData[i] = fround(aData[i] + bData[i]);
        }

        if (out.requiresGrad) {
            out.prev = [this, b];
            out.op = 'add';
            out._backward = () => {
                const oGrad = out.grad;
                if (!oGrad) return;
                if (this.grad) {
                    const aGrad = this.grad;
                    let i = 0;
                    for (; i <= aSize - 4; i += 4) {
                        aGrad[i] = fround(aGrad[i] + oGrad[i]);
                        aGrad[i+1] = fround(aGrad[i+1] + oGrad[i+1]);
                        aGrad[i+2] = fround(aGrad[i+2] + oGrad[i+2]);
                        aGrad[i+3] = fround(aGrad[i+3] + oGrad[i+3]);
                    }
                    for (; i < aSize; i++) aGrad[i] = fround(aGrad[i] + oGrad[i]);
                }
                if (b.grad) {
                    const bGrad = b.grad;
                    if (bSize === 1) {
                        let sum = fround(0.0);
                        for (let i = 0; i < aSize; i++) sum = fround(sum + oGrad[i]);
                        bGrad[0] = fround(bGrad[0] + sum);
                    } else {
                        let i = 0;
                        for (; i <= aSize - 4; i += 4) {
                            bGrad[i] = fround(bGrad[i] + oGrad[i]);
                            bGrad[i+1] = fround(bGrad[i+1] + oGrad[i+1]);
                            bGrad[i+2] = fround(bGrad[i+2] + oGrad[i+2]);
                            bGrad[i+3] = fround(bGrad[i+3] + oGrad[i+3]);
                        }
                        for (; i < aSize; i++) bGrad[i] = fround(bGrad[i] + oGrad[i]);
                    }
                }
            };
        }
        return out;
    }

    sub(b) {
        const fround = Math.fround;
        if (typeof b === 'number') return this.addScalar(fround(-b));
        const aSize = this.size, bSize = b.size;
        const out = new Tensor(new Float32Array(aSize), this.shape, this.requiresGrad || b.requiresGrad);
        const aData = this.data, bData = b.data, outData = out.data;

        if (bSize === 1) {
            const valB = fround(bData[0]);
            let i = 0;
            for (; i <= aSize - 4; i += 4) {
                outData[i] = fround(aData[i] - valB);
                outData[i+1] = fround(aData[i+1] - valB);
                outData[i+2] = fround(aData[i+2] - valB);
                outData[i+3] = fround(aData[i+3] - valB);
            }
            for (; i < aSize; i++) outData[i] = fround(aData[i] - valB);
        } else {
            let i = 0;
            for (; i <= aSize - 4; i += 4) {
                outData[i] = fround(aData[i] - bData[i]);
                outData[i+1] = fround(aData[i+1] - bData[i+1]);
                outData[i+2] = fround(aData[i+2] - bData[i+2]);
                outData[i+3] = fround(aData[i+3] - bData[i+3]);
            }
            for (; i < aSize; i++) outData[i] = fround(aData[i] - bData[i]);
        }

        if (out.requiresGrad) {
            out.prev = [this, b];
            out.op = 'sub';
            out._backward = () => {
                const oGrad = out.grad;
                if (!oGrad) return;
                if (this.grad) {
                    const aGrad = this.grad;
                    let i = 0;
                    for (; i <= aSize - 4; i += 4) {
                        aGrad[i] = fround(aGrad[i] + oGrad[i]);
                        aGrad[i+1] = fround(aGrad[i+1] + oGrad[i+1]);
                        aGrad[i+2] = fround(aGrad[i+2] + oGrad[i+2]);
                        aGrad[i+3] = fround(aGrad[i+3] + oGrad[i+3]);
                    }
                    for (; i < aSize; i++) aGrad[i] = fround(aGrad[i] + oGrad[i]);
                }
                if (b.grad) {
                    const bGrad = b.grad;
                    if (bSize === 1) {
                        let sum = fround(0.0);
                        for (let i = 0; i < aSize; i++) sum = fround(sum - oGrad[i]);
                        bGrad[0] = fround(bGrad[0] + sum);
                    } else {
                        let i = 0;
                        for (; i <= aSize - 4; i += 4) {
                            bGrad[i] = fround(bGrad[i] - oGrad[i]);
                            bGrad[i+1] = fround(bGrad[i+1] - oGrad[i+1]);
                            bGrad[i+2] = fround(bGrad[i+2] - oGrad[i+2]);
                            bGrad[i+3] = fround(bGrad[i+3] - oGrad[i+3]);
                        }
                        for (; i < aSize; i++) bGrad[i] = fround(bGrad[i] - oGrad[i]);
                    }
                }
            };
        }
        return out;
    }

    mul(b) {
        const fround = Math.fround;
        if (typeof b === 'number') return this.mulScalar(b);
        const aSize = this.size, bSize = b.size;
        const out = new Tensor(new Float32Array(aSize), this.shape, this.requiresGrad || b.requiresGrad);
        const aData = this.data, bData = b.data, outData = out.data;

        if (bSize === 1) {
            const valB = fround(bData[0]);
            let i = 0;
            for (; i <= aSize - 4; i += 4) {
                outData[i] = fround(aData[i] * valB);
                outData[i+1] = fround(aData[i+1] * valB);
                outData[i+2] = fround(aData[i+2] * valB);
                outData[i+3] = fround(aData[i+3] * valB);
            }
            for (; i < aSize; i++) outData[i] = fround(aData[i] * valB);
        } else {
            let i = 0;
            for (; i <= aSize - 4; i += 4) {
                outData[i] = fround(aData[i] * bData[i]);
                outData[i+1] = fround(aData[i+1] * bData[i+1]);
                outData[i+2] = fround(aData[i+2] * bData[i+2]);
                outData[i+3] = fround(aData[i+3] * bData[i+3]);
            }
            for (; i < aSize; i++) outData[i] = fround(aData[i] * bData[i]);
        }

        if (out.requiresGrad) {
            out.prev = [this, b];
            out.op = 'mul';
            out._backward = () => {
                const oGrad = out.grad;
                if (!oGrad) return;
                const bVal = bSize === 1 ? fround(bData[0]) : null;
                if (this.grad) {
                    const aGrad = this.grad;
                    let i = 0;
                    for (; i <= aSize - 4; i += 4) {
                        const val = bVal !== null ? bVal : bData[i];
                        aGrad[i] = fround(aGrad[i] + fround(oGrad[i] * val));
                        aGrad[i+1] = fround(aGrad[i+1] + fround(oGrad[i+1] * (bVal !== null ? bVal : bData[i+1])));
                        aGrad[i+2] = fround(aGrad[i+2] + fround(oGrad[i+2] * (bVal !== null ? bVal : bData[i+2])));
                        aGrad[i+3] = fround(aGrad[i+3] + fround(oGrad[i+3] * (bVal !== null ? bVal : bData[i+3])));
                    }
                    for (; i < aSize; i++) aGrad[i] = fround(aGrad[i] + fround(oGrad[i] * (bVal !== null ? bVal : bData[i])));
                }
                if (b.grad) {
                    const bGrad = b.grad;
                    if (bSize === 1) {
                        let sum = fround(0.0);
                        for (let i = 0; i < aSize; i++) sum = fround(sum + fround(oGrad[i] * aData[i]));
                        bGrad[0] = fround(bGrad[0] + sum);
                    } else {
                        let i = 0;
                        for (; i <= aSize - 4; i += 4) {
                            bGrad[i] = fround(bGrad[i] + fround(oGrad[i] * aData[i]));
                            bGrad[i+1] = fround(bGrad[i+1] + fround(oGrad[i+1] * aData[i+1]));
                            bGrad[i+2] = fround(bGrad[i+2] + fround(oGrad[i+2] * aData[i+2]));
                            bGrad[i+3] = fround(bGrad[i+3] + fround(oGrad[i+3] * aData[i+3]));
                        }
                        for (; i < aSize; i++) bGrad[i] = fround(bGrad[i] + fround(oGrad[i] * aData[i]));
                    }
                }
            };
        }
        return out;
    }

    mulScalar(v) {
        const aSize = this.size, out = new Tensor(new Float32Array(aSize), this.shape, this.requiresGrad);
        const aData = this.data, outData = out.data, fround = Math.fround;
        const valV = fround(v);
        let i = 0;
        for (; i <= aSize - 4; i += 4) {
            outData[i] = fround(aData[i] * valV);
            outData[i+1] = fround(aData[i+1] * valV);
            outData[i+2] = fround(aData[i+2] * valV);
            outData[i+3] = fround(aData[i+3] * valV);
        }
        for (; i < aSize; i++) outData[i] = fround(aData[i] * valV);
        if (out.requiresGrad) {
            out.prev = [this];
            out.op = 'mulScalar';
            out._backward = () => {
                const oGrad = out.grad;
                if (this.grad) {
                    const aGrad = this.grad;
                    let i = 0;
                    for (; i <= aSize - 4; i += 4) {
                        aGrad[i] = fround(aGrad[i] + fround(oGrad[i] * valV));
                        aGrad[i+1] = fround(aGrad[i+1] + fround(oGrad[i+1] * valV));
                        aGrad[i+2] = fround(aGrad[i+2] + fround(oGrad[i+2] * valV));
                        aGrad[i+3] = fround(aGrad[i+3] + fround(oGrad[i+3] * valV));
                    }
                    for (; i < aSize; i++) aGrad[i] = fround(aGrad[i] + fround(oGrad[i] * valV));
                }
            };
        }
        return out;
    }

    addScalar(v) {
        const aSize = this.size, out = new Tensor(new Float32Array(aSize), this.shape, this.requiresGrad);
        const aData = this.data, outData = out.data, fround = Math.fround;
        const valV = fround(v);
        let i = 0;
        for (; i <= aSize - 4; i += 4) {
            outData[i] = fround(aData[i] + valV);
            outData[i+1] = fround(aData[i+1] + valV);
            outData[i+2] = fround(aData[i+2] + valV);
            outData[i+3] = fround(aData[i+3] + valV);
        }
        for (; i < aSize; i++) outData[i] = fround(aData[i] + valV);
        if (out.requiresGrad) {
            out.prev = [this];
            out.op = 'addScalar';
            out._backward = () => {
                const oGrad = out.grad;
                if (this.grad) {
                    const aGrad = this.grad;
                    let i = 0;
                    for (; i <= aSize - 4; i += 4) {
                        aGrad[i] = fround(aGrad[i] + oGrad[i]);
                        aGrad[i+1] = fround(aGrad[i+1] + oGrad[i+1]);
                        aGrad[i+2] = fround(aGrad[i+2] + oGrad[i+2]);
                        aGrad[i+3] = fround(aGrad[i+3] + oGrad[i+3]);
                    }
                    for (; i < aSize; i++) aGrad[i] = fround(aGrad[i] + oGrad[i]);
                }
            };
        }
        return out;
    }

    softmax() {
        const aData = this.data, aSize = this.size, shape = this.shape, fround = Math.fround;
        const lastDim = shape[shape.length - 1], numRows = aSize / lastDim;
        const out = new Tensor(new Float32Array(aSize), shape, this.requiresGrad);
        const outData = out.data;

        for (let r = 0; r < numRows; r++) {
            const offset = r * lastDim;
            let max = fround(-Infinity);
            // HOISTED PROPERTY READS
            for (let i = 0; i < lastDim; i++) {
                const idx = offset + i;
                const val = fround(aData[idx]);
                if (val > max) max = val;
            }
            let sum = fround(0.0);
            for (let i = 0; i < lastDim; i++) {
                const idx = offset + i;
                const e = fround(Math.exp(fround(aData[idx] - max)));
                outData[idx] = e;
                sum = fround(sum + e);
            }
            // USE MULTIPLICATION INSTEAD OF DIVISION
            const invSum = fround(1.0 / sum);
            let i = 0;
            for (; i <= lastDim - 4; i += 4) {
                const idx = offset + i;
                outData[idx] = fround(outData[idx] * invSum);
                outData[idx + 1] = fround(outData[idx + 1] * invSum);
                outData[idx + 2] = fround(outData[idx + 2] * invSum);
                outData[idx + 3] = fround(outData[idx + 3] * invSum);
            }
            for (; i < lastDim; i++) {
                const idx = offset + i;
                outData[idx] = fround(outData[idx] * invSum);
            }
        }

        if (out.requiresGrad) {
            out.prev = [this];
            out.op = 'softmax';
            out._backward = () => {
                const oGrad = out.grad;
                if (!oGrad || !this.grad) return;
                const aGrad = this.grad;
                for (let r = 0; r < numRows; r++) {
                    const offset = r * lastDim;
                    let dot = fround(0.0);
                    for (let i = 0; i < lastDim; i++) {
                        const idx = offset + i;
                        dot = fround(dot + fround(outData[idx] * oGrad[idx]));
                    }
                    for (let i = 0; i < lastDim; i++) {
                        const idx = offset + i;
                        aGrad[idx] = fround(aGrad[idx] + fround(outData[idx] * fround(oGrad[idx] - dot)));
                    }
                }
            };
        }
        return out;
    }

    relu() {
        const aSize = this.size, aData = this.data, out = new Tensor(new Float32Array(aSize), this.shape, this.requiresGrad), fround = Math.fround;
        const outData = out.data;
        let i = 0;
        for (; i <= aSize - 4; i += 4) {
            outData[i] = aData[i] > 0 ? fround(aData[i]) : fround(0);
            outData[i+1] = aData[i+1] > 0 ? fround(aData[i+1]) : fround(0);
            outData[i+2] = aData[i+2] > 0 ? fround(aData[i+2]) : fround(0);
            outData[i+3] = aData[i+3] > 0 ? fround(aData[i+3]) : fround(0);
        }
        for (; i < aSize; i++) outData[i] = aData[i] > 0 ? fround(aData[i]) : fround(0);
        if (out.requiresGrad) {
            out.prev = [this];
            out.op = 'relu';
            out._backward = () => {
                const oGrad = out.grad;
                if (this.grad) {
                    const aGrad = this.grad;
                    for (let i = 0; i < aSize; i++) if (aData[i] > 0) aGrad[i] = fround(aGrad[i] + oGrad[i]);
                }
            };
        }
        return out;
    }

    layerNorm(gamma, beta, eps = 1e-5) {
        const aData = this.data, lastDim = this.shape[this.shape.length - 1], numRows = this.size / lastDim, fround = Math.fround;
        const out = new Tensor(new Float32Array(this.size), this.shape, this.requiresGrad);
        const outData = out.data, gData = gamma.data, bData = beta.data;
        const mean = new Float32Array(numRows), invStd = new Float32Array(numRows);

        for (let r = 0; r < numRows; r++) {
            const offset = r * lastDim;
            let sum = fround(0.0);
            for (let i = 0; i < lastDim; i++) {
                sum = fround(sum + aData[offset + i]);
            }
            const m = fround(sum / lastDim);
            mean[r] = m;
            let varSum = fround(0.0);
            for (let i = 0; i < lastDim; i++) {
                const idx = offset + i;
                const diff = fround(aData[idx] - m);
                varSum = fround(varSum + fround(diff * diff));
            }
            const is = fround(1.0 / Math.sqrt(fround((varSum / lastDim) + eps)));
            invStd[r] = is;
            for (let i = 0; i < lastDim; i++) {
                const idx = offset + i;
                const xHat = fround(fround(aData[idx] - m) * is);
                outData[idx] = fround(fround(xHat * gData[i]) + bData[i]);
            }
        }

        if (out.requiresGrad) {
            out.prev = [this, gamma, beta];
            out.op = 'layerNorm';
            out._backward = () => {
                const oGrad = out.grad;
                if (!oGrad) return;
                for (let r = 0; r < numRows; r++) {
                    const offset = r * lastDim, m = mean[r], is = invStd[r];
                    let dXHatSum = fround(0.0), dXHatDotXHat = fround(0.0);
                    for (let i = 0; i < lastDim; i++) {
                        const idx = offset + i;
                        const xHat = fround(fround(aData[idx] - m) * is);
                        const dO = fround(oGrad[idx]);
                        if (gamma.grad) gamma.grad[i] = fround(gamma.grad[i] + fround(dO * xHat));
                        if (beta.grad) beta.grad[i] = fround(beta.grad[i] + dO);
                        const dXHat = fround(dO * gData[i]);
                        dXHatSum = fround(dXHatSum + dXHat);
                        dXHatDotXHat = fround(dXHatDotXHat + fround(dXHat * xHat));
                    }
                    const invN = fround(1.0 / lastDim);
                    if (this.grad) {
                        const aGrad = this.grad;
                        for (let i = 0; i < lastDim; i++) {
                            const idx = offset + i;
                            const xHat = fround(fround(aData[idx] - m) * is);
                            const dXHat = fround(oGrad[idx] * gData[i]);
                            aGrad[idx] = fround(aGrad[idx] + fround(is * fround(fround(dXHat - fround(invN * dXHatSum)) - fround(invN * fround(xHat * dXHatDotXHat)))));
                        }
                    }
                }
            };
        }
        return out;
    }

    static transpose(a) {
        return a.transpose();
    }

    transpose() {
        const shape = this.shape;
        const rank = shape.length;
        if (rank < 2) throw new Error("Transpose requires at least 2D tensor");

        const newShape = [...shape];
        const M = shape[rank - 2];
        const N = shape[rank - 1];
        newShape[rank - 2] = N;
        newShape[rank - 1] = M;

        const out = new Tensor(null, newShape, this.requiresGrad);
        const inData = this.data;
        const outData = out.data;

        // Calculate the number of matrices to transpose (for rank > 2)
        let P = 1;
        for (let i = 0; i < rank - 2; i++) P *= shape[i];
        const MN = M * N;

        for (let p = 0; p < P; p++) {
            const offset = p * MN;
            for (let i = 0; i < M; i++) {
                const iN = i * N;
                let j = 0;
                // 4x Loop Unrolling for physical rearrangement
                for (; j <= N - 4; j += 4) {
                    outData[offset + j * M + i] = inData[offset + iN + j];
                    outData[offset + (j + 1) * M + i] = inData[offset + iN + j + 1];
                    outData[offset + (j + 2) * M + i] = inData[offset + iN + j + 2];
                    outData[offset + (j + 3) * M + i] = inData[offset + iN + j + 3];
                }
                for (; j < N; j++) {
                    outData[offset + j * M + i] = inData[offset + iN + j];
                }
            }
        }

        if (out.requiresGrad) {
            out.prev = [this];
            out.op = 'transpose';
            out._backward = () => {
                const oGrad = out.grad;
                const aGrad = this.grad;
                if (!oGrad || !aGrad) return;

                const fround = Math.fround;
                // Transpose gradients back: same logic, swap M and N
                for (let p = 0; p < P; p++) {
                    const offset = p * MN;
                    for (let j = 0; j < N; j++) {
                        const jM = j * M;
                        const jOffset = offset + jM;
                        const aOffset = offset + j;
                        for (let i = 0; i < M; i++) {
                            aGrad[aOffset + i * N] = fround(aGrad[aOffset + i * N] + oGrad[jOffset + i]);
                        }
                    }
                }
            };
        }
        return out;
    }

    static randn(shape, scale = 1.0) {
        const size = shape.reduce((a, b) => a * b, 1);
        const data = new Float32Array(size);
        for (let i = 0; i < size; i++) data[i] = randn_bm() * scale;
        return new Tensor(data, shape);
    }
}

class AdamOptimizer {
    constructor(params, lr = 0.001, beta1 = 0.9, beta2 = 0.999, eps = 1e-8) {
        // Flatten and sanitize inputs
        this.params = (params || []).flat(Infinity).filter(p => p && p.data);
        this.lr = lr;
        this.beta1 = beta1;
        this.beta2 = beta2;
        this.eps = eps;
        this.t = 0;
        this.m = [];
        this.v = [];
    }

    step() {
        this.t++;
        const { lr, beta1, beta2, eps, t } = this;
        const bc1 = 1 / (1 - Math.pow(beta1, t));
        const bc2 = 1 / (1 - Math.pow(beta2, t));
        const fround = Math.fround;

        for (let i = 0; i < this.params.length; i++) {
            let p = this.params[i];
            
            // AGGRESSIVE SAFEGUARDS: Prevent null pointer crashes
            if (!p || !p.data) continue;
            const size = p.data.length;

            if (!p.grad) p.grad = new Float32Array(size);
            if (!this.m[i]) this.m[i] = new Float32Array(size);
            if (!this.v[i]) this.v[i] = new Float32Array(size);

            const pData = p.data;
            const pGrad = p.grad;
            const m = this.m[i];
            const v = this.v[i];

            let j = 0;
            // 4x Loop Unrolling for weight updates with 32-bit float coercion
            for (; j <= size - 4; j += 4) {
                // index j
                m[j] = fround(fround(beta1 * m[j]) + fround((1 - beta1) * pGrad[j]));
                v[j] = fround(fround(beta2 * v[j]) + fround(fround((1 - beta2) * pGrad[j]) * pGrad[j]));
                pData[j] = fround(pData[j] - fround(lr * fround(fround(m[j] * bc1) / fround(Math.sqrt(fround(v[j] * bc2)) + eps))));
                // index j+1
                m[j+1] = fround(fround(beta1 * m[j+1]) + fround((1 - beta1) * pGrad[j+1]));
                v[j+1] = fround(fround(beta2 * v[j+1]) + fround(fround((1 - beta2) * pGrad[j+1]) * pGrad[j+1]));
                pData[j+1] = fround(pData[j+1] - fround(lr * fround(fround(m[j+1] * bc1) / fround(Math.sqrt(fround(v[j+1] * bc2)) + eps))));
                // index j+2
                m[j+2] = fround(fround(beta1 * m[j+2]) + fround((1 - beta1) * pGrad[j+2]));
                v[j+2] = fround(fround(beta2 * v[j+2]) + fround(fround((1 - beta2) * pGrad[j+2]) * pGrad[j+2]));
                pData[j+2] = fround(pData[j+2] - fround(lr * fround(fround(m[j+2] * bc1) / fround(Math.sqrt(fround(v[j+2] * bc2)) + eps))));
                // index j+3
                m[j+3] = fround(fround(beta1 * m[j+3]) + fround((1 - beta1) * pGrad[j+3]));
                v[j+3] = fround(fround(beta2 * v[j+3]) + fround(fround((1 - beta2) * pGrad[j+3]) * pGrad[j+3]));
                pData[j+3] = fround(pData[j+3] - fround(lr * fround(fround(m[j+3] * bc1) / fround(Math.sqrt(fround(v[j+3] * bc2)) + eps))));
            }
            for (; j < size; j++) {
                m[j] = fround(fround(beta1 * m[j]) + fround((1 - beta1) * pGrad[j]));
                v[j] = fround(fround(beta2 * v[j]) + fround(fround((1 - beta2) * pGrad[j]) * pGrad[j]));
                pData[j] = fround(pData[j] - fround(lr * fround(fround(m[j] * bc1) / fround(Math.sqrt(fround(v[j] * bc2)) + eps))));
            }
        }
    }

    zeroGrad() {
        for (const p of this.params) {
            if (p && p.zeroGrad) p.zeroGrad();
        }
    }
}

if (typeof module !== 'undefined') {
    module.exports = { Tensor, AdamOptimizer };
} else {
    globalThis.Tensor = Tensor;
    globalThis.AdamOptimizer = AdamOptimizer;
}
