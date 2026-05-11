/**
 * model.js - NanoPika LLM Architecture
 * Optimized for high-performance sequential CPU execution.
 */

class Linear {
    constructor(in_features, out_features, name = "linear") {
        this.name = name;
        // Xavier/Glorot Initialization
        const scale = Math.sqrt(2.0 / (in_features + out_features));
        this.weight = Tensor.randn([in_features, out_features], scale);
        this.weight.requiresGrad = true;
        this.bias = new Tensor(new Float32Array(out_features), [out_features], true);
    }

    forward(x) {
        // x: [SeqLen, InFeatures]
        // w: [InFeatures, OutFeatures]
        // out: [SeqLen, OutFeatures]
        const xW = Tensor.matmul(x, this.weight);
        
        // Broadcast bias addition
        const out = new Tensor(new Float32Array(xW.size), xW.shape, x.requiresGrad || this.weight.requiresGrad);
        const [seqLen, outFeatures] = xW.shape;
        for (let i = 0; i < seqLen; i++) {
            const offset = i * outFeatures;
            for (let j = 0; j < outFeatures; j++) {
                out.data[offset + j] = xW.data[offset + j] + this.bias.data[j];
            }
        }

        if (out.requiresGrad) {
            out.prev = [xW, this.bias];
            out.op = 'linear_bias_add';
            out._backward = () => {
                if (!out.grad || !xW.grad || !this.bias.grad) return;
                const bRows = (out.shape ? out.shape[0] : 0) || seqLen;
                const bCols = (out.shape ? out.shape[1] : 0) || outFeatures;
                
                for (let i = 0; i < bRows; i++) {
                    const offset = i * bCols;
                    for (let j = 0; j < bCols; j++) {
                        const g = out.grad[offset + j];
                        if (g === undefined) continue;
                        xW.grad[offset + j] += g;
                        this.bias.grad[j] += g;
                    }
                }
            };
        }
        return out;
    }

    getParameters() {
        return [this.weight, this.bias].filter(t => t != null && t.data !== undefined);
    }
}

class Embedding {
    constructor(vocabSize, d_model) {
        const scale = 1.0 / Math.sqrt(d_model);
        this.weight = Tensor.randn([vocabSize, d_model], scale);
        this.weight.requiresGrad = true;
    }

    forward(tokenIds) {
        // Fortify Embedding: Halt on null/undefined tokens
        if (!tokenIds || tokenIds.some(id => id == null)) {
            const err = "Embedding Layer Fatal: tokenIds contains undefined or null values.";
            if (typeof logToTerminal === 'function') logToTerminal(err, "error");
            console.error(err, tokenIds);
            throw new Error(err);
        }
        const seqLen = tokenIds.length;
        const d_model = this.weight.shape[1];
        const out = new Tensor(new Float32Array(seqLen * d_model), [seqLen, d_model], true);

        for (let i = 0; i < seqLen; i++) {
            const id = tokenIds[i];
            
            // Safety Check: Pull from ID 0 if out of bounds (unlearned token)
            const safeId = (id >= 0 && id < this.weight.shape[0]) ? id : 0;
            
            const offset = i * d_model;
            const wOffset = safeId * d_model;
            for (let j = 0; j < d_model; j++) {
                const g = this.weight.data[wOffset + j];
                out.data[offset + j] = g;
            }
        }

        out.prev = [this.weight];
        out.op = 'embedding_lookup';
        out._backward = () => {
            if (!out.grad || !this.weight.grad || !tokenIds) return;
            const bSeqLen = (out.shape ? out.shape[0] : 0) || seqLen;
            const bDModel = (out.shape ? out.shape[1] : 0) || d_model;
            
            for (let i = 0; i < bSeqLen; i++) {
                const id = tokenIds[i];
                if (id === undefined || id === null) continue;
                const offset = i * bDModel;
                const wOffset = id * bDModel;
                for (let j = 0; j < bDModel; j++) {
                    const g = out.grad[offset + j];
                    if (g === undefined) continue;
                    this.weight.grad[wOffset + j] += g;
                }
            }
        };
        return out;
    }

    getParameters() {
        return [this.weight].filter(t => t != null && t.data !== undefined);
    }
}

class CausalSelfAttention {
    constructor(d_model, n_heads) {
        this.d_model = d_model;
        this.n_heads = n_heads;
        this.head_dim = d_model / n_heads;

        this.q_proj = new Linear(d_model, d_model, "q_proj");
        this.k_proj = new Linear(d_model, d_model, "k_proj");
        this.v_proj = new Linear(d_model, d_model, "v_proj");
        this.out_proj = new Linear(d_model, d_model, "out_proj");
    }

    reset() {}

    forward(x) {
        const [T, C] = x.shape;
        const Q = this.q_proj.forward(x);
        const K = this.k_proj.forward(x);
        const V = this.v_proj.forward(x);

        const outData = new Float32Array(T * C);
        const heads = [];

        for (let h = 0; h < this.n_heads; h++) {
            const headOffset = h * this.head_dim;
            const qh = this._sliceHead(Q, headOffset);
            const kh = this._sliceHead(K, headOffset);
            const vh = this._sliceHead(V, headOffset);

            const kt = kh.transpose();
            let att = Tensor.matmul(qh, kt);
            att = Tensor.mulScalar(att, 1.0 / Math.sqrt(this.head_dim));

            for (let i = 0; i < T; i++) {
                for (let j = i + 1; j < T; j++) {
                    att.data[i * T + j] = -1e9;
                }
            }

            const probs = Tensor.softmax(att);
            const outHead = Tensor.matmul(probs, vh);
            heads.push(outHead);
        }

        const merged = new Tensor(outData, [T, C], true);
        for (let h = 0; h < this.n_heads; h++) {
            const headOffset = h * this.head_dim;
            const head = heads[h];
            for (let i = 0; i < T; i++) {
                for (let j = 0; j < this.head_dim; j++) {
                    merged.data[i * C + headOffset + j] = head.data[i * this.head_dim + j];
                }
            }
        }

        return this.out_proj.forward(merged);
    }

    _sliceHead(tensor, offset) {
        const [T, C] = tensor.shape;
        const out = new Tensor(new Float32Array(T * this.head_dim), [T, this.head_dim], true);
        for (let i = 0; i < T; i++) {
            for (let j = 0; j < this.head_dim; j++) {
                out.data[i * this.head_dim + j] = tensor.data[i * C + offset + j];
            }
        }
        return out;
    }

    getParameters() {
        return [
            this.q_proj.getParameters(),
            this.k_proj.getParameters(),
            this.v_proj.getParameters(),
            this.out_proj.getParameters()
        ].flat(Infinity).filter(p => p != null && p.data !== undefined);
    }
}

class MLP {
    constructor(d_model) {
        this.l1 = new Linear(d_model, 4 * d_model, "mlp_l1");
        this.l2 = new Linear(4 * d_model, d_model, "mlp_l2");
    }

    forward(x) {
        let out = this.l1.forward(x);
        out = Tensor.relu(out);
        out = this.l2.forward(out);
        return out;
    }

    getParameters() {
        return [this.l1.getParameters(), this.l2.getParameters()].flat(Infinity).filter(p => p != null && p.data !== undefined);
    }
}

class TransformerBlock {
    constructor(d_model, n_heads) {
        this.attn = new CausalSelfAttention(d_model, n_heads);
        this.mlp = new MLP(d_model);
        this.gamma1 = new Tensor(new Float32Array(d_model).fill(1.0), [d_model], true);
        this.beta1 = new Tensor(new Float32Array(d_model).fill(0.0), [d_model], true);
        this.gamma2 = new Tensor(new Float32Array(d_model).fill(1.0), [d_model], true);
        this.beta2 = new Tensor(new Float32Array(d_model).fill(0.0), [d_model], true);
    }

    reset() { this.attn.reset(); }

    forward(x) {
        x = Tensor.add(x, this.attn.forward(Tensor.layerNorm(x, this.gamma1, this.beta1)));
        x = Tensor.add(x, this.mlp.forward(Tensor.layerNorm(x, this.gamma2, this.beta2)));
        return x;
    }

    getParameters() {
        return [
            this.gamma1, this.beta1, 
            this.attn.getParameters(),
            this.gamma2, this.beta2,
            this.mlp.getParameters()
        ].flat(Infinity).filter(p => p != null && p.data !== undefined);
    }
}

class NanoPikaLLM {
    constructor(config) {
        this.config = config;
        this.token_emb = new Embedding(config.vocabSize, config.d_model);
        this.pos_emb = new Embedding(config.max_seq_len, config.d_model);
        this.blocks = [];
        for (let i = 0; i < config.n_layers; i++) {
            this.blocks.push(new TransformerBlock(config.d_model, config.n_heads));
        }
        this.ln_f_gamma = new Tensor(new Float32Array(config.d_model).fill(1.0), [config.d_model], true);
        this.ln_f_beta = new Tensor(new Float32Array(config.d_model).fill(0.0), [config.d_model], true);
        this.lm_head = new Linear(config.d_model, config.vocabSize, "lm_head");
    }

    forward(tokenIds) {
        const T = tokenIds.length;
        if (T > this.config.max_seq_len) throw new Error("Sequence too long");
        let x = this.token_emb.forward(tokenIds);
        const posIds = Array.from({length: T}, (_, i) => i);
        let p = this.pos_emb.forward(posIds);
        x = Tensor.add(x, p);
        for (const block of this.blocks) x = block.forward(x);
        x = Tensor.layerNorm(x, this.ln_f_gamma, this.ln_f_beta);
        return this.lm_head.forward(x);
    }

    getParameters() {
        const params = [
            this.token_emb.getParameters(),
            this.pos_emb.getParameters(),
            this.ln_f_gamma, this.ln_f_beta,
            this.lm_head.getParameters()
        ];
        for (const block of this.blocks) params.push(block.getParameters());
        return params.flat(Infinity).filter(p => p != null && p.data !== undefined);
    }

    reset() { 
        // Stateless grid - no internal cache to purge.
    }
}

// Global Export Logic
if (typeof module !== 'undefined') {
    module.exports = { NanoPikaLLM };
} else {
    globalThis.NanoPikaLLM = NanoPikaLLM;
}
