/**
 * NanoPika AI - Core Application Logic
 * Rebuilt for standard autoregressive inference and premium UI.
 */

class ChatEngine {
    constructor() {
        this.model = new NanoPikaLLM({
            vocabSize: 16000,
            d_model: 256,
            n_layers: 6,
            n_heads: 8,
            max_seq_len: 512
        });
        
        this.tokenizer = tokenizer; // From tokenizer.js
        this.isGenerating = false;
        
        this.ui = {
            chat: document.getElementById('chat-container'),
            prompt: document.getElementById('prompt'),
            send: document.getElementById('send'),
            status: document.querySelector('#status span'),
            bootBtn: document.getElementById('boot-btn'),
            bootStatus: document.getElementById('boot-status'),
            overlay: document.getElementById('init-overlay'),
            binInput: document.getElementById('upload-bin'),
            jsonInput: document.getElementById('upload-json')
        };

        this.initEventListeners();
    }

    initEventListeners() {
        this.ui.bootBtn.addEventListener('click', () => this.ui.binInput.click());
        
        this.ui.binInput.addEventListener('change', async (e) => {
            const file = e.target.files[0];
            if (!file) return;
            try {
                this.ui.bootStatus.innerText = "HYDRATING NEURAL GRID...";
                await this.loadWeights(file);
                this.ui.bootStatus.innerText = "WEIGHTS SECURED. LOADING VOCAB...";
                this.ui.jsonInput.click();
            } catch (err) {
                this.ui.bootStatus.innerText = "FATAL ERROR: GRID COLLAPSE";
                console.error(err);
            }
        });

        this.ui.jsonInput.addEventListener('change', async (e) => {
            const file = e.target.files[0];
            if (!file) return;
            try {
                const size = await this.tokenizer.hydrate(file);
                if (size > 0) {
                    this.completeBoot();
                }
            } catch (err) {
                this.ui.bootStatus.innerText = "FATAL ERROR: VOCAB CORRUPTION";
                console.error(err);
            }
        });

        this.ui.send.addEventListener('click', () => this.handleSendMessage());
        this.ui.prompt.addEventListener('keypress', (e) => {
            if (e.key === 'Enter' && !this.isGenerating) this.handleSendMessage();
        });
    }

    async loadWeights(file) {
        const buffer = await file.arrayBuffer();
        const weights = new Float32Array(buffer);
        const params = this.model.getParameters();
        
        let expected = 0;
        for (const p of params) expected += p.data.length;

        if (weights.length !== expected) {
            throw new Error(`Arch Mismatch: Expected ${expected}, got ${weights.length}`);
        }

        let offset = 0;
        for (const p of params) {
            p.data.set(weights.subarray(offset, offset + p.data.length));
            offset += p.data.length;
        }
        console.log(`[ChatEngine]: ${offset} parameters active.`);
    }

    completeBoot() {
        this.ui.overlay.style.opacity = '0';
        setTimeout(() => {
            this.ui.overlay.classList.add('hidden');
            this.ui.status.innerText = "Online";
            this.ui.status.parentElement.style.color = "#a78bfa";
            this.ui.prompt.disabled = false;
            this.ui.send.disabled = false;
            this.appendMessage('bot', 'System online. Neural grid initialized. How can I assist you today?');
        }, 500);
    }

    appendMessage(sender, text) {
        const msgDiv = document.createElement('div');
        msgDiv.className = `message ${sender}`;
        
        if (sender === 'bot') {
            msgDiv.innerHTML = `<div class="content">${text}</div>`;
        } else {
            msgDiv.innerText = text;
        }
        
        this.ui.chat.appendChild(msgDiv);
        this.ui.chat.scrollTop = this.ui.chat.scrollHeight;
        return msgDiv;
    }

    async handleSendMessage() {
        const text = this.ui.prompt.value.trim();
        if (!text || this.isGenerating) return;

        this.ui.prompt.value = '';
        this.isGenerating = true;
        this.ui.send.disabled = true;

        this.appendMessage('user', text);
        
        const botMsg = this.appendMessage('bot', '');
        const contentDiv = botMsg.querySelector('.content');
        const loader = document.createElement('div');
        loader.className = 'loader';
        loader.innerHTML = '<span></span><span></span><span></span>';
        contentDiv.appendChild(loader);

        try {
            await this.generateResponse(text, contentDiv);
        } catch (err) {
            contentDiv.innerText = `[Error]: ${err.message}`;
            console.error(err);
        } finally {
            this.isGenerating = false;
            this.ui.send.disabled = false;
            this.ui.prompt.focus();
        }
    }

    async generateResponse(userInput, outputElement) {
        const formattedPrompt = `<|user|> ${userInput}\n<|bot|> `;
        let tokens = this.tokenizer.encode(formattedPrompt);
        let responseTokens = [];
        const maxNewTokens = 128;
        const vocabSize = 16000;

        // Clear loader
        outputElement.innerHTML = '';

        for (let i = 0; i < maxNewTokens; i++) {
            // Standard Autoregressive: Reset and re-run full sequence
            this.model.reset();
            
            // Forward pass
            const logitsTensor = this.model.forward(tokens);
            const logits = logitsTensor.data;
            
            // Get last token's logits
            const lastLogitOffset = logits.length - vocabSize;
            
            // Greedy Sampling (Basic Mechanism)
            let maxVal = -Infinity;
            let nextTokenId = 0;
            for (let j = 0; j < this.tokenizer.size; j++) {
                const val = logits[lastLogitOffset + j];
                if (val > maxVal) {
                    maxVal = val;
                    nextTokenId = j;
                }
            }

            if (maxVal === -Infinity) throw new Error("Neural Collapse (NaN)");

            // Decode and Update UI
            const nextWord = this.tokenizer.decode([nextTokenId]);
            
            // Stop conditions
            if (nextWord === '<|user|>' || nextWord === '\n' || nextWord === '<|end|>') break;

            responseTokens.push(nextTokenId);
            tokens.push(nextTokenId);
            
            // Streaming update
            outputElement.innerText += nextWord;
            this.ui.chat.scrollTop = this.ui.chat.scrollHeight;

            // Yield to main thread for UI responsiveness
            if (i % 2 === 0) await new Promise(r => setTimeout(r, 1));
        }

        if (outputElement.innerText.trim() === '') {
            outputElement.innerText = "I'm sorry, I couldn't generate a response.";
        }
    }
}

// Global initialization
window.addEventListener('DOMContentLoaded', () => {
    window.engine = new ChatEngine();
});
