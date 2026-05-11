class NanoPikaTokenizer {
    constructor() {
        this.strToId = new Map();
        this.idToStr = new Map();
        this.size = 0;
        this.sortedVocab = [];
    }

    async hydrate(file) {
        try {
            const text = await file.text();
            let data = JSON.parse(text);
            let count = 0;

            this.strToId.clear();
            this.idToStr.clear();

            // Support both direct formats and {idToToken, tokenToId} wrappers
            const vocabSource = data.idToToken || data.tokenToId || data.vocab || data;

            if (Array.isArray(vocabSource)) {
                vocabSource.forEach((str, id) => {
                    this._add(str, id);
                    count++;
                });
            } else {
                for (const [key, val] of Object.entries(vocabSource)) {
                    const isKeyStr = isNaN(parseInt(key));
                    const str = isKeyStr ? key : val;
                    const id = isKeyStr ? parseInt(val) : parseInt(key);
                    this._add(str, id);
                    count++;
                }
            }

            this.size = count;
            this.sortedVocab = Array.from(this.strToId.keys()).sort((a, b) => b.length - a.length);
            
            console.log(`[Tokenizer]: Neural mapping complete. ${this.size} tokens loaded into memory.`);
            return this.size;
        } catch (e) {
            console.error("[Tokenizer]: Hydration sequence failed.", e);
            return 0;
        }
    }

    _add(str, id) {
        if (str === undefined || str === null) return;
        this.strToId.set(str, id);
        this.idToStr.set(id, str);
    }

    encode(text) {
        if (!text) return [];
        let tokens = [];
        let remaining = text;
        
        while (remaining.length > 0) {
            let matched = false;
            for (const str of this.sortedVocab) {
                if (remaining.startsWith(str)) {
                    tokens.push(this.strToId.get(str));
                    remaining = remaining.slice(str.length);
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                // Fallback: Skip character or use UNK (ID 0)
                remaining = remaining.slice(1);
            }
        }
        return tokens;
    }

    decode(ids) {
        return ids.map(id => this.idToStr.get(id) || "").join("");
    }

    // Compatibility aliases
    loadVocab(json) { return this.hydrate({ text: () => Promise.resolve(json) }); }
}

// Global instantiation for the NanoPika system
const tokenizer = new NanoPikaTokenizer();
globalThis.tokenizer = tokenizer;
globalThis.UniversalTokenizer = NanoPikaTokenizer;
globalThis.BPETokenizer = NanoPikaTokenizer; // Alias for training compatibility
