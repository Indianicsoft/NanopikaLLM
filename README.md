# NanopikaLLM
A sovereign, 15M parameter Large Language Model inference engine built entirely in vanilla JavaScript. Zero heavy dependencies, custom memory management, and engineered for pure edge-deployment in the browser.


NanoPika // Core: 15M Edge-Deployed JS LLM
NanoPika is a completely independent, from-scratch Large Language Model inference pipeline built in vanilla JavaScript. It runs a custom 15-million parameter architecture natively in the browser without relying on heavy Python backends, PyTorch, or TensorFlow.

This repository strips away the "magic" of modern AI frameworks to expose the raw mathematical reality of autoregressive generation, matrix slicing, and state management.
 
🧠 Core Architecture
This is not a wrapper. The inference pipeline is built on a strict, minimalist 3-file architecture (index.html, tokenizer.js, app.js), featuring:

Bare-Metal Tensor Slicing: A custom "True Dimensional Slicer" that accurately navigates 16,000-parameter logit blocks using pure JS Float32Arrays, bypassing the need for complex tensor libraries.

Universal Tokenizer: A robust, zero-dependency UniversalTokenizer capable of dynamically hydrating two-way maps from raw .json dictionaries, impervious to JavaScript object iteration bugs.

Full-RAM State Management: Completely bypasses native, often unstable CPU cache layers in favor of a manual, RAM-driven sequence array that forces perfect contextual recall during generation.

Greedy Decoding & Strict Boundaries: Built with impenetrable failsafes, including mathematically constrained argmax loops and strict multi-token stop conditions to prevent hallucination and matrix collapse.

🚀 Why This Exists
Modern AI development relies heavily on high-level abstractions. NanoPika was built to understand the deepest trenches of machine learning engineering.

This project is completely independent development. It is a testament to the fact that you can build, train, and execute a fully functioning, sovereign neural construct using nothing but fundamental mathematics and the JavaScript execution thread. If you want to understand exactly how a neural network predicts the next word—and the exact engineering hurdles required to prevent it from predicting NaN—this codebase is your blueprint.

🛠️ Getting Started
(Add your instructions here on how to host it locally, how to select the model.bin and vocab.json files in the UI, and the exact commands to test it.)
