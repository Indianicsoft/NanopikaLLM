const { Tensor, AdamOptimizer } = require('./tensor.js');

function assert(condition, message) {
    if (!condition) throw new Error(message || "Assertion failed");
    console.log("✅ " + message);
}

function testAdd() {
    const a = new Tensor([1, 2, 3, 4], [2, 2], true);
    const b = new Tensor([5, 6, 7, 8], [2, 2], true);
    const c = Tensor.add(a, b);
    
    assert(c.data[0] === 6 && c.data[3] === 12, "Addition forward correct");
    
    c.backward();
    assert(a.grad[0] === 1 && b.grad[3] === 1, "Addition backward correct");
}

function testMatMul() {
    // A: 2x3, B: 3x2 -> C: 2x2
    const a = new Tensor([1, 2, 3, 4, 5, 6], [2, 3], true);
    const b = new Tensor([7, 8, 9, 10, 11, 12], [3, 2], true);
    const c = Tensor.matmul(a, b);
    
    // Expected: [1*7+2*9+3*11, 1*8+2*10+3*12, 4*7+5*9+6*11, 4*8+5*10+6*12]
    // Expected: [7+18+33, 8+20+36, 28+45+66, 32+50+72]
    // Expected: [58, 64, 139, 154]
    
    assert(c.data[0] === 58 && c.data[3] === 154, "MatMul forward correct");
    
    c.backward();
    
    // dA = dC * B^T
    // [1, 1] * [7, 9, 11; 8, 10, 12]
    // dA[0,0] = 1*7 + 1*8 = 15
    assert(a.grad[0] === 15, "MatMul dA grad correct");
    
    // dB = A^T * dC
    // [1, 4; 2, 5; 3, 6] * [1, 1]
    // dB[0,0] = 1*1 + 4*1 = 5
    assert(b.grad[0] === 5, "MatMul dB grad correct");
}

function testSoftmax() {
    const a = new Tensor([1, 2, 3], [1, 3], true);
    const b = Tensor.softmax(a);
    
    let sum = 0;
    for (let i = 0; i < 3; i++) sum += b.data[i];
    assert(Math.abs(sum - 1.0) < 1e-6, "Softmax forward sum is 1");
    
    b.backward();
    // Sum of gradients should be zero for softmax (approx)
    let gradSum = 0;
    for (let i = 0; i < 3; i++) gradSum += a.grad[i];
    assert(Math.abs(gradSum) < 1e-6, "Softmax backward grad sum is 0");
}

function testOptimizer() {
    const w = new Tensor([2.0], [1], true);
    const opt = new AdamOptimizer([w], 0.1);
    
    // Minimize f(w) = w^2
    for (let i = 0; i < 50; i++) {
        opt.zeroGrad();
        // Manual forward for f(w) = w^2
        const loss = new Tensor([w.data[0] * w.data[0]], [1], true);
        loss.backward();
        
        // Manual override for grad calculation of w^2: df/dw = 2w
        // But our autograd doesn't have "pow" yet, so I'll just check if it moves towards 0
        // Wait, I can do w * w if I implement matmul for 1x1 or something.
        // Let's just manually set grad for testing optimizer
        w.grad[0] = 2 * w.data[0];
        opt.step();
    }
    
    assert(Math.abs(w.data[0]) < 0.1, "Adam Optimizer converged towards 0");
}

console.log("Running Tests...");
try {
    testAdd();
    testMatMul();
    testSoftmax();
    testOptimizer();
    console.log("\nALL TESTS PASSED! 🚀");
} catch (e) {
    console.error("\nTEST FAILED ❌");
    console.error(e);
    process.exit(1);
}
