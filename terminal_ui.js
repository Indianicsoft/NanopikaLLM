/**
 * terminal_ui.js - NanoPika UI Controller
 * Manages the "AI Forge" dashboard and terminal output.
 */

const UI = {
    elements: {
        epoch: document.getElementById('train-epoch'),
        step: document.getElementById('train-step'),
        lr: document.getElementById('train-lr'),
        loss: document.getElementById('train-loss'),
        terminal: document.getElementById('terminal-output')
    },
    lastLoss: Infinity
};

/**
 * Updates the dashboard metrics with real-time training data.
 * 
 * @param {string|number} epoch - Current epoch (e.g., "1 / 100")
 * @param {number} step - Current step index
 * @param {number} lr - Current learning rate
 * @param {number} loss - Current loss value
 */
function updateMetrics(epoch, step, lr, loss) {
    if (UI.elements.epoch) UI.elements.epoch.innerText = epoch;
    if (UI.elements.step) UI.elements.step.innerText = step;
    if (UI.elements.lr) UI.elements.lr.innerText = lr.toFixed(6);
    
    if (UI.elements.loss) {
        UI.elements.loss.innerText = loss.toFixed(4);
        
        // Glow Logic: Green for improvement, Red for spikes
        if (loss < UI.lastLoss) {
            UI.elements.loss.style.color = '#39ff14'; // Neon Green
            UI.elements.loss.style.textShadow = '0 0 20px rgba(57, 255, 20, 0.4)';
        } else if (loss > UI.lastLoss) {
            UI.elements.loss.style.color = '#ff3131'; // Neon Red
            UI.elements.loss.style.textShadow = '0 0 20px rgba(255, 49, 49, 0.4)';
        }
        UI.lastLoss = loss;
    }
}

/**
 * Appends a message to the system terminal.
 * 
 * @param {string} message - Content to log
 * @param {string} type - 'info', 'success', 'error', or 'system'
 */
function logToTerminal(message, type = 'info') {
    if (!UI.elements.terminal) return;

    const p = document.createElement('p');
    p.className = `log-${type}`;
    
    const timestamp = new Date().toLocaleTimeString([], { hour12: false });
    p.innerText = `[${timestamp}] ${message}`;
    
    UI.elements.terminal.appendChild(p);
    
    // Auto-scroll to bottom
    UI.elements.terminal.scrollTop = UI.elements.terminal.scrollHeight;
}

// Global Exports
window.updateMetrics = updateMetrics;
window.logToTerminal = logToTerminal;

// Hook into console.log to mirror to terminal (optional but helpful)
const originalConsoleLog = console.log;
console.log = function(...args) {
    const msg = args.map(arg => typeof arg === 'object' ? JSON.stringify(arg) : arg).join(' ');
    logToTerminal(msg, 'info');
    originalConsoleLog.apply(console, args);
};
