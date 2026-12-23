document.addEventListener('DOMContentLoaded', () => {
    const input = document.getElementById('user-input');
    const sendBtn = document.getElementById('send-btn');
    const chatHistory = document.getElementById('chat-history');
    const navLinks = document.querySelectorAll('.nav-links a[data-tab]');
    const tabPanels = document.querySelectorAll('.tab-panel');

    function appendMessage(role, content, type = 'chat') {
        const msgDiv = document.createElement('div');
        msgDiv.className = `message ${role}`;

        const avatarDiv = document.createElement('div');
        avatarDiv.className = 'avatar';
        avatarDiv.textContent = role === 'user' ? 'U' : 'C';

        const contentDiv = document.createElement('div');
        contentDiv.className = 'content';
        if (type === 'terminal') contentDiv.classList.add('terminal-output');
        if (type === 'terminal_error') contentDiv.classList.add('terminal-error');
        contentDiv.style.whiteSpace = 'pre-wrap';
        contentDiv.textContent = content;

        msgDiv.appendChild(avatarDiv);
        msgDiv.appendChild(contentDiv);
        chatHistory.appendChild(msgDiv);
        chatHistory.scrollTop = chatHistory.scrollHeight;
    }

    async function refreshStatus() {
        try {
            const res = await fetch('/api/status');
            const data = await res.json();
            document.getElementById('metric-params').textContent = data.parameters.toLocaleString();
            document.getElementById('metric-memory').textContent = `${data.episodes} / ${data.lemmas.length}`;
            document.getElementById('metric-acc').textContent = `${(data.incumbent.accuracy * 100).toFixed(1)}%`;

            const archView = document.getElementById('architecture-view');
            const theoremList = data.proven_theorems && data.proven_theorems.length
                ? data.proven_theorems.map(t => `  ${t.operator} :: ${t.law} (${t.certificate})`).join('\n')
                : '  None yet — run /conjecture or /evolve to discover and prove algebraic laws.';
            archView.textContent = [
                `Engine: ${data.engine} (Context=${data.context_len})`,
                `Active Mathematical Pillars:\n  - ${data.pillars.join('\n  - ')}`,
                `\nDiscovered MDL Macros & Lemmas (${data.lemmas.length}):`,
                data.lemmas.length
                    ? data.lemmas.map(l => `  ${l.macro_token || ''} ${l.name}: ${l.pattern} (x${l.occurrences}, saved ${l.savings_bits} bits)`).join('\n')
                    : '  None yet — run /evolve to trigger Wake-Sleep MDL compression.',
                `\nProven Algebraic Theorems (${data.laws_proven || 0}):\n${theoremList}`,
                `\nCurriculum Summary:\n${JSON.stringify(data.curriculum, null, 2)}`,
            ].join('\n\n');

            const logsView = document.getElementById('logs-view');
            logsView.textContent = data.shootout
                ? JSON.stringify(data.shootout, null, 2)
                : 'No latest_shootout.json found yet. Run: python -m craton_v2.experiments.math_shootout';
        } catch (err) {
            document.getElementById('metric-status').textContent = 'DEGRADED';
        }
    }

    navLinks.forEach(link => {
        link.addEventListener('click', (e) => {
            e.preventDefault();
            const target = link.dataset.tab;
            navLinks.forEach(l => l.classList.remove('active'));
            link.classList.add('active');
            tabPanels.forEach(p => {
                p.classList.toggle('active', p.id === `tab-${target}`);
            });
            refreshStatus();
        });
    });

    async function sendMessage() {
        const text = input.value.trim();
        if (!text) return;

        appendMessage('user', text);
        input.value = '';

        try {
            const response = await fetch('/api/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ message: text }),
            });
            const data = await response.json();
            appendMessage('system', data.response, data.type);
            refreshStatus();
        } catch (error) {
            appendMessage('system', 'Error: Bridge to Craton v2 backend interrupted.', 'terminal_error');
        }
    }

    sendBtn.addEventListener('click', sendMessage);
    input.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') sendMessage();
    });

    refreshStatus();
});
