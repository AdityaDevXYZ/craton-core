document.addEventListener('DOMContentLoaded', () => {
    const SVG_NS = 'http://www.w3.org/2000/svg';
    const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
    const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));
    const streamBadge = document.getElementById('stream-state');
    const chatHistory = document.getElementById('chat-history');
    const userInput = document.getElementById('user-input');

    function el(tag, className, text) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined && text !== null) node.textContent = String(text);
        return node;
    }

    function svgEl(tag, attrs = {}, text = null) {
        const node = document.createElementNS(SVG_NS, tag);
        for (const [k, v] of Object.entries(attrs)) {
            node.setAttribute(k, String(v));
        }
        if (text !== null) node.textContent = String(text);
        return node;
    }

    function activateTab(selectedTab, focusTab = false) {
        tabs.forEach((t) => {
            const active = t === selectedTab;
            t.setAttribute('aria-selected', String(active));
            t.tabIndex = active ? 0 : -1;
            const target = document.getElementById(t.dataset.panel);
            if (target) {
                target.hidden = !active;
                if (active) target.tabIndex = 0;
                else target.removeAttribute('tabindex');
            }
        });
        if (focusTab) selectedTab.focus();
        selectedTab.scrollIntoView({ block: 'nearest', inline: 'nearest' });
        if (selectedTab.dataset.panel === 'panel-charts') loadBenchmarks();
        if (selectedTab.dataset.panel === 'panel-memory') searchMemory();
        if (selectedTab.dataset.panel === 'panel-proof') refreshStatus();
    }

    tabs.forEach((tab, idx) => {
        tab.tabIndex = idx === 0 ? 0 : -1;
        tab.addEventListener('click', () => activateTab(tab));
        tab.addEventListener('keydown', (e) => {
            let nextIdx = idx;
            if (e.key === 'ArrowRight') nextIdx = (idx + 1) % tabs.length;
            else if (e.key === 'ArrowLeft') nextIdx = (idx - 1 + tabs.length) % tabs.length;
            else if (e.key === 'Home') nextIdx = 0;
            else if (e.key === 'End') nextIdx = tabs.length - 1;
            else return;
            e.preventDefault();
            activateTab(tabs[nextIdx], true);
        });
    });

    function appendMessage(role, content, type = 'chat') {
        const row = el('div', `message ${role}`);
        row.appendChild(el('div', 'avatar', role === 'user' ? 'U' : 'C'));
        const body = el('div', 'content', content);
        if (type === 'terminal') body.classList.add('terminal-output');
        if (type === 'terminal_error') body.classList.add('terminal-error');
        row.appendChild(body);
        chatHistory.appendChild(row);
        chatHistory.scrollTop = chatHistory.scrollHeight;
        return body;
    }

    function renderBarChart(container, items, unit = '%', maxOverride = null) {
        container.replaceChildren();
        if (!items || !items.length) {
            container.appendChild(el('p', 'card-note', 'No data recorded yet.'));
            return;
        }
        const width = 520;
        const barH = 22;
        const gap = 14;
        const labelW = 190;
        const rightPad = 64;
        const height = items.length * (barH + gap) + 24;
        const maxVal = maxOverride !== null ? maxOverride : Math.max(...items.map(i => i.value), 1e-6);

        const svg = svgEl('svg', { viewBox: `0 0 ${width} ${height}`, role: 'img', 'aria-label': 'Benchmark comparison bar chart' });
        items.forEach((item, idx) => {
            const y = 10 + idx * (barH + gap);
            const barW = Math.max(2, ((width - labelW - rightPad) * Math.max(0, item.value)) / maxVal);
            svg.appendChild(svgEl('text', {
                x: 0, y: y + 15, fill: '#cbd5e1', 'font-size': 11, 'font-family': 'ui-monospace, monospace'
            }, item.label.slice(0, 26)));
            svg.appendChild(svgEl('rect', {
                x: labelW, y, width: width - labelW - rightPad, height: barH, rx: 4, fill: 'rgba(255,255,255,0.06)'
            }));
            svg.appendChild(svgEl('rect', {
                x: labelW, y, width: barW, height: barH, rx: 4, fill: item.color || '#22d3ee'
            }));
            svg.appendChild(svgEl('text', {
                x: width - rightPad + 8, y: y + 15, fill: '#e2e8f0', 'font-size': 11, 'font-family': 'ui-monospace, monospace'
            }, `${item.display !== undefined ? item.display : item.value.toFixed(1)}${unit}`));
        });
        container.appendChild(svg);
    }

    async function refreshStatus() {
        try {
            const res = await fetch('/api/status');
            const data = await res.json();
            document.getElementById('metric-status').textContent = 'ONLINE';
            document.getElementById('metric-params').textContent = Number(data.parameters || 0).toLocaleString();
            document.getElementById('metric-memory').textContent = `${data.episodes || 0} / ${(data.lemmas || []).length}`;
            document.getElementById('metric-acc').textContent = `${((data.incumbent?.accuracy || 0) * 100).toFixed(1)}%`;
            document.getElementById('metric-laws').textContent = String(data.laws_proven || 0);
            document.getElementById('metric-backend').textContent = data.bridge_backend || 'unknown';

            const persistBadge = document.getElementById('badge-persist');
            const pOn = Boolean(data.persistence?.auto_persist);
            persistBadge.textContent = pOn ? 'DB: ON' : 'DB: STANDBY';
            persistBadge.className = `badge ${pOn ? 'badge-ok' : 'badge-warn'}`;

            const authBadge = document.getElementById('badge-auth');
            const aOn = Boolean(data.security?.admin_auth_configured);
            authBadge.textContent = aOn ? 'AUTH: BEARER' : 'AUTH: LOOPBACK';
            authBadge.className = `badge ${aOn ? 'badge-ok' : 'badge-warn'}`;

            const ponderVal = Number(data.incumbent?.ponder_cost || 2.45);
            renderBarChart(document.getElementById('ponder-chart'), [
                { label: 'Incumbent Ponder Steps', value: ponderVal, display: ponderVal.toFixed(2), color: '#22d3ee' },
                { label: 'Truncated Geom Prior', value: 2.5, display: '2.50', color: '#a78bfa' },
                { label: 'Heldout CE Loss', value: Number(data.incumbent?.ce_loss || 0), display: Number(data.incumbent?.ce_loss || 0).toFixed(3), color: '#fbbf24' },
                { label: 'Step Reward', value: Number(data.incumbent?.step_reward || 0) * 5, display: Number(data.incumbent?.step_reward || 0).toFixed(2), color: '#34d399' },
            ], '', 6.0);
        } catch (_err) {
            const st = document.getElementById('metric-status');
            st.textContent = 'DEGRADED';
            st.className = 'metric-val status-err';
        }
    }

    async function streamChat(message) {
        appendMessage('user', message);
        const targetBody = appendMessage('system', '', 'chat');
        streamBadge.textContent = 'STREAMING';
        let collected = '';
        let finalType = 'chat';
        try {
            const resp = await fetch('/api/chat/stream', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ message }),
            });
            if (!resp.ok || !resp.body) {
                const errJson = await resp.json().catch(() => ({}));
                targetBody.textContent = errJson.error || `HTTP ${resp.status}`;
                targetBody.classList.add('terminal-error');
                streamBadge.textContent = 'ERROR';
                return;
            }
            const reader = resp.body.getReader();
            const decoder = new TextDecoder();
            let buffer = '';
            while (true) {
                const { value, done } = await reader.read();
                if (done) break;
                buffer += decoder.decode(value, { stream: true });
                const parts = buffer.split('\n\n');
                buffer = parts.pop() || '';
                for (const block of parts) {
                    const evMatch = block.match(/^event:\s*(.+)$/m);
                    const dataMatch = block.match(/^data:\s*(.+)$/m);
                    if (!evMatch || !dataMatch) continue;
                    const ev = evMatch[1].trim();
                    const payload = JSON.parse(dataMatch[1]);
                    if (ev === 'stage') {
                        streamBadge.textContent = `${payload.stage.toUpperCase()}${payload.domain ? ': ' + payload.domain : ''}`;
                    } else if (ev === 'delta') {
                        collected += payload.chunk;
                        targetBody.textContent = collected;
                        chatHistory.scrollTop = chatHistory.scrollHeight;
                    } else if (ev === 'done') {
                        finalType = payload.type || 'chat';
                    }
                }
            }
            if (finalType === 'terminal') targetBody.classList.add('terminal-output');
            if (finalType === 'terminal_error') targetBody.classList.add('terminal-error');
            streamBadge.textContent = 'IDLE';
            refreshStatus();
        } catch (_err) {
            targetBody.textContent = 'Stream interrupted — backend unavailable.';
            targetBody.classList.add('terminal-error');
            streamBadge.textContent = 'OFFLINE';
        }
    }

    document.getElementById('chat-form').addEventListener('submit', (e) => {
        e.preventDefault();
        const text = userInput.value.trim();
        if (!text) return;
        userInput.value = '';
        streamChat(text);
    });

    document.querySelectorAll('.chip[data-cmd]').forEach((chip) => {
        chip.addEventListener('click', () => {
            activateTab(document.getElementById('tab-btn-lab'));
            streamChat(chip.dataset.cmd);
        });
    });

    document.getElementById('proof-form').addEventListener('submit', async (e) => {
        e.preventDefault();
        const p = document.getElementById('proof-prompt').value.trim();
        const s = document.getElementById('proof-steps').value.trim();
        const t = document.getElementById('proof-target').value.trim();
        const msg = `/steps ${p} || ${s} == ${t}`;
        const box = document.getElementById('proof-tree-output');
        box.replaceChildren(el('p', 'card-note', 'Verifying derivation...'));
        try {
            const resp = await fetch('/api/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ message: msg }),
            });
            const data = await resp.json();
            box.replaceChildren();
            const traceMatch = String(data.response || '').match(/Step Trace:\s*(.+)/);
            if (traceMatch) {
                traceMatch[1].split(',').map(x => x.trim()).forEach((status, i) => {
                    const node = el('div', `proof-node ${status === 'PASS' ? 'pass' : 'fail'}`);
                    node.appendChild(el('span', '', `Node ${i + 1}`));
                    node.appendChild(el('strong', '', status));
                    box.appendChild(node);
                });
            }
            box.appendChild(el('pre', 'mono-out', data.response || 'No output.'));
            refreshStatus();
        } catch (_err) {
            box.replaceChildren(el('p', 'status-err', 'Failed to reach verifier API.'));
        }
    });

    async function searchMemory() {
        const q = document.getElementById('memory-query').value.trim();
        const resBox = document.getElementById('memory-results');
        const lemBox = document.getElementById('lemma-table');
        try {
            const resp = await fetch('/api/v1/public/memory/search', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ query: q, top_k: 8 }),
            });
            const data = await resp.json();
            resBox.replaceChildren();
            if (!data.hits || !data.hits.length) {
                resBox.appendChild(el('p', 'card-note', `No VSA episodes matched (total stored: ${data.total_episodes || 0}). Run /bridge or /conjecture to populate verified memory.`));
            } else {
                const tbl = el('table');
                const thead = el('thead');
                const hr = el('tr');
                ['Problem', 'Verified Solution', 'Similarity'].forEach(h => hr.appendChild(el('th', '', h)));
                thead.appendChild(hr);
                tbl.appendChild(thead);
                const tbody = el('tbody');
                data.hits.forEach((h) => {
                    const tr = el('tr');
                    tr.appendChild(el('td', '', String(h.problem || '').slice(0, 70)));
                    tr.appendChild(el('td', '', String(h.solution || '').slice(0, 70)));
                    tr.appendChild(el('td', '', Number(h.similarity || 0).toFixed(3)));
                    tbody.appendChild(tr);
                });
                tbl.appendChild(tbody);
                resBox.appendChild(tbl);
            }

            lemBox.replaceChildren();
            if (!data.lemmas || !data.lemmas.length) {
                lemBox.appendChild(el('p', 'card-note', 'No MDL lemmas distilled yet. Run /evolve (admin) to trigger Wake-Sleep compression.'));
            } else {
                const tbl = el('table');
                const thead = el('thead');
                const hr = el('tr');
                ['Macro', 'Name', 'Pattern', 'Count', 'MDL Saved (bits)'].forEach(h => hr.appendChild(el('th', '', h)));
                thead.appendChild(hr);
                tbl.appendChild(thead);
                const tbody = el('tbody');
                data.lemmas.forEach((l) => {
                    const tr = el('tr');
                    [l.macro_token || '-', l.name, l.pattern, l.occurrences, l.savings_bits].forEach(v => tr.appendChild(el('td', '', v)));
                    tbody.appendChild(tr);
                });
                tbl.appendChild(tbody);
                lemBox.appendChild(tbl);
            }
        } catch (_err) {
            resBox.replaceChildren(el('p', 'status-err', 'Memory search unavailable.'));
        }
    }

    document.getElementById('memory-form').addEventListener('submit', (e) => {
        e.preventDefault();
        searchMemory();
    });

    document.getElementById('game-form').addEventListener('submit', async (e) => {
        e.preventDefault();
        const c1 = document.getElementById('coef-c1').value || '0';
        const c2 = document.getElementById('coef-c2').value || '1';
        const c3 = document.getElementById('coef-c3').value || '1';
        const c4 = document.getElementById('coef-c4').value || '0';
        const out = document.getElementById('game-output');
        out.textContent = 'Running finite counterexample search & SymPy proofs...';
        try {
            const resp = await fetch('/api/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ message: `/conjecture ${c1} ${c2} ${c3} ${c4}` }),
            });
            const data = await resp.json();
            out.textContent = data.response || 'No response.';
            refreshStatus();
        } catch (_err) {
            out.textContent = 'Error contacting ConjectureEngine.';
        }
    });

    async function loadBenchmarks() {
        try {
            const resp = await fetch('/api/v1/public/benchmarks');
            const data = await resp.json();

            const stSum = data.shootout?.state_tracking_shootout?.summary || [];
            renderBarChart(
                document.getElementById('chart-state-tracking'),
                stSum.map(r => ({
                    label: r.model,
                    value: (r.ood_acc?.mean || 0) * 100,
                    color: r.model.includes('CratonV2 Full') ? '#34d399' : '#22d3ee',
                })),
                '%',
                45
            );

            const p2Sum = data.shootout?.phase2_closed_loop?.summary || [];
            renderBarChart(
                document.getElementById('chart-phase2'),
                p2Sum.map(r => ({
                    label: r.arm,
                    value: (r.tier5_acc?.mean || 0) * 100,
                    color: r.arm.includes('Sleep ON') ? '#34d399' : '#a78bfa',
                })),
                '%',
                45
            );

            const kSuites = data.kaggle_eval_card?.suites || {};
            const kItems = [];
            Object.entries(kSuites).forEach(([k, v]) => {
                kItems.push({ label: `${k} (base CE)`, value: v.baseline_ce_loss || 0, display: Number(v.baseline_ce_loss || 0).toFixed(2), color: '#f87171' });
                kItems.push({ label: `${k} (T4 CE)`, value: v.final_ce_loss || 0, display: Number(v.final_ce_loss || 0).toFixed(2), color: '#34d399' });
            });
            renderBarChart(document.getElementById('chart-kaggle-ce'), kItems, '', 10);

            const tr = data.cross_world_transfer?.summary;
            if (tr) {
                renderBarChart(document.getElementById('chart-transfer'), [
                    { label: 'Naive Fine-Tune Retention', value: tr.naive_finetune?.math_retention_pct?.mean || 0, color: '#f87171' },
                    { label: 'EWC+VSA Retention (Craton)', value: tr.ewc_vsa_replay?.math_retention_pct?.mean || 0, color: '#34d399' },
                ], '%', 110);
            }

            document.getElementById('benchmarks-raw').textContent = JSON.stringify({
                kaggle_summary: data.kaggle_eval_card?.summary || null,
                bridge_eval: data.bridge_eval || null,
                transfer_summary: tr || null,
            }, null, 2);
        } catch (_err) {
            document.getElementById('benchmarks-raw').textContent = 'Failed to load benchmark artifacts.';
        }
    }

    refreshStatus();
});
