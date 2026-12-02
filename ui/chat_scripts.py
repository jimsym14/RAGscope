
GLOBAL_NAV_ARROWS_HTML = """
<script>
    const parentDoc = window.parent.document;
    if (!parentDoc.getElementById('nav-arrows')) {
        const container = parentDoc.createElement('div');
        container.id = 'nav-arrows';
        container.innerHTML = `
            <style>
            .nav-arrows-container {
                position: fixed;
                right: 32px;
                top: 50%;
                transform: translateY(-50%);
                display: flex;
                flex-direction: column;
                gap: 12px;
                z-index: 9999;
            }
            .nav-arrow-btn {
                background: rgba(10, 10, 10, 0.6);
                border: 1px solid rgba(143, 138, 130, 0.3);
                color: #8f8a82;
                width: 44px;
                height: 44px;
                border-radius: 50%;
                display: flex;
                align-items: center;
                justify-content: center;
                cursor: pointer;
                transition: all 0.2s cubic-bezier(0.175, 0.885, 0.32, 1.275);
                backdrop-filter: blur(8px);
                -webkit-backdrop-filter: blur(8px);
            }
            .nav-arrow-btn:hover {
                transform: scale(1.15);
                background: rgba(30, 30, 30, 0.9);
                color: #eab308;
                border-color: #eab308;
            }
            .copy-btn {
                cursor: pointer;
                transition: transform 0.1s ease;
                display: flex;
                align-items: center;
            }
            .copy-btn:hover {
                color: #fff;
                transform: scale(1.15);
            }
            .user-request-anchor {
                scroll-margin-top: 68px;
                display: block;
                height: 1px;
            }
            </style>
            <div class="nav-arrows-container">
                <div class="nav-arrow-btn" id="nav-up" title="Previous Request">
                    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M18 15l-6-6-6 6"/></svg>
                </div>
                <div class="nav-arrow-btn" id="nav-down" title="Next Request">
                    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M6 9l6 6 6-6"/></svg>
                </div>
            </div>
        `;
        parentDoc.body.appendChild(container);

        let currentScrollIndex = -1;

        function updateArrowsVisibility() {
            const reqs = Array.from(parentDoc.querySelectorAll('.user-request-anchor'));
            const upBtn = parentDoc.getElementById('nav-up');
            const downBtn = parentDoc.getElementById('nav-down');
            const container = parentDoc.querySelector('.nav-arrows-container');
            const navWrapper = parentDoc.getElementById('nav-arrows');

            if (!container) return;

            if (reqs.length <= 1) {
                container.style.display = 'none';
                if (navWrapper) navWrapper.style.display = 'none';
                return;
            }
            container.style.display = 'flex';
            if (navWrapper) navWrapper.style.display = 'block';

            if (currentScrollIndex <= 0) {
                upBtn.style.opacity = '0.3';
                upBtn.style.pointerEvents = 'none';
            } else {
                upBtn.style.opacity = '1';
                upBtn.style.pointerEvents = 'auto';
            }

            if (currentScrollIndex >= reqs.length - 1) {
                downBtn.style.opacity = '0.3';
                downBtn.style.pointerEvents = 'none';
            } else {
                downBtn.style.opacity = '1';
                downBtn.style.pointerEvents = 'auto';
            }
        }

        const existingReqs = Array.from(parentDoc.querySelectorAll('.user-request-anchor'));
        if (existingReqs.length > 0) {
            currentScrollIndex = existingReqs.length - 1;
        }
        let currentAnchorId = existingReqs.length ? existingReqs[existingReqs.length - 1].id : '';

        parentDoc.getElementById('nav-up').onclick = () => {
            const reqs = Array.from(parentDoc.querySelectorAll('.user-request-anchor'));
            if (reqs.length === 0) return;
            if (currentScrollIndex > 0) {
                currentScrollIndex--;
            } else {
                currentScrollIndex = 0;
            }

            reqs[currentScrollIndex].scrollIntoView({ behavior: 'smooth', block: 'start' });
            updateArrowsVisibility();
        };

        parentDoc.getElementById('nav-down').onclick = () => {
            const reqs = Array.from(parentDoc.querySelectorAll('.user-request-anchor'));
            if (reqs.length === 0) return;
            if (currentScrollIndex < reqs.length - 1) {
                currentScrollIndex++;
            } else {
                currentScrollIndex = reqs.length - 1;
            }

            reqs[currentScrollIndex].scrollIntoView({ behavior: 'smooth', block: 'start' });
            updateArrowsVisibility();
        };

        function pinLatestRequestToTop() {
            const reqs = parentDoc.querySelectorAll('.user-request-anchor');
            const latestRequest = reqs[reqs.length - 1];
            if (!latestRequest) return;
            latestRequest.scrollIntoView({ behavior: 'instant', block: 'start' });
        }

        function fitChatTitleInput(input) {
            if (!input) return;
            const text = input.value || input.placeholder || '';
            const fitKey = `${text}|${input.clientWidth}|${parentDoc.fonts ? parentDoc.fonts.status : 'ready'}`;
            if (input.dataset.ragTitleFitKey === fitKey) return;
            const style = parentDoc.defaultView.getComputedStyle(input);
            const canvas = parentDoc.createElement('canvas');
            const context = canvas.getContext('2d');
            if (!context) return;
            const padding = Number.parseFloat(style.paddingLeft || '0') + Number.parseFloat(style.paddingRight || '0');
            const available = Math.max(80, input.clientWidth - padding - 4);
            const maxSize = 22;
            const minSize = 15;
            const baseLetterSpacing = Number.parseFloat(style.letterSpacing || '0') || 0;
            let size = maxSize;
            while (size >= minSize) {
                context.font = `${style.fontWeight} ${size}px ${style.fontFamily}`;
                const measured = context.measureText(text).width + Math.max(0, text.length - 1) * baseLetterSpacing * (size / maxSize);
                if (measured <= available) break;
                size -= 0.25;
            }
            size = Math.max(minSize, size);
            input.style.setProperty('font-size', `${size}px`, 'important');
            input.scrollLeft = 0;
            input.title = input.value || '';
            input.dataset.ragTitleFitKey = fitKey;
        }

        function syncHeaderTitleAndCopy() {
            const titleInput = parentDoc.querySelector('input[aria-label="Chat Title"]');
            const copyWrapper = parentDoc.querySelector('#rag-copy-all-chat-wrapper');
            if (!titleInput || !copyWrapper) return;

            const titleContainer = titleInput.closest('[data-testid="stElementContainer"]');
            if (!titleContainer) return;

            if (!titleContainer.contains(copyWrapper)) {
                copyWrapper.dataset.docked = "true";
                const originalContainer = copyWrapper.closest('[data-testid="stElementContainer"]');
                copyWrapper.__ragOriginalContainer = originalContainer;
                titleContainer.insertBefore(copyWrapper, titleContainer.firstChild);
                if (originalContainer && originalContainer.isConnected && !titleContainer.contains(originalContainer)) {
                    originalContainer.style.setProperty('display', 'none', 'important');
                }
            }
            copyWrapper.style.setProperty('display', 'inline-flex', 'important');
            copyWrapper.style.setProperty('visibility', 'visible', 'important');
            copyWrapper.style.setProperty('opacity', '1', 'important');
            const copyButton = copyWrapper.querySelector('.rag-copy-all-chat-btn');
            if (copyButton) {
                copyButton.style.setProperty('display', 'inline-flex', 'important');
                copyButton.style.setProperty('visibility', 'visible', 'important');
            }
        }


        function positionStopBesideSubmit() {
            const allWrappers = Array.from(parentDoc.querySelectorAll('.st-key-stop_generating_btn'));
            if (allWrappers.length === 0) return;

            const submit = parentDoc.querySelector('[data-testid="stChatInputSubmitButton"]');
            const inputRoot = parentDoc.querySelector('[data-testid="stChatInput"]');
            const activeWork = parentDoc.querySelector('.rag-working-counter[data-working-start]:not([data-working-final])');

            if (!activeWork || !submit || !inputRoot) {
                allWrappers.forEach(w => {
                    const orig = w.__ragOriginalContainer;
                    w.remove();
                    if (orig && orig.isConnected) {
                        orig.style.setProperty('display', 'none', 'important');
                    }
                });
                return;
            }

            const outsideWrappers = allWrappers.filter(w => !inputRoot.contains(w));
            let wrapper;
            if (outsideWrappers.length > 0) {
                inputRoot.querySelectorAll('.st-key-stop_generating_btn').forEach(oldW => oldW.remove());
                wrapper = outsideWrappers[outsideWrappers.length - 1];
                outsideWrappers.slice(0, -1).forEach(extraW => extraW.remove());
                const originalContainer = wrapper.closest('[data-testid="stElementContainer"]');
                wrapper.__ragOriginalContainer = originalContainer;
                inputRoot.appendChild(wrapper);
                if (originalContainer && !inputRoot.contains(originalContainer)) {
                    originalContainer.style.setProperty('display', 'none', 'important');
                }
            } else {
                wrapper = allWrappers[allWrappers.length - 1];
                allWrappers.slice(0, -1).forEach(extraW => extraW.remove());
            }
            if (parentDoc.defaultView.getComputedStyle(inputRoot).position === 'static') {
                inputRoot.style.setProperty('position', 'relative', 'important');
            }
            if (inputRoot.style.getPropertyValue('overflow') !== 'visible') {
                inputRoot.style.setProperty('overflow', 'visible', 'important');
            }
            const rect = submit.getBoundingClientRect();
            const rootRect = inputRoot.getBoundingClientRect();
            if (!rect.width || !rect.height) return;
            const width = Math.round(rect.width);
            const height = Math.round(rect.height);
            const left = Math.round(rect.left - rootRect.left - width - 8);
            const top = Math.round(rect.top - rootRect.top);
            if (wrapper.__lastLeft === left && wrapper.__lastTop === top && wrapper.style.left === `${left}px`) {
                return;
            }
            wrapper.__lastLeft = left;
            wrapper.__lastTop = top;
            const setIfChanged = (property, value) => {
                if (wrapper.style.getPropertyValue(property) !== value || wrapper.style.getPropertyPriority(property) !== 'important') {
                    wrapper.style.setProperty(property, value, 'important');
                }
            };
            setIfChanged('display', 'flex');
            setIfChanged('align-items', 'center');
            setIfChanged('justify-content', 'center');
            setIfChanged('position', 'absolute');
            setIfChanged('left', `${left}px`);
            setIfChanged('top', `${top}px`);
            setIfChanged('width', `${width}px`);
            setIfChanged('height', `${height}px`);
            setIfChanged('min-width', `${width}px`);
            setIfChanged('min-height', `${height}px`);
            setIfChanged('box-sizing', 'border-box');
            setIfChanged('visibility', 'visible');

            const stopButton = wrapper.querySelector('button');
            if (stopButton) {
                stopButton.setAttribute('aria-label', 'Stop generating');
                for (const [property, value] of Object.entries({
                    display: 'flex',
                    'align-items': 'center',
                    'justify-content': 'center',
                    width: `${width}px`,
                    'min-width': `${width}px`,
                    height: `${height}px`,
                    'min-height': `${height}px`,
                    padding: '0',
                    overflow: 'hidden',
                    'box-sizing': 'border-box',
                })) {
                    stopButton.style.setProperty(property, value, 'important');
                }
            }
        }

        parentDoc.addEventListener('input', event => {
            if (event.target && event.target.matches('input[aria-label="Chat Title"]')) {
                fitChatTitleInput(event.target);
                syncHeaderTitleAndCopy();
            }
        }, true);

        if (!parentDoc._ragscope_del_attached) {
            parentDoc._ragscope_del_attached = true;
            function markDeleting(el) {
                if (!el) return;
                const btn = el.closest('button');
                if (!btn) return;
                const delContainer = btn.closest('div[class*="st-key-chat_del_"]');
                const hasDelKey = (btn.getAttribute('key') || '').startsWith('chat_del_') || (btn.id || '').includes('chat_del_');
                if (!delContainer && !hasDelKey) return;

                const row = btn.closest('div[data-testid="stHorizontalBlock"]');
                if (row) {
                    row.classList.add('chat-item-deleting');
                    btn.style.pointerEvents = 'none';
                }
            }
            parentDoc.addEventListener('pointerdown', e => markDeleting(e.target), true);
            parentDoc.addEventListener('click', e => markDeleting(e.target), true);
            parentDoc.addEventListener('keydown', e => {
                if (e.key === 'Enter' || e.key === ' ') markDeleting(e.target);
            }, true);
        }

        if (window.parent.__ragscope_title_interval) {
            clearInterval(window.parent.__ragscope_title_interval);
        }
        window.parent.__ragscope_title_interval = window.parent.setInterval(() => {
            const titleInput = parentDoc.querySelector('input[aria-label="Chat Title"]');
            if (titleInput) {
                fitChatTitleInput(titleInput);
                syncHeaderTitleAndCopy();
            }
        }, 500);

        window.parent.addEventListener('resize', () => {
            const titleInput = parentDoc.querySelector('input[aria-label="Chat Title"]');
            if (titleInput) {
                fitChatTitleInput(titleInput);
                syncHeaderTitleAndCopy();
            }
            positionStopBesideSubmit();
        }, { passive: true });

        if (window.parent.__ragscope_observer) {
            try { window.parent.__ragscope_observer.disconnect(); } catch(e) {}
        }
        let rafPending = false;
        const observer = new MutationObserver((records) => {
            if (rafPending) return;
            rafPending = true;
            window.parent.requestAnimationFrame(() => {
                rafPending = false;
                const reqs = Array.from(parentDoc.querySelectorAll('.user-request-anchor'));
                const latestRequest = reqs[reqs.length - 1];
                if (latestRequest && latestRequest.id !== currentAnchorId) {
                    currentAnchorId = latestRequest.id;
                    currentScrollIndex = reqs.length - 1;
                } else if (reqs.length > 0 && currentScrollIndex === -1) {
                    currentScrollIndex = reqs.length - 1;
                }
                if (latestRequest && parentDoc.__ragscope_last_pinned_request !== latestRequest.id) {
                    parentDoc.__ragscope_last_pinned_request = latestRequest.id;
                    window.parent.requestAnimationFrame(() => {
                        window.parent.requestAnimationFrame(pinLatestRequestToTop);
                    });
                }
                updateArrowsVisibility();

                parentDoc.querySelectorAll('.rag-trace-collapse-after:not([data-collapse-scheduled])').forEach(trace => {
                    trace.dataset.collapseScheduled = 'true';
                    const delay = parentDoc.defaultView.matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : 480;
                    parentDoc.defaultView.setTimeout(() => {
                        if (!trace.isConnected) return;
                        trace.removeAttribute('open');
                        trace.classList.remove('rag-trace-collapse-after');
                    }, delay);
                });

                const stopBtn = parentDoc.querySelector('.st-key-stop_generating_btn button');
                if (stopBtn) positionStopBesideSubmit();
                const chatSubmit = parentDoc.querySelector('[data-testid="stChatInputSubmitButton"]');
                if (chatSubmit && chatSubmit.disabled) {
                    chatSubmit.disabled = false;
                    chatSubmit.style.opacity = '1';
                    chatSubmit.style.cursor = 'pointer';
                }
                const titleInput = parentDoc.querySelector('input[aria-label="Chat Title"]');
                if (titleInput) {
                    fitChatTitleInput(titleInput);
                    syncHeaderTitleAndCopy();
                }
                updateComposerTabs();

                updateWorkingCounters();
            });
        });
        observer.observe(parentDoc.body, { childList: true, subtree: true });
        window.parent.__ragscope_observer = observer;

        function updateComposerTabs() {
            const inputRoot = parentDoc.querySelector('[data-testid="stChatInput"]');
            if (!inputRoot) return;
            if (!inputRoot.__ragscopeQueueSubmitAttached) {
                const chatForm = inputRoot.closest('form');
                if (chatForm) {
                    chatForm.addEventListener('submit', () => {
                        const data = parentDoc.getElementById('rag-queue-data');
                        let known = [];
                        let activeId = '';
                        try {
                            known = JSON.parse(data?.dataset.acceptedIds || '[]');
                            activeId = data?.dataset.activeId || '';
                        } catch(e) {}
                        const queue = parentDoc.getElementById('rag-composer-queue-container') || parentDoc.createElement('div');
                        queue.id = 'rag-composer-queue-container';
                        queue.className = 'rag-composer-queue-container';
                        queue.style.position = 'fixed';
                        if (queue.parentElement !== parentDoc.body) parentDoc.body.appendChild(queue);
                        queue.dataset.renderedSig = 'pending';
                        if (!queue.querySelector('.rag-composer-queue-pending')) {
                            queue.insertAdjacentHTML('beforeend', '<div class="rag-composer-queue-pending"><span class="queue-pending-spinner"></span><span>ADDING TO QUEUE</span></div>');
                        }
                        parentDoc.__ragscopeQueuePending = { known, activeId, startedAt: Date.now() };
                    }, true);
                    inputRoot.__ragscopeQueueSubmitAttached = true;
                }
            }

            if (parentDoc.defaultView.getComputedStyle(inputRoot).position === 'static') {
                inputRoot.style.setProperty('position', 'relative', 'important');
            }
            if (inputRoot.style.getPropertyValue('overflow') !== 'visible') {
                inputRoot.style.setProperty('overflow', 'visible', 'important');
            }

            const bottomEl = parentDoc.querySelector('[data-testid="stBottom"]');
            if (bottomEl && bottomEl.style.backgroundColor !== 'transparent') {
                bottomEl.style.setProperty('background', 'transparent', 'important');
                bottomEl.style.setProperty('background-color', 'transparent', 'important');
                bottomEl.style.setProperty('border', 'none', 'important');
                bottomEl.style.setProperty('box-shadow', 'none', 'important');
                bottomEl.style.setProperty('pointer-events', 'none', 'important');
            }
            const bottomBlock = parentDoc.querySelector('[data-testid="stBottomBlockContainer"]');
            if (bottomBlock && bottomBlock.style.backgroundColor !== 'transparent') {
                bottomBlock.style.setProperty('background', 'transparent', 'important');
                bottomBlock.style.setProperty('background-color', 'transparent', 'important');
                bottomBlock.style.setProperty('border', 'none', 'important');
                bottomBlock.style.setProperty('box-shadow', 'none', 'important');
                bottomBlock.style.setProperty('pointer-events', 'none', 'important');
            }

            const memDataEl = parentDoc.getElementById('rag-memory-data');
            let memTab = parentDoc.getElementById('rag-composer-mem-tab');
            if (memDataEl) {
                const isEnabled = memDataEl.dataset.enabled === 'true';
                const isInitiated = memDataEl.dataset.initiated === 'true';

                if (!memTab) {
                    memTab = parentDoc.createElement('div');
                    memTab.id = 'rag-composer-mem-tab';
                    memTab.className = 'rag-composer-mem-tab' + (isInitiated ? ' is-collapsed' : '');

                    memTab.addEventListener('click', (e) => {
                        e.preventDefault();
                        e.stopPropagation();
                        if (memTab.dataset.isInitiated === 'true' || memTab.classList.contains('is-collapsed')) {
                            return;
                        }
                        if (memTab.dataset.pending === 'true') {
                            return;
                        }

                        const currentlyOn = memTab.dataset.currentEnabled === 'true';
                        const targetOn = !currentlyOn;
                        memTab.dataset.pending = 'true';
                        memTab.dataset.targetEnabled = String(targetOn);
                        memTab.classList.add('is-pending');
                        const dot = memTab.querySelector('.mem-dot');
                        if (dot) {
                            dot.className = 'mem-dot is-pending';
                        }
                        memTab.title = 'Updating memory...';
                        if (memTab.__pendingTimeout) clearTimeout(memTab.__pendingTimeout);
                        memTab.__pendingTimeout = setTimeout(() => {
                            if (memTab && memTab.dataset.pending === 'true') {
                                memTab.dataset.pending = 'false';
                                memTab.classList.remove('is-pending');
                                const currentBackend = memDataEl ? (memDataEl.dataset.enabled === 'true') : currentlyOn;
                                memTab.dataset.currentEnabled = String(currentBackend);
                                memTab.dataset.renderedSig = '';
                                updateComposerTabs();
                            }
                        }, 4000);
                        const btn = parentDoc.querySelector('.st-key-composer_mem_toggle_btn button') || parentDoc.querySelector('button[key="composer_mem_toggle_btn"]');
                        if (btn) {
                            btn.click();
                        }
                    });

                    inputRoot.appendChild(memTab);
                }
                memTab.dataset.isInitiated = String(isInitiated);
                if (isInitiated && !memTab.classList.contains('is-collapsed')) {
                    memTab.classList.add('is-collapsed');
                } else if (!isInitiated && memTab.classList.contains('is-collapsed')) {
                    memTab.classList.remove('is-collapsed');
                }
                if (memTab.dataset.pending === 'true') {
                    if (memDataEl.dataset.enabled === memTab.dataset.targetEnabled) {
                        memTab.dataset.pending = 'false';
                        memTab.classList.remove('is-pending');
                        if (memTab.__pendingTimeout) {
                            clearTimeout(memTab.__pendingTimeout);
                            memTab.__pendingTimeout = null;
                        }
                    } else {
                        return;
                    }
                }
                const sig = `${isEnabled}|${isInitiated}`;
                if (memTab.dataset.renderedSig !== sig) {
                    memTab.dataset.renderedSig = sig;
                    memTab.dataset.currentEnabled = String(isEnabled);
                    memTab.classList.remove('is-pending');

                    const dotHtml = `<span class="mem-dot ${isEnabled ? 'is-on' : 'is-off'}"></span>`;
                    const memoryHelp = isEnabled
                        ? 'Uses only the latest exchange as follow-up context; retrieved filings remain the evidence.'
                        : 'Off. Turn on before the first message to include the latest exchange as follow-up context.';
                    if (isInitiated) {
                        memTab.innerHTML = `${dotHtml}<span class="mem-label">Memory</span>`;
                        memTab.title = `Memory ${isEnabled ? 'ON' : 'OFF'}. ${memoryHelp}`;
                    } else {
                        memTab.innerHTML = `<span class="mem-label">Memory</span>${dotHtml}`;
                        memTab.title = `Memory ${isEnabled ? 'ON' : 'OFF'}. ${memoryHelp}`;
                    }
                }
            } else if (memTab) {
                memTab.remove();
            }

            // Answer settings tab (right side of the composer): shows the active profile and
            // search setup, and opens the settings dialog.
            const setDataEl = parentDoc.getElementById('rag-settings-data');
            let setTab = parentDoc.getElementById('rag-composer-settings-tab');
            if (setDataEl) {
                if (!setTab) {
                    setTab = parentDoc.createElement('button');
                    setTab.type = 'button';
                    setTab.id = 'rag-composer-settings-tab';
                    setTab.className = 'rag-composer-settings-tab';
                    setTab.addEventListener('click', (e) => {
                        e.preventDefault();
                        e.stopPropagation();
                        const btn = parentDoc.querySelector('.st-key-composer_settings_btn button');
                        if (btn) btn.click();
                    });
                    inputRoot.appendChild(setTab);
                }
                const profile = setDataEl.dataset.profile || 'Analyst';
                const mode = setDataEl.dataset.mode || 'Adaptive search';
                const setSig = profile + '|' + mode;
                if (setTab.dataset.renderedSig !== setSig) {
                    setTab.dataset.renderedSig = setSig;
                    const esc = (v) => String(v).replace(/&/g, '&amp;').replace(/</g, '&lt;');
                    setTab.innerHTML = `<span class="set-profile">${esc(profile)}</span><span class="set-mode">${esc(mode)}</span>`
                        + '<svg class="set-icon" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true"><path d="M4 7h10M18 7h2M4 17h4M12 17h8"/><circle cx="16" cy="7" r="2"/><circle cx="10" cy="17" r="2"/></svg>';
                    setTab.title = 'Answer settings: ' + profile + ', ' + mode;
                    setTab.setAttribute('aria-label', 'Answer settings. Profile ' + profile + ', ' + mode);
                }
            } else if (setTab) {
                setTab.remove();
            }

            const queueDataEl = parentDoc.getElementById('rag-queue-data');
            let queueContainer = parentDoc.getElementById('rag-composer-queue-container');
            if (queueDataEl && queueDataEl.dataset.items) {
                try {
                    const items = JSON.parse(queueDataEl.dataset.items);
                    const pending = parentDoc.__ragscopeQueuePending;
                    if (pending) {
                        let accepted = [];
                        try { accepted = JSON.parse(queueDataEl.dataset.acceptedIds || '[]'); } catch(e) {}
                        const activeId = queueDataEl.dataset.activeId || '';
                        const confirmed = accepted.some(id => !pending.known.includes(id))
                            || (activeId && activeId !== (pending.activeId || ''))
                            || items.some(item => !pending.known.includes(item.id));
                        if (confirmed || Date.now() - pending.startedAt > 15000) {
                            parentDoc.__ragscopeQueuePending = null;
                            if (queueContainer) queueContainer.dataset.renderedSig = '';
                        }
                    }
                    const stillPending = Boolean(parentDoc.__ragscopeQueuePending);
                    if (items && items.length > 0) {
                        if (!queueContainer) {
                            queueContainer = parentDoc.createElement('div');
                            queueContainer.id = 'rag-composer-queue-container';
                            queueContainer.className = 'rag-composer-queue-container';
                            if (queueContainer.parentElement !== parentDoc.body) parentDoc.body.appendChild(queueContainer);
                        }
                        if (queueContainer.parentElement !== parentDoc.body) parentDoc.body.appendChild(queueContainer);

                        const rootRect = inputRoot.getBoundingClientRect();
                        queueContainer.style.position = 'fixed';
                        queueContainer.style.left = `${Math.round(rootRect.left + 18)}px`;
                        queueContainer.style.top = `${Math.round(rootRect.bottom - 1)}px`;
                        queueContainer.style.width = `${Math.max(0, Math.round(rootRect.width - 36))}px`;

                        if (!queueContainer.__listenersAttached) {
                            queueContainer.__listenersAttached = true;
                            queueContainer.addEventListener('click', (e) => {
                                const delBtn = e.target.closest('.queue-del-btn');
                                if (delBtn) {
                                    e.preventDefault();
                                    e.stopPropagation();
                                    const reqId = delBtn.getAttribute('data-del-id');
                                    if (reqId) {
                                        const b = parentDoc.querySelector(`.st-key-del_queue_${reqId} button`);
                                        if (b) {
                                            b.click();
                                        }
                                    }
                                    return;
                                }

                                const delAllBtn = e.target.closest('.queue-del-all-btn');
                                if (delAllBtn) {
                                    e.preventDefault();
                                    e.stopPropagation();
                                    const b = parentDoc.querySelector('.st-key-del_queue_all_btn button');
                                    if (b) {
                                        b.click();
                                    }
                                    return;
                                }
                            });
                        }

                        const maxVisible = Math.max(1, Math.min(3, Math.floor((rootRect.width - 100) / 200)));
                        const visibleLimit = stillPending ? Math.max(0, maxVisible - 1) : maxVisible;
                        const visibleItems = items.slice(0, visibleLimit);
                        const overflowCount = items.length - visibleItems.length;
                        const currentSig = JSON.stringify(visibleItems) + '|ov:' + overflowCount + '|pending:' + stillPending;
                        const renderedSig = queueContainer.dataset.renderedSig || '';
                        if (renderedSig !== currentSig) {
                            queueContainer.dataset.renderedSig = currentSig;

                            function escapeHtml(str) {
                                if (str == null) return '';
                                return String(str)
                                    .replace(/&/g, '&amp;')
                                    .replace(/</g, '&lt;')
                                    .replace(/>/g, '&gt;')
                                    .replace(/"/g, '&quot;')
                                    .replace(/'/g, '&#39;');
                            }

                            let itemsHtml = visibleItems.map(item => {
                                const escPrompt = escapeHtml(item.prompt);
                                const escModel = escapeHtml(item.model || 'N/A');
                                const escK = escapeHtml(item.k != null ? item.k : 'N/A');
                                const escCtx = escapeHtml(item.context != null ? item.context : 'N/A');
                                const escRag = escapeHtml(item.rag || 'Dense');

                                return `
                                <div class="rag-composer-queue-item" data-request-id="${escapeHtml(item.id)}">
                                    <span class="queue-chip-badge">QUEUED</span>
                                    <span class="queue-text" title="${escPrompt}">${escPrompt}</span>
                                    <span class="queue-del-btn" title="Remove from queue" data-del-id="${escapeHtml(item.id)}">×</span>
                                    <div class="queue-item-tooltip">
                                        <div class="qtip-entry"><span class="qtip-key">model</span><span class="qtip-val qtip-val-model">${escModel}</span></div>
                                        <span class="qtip-divider">•</span>
                                        <div class="qtip-entry"><span class="qtip-key">k</span><span class="qtip-val qtip-val-k">${escK}</span></div>
                                        <span class="qtip-divider">•</span>
                                        <div class="qtip-entry"><span class="qtip-key">ctx</span><span class="qtip-val qtip-val-ctx">${escCtx}</span></div>
                                        <span class="qtip-divider">•</span>
                                        <div class="qtip-entry"><span class="qtip-key">rag</span><span class="qtip-val qtip-val-rag">${escRag}</span></div>
                                    </div>
                                </div>
                                `;
                            }).join('');

                            if (overflowCount > 0) {
                                itemsHtml += `
                                <div class="rag-composer-queue-overflow" title="${overflowCount} more queued • Click × to cancel all">
                                    <span class="overflow-badge">+${overflowCount}</span>
                                    <span class="queue-del-all-btn" title="Cancel all queued">×</span>
                                </div>
                                `;
                            }
                            if (stillPending) {
                                itemsHtml += '<div class="rag-composer-queue-pending"><span class="queue-pending-spinner"></span><span>ADDING TO QUEUE</span></div>';
                            }
                            queueContainer.innerHTML = itemsHtml;
                        }
                    } else if (queueContainer) {
                        const rootRect = inputRoot.getBoundingClientRect();
                        queueContainer.style.position = 'fixed';
                        queueContainer.style.left = `${Math.round(rootRect.left + 18)}px`;
                        queueContainer.style.top = `${Math.round(rootRect.bottom - 1)}px`;
                        queueContainer.style.width = `${Math.max(0, Math.round(rootRect.width - 36))}px`;
                        if (stillPending) {
                            if (queueContainer.dataset.renderedSig !== 'pending') {
                                queueContainer.dataset.renderedSig = 'pending';
                                if (!queueContainer.querySelector('.rag-composer-queue-pending')) {
                                    queueContainer.insertAdjacentHTML('beforeend', '<div class="rag-composer-queue-pending"><span class="queue-pending-spinner"></span><span>ADDING TO QUEUE</span></div>');
                                }
                            }
                            if (queueContainer.parentElement !== parentDoc.body) parentDoc.body.appendChild(queueContainer);
                        } else {
                            queueContainer.remove();
                        }
                    }
                } catch(e) {}
            } else if (queueContainer) {
                queueContainer.remove();
            }
        }
        if (window.parent.__ragscope_composer_interval) {
            clearInterval(window.parent.__ragscope_composer_interval);
        }
        window.parent.__ragscope_composer_interval = window.parent.setInterval(updateComposerTabs, 100);

        function formatWorkingTime(totalSeconds) {
            const seconds = Math.max(0, Math.floor(totalSeconds));
            const hours = Math.floor(seconds / 3600);
            const minutes = Math.floor((seconds % 3600) / 60);
            const remainder = seconds % 60;
            if (hours > 0) return `${hours}h ${minutes}m ${remainder}s`;
            if (minutes > 0) return `${minutes}m ${remainder}s`;
            return `${remainder}s`;
        }

        function updateWorkingCounters() {
            parentDoc.querySelectorAll('.rag-working-counter[data-working-start]').forEach(counter => {
                if (counter.dataset.workingFinal) return;
                const startedAt = Number(counter.dataset.workingStart);
                if (!Number.isFinite(startedAt) || startedAt <= 0) return;
                const label = `Working for ${formatWorkingTime((Date.now() - startedAt) / 1000)}`;
                if (counter.textContent !== label) counter.textContent = label;
            });
        }
        updateWorkingCounters();
        if (window.parent.__ragscope_counter_interval) {
            clearInterval(window.parent.__ragscope_counter_interval);
        }
        window.parent.__ragscope_counter_interval = window.parent.setInterval(updateWorkingCounters, 1000);

        updateArrowsVisibility();
        window.addEventListener('beforeunload', () => {
            const el = parentDoc.getElementById('nav-arrows');
            if (el) el.remove();
        });
        window.addEventListener('pagehide', () => {
            const el = parentDoc.getElementById('nav-arrows');
            if (el) el.remove();
        });

        function fallbackCopy(text, doc) {
            return new Promise((resolve, reject) => {
                const targetDoc = doc || document;
                const textArea = targetDoc.createElement("textarea");
                textArea.value = text;
                textArea.style.position = "fixed";
                textArea.style.top = "0";
                textArea.style.left = "0";
                textArea.style.width = "2em";
                textArea.style.height = "2em";
                textArea.style.padding = "0";
                textArea.style.border = "none";
                textArea.style.outline = "none";
                textArea.style.boxShadow = "none";
                textArea.style.background = "transparent";
                textArea.setAttribute("readonly", "");
                targetDoc.body.appendChild(textArea);
                textArea.focus();
                textArea.select();
                textArea.setSelectionRange(0, textArea.value.length);
                try {
                    const ok = targetDoc.execCommand('copy');
                    targetDoc.body.removeChild(textArea);
                    if (ok) resolve(); else reject(new Error('execCommand returned false'));
                } catch (err) {
                    targetDoc.body.removeChild(textArea);
                    reject(err);
                }
            });
        }

        const copyHandler = function(btn) {
            if (!btn) return;
            const targetDoc = btn.ownerDocument || parentDoc;
            let el = btn;
            while(el && !el.classList.contains('agent-response-wrapper')) {
                el = el.parentElement;
            }
            if (el) {
                const textElement = el.querySelector('.agent-response-text');
                if (textElement) {
                    const clone = textElement.cloneNode(true);
                    const unwanted = clone.querySelectorAll('.thought-accordion, details, .rag-sources-accordion, .rag-sources-container, .rag-telemetry-container, [data-no-copy="true"]');
                    unwanted.forEach(a => a.remove());
                    const text = (clone.innerText || textElement.innerText).trim();

                    const showSuccess = () => {
                        const original = btn.innerHTML;
                        btn.innerHTML = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#22c55e" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg>';
                        btn.style.borderColor = 'rgba(34, 197, 94, 0.6)';
                        btn.style.backgroundColor = 'rgba(34, 197, 94, 0.15)';
                        setTimeout(() => {
                            btn.innerHTML = original;
                            btn.style.borderColor = '';
                            btn.style.backgroundColor = '';
                        }, 2000);
                    };

                    const targetWin = targetDoc.defaultView || window;
                    if (targetWin.navigator.clipboard && targetWin.isSecureContext) {
                        targetWin.navigator.clipboard.writeText(text).then(showSuccess).catch(() => {
                            fallbackCopy(text, targetDoc).then(showSuccess).catch(console.error);
                        });
                    } else {
                        fallbackCopy(text, targetDoc).then(showSuccess).catch(() => {
                            try {
                                const range = targetDoc.createRange();
                                range.selectNodeContents(textElement);
                                const sel = targetWin.getSelection();
                                sel.removeAllRanges();
                                sel.addRange(range);
                                targetDoc.execCommand('copy');
                                sel.removeAllRanges();
                                showSuccess();
                            } catch(e) {
                                console.error('Final copy fallback failed', e);
                            }
                        });
                    }
                }
            }
        };

        const copyAllChatHandler = function(btn) {
            if (!btn) return;
            const targetDoc = btn.ownerDocument || parentDoc;
            const exportWrapper = targetDoc.getElementById('rag-copy-all-chat-wrapper');
            if (!exportWrapper) return;
            const encodedExport = exportWrapper.getAttribute('data-export-b64');
            if (!encodedExport) return;
            let text;
            try {
                const targetWin = targetDoc.defaultView || window;
                const binary = targetWin.atob(encodedExport);
                const bytes = targetWin.Uint8Array.from(binary, char => char.charCodeAt(0));
                text = new targetWin.TextDecoder('utf-8').decode(bytes);
            } catch(e) {
                console.error('Could not decode full chat export', e);
                return;
            }
            if (!text) return;

            const showSuccess = () => {
                const originalHtml = btn.innerHTML;
                btn.classList.add('copied');
                btn.innerHTML = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#22c55e" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg><span class="btn-text" style="color:#22c55e;">Copied!</span>';
                btn.style.borderColor = 'rgba(34, 197, 94, 0.6)';
                btn.style.backgroundColor = 'rgba(34, 197, 94, 0.15)';
                setTimeout(() => {
                    btn.classList.remove('copied');
                    btn.innerHTML = originalHtml;
                    btn.style.borderColor = '';
                    btn.style.backgroundColor = '';
                }, 2000);
            };

            const targetWin = targetDoc.defaultView || window;
            if (targetWin.navigator.clipboard && targetWin.isSecureContext) {
                targetWin.navigator.clipboard.writeText(text).then(showSuccess).catch(() => {
                    fallbackCopy(text, targetDoc).then(showSuccess).catch(console.error);
                });
            } else {
                fallbackCopy(text, targetDoc).then(showSuccess).catch(() => {
                    try {
                        const range = targetDoc.createRange();
                        range.selectNodeContents(exportArea);
                        const sel = targetWin.getSelection();
                        sel.removeAllRanges();
                        sel.addRange(range);
                        targetDoc.execCommand('copy');
                        sel.removeAllRanges();
                        showSuccess();
                    } catch(e) {
                        console.error('Final copy fallback failed', e);
                    }
                });
            }
        };

        parentDoc.defaultView.copyAgentText = copyHandler;
        window.copyAgentText = copyHandler;
        parentDoc.defaultView.copyAllChat = copyAllChatHandler;
        window.copyAllChat = copyAllChatHandler;

        parentDoc.addEventListener('click', function(e) {
            var btn = e.target.closest('.copy-btn');
            if (btn) {
                e.preventDefault();
                e.stopPropagation();
                copyHandler(btn);
                return;
            }
            var allChatBtn = e.target.closest('#rag-copy-all-chat-btn, .rag-copy-all-chat-btn');
            if (allChatBtn) {
                e.preventDefault();
                e.stopPropagation();
                copyAllChatHandler(allChatBtn);
                return;
            }
            var cite = e.target.closest('.rag-inline-cite');
            if (cite) {
                e.preventDefault();
                e.stopPropagation();
                var srcIdx = cite.getAttribute('data-source-idx');
                if (srcIdx) {
                    var respWrap = cite.closest('.agent-response-wrapper') || cite.closest('[data-testid="stChatMessage"]') || parentDoc;
                    var accordion = respWrap.querySelector('details.rag-sources-accordion');
                    if (accordion && !accordion.open) {
                        accordion.open = true;
                    }
                    var card = respWrap.querySelector('.rag-source-card[data-source-idx="' + srcIdx + '"]');
                    if (card) {
                        var evidence = cite.getAttribute('data-evidence');
                        var snippet = card.querySelector('.rag-source-snippet');
                        if (evidence && snippet) {
                            snippet.textContent = '“' + evidence + '”';
                        }
                        card.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
                        card.classList.add('rag-source-card-highlight');
                        setTimeout(function() {
                            card.classList.remove('rag-source-card-highlight');
                        }, 2200);
                    }
                }
                return;
            }
        });
    }
</script>
"""

USER_CARD_HTML = """
<style>
@media (max-width: 640px) { .user-request-card { max-width: 90% !important; padding: 10px 14px !important; } #content { font-size: 16px !important; } }
</style>
<div id="card" class="user-request-card" style="position: relative; width: fit-content; max-width: min(78%, 680px); margin: 6px 0 6px auto; padding: 12px 16px 12px 18px; border-radius: 20px 20px 6px 20px; font-family: 'AHG', -apple-system, sans-serif; line-height: 1.5; box-sizing: border-box; background: #242422; border: 1px solid rgba(143, 138, 130, 0.28);">
    <div id="content-container" style="position: relative; z-index: 1; display: flex; flex-direction: row-reverse; gap: 12px; align-items: flex-start; text-align: left;">
        <div style="display: flex; flex-direction: column; align-items: flex-end; min-width: 0;">
            <div id="attachments" style="display: flex; flex-wrap: wrap; gap: 8px; justify-content: flex-end; margin-bottom: 8px; width: 100%;"></div>
            <div id="content" style="white-space: pre-wrap; overflow-wrap: anywhere; color: #f2efe9; font-size: 17px; line-height: 1.5; text-align: left;"></div>
        </div>
    </div>
</div>
"""

USER_CARD_JS = """
export default function (component) {
  const { data, parentElement } = component;
  const content = parentElement.querySelector("#content");
  const attachments = parentElement.querySelector("#attachments");

  if (content) {
      content.textContent = data.text;
  }

  if (attachments) {
      attachments.innerHTML = "";
      if (data.files && data.files.length > 0) {
          data.files.forEach(f => {
              const pill = document.createElement("div");
              pill.style.cssText = "display: inline-flex; align-items: center; background: rgba(143, 138, 130, 0.15); padding: 6px 12px; border-radius: 12px; font-size: 13px; color: #d6d3cd; border: 1px solid rgba(143, 138, 130, 0.3); box-shadow: 0 2px 5px rgba(0,0,0,0.2);";
              pill.innerHTML = `<span style="margin-right:6px; opacity:0.8;">📄</span> ${f}`;
              attachments.appendChild(pill);
          });
      }
  }
}
"""

AGENT_RESPONSE_PREFIX = """
<style>
@keyframes morph-strong {
    0%, 100% { border-radius: 40% 60% 70% 30% / 40% 40% 60% 50%; transform: rotate(0deg) scale(1); }
    34% { border-radius: 70% 30% 50% 50% / 30% 30% 70% 70%; transform: rotate(15deg) scale(1.05); }
    67% { border-radius: 100% 60% 60% 100% / 100% 100% 60% 60%; transform: rotate(-10deg) scale(0.95); }
}
.agent-blob {
    background-color: #e11d48;
    animation: morph-strong 5s ease-in-out infinite;
    width: 32px;
    height: 32px;
    flex-shrink: 0;
    margin-top: 4px;
}

.animated-dots {
    display: inline-flex !important;
    align-items: center !important;
    margin-left: 3px !important;
    letter-spacing: 2px !important;
}

.animated-dots .dot {
    opacity: 0.2 !important;
    animation: seqDotPulse 1.4s infinite ease-in-out !important;
    font-weight: 700 !important;
}

.animated-dots .dot-1 {
    animation-delay: 0s !important;
}

.animated-dots .dot-2 {
    animation-delay: 0.25s !important;
}

.animated-dots .dot-3 {
    animation-delay: 0.5s !important;
}

@keyframes seqDotPulse {
    0%, 20% {
        opacity: 0.2;
        transform: translateY(0);
    }
    40% {
        opacity: 1;
        transform: translateY(-1px);
    }
    60%, 100% {
        opacity: 0.2;
        transform: translateY(0);
    }
}

.ragscope-brand-anchor {
    font-family: -apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', sans-serif !important;
    font-size: 17.5px !important;
    font-weight: 700 !important;
    letter-spacing: 0.04em !important;
    color: #f4f4f5 !important;
    margin-bottom: 12px !important;
    margin-top: 4px !important;
    line-height: 1.2 !important;
    display: inline-flex !important;
    align-items: center !important;
}
.rag-working-counter {
    margin-left: 12px !important;
    color: #929292 !important;
    font-size: 14px !important;
    font-weight: 400 !important;
    letter-spacing: 0 !important;
    font-family: -apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', sans-serif !important;
    font-variant-numeric: tabular-nums !important;
    white-space: nowrap !important;
}
.rag-trace-details {
    margin: 0 0 14px 0 !important;
    padding: 12px 16px !important;
    border: 1px solid rgba(143, 138, 130, 0.28) !important;
    border-radius: 12px !important;
    background: linear-gradient(135deg, rgba(255,255,255,.035), rgba(255,255,255,.012)) !important;
    box-shadow: inset 0 1px 0 rgba(255,255,255,.035) !important;
    font-family: -apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', sans-serif !important;
}
.rag-trace-live {
    transform-origin: top left !important;
    animation: ragTraceArrive .42s cubic-bezier(.2,.75,.25,1) both !important;
}
.rag-trace-live .rag-process-step,
.rag-trace-live .rag-process-active {
    animation: ragTraceStepIn .38s cubic-bezier(.2,.75,.25,1) both !important;
    animation-delay: calc(var(--trace-index, 0) * 34ms) !important;
}
.rag-trace-streaming .rag-process-step,
.rag-trace-streaming .rag-process-active {
    animation: ragProcessFloat 5s ease-in-out infinite !important;
    animation-delay: calc(var(--trace-index, 0) * 115ms) !important;
}
.rag-trace-streaming .rag-process-dot {
    animation: ragProcessPulse 1.1s ease-in-out infinite alternate !important;
}
.rag-trace-final {
    transform-origin: top left !important;
    animation: ragTraceCollapse .48s cubic-bezier(.2,.75,.25,1) both !important;
}
.rag-trace-collapse-after .rag-trace-content {
    overflow: hidden !important;
    animation: ragTraceContentCollapse .46s cubic-bezier(.4,0,.2,1) both !important;
}
@keyframes ragTraceArrive {
    from { opacity: 0; transform: translateX(10px); }
    to { opacity: 1; transform: translateX(0); }
}
@keyframes ragTraceStepIn {
    0% { opacity: 0; transform: translateX(14px); }
    70% { opacity: 1; transform: translateX(-3px); }
    100% { opacity: 1; transform: translateX(0); }
}
@keyframes ragTraceCollapse {
    0% { opacity: .72; transform: translateY(-3px) scaleY(1.025); }
    100% { opacity: 1; transform: translateY(0) scaleY(1); }
}
@keyframes ragTraceContentCollapse {
    from { max-height: 900px; opacity: 1; }
    to { max-height: 0; opacity: 0; }
}
@keyframes ragProcessFloat {
    0%, 100% { transform: translateX(0); }
    50% { transform: translateX(0.55px); }
}
@keyframes ragProcessPulse {
    from { opacity: .45; transform: scale(.82); }
    to { opacity: 1; transform: scale(1.12); }
}
.rag-trace-summary {
    display: inline-flex !important;
    align-items: center !important;
    gap: 9px !important;
    cursor: pointer !important;
    list-style: none !important;
    color: #a1a1aa !important;
    font-size: 16px !important;
    font-weight: 600 !important;
    letter-spacing: .01em !important;
    user-select: none !important;
    transition: color .2s ease, transform .35s ease !important;
}
.rag-trace-details:hover .rag-trace-summary { transform: translateX(1px) !important; }
.rag-trace-summary::-webkit-details-marker { display: none !important; }
.rag-trace-chevron {
    width: 7px !important;
    height: 7px !important;
    border-right: 1.5px solid currentColor !important;
    border-bottom: 1.5px solid currentColor !important;
    transform: rotate(-45deg) !important;
    transition: transform .16s ease !important;
}
.rag-trace-details[open] .rag-trace-chevron { transform: rotate(45deg) !important; }
.rag-trace-content {
    padding: 10px 0 2px 16px !important;
    color: #a1a1aa !important;
    font: 14px/1.65 -apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', sans-serif !important;
}
.rag-pipeline-steps {
    display: flex !important;
    flex-wrap: wrap !important;
    align-items: center !important;
    gap: 6px !important;
    margin: 0 0 11px 0 !important;
}
.rag-pipeline-caption {
    margin-right: 3px !important;
    color: #85858d !important;
    font-size: 10px !important;
    font-weight: 700 !important;
    letter-spacing: .09em !important;
}
.rag-pipeline-step {
    padding: 3px 8px !important;
    border: 1px solid rgba(143, 138, 130, .24) !important;
    border-radius: 999px !important;
    background: rgba(255, 255, 255, .035) !important;
    color: #d4d4d8 !important;
    font: 11px/1.3 -apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', sans-serif !important;
    white-space: nowrap !important;
}
.rag-pipeline-arrow {
    color: #777780 !important;
    font: 14px/1 -apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', sans-serif !important;
}
.rag-process-step { color: #a1a1aa !important; font: 15px/1.55 -apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', sans-serif !important; }
.rag-process-active { display: flex !important; align-items: center !important; gap: 9px !important; color: #f1f5f9 !important; font-size: 15px !important; font-weight: 650 !important; line-height: 1.6 !important; }
.rag-process-dot { color: #fda4af !important; font-size: 10px !important; }
.post-generation-item {
    animation: postGenerationEnter .34s cubic-bezier(.2,.75,.25,1) both !important;
}
.post-generation-sources { animation-delay: 0ms !important; }
.post-generation-telemetry { animation-delay: 70ms !important; }
@keyframes postGenerationEnter {
    from { opacity: 0; transform: translateY(-7px); }
    to { opacity: 1; transform: translateY(0); }
}

details.thought-accordion {
    margin: 6px 0 16px 0 !important;
    border-radius: 12px !important;
    background: rgba(255, 255, 255, 0.02) !important;
    border: 1px solid rgba(143, 138, 130, 0.2) !important;
    overflow: hidden !important;
    transition: all 0.2s ease !important;
}

details.thought-accordion:not(:has(.thought-body:not(:empty))) {
    display: none !important;
}

details.thought-accordion:hover {
    border-color: rgba(143, 138, 130, 0.35) !important;
    background: rgba(255, 255, 255, 0.035) !important;
}

details.thought-accordion.is-thinking {
    border: 1px solid rgba(143, 138, 130, 0.28) !important;
    background: rgba(255, 255, 255, 0.02) !important;
}

details.thought-accordion > summary {
    display: flex !important;
    align-items: center !important;
    justify-content: flex-start !important;
    padding: 8px 14px !important;
    min-height: 38px !important;
    cursor: pointer !important;
    user-select: none !important;
    font-family: -apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', sans-serif !important;
    font-size: 16.5px !important;
    font-weight: 650 !important;
    letter-spacing: -0.01em !important;
    color: #e4e4e7 !important;
    transition: color 0.2s, background-color 0.2s !important;
    list-style: none !important;
}

details.thought-accordion > summary::-webkit-details-marker {
    display: none !important;
}

details.thought-accordion > summary:hover {
    color: #f4f4f5 !important;
}

.thought-summary-inner {
    display: inline-flex !important;
    align-items: center !important;
    gap: 8px !important;
}

.thought-chevron {
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    font-size: 15px !important;
    font-family: -apple-system, BlinkMacSystemFont, 'Inter', sans-serif !important;
    font-weight: 700 !important;
    color: #a1a1aa !important;
    transition: transform 0.2s cubic-bezier(0.4, 0, 0.2, 1), color 0.2s !important;
    transform: rotate(0deg);
}

details.thought-accordion[open] > summary .thought-chevron {
    transform: rotate(180deg) !important;
    color: #e4e4e7 !important;
}

.thought-label-text {
    font-size: 16.5px !important;
    font-weight: 650 !important;
    letter-spacing: -0.01em !important;
    color: #e4e4e7 !important;
}


@keyframes thinkingHighlightSweep {
    0% {
        background-position: -200% 0;
    }
    100% {
        background-position: 200% 0;
    }
}

details.thought-accordion.is-thinking .thought-label-text {
    background: linear-gradient(
        90deg,
        #a1a1aa 0%,
        #e4e4e7 30%,
        #ffffff 50%,
        #e4e4e7 70%,
        #a1a1aa 100%
    );
    background-size: 200% 100%;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: thinkingHighlightSweep 1.2s linear infinite;
    display: inline-block;
}

details.thought-accordion:not(.is-thinking) .thought-label-text {
    color: #e4e4e7 !important;
    background: none !important;
    -webkit-text-fill-color: #e4e4e7 !important;
    animation: none !important;
}

.thought-body {
    padding: 8px 18px 16px 18px !important;
    margin: 0 !important;
    border-left: none !important;
    font-family: -apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', Roboto, sans-serif !important;
    font-size: 15.5px !important;
    line-height: 1.62 !important;
    color: rgba(220, 215, 205, 0.9) !important;
    white-space: normal !important;
    word-break: break-word !important;
    max-height: 460px !important;
    overflow-y: auto !important;
    scrollbar-width: thin !important;
    scrollbar-color: rgba(143, 138, 130, 0.3) transparent !important;
}

.thought-body::-webkit-scrollbar {
    width: 6px !important;
}
.thought-body::-webkit-scrollbar-track {
    background: transparent !important;
}
.thought-body::-webkit-scrollbar-thumb {
    background: rgba(143, 138, 130, 0.3) !important;
    border-radius: 4px !important;
}

.thought-body p {
    margin: 0 0 8px 0 !important;
}

.thought-body ul, .thought-body ol {
    margin: 4px 0 8px 0 !important;
    padding-left: 18px !important;
}

.thought-body li {
    margin-bottom: 3px !important;
}


.rag-stage-indicator {
    display: inline-flex !important;
    align-items: center !important;
    padding: 6px 0 !important;
    margin: 2px 0 8px 0 !important;
    animation: ragStageFadeIn 0.25s cubic-bezier(0.16, 1, 0.3, 1) forwards !important;
}

.rag-stage-text {
    font-family: -apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', sans-serif !important;
    font-size: 15px !important;
    font-weight: 500 !important;
    letter-spacing: -0.01em !important;
    color: #b2b2b8 !important;
    background: linear-gradient(105deg,
        #a5a5ab 0%,
        #b2b2b8 37%,
        #d2d2d6 46%,
        #ffffff 50%,
        #d2d2d6 54%,
        #b2b2b8 63%,
        #a5a5ab 100%);
    background-size: 240% 100%;
    background-position: 100% 0;
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: ragStatusGlowSweep 2.6s linear infinite !important;
    display: inline-flex !important;
    align-items: center !important;
}

@keyframes ragStatusGlowSweep {
    from { background-position: 100% 0; }
    to { background-position: 0% 0; }
}

@keyframes textBreathing {
    0%, 100% { opacity: 0.65; }
    50% { opacity: 1; }
}

@keyframes ragStageFadeIn {
    0% { opacity: 0; transform: translateY(2px); }
    100% { opacity: 1; transform: translateY(0); }
}


/* Evidence: figures checked against sources, sentence references, source list.
   Audit tick marks: a verified figure carries a tick and the number of its source. */
.fig { font-variant-numeric: lining-nums tabular-nums; white-space: nowrap; }
.fig.is-verified {
    position: relative; cursor: pointer;
    text-decoration: underline; text-decoration-color: rgba(240, 68, 98, 0.55);
    text-decoration-thickness: 1px; text-underline-offset: 3px;
}
.fig.is-verified .tick {
    margin-left: 2px; color: #f04462; font-family: 'AHG', -apple-system, sans-serif;
    font-size: 0.62em; font-weight: 700; letter-spacing: 0; line-height: 0; vertical-align: 0.6em;
}
.fig.is-unverified {
    cursor: help; text-decoration: underline dotted; text-decoration-color: rgba(143, 138, 130, 0.8);
    text-decoration-thickness: 1px; text-underline-offset: 3px;
}
sup.rag-inline-cite.ref {
    position: relative; margin-left: 1px; padding: 0 2px; cursor: pointer;
    color: #f04462; font-family: 'AHG', -apple-system, sans-serif; font-size: 0.66em; font-weight: 700;
    line-height: 0; vertical-align: 0.6em;
}
sup.rag-inline-cite.ref:hover, .fig.is-verified:hover .tick { color: #ff8197; }
.fig:focus-visible, .rag-inline-cite:focus-visible {
    outline: 2px solid #f04462; outline-offset: 2px; border-radius: 3px;
}

.rag-citation-popover.evidence-slip {
    display: none; position: absolute; left: 50%; bottom: calc(100% + 10px); z-index: 999999;
    width: min(380px, calc(100vw - 32px)); box-sizing: border-box; padding: 14px 16px 12px;
    transform: translate(-50%, 4px); opacity: 0; pointer-events: none;
    background: #242422; border: 1px solid rgba(143, 138, 130, 0.32); border-left: 3px solid #881337;
    border-radius: 8px; box-shadow: 0 14px 36px rgba(0, 0, 0, 0.5);
    color: #e8e8e3; text-align: left; white-space: normal; font-weight: 400; letter-spacing: normal;
    line-height: 1.4; vertical-align: baseline; transition: opacity 120ms ease, transform 120ms ease;
}
.rag-inline-cite:hover > .evidence-slip,
.rag-inline-cite:focus > .evidence-slip,
.rag-inline-cite:focus-within > .evidence-slip { display: block; opacity: 1; transform: translate(-50%, 0); }
.slip-head { display: flex; flex-direction: column; gap: 2px; margin-bottom: 10px; font-family: 'AHG', -apple-system, sans-serif; }
.slip-ref { color: #e8e8e3; font-size: 12.5px; font-weight: 700; }
.slip-where { color: #8f8a82; font-size: 12px; }
.slip-quote {
    display: block; max-height: 168px; overflow-y: auto; overflow-wrap: anywhere;
    color: #e8e8e3; font-family: 'AG', Georgia, serif; font-size: 15px; line-height: 1.55;
}
.slip-quote mark { padding: 0 2px; border-radius: 2px; background: rgba(240, 68, 98, 0.24); color: #fff; }
.slip-note {
    display: block; margin-top: 10px; padding-top: 8px; border-top: 1px solid rgba(143, 138, 130, 0.2);
    color: #a8a39b; font-family: 'AHG', -apple-system, sans-serif; font-size: 11.5px;
}
/* Phones: the slip opens under the line, as wide as the answer text, so it never
   runs off the screen whichever word the figure sits on. */
@media (max-width: 640px) {
    .agent-response-text { position: relative; }
    .fig.is-verified, sup.rag-inline-cite.ref { position: static; }
    .rag-citation-popover.evidence-slip {
        left: 0; right: 0; top: auto; bottom: auto; width: auto; margin-top: 1.7em; transform: none;
    }
    .rag-inline-cite:hover > .evidence-slip,
    .rag-inline-cite:focus > .evidence-slip,
    .rag-inline-cite:focus-within > .evidence-slip { transform: none; }
}

/* Sources: their own section under the answer, each passage set as a quotation */
.rag-sources-container { margin: 22px 0 6px; padding-top: 4px; border-top: 1px solid rgba(143, 138, 130, 0.22); }
details.rag-sources-accordion {
    margin: 0 !important; padding: 0 !important; overflow: visible !important;
    background: transparent !important; border: none !important; border-radius: 0 !important;
}
details.rag-sources-accordion > summary {
    display: flex !important; align-items: baseline !important; gap: 10px !important; flex-wrap: wrap !important;
    padding: 12px 0 10px !important; cursor: pointer !important; list-style: none !important; user-select: none !important;
    color: #e8e8e3 !important; font-family: 'AHG', -apple-system, sans-serif !important;
}
details.rag-sources-accordion > summary::-webkit-details-marker { display: none !important; }
details.rag-sources-accordion > summary:focus-visible { outline: 2px solid #f04462; outline-offset: 2px; border-radius: 4px; }
.rag-sources-title-wrap { font-family: 'AG', Georgia, serif; font-size: 19px; font-weight: 700; letter-spacing: 0.005em; }
.rag-sources-chevron {
    display: inline-block !important; width: 10px !important; color: #8f8a82 !important; font-size: 16px !important;
    transition: transform 0.18s ease !important;
}
details.rag-sources-accordion[open] > summary .rag-sources-chevron { transform: rotate(90deg) !important; }
.src-summary { color: #8f8a82; font-size: 13px; font-weight: 500; }
ol.source-list,
.agent-response-text ol.source-list,
.agent-response-wrapper ol.source-list {
    display: flex !important; flex-direction: column !important; gap: 12px !important;
    margin: 4px 0 6px !important; padding: 0 !important; list-style: none !important;
}
.agent-response-text ol.source-list > li.rag-source-card { margin: 0 !important; }
.agent-response-text ol.source-list > li.rag-source-card.src-quote,
.rag-source-card.src-quote {
    position: relative; display: block; margin: 0 !important; padding: 18px 20px 14px 64px !important;
    border-radius: 12px; background: #1f1f1e; border: 1px solid rgba(143, 138, 130, 0.16);
    transition: background-color 0.3s ease, border-color 0.3s ease;
}
.rag-source-card.src-quote.is-cited { border-color: rgba(240, 68, 98, 0.28); }
.src-mark {
    position: absolute; top: 6px; left: 16px; color: #881337; font-family: 'AG', Georgia, serif;
    font-size: 72px; font-weight: 700; line-height: 1; user-select: none;
}
.rag-source-card.src-quote.is-cited .src-mark { color: #f04462; }
blockquote.rag-source-snippet {
    margin: 0 !important; padding: 0 !important; border: none !important; background: none !important;
    color: #d8d4cd; font-family: 'AG', Georgia, serif !important; font-size: 16px !important; font-style: normal !important;
    line-height: 1.6 !important; overflow-wrap: anywhere;
    display: -webkit-box; -webkit-line-clamp: 5; -webkit-box-orient: vertical; overflow: hidden;
}
.src-attrib {
    display: grid; grid-template-columns: auto minmax(0, 1fr) auto; align-items: baseline; gap: 4px 10px; margin-top: 10px;
    font-family: 'AHG', -apple-system, sans-serif; font-size: 12.5px; color: #8f8a82;
}
.src-attrib .src-num {
    display: inline-flex; align-items: center; justify-content: center; min-width: 20px; height: 20px; padding: 0 5px;
    border-radius: 6px; background: rgba(143, 138, 130, 0.16); color: #e8e8e3; font-weight: 700; font-variant-numeric: tabular-nums;
}
.rag-source-card.is-cited .src-attrib .src-num { background: rgba(240, 68, 98, 0.2); color: #ffb3c0; }
.src-attrib .src-where { min-width: 0; overflow-wrap: anywhere; }
.src-attrib .src-used { color: #f3a2b0; font-weight: 600; }
.rag-source-card.rag-source-card-highlight { background: rgba(136, 19, 55, 0.2); border-color: rgba(240, 68, 98, 0.55); }
@media (max-width: 640px) {
    .agent-response-text ol.source-list > li.rag-source-card.src-quote,
    .rag-source-card.src-quote { padding: 14px 14px 12px 46px !important; }
    .src-mark { left: 10px; font-size: 54px; }
    blockquote.rag-source-snippet { font-size: 15px !important; }
    .src-attrib { grid-template-columns: auto minmax(0, 1fr); }
    .src-attrib .src-used { grid-column: 2; }
}

/* RAG trace: summary line, why this setup, the pipeline, then numbered steps */
.rag-trace-summary { display: flex !important; align-items: baseline !important; gap: 10px !important; flex-wrap: wrap !important; }
.rag-trace-summary .trace-title { color: #e8e8e3; font-weight: 600; }
.rag-trace-summary .trace-sub { color: #8f8a82; font-weight: 500; font-size: 0.92em; }
.trace-plan { margin: 2px 0 12px; padding: 10px 12px; border-left: 2px solid #881337; background: rgba(255, 255, 255, 0.025); border-radius: 0 8px 8px 0; }
.trace-facts { display: flex; flex-wrap: wrap; gap: 4px 16px; margin-bottom: 6px; color: #8f8a82; font-family: 'AHG', -apple-system, sans-serif; font-size: 13px; }
.trace-facts b { color: #e8e8e3; font-weight: 600; }
ul.trace-why { margin: 0 !important; padding-left: 18px !important; color: #c9c5be; font-family: 'AHG', -apple-system, sans-serif; font-size: 13px; line-height: 1.5; }
ul.trace-why li { margin: 2px 0 !important; padding: 0 !important; font-family: 'AHG', -apple-system, sans-serif !important; font-size: 13px !important; color: #c9c5be !important; }
ol.trace-steps {
    margin: 10px 0 4px !important; padding: 0 !important; list-style: none !important; counter-reset: trace;
    display: flex; flex-direction: column; gap: 8px;
}
ol.trace-steps > li.trace-step {
    position: relative; margin: 0 !important; padding: 0 0 0 30px !important; counter-increment: trace;
    display: flex; flex-direction: column; gap: 2px; font-family: 'AHG', -apple-system, sans-serif !important;
}
ol.trace-steps > li.trace-step::before {
    content: counter(trace); position: absolute; left: 0; top: 1px; width: 20px; height: 20px; border-radius: 50%;
    display: inline-flex; align-items: center; justify-content: center; background: rgba(143, 138, 130, 0.16);
    color: #c9c5be; font-size: 11px; font-weight: 700; font-variant-numeric: tabular-nums;
}
ol.trace-steps > li.trace-step.is-active::before { background: rgba(240, 68, 98, 0.22); color: #ffb3c0; }
ol.trace-steps > li.trace-step.is-fallback::before { background: rgba(229, 186, 112, 0.2); color: #e5ba70; }
.trace-step-label { color: #e0ddd7; font-size: 14px !important; font-weight: 600; line-height: 1.45 !important; }
.trace-step-detail { color: #8f8a82; font-size: 13px; line-height: 1.45; }
li.trace-step.is-done .trace-step-label { color: #a8a39b; font-weight: 500; }
li.trace-step.is-active { flex-direction: row !important; align-items: center; gap: 8px !important; }
li.trace-step.is-active .rag-process-dot {
    position: absolute; left: 7px; top: 8px; width: 6px; height: 6px; border-radius: 50%; background: #f04462;
}
li.trace-step.is-active .rag-stage-text { color: #f1f1ee; font-size: 14px; font-weight: 600; line-height: 1.45; }
.rag-pipeline-steps { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin: 2px 0 4px; }
.rag-pipeline-step {
    padding: 2px 9px; border-radius: 999px; background: rgba(143, 138, 130, 0.14); color: #c9c5be;
    font-family: 'AHG', -apple-system, sans-serif; font-size: 12px; white-space: nowrap;
}
.rag-pipeline-arrow { color: #6f6a63; font-size: 13px; }

@media (prefers-reduced-motion: reduce) {
    .rag-citation-popover.evidence-slip, .rag-source-card, .rag-sources-chevron { transition: none !important; }
}

@media (prefers-reduced-motion: reduce) {
    .rag-stage-text,
    .animated-dots .dot {
        animation: none !important;
        opacity: 1 !important;
        background: none !important;
        -webkit-text-fill-color: #e2e8f0 !important;
    }
    .rag-stage-indicator {
        animation: none !important;
    }
    .rag-trace-live, .rag-trace-live .rag-process-step, .rag-trace-live .rag-process-active,
    .rag-trace-live .rag-process-dot, .rag-trace-final, .post-generation-item {
        animation: none !important;
    }
    .rag-trace-collapse-after .rag-trace-content {
        animation: none !important;
    }
}

.agent-response-text,
.agent-response-text p,
.agent-response-text li,
.agent-response-text td,
.agent-response-text th,
.agent-response-text blockquote,
.agent-response-text strong,
.agent-response-text em,
.agent-response-text b,
.agent-response-text i {
    font-family: 'AG', Georgia, serif !important;
}

.agent-response-text {
    font-size: 18.5px !important;
    line-height: 1.7 !important;
    letter-spacing: 0.01em !important;
}

.agent-response-text p {
    margin: 0.45em 0 0.8em !important;
}
.agent-response-text h1,
.agent-response-text h2,
.agent-response-text h3 {
    font-family: 'AG', Georgia, serif !important;
    color: #f4f4f5 !important;
    line-height: 1.25 !important;
    letter-spacing: -0.015em !important;
    margin: 1.05em 0 0.38em !important;
}
.agent-response-text h1 { font-size: 1.35em !important; }
.agent-response-text h2 { font-size: 1.2em !important; }
.agent-response-text h3 { font-size: 1.08em !important; }
.agent-response-text ul,
.agent-response-text ol {
    margin: 0.35em 0 0.85em !important;
    padding-left: 1.45em !important;
}
.agent-response-text li {
    padding-left: 0.12em !important;
    margin: 0.18em 0 !important;
}

.agent-response-text strong,
.agent-response-text b {
    font-weight: 700 !important;
}

.agent-response-text em,
.agent-response-text i {
    font-style: italic !important;
}

/* ===== Answer block v3: header, answer text, and one disclosure style for trace and sources ===== */
.agent-response-wrapper > div { gap: 14px !important; }
.agent-blob { width: 26px !important; height: 26px !important; margin-top: 1px !important; }
.agent-response-wrapper:has(.rag-working-counter[data-working-final]) .agent-blob { animation-play-state: paused !important; }
.ragscope-brand-anchor {
    display: flex !important; align-items: baseline !important; gap: 10px !important;
    height: 28px !important; margin: 0 0 14px !important; line-height: 28px !important; letter-spacing: 0 !important;
    font-family: 'AG', Georgia, serif !important; font-size: 21px !important; font-weight: 700 !important; color: #f2efe9 !important;
}
.ragscope-brand-anchor .brand-name { font: inherit !important; letter-spacing: -0.01em !important; }
.rag-working-counter {
    margin-left: 0 !important; color: #8f8a82 !important; font-family: 'AHG', -apple-system, sans-serif !important;
    font-size: 13px !important; font-weight: 500 !important;
}

.agent-response-text,
div[data-testid="stMainBlockContainer"] [data-testid="stMarkdownContainer"] .agent-response-text > p,
div[data-testid="stMainBlockContainer"] [data-testid="stMarkdownContainer"] .agent-response-text > ul li,
div[data-testid="stMainBlockContainer"] [data-testid="stMarkdownContainer"] .agent-response-text > ol li { font-size: 19px !important; line-height: 1.65 !important; }
div[data-testid="stMainBlockContainer"] [data-testid="stMarkdownContainer"] .agent-response-text > p { margin: 0 0 0.75em !important; color: #ece9e3 !important; }

/* Disclosure panel: the RAG trace and the sources share it */
details.rs-panel {
    margin: 0 0 18px !important; padding: 0 !important; overflow: hidden !important;
    border: 1px solid rgba(143, 138, 130, 0.22) !important; border-radius: 12px !important;
    background: #1f1f1e !important; box-shadow: none !important;
    font-family: 'AHG', -apple-system, BlinkMacSystemFont, sans-serif !important;
}
details.rs-panel > summary.rs-disc {
    display: flex !important; align-items: center !important; gap: 10px !important; flex-wrap: nowrap !important;
    min-height: 48px !important; margin: 0 !important; padding: 8px 10px 8px 14px !important;
    list-style: none !important; cursor: pointer !important; user-select: none !important;
    color: #e8e8e3 !important; transform: none !important; transition: background-color .15s ease !important;
    font-family: 'AHG', -apple-system, sans-serif !important; font-size: 14.5px !important;
}
details.rs-panel > summary.rs-disc::-webkit-details-marker { display: none !important; }
details.rs-panel > summary.rs-disc:hover { background: rgba(255, 255, 255, 0.03) !important; }
details.rs-panel > summary.rs-disc:focus-visible { outline: 2px solid #f04462 !important; outline-offset: -2px !important; border-radius: 12px !important; }
.rs-disc-icon {
    display: inline-flex !important; flex: 0 0 28px; align-items: center; justify-content: center;
    width: 28px; height: 28px; border-radius: 8px; background: rgba(136, 19, 55, 0.22); color: #f3a2b0;
}
.rs-disc-title { flex: 0 0 auto; font-weight: 600 !important; font-size: 14.5px !important; color: #e8e8e3 !important; }
.rs-disc-tags { display: flex; flex: 1 1 auto; min-width: 0; gap: 6px; overflow: hidden; flex-wrap: nowrap; }
.rs-tag {
    flex: 0 0 auto; padding: 2px 9px; border-radius: 999px; background: #2a2928; color: #b8b3ab;
    font-size: 12.5px !important; font-weight: 500; line-height: 1.6; white-space: nowrap;
}
.rs-disc-toggle {
    display: inline-flex !important; flex: 0 0 auto; align-items: center; gap: 7px; height: 30px; padding: 0 10px 0 12px;
    margin-left: auto; border: 1px solid rgba(143, 138, 130, 0.3); border-radius: 8px; color: #c9c5be;
    font-size: 12.5px; font-weight: 600;
}
.rs-disc-toggle::before { content: "Show"; }
details.rs-panel[open] > summary .rs-disc-toggle::before { content: "Hide"; }
.rs-disc-chev {
    width: 7px; height: 7px; margin-top: -3px; border-right: 1.6px solid currentColor; border-bottom: 1.6px solid currentColor;
    transform: rotate(45deg); transition: transform .16s ease;
}
details.rs-panel[open] > summary .rs-disc-chev { margin-top: 3px; transform: rotate(-135deg); }
details.rs-panel > summary.rs-disc:hover .rs-disc-toggle { border-color: rgba(240, 68, 98, 0.5); color: #fff; }

/* Trace body */
details.rag-trace-details.rs-panel .rag-trace-content {
    padding: 4px 16px 16px 52px !important; border-top: 1px solid rgba(143, 138, 130, 0.14) !important;
    color: #b8b3ab !important; font: 13.5px/1.55 'AHG', -apple-system, sans-serif !important;
}
.rag-trace-content .trace-plan { margin: 12px 0 4px !important; padding: 0 !important; border: none !important; background: none !important; }
.rag-trace-content dl.trace-facts {
    display: grid !important; grid-template-columns: repeat(auto-fit, minmax(120px, max-content)); gap: 8px 32px;
    margin: 0 0 14px !important; padding: 0 !important;
}
.trace-fact dt { margin: 0; color: #8f8a82; font-size: 12px; font-weight: 500; }
.trace-fact dd { margin: 2px 0 0; color: #e8e8e3; font-size: 15px; font-weight: 600; font-variant-numeric: tabular-nums; }
.rag-trace-content .trace-label { margin: 14px 0 6px !important; color: #8f8a82 !important; font-size: 12px !important; font-weight: 600 !important; font-family: 'AHG', -apple-system, sans-serif !important; }
.rag-trace-content ul.trace-why { margin: 0 !important; padding-left: 16px !important; }
.rag-trace-content ul.trace-why li { margin: 3px 0 !important; color: #d6d2cb !important; font-size: 13.5px !important; line-height: 1.5 !important; }
.rag-trace-content ol.trace-steps {
    margin: 0 !important; padding: 0 !important; list-style: none !important; counter-reset: tstep;
    border-left: 1px solid rgba(143, 138, 130, 0.22); 
}
.rag-trace-content ol.trace-steps > li.trace-step {
    position: relative; display: grid !important; grid-template-columns: minmax(150px, 220px) minmax(0, 1fr); gap: 2px 18px;
    margin: 0 !important; padding: 7px 0 7px 22px !important; counter-increment: tstep;
    border-bottom: 1px solid rgba(143, 138, 130, 0.08);
}
.rag-trace-content ol.trace-steps > li.trace-step:last-child { border-bottom: none; }
.rag-trace-content ol.trace-steps > li.trace-step::before {
    content: counter(tstep) !important; position: absolute; left: -10px; top: 8px;
    display: flex; align-items: center; justify-content: center; width: 19px; height: 19px; border-radius: 50%;
    background: #2a2928; border: 1px solid rgba(143, 138, 130, 0.3); color: #c9c5be;
    font-size: 10.5px; font-weight: 700; font-variant-numeric: tabular-nums;
}
.rag-trace-content .trace-step-label { color: #e8e8e3 !important; font-weight: 600 !important; font-size: 13.5px !important; }
.rag-trace-content .trace-step-detail { color: #a8a39b !important; font-size: 13px !important; }
.rag-trace-content li.trace-step.is-fallback .trace-step-label { color: #e5ba70 !important; }
.rag-trace-content li.trace-step.is-active::before { background: #881337; border-color: #f04462; color: #fff; }
.rag-trace-content li.trace-step.is-active .rag-process-dot { display: none !important; }
.rag-trace-content ol.rag-process-list > li.trace-step { grid-template-columns: minmax(0, 1fr) !important; }
.rag-trace-content li.trace-step.is-active .rag-stage-text { color: #e8e8e3 !important; font-weight: 600; }

/* Sources */
.rag-sources-container { margin: 0 !important; padding: 0 !important; border-top: none !important; }
details.rag-sources-accordion.rs-panel > ol.source-list,
.agent-response-text details.rag-sources-accordion.rs-panel > ol.source-list {
    gap: 0 !important; margin: 0 !important; padding: 0 !important; border-top: 1px solid rgba(143, 138, 130, 0.14);
}
.agent-response-text ol.source-list > li.rag-source-card.src-quote,
.rag-source-card.src-quote {
    display: grid !important; grid-template-columns: 30px minmax(0, 1fr); gap: 0 12px;
    padding: 14px 16px 14px 14px !important; margin: 0 !important;
    border: none !important; border-bottom: 1px solid rgba(143, 138, 130, 0.12) !important; border-radius: 0 !important;
    background: transparent !important;
}
.agent-response-text ol.source-list > li.rag-source-card.src-quote:last-child { border-bottom: none !important; }
.rag-source-card.src-quote .src-mark {
    position: static !important; display: block; height: 30px; text-align: center;
    color: #6d2a3c !important; font-family: 'AG', Georgia, serif; font-size: 44px !important; line-height: 0.95 !important; font-weight: 700;
}
.rag-source-card.src-quote.is-cited .src-mark { color: #f04462 !important; }
.rag-source-card.src-quote.is-cited { background: rgba(136, 19, 55, 0.08) !important; }
.src-body { min-width: 0; }
.rag-source-card.src-quote blockquote.rag-source-snippet {
    color: #d8d4cd !important; font-size: 16px !important; line-height: 1.55 !important; -webkit-line-clamp: 3 !important;
}
.rag-source-card.src-quote .src-attrib {
    display: flex !important; align-items: center !important; flex-wrap: wrap !important; gap: 4px 8px !important; margin-top: 8px !important;
}
.rag-source-card.src-quote .src-attrib .src-num { min-width: 19px; height: 19px; font-size: 11px; border-radius: 5px; }
.rag-source-card.src-quote .src-attrib .src-num { flex: 0 0 auto; }
.rag-source-card.src-quote .src-attrib .src-where { flex: 1 1 0 !important; min-width: 0 !important; }
.rag-source-card.src-quote .src-attrib .src-used { flex: 0 0 auto; margin-left: 27px; }
.rag-source-card.src-quote .src-attrib .src-used {
    padding: 1px 8px; border-radius: 999px; background: rgba(240, 68, 98, 0.16); color: #f7b6c2 !important;
    font-size: 11.5px; font-weight: 600;
}
.rag-source-card.rag-source-card-highlight { background: rgba(136, 19, 55, 0.2) !important; }

@media (max-width: 640px) {
    .agent-response-text,
    div[data-testid="stMainBlockContainer"] [data-testid="stMarkdownContainer"] .agent-response-text > p,
    div[data-testid="stMainBlockContainer"] [data-testid="stMarkdownContainer"] .agent-response-text > ul li,
    div[data-testid="stMainBlockContainer"] [data-testid="stMarkdownContainer"] .agent-response-text > ol li { font-size: 17px !important; }
    .ragscope-brand-anchor { font-size: 19px !important; }
    details.rs-panel > summary.rs-disc { padding: 8px 8px 8px 10px !important; gap: 8px !important; }
    .rs-disc-tags .rs-tag:not(:first-child) { display: none; }
    .rs-disc-toggle { padding: 0 9px; }
    .rs-disc-toggle::before, details.rs-panel[open] > summary .rs-disc-toggle::before { content: none; }
    details.rag-trace-details.rs-panel .rag-trace-content { padding: 4px 12px 14px 22px !important; }
    .rag-trace-content ol.trace-steps > li.trace-step { grid-template-columns: minmax(0, 1fr); }
    .rag-trace-content dl.trace-facts { grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px 12px; }
    .trace-fact dd { font-size: 14px; }
    .agent-response-text ol.source-list > li.rag-source-card.src-quote,
    .rag-source-card.src-quote { grid-template-columns: 22px minmax(0, 1fr); gap: 0 8px; padding: 12px 12px 12px 10px !important; }
    .rag-source-card.src-quote .src-mark { font-size: 34px !important; }
    .rag-source-card.src-quote blockquote.rag-source-snippet { font-size: 15px !important; }
}
@media (prefers-reduced-motion: reduce) { .rs-disc-chev { transition: none; } }

.agent-response-text code,
.agent-response-text pre {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
    font-size: 14.5px !important;
}
</style>
<div class="agent-response-wrapper" style="
    padding: 24px 40px;
    background-image: url('data:image/svg+xml,%3csvg width=%22100%25%22 height=%22100%25%22 xmlns=%22http://www.w3.org/2000/svg%22%3e%3crect x=%220.75%22 y=%220.75%22 width=%22calc(100%25 - 1.5px)%22 height=%22calc(100%25 - 1.5px)%22 fill=%22none%22 rx=%2224%22 ry=%2224%22 stroke=%22%238f8a82%22 stroke-width=%221.5%22 stroke-dasharray=%224 8%22 /%3e%3c/svg%3e');
    border-radius: 24px;
    margin-bottom: 20px;
    margin-top: 0;
">
    <div style="display: flex; gap: 16px; align-items: flex-start;">
        <div class="agent-blob"></div>
        <div style="display: flex; flex-direction: column; width: 100%;">
            <div class="ragscope-brand-anchor">RAGscope</div>
            <div class="agent-response-text" style="font-family: 'AG', Georgia, serif; color: var(--st-text-color); font-size: 18.5px; line-height: 1.7; letter-spacing: 0.01em;">
"""


def render_agent_response_prefix(started_at_ms=None, worked_for_seconds=None):

    brand = '<div class="ragscope-brand-anchor"><span class="brand-name">RAGscope</span>'
    if started_at_ms is not None:
        counter = (
            f'<span class="rag-working-counter" data-working-start="{int(started_at_ms)}">'
            'Working for 0s</span>'
        )
    elif worked_for_seconds is not None:
        seconds = max(0, int(round(float(worked_for_seconds))))
        hours, rem = divmod(seconds, 3600)
        minutes, seconds = divmod(rem, 60)
        if hours:
            elapsed = f"{hours}h {minutes}m {seconds}s"
        elif minutes:
            elapsed = f"{minutes}m {seconds}s"
        else:
            elapsed = f"{seconds}s"
        counter = f'<span class="rag-working-counter" data-working-final="true">Worked for {elapsed}</span>'
    else:
        counter = ""
    return AGENT_RESPONSE_PREFIX.replace(
        '<div class="ragscope-brand-anchor">RAGscope</div>',
        brand + counter + '</div>',
    )

AGENT_RESPONSE_SUFFIX_STREAM = """</div>
</div>
</div>
</div>"""

DISABLE_SIDEBAR_STYLE = ""

__all__ = [
    "GLOBAL_NAV_ARROWS_HTML",
    "USER_CARD_HTML",
    "USER_CARD_JS",
    "AGENT_RESPONSE_PREFIX",
    "render_agent_response_prefix",
    "AGENT_RESPONSE_SUFFIX_STREAM",
    "DISABLE_SIDEBAR_STYLE",
]
