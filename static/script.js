let chatHistory = [];
let selectedFiles = [];
let currentMode = 'chat';
let selectedStyle = 'arknights';
let selectedModel = localStorage.getItem('selectedModel') || 'base';
let strengthValue = parseFloat(localStorage.getItem('strengthValue') || '0.75');
let isUploading = false;

function setMode(mode) {
    currentMode = mode;
    document.querySelectorAll('.mode-option').forEach(el => el.classList.remove('active'));
    
    const styleToolbar = document.querySelector('.style-toolbar');

    if (mode === 'chat') {
        document.getElementById('modeChat').classList.add('active');
        document.getElementById('userInput').placeholder = "Send a message...";
        if (styleToolbar) styleToolbar.style.display = 'none';
    } else {
        document.getElementById('modeImage').classList.add('active');
        document.getElementById('userInput').placeholder = "Describe the image you want to generate...";
        if (styleToolbar) styleToolbar.style.display = 'flex';
    }
}

function setStyle(style) {
    selectedStyle = style;
    localStorage.setItem('selectedStyle', style);
    document.querySelectorAll('.style-chip').forEach(btn => {
        const isActive = btn.dataset.style === style;
        btn.classList.toggle('active', isActive);
    });
}

function setSendEnabled(enabled) {
    const sendBtn = document.querySelector('.send-btn');
    const input = document.getElementById('userInput');
    if (sendBtn) {
        sendBtn.disabled = !enabled;
        sendBtn.classList.toggle('disabled', !enabled);
    }
    if (input) {
        input.disabled = !enabled && isUploading;
    }
}

function updateStrengthValue(value) {
    strengthValue = parseFloat(value);
    localStorage.setItem('strengthValue', strengthValue.toString());
    const display = document.getElementById('strengthValue');
    const slider = document.getElementById('strengthSlider');
    if (display) display.textContent = strengthValue.toFixed(2);
    if (slider && slider.value !== value) slider.value = value;
}

function getStrengthValue() {
    return Math.min(1, Math.max(0, strengthValue || 0.75));
}

function showUploadProgress() {
    document.querySelectorAll('.upload-progress').forEach(bar => {
        bar.style.opacity = 1;
    });
}

function updateUploadProgress(percent) {
    document.querySelectorAll('.upload-progress').forEach(bar => {
        const inner = bar.querySelector('.upload-progress-bar');
        if (!inner) return;
        if (percent === null || percent === undefined) {
            inner.style.width = '25%';
            inner.classList.add('indeterminate');
        } else {
            inner.classList.remove('indeterminate');
            inner.style.width = `${Math.min(100, percent)}%`;
        }
    });
}

function resetUploadProgress() {
    document.querySelectorAll('.upload-progress').forEach(bar => {
        bar.style.opacity = 0;
        const inner = bar.querySelector('.upload-progress-bar');
        if (inner) inner.style.width = '0%';
    });
}

function clearSelectedFilesUI() {
    selectedFiles = [];
    const previewArea = document.getElementById('previewArea');
    if (previewArea) {
        previewArea.innerHTML = '';
    }
}

// Load history from local storage on startup
window.onload = function() {
    const savedHistory = localStorage.getItem('chatHistory');
    if (savedHistory) {
        chatHistory = JSON.parse(savedHistory);
        // Rebuild UI from history
        if (chatHistory.length > 0) {
            const welcomeScreen = document.getElementById('welcomeScreen');
            if (welcomeScreen) welcomeScreen.style.display = 'none';
            
            chatHistory.forEach(msg => {
                // Pass existing ID if available, or let it generate (but better to keep IDs if we had them)
                // For simplicity in this version, we just re-render. 
                // If we want to preserve exact IDs for "Copy" button to work with exact same ID, we should store it.
                // Let's assume msg.id exists if we saved it properly.
                addMessage(msg.role, msg.content, [], msg.id); 
            });
        }
    }
    
    const savedSidebar = localStorage.getItem('sidebarHistory');
    if (savedSidebar) {
        const sidebarItems = JSON.parse(savedSidebar);
        // Reverse to show newest first if we prepend, or just iterate.
        // Our addSidebarItemToUI prepends, so we should iterate in reverse order of creation (oldest first) 
        // so that newest ends up on top? 
        // Actually savedSidebar is likely [newest, ..., oldest].
        // If we iterate [newest, ..., oldest] and prepend, oldest will be at top.
        // So we should iterate in reverse: [oldest, ..., newest] -> prepend -> newest at top.
        for (let i = sidebarItems.length - 1; i >= 0; i--) {
            addSidebarItemToUI(sidebarItems[i].text, sidebarItems[i].id);
        }
    }

    const savedStyle = localStorage.getItem('selectedStyle');
    if (savedStyle) {
        selectedStyle = savedStyle;
    }
    const modelSelect = document.getElementById('modelSelect');
    if (modelSelect) {
        modelSelect.value = selectedModel;
        modelSelect.addEventListener('change', (e) => {
            selectedModel = e.target.value;
            localStorage.setItem('selectedModel', selectedModel);
        });
    }

    const strengthSlider = document.getElementById('strengthSlider');
    if (strengthSlider) {
        strengthSlider.value = strengthValue;
        updateStrengthValue(strengthValue);
    }

    setSendEnabled(true);
    setStyle(selectedStyle);
    setMode(currentMode);
};

function saveHistory() {
    localStorage.setItem('chatHistory', JSON.stringify(chatHistory));
}

function saveSidebar(text, id) {
    let sidebarItems = JSON.parse(localStorage.getItem('sidebarHistory') || '[]');
    // Avoid duplicates or just add new? For now, simple list.
    sidebarItems.unshift({text: text, id: id});
    // Limit sidebar items?
    if (sidebarItems.length > 50) sidebarItems = sidebarItems.slice(0, 50);
    localStorage.setItem('sidebarHistory', JSON.stringify(sidebarItems));
}

function updateSidebarHistory(text, msgId) {
    // Only add to sidebar if it's a new conversation start? 
    // Or every message? Usually sidebar is "Chats".
    // Since we don't have real "Sessions", we'll just add the first message of the session?
    // But here we have a single continuous history.
    // User asked for "History persistence".
    // Let's just add every user message to sidebar for navigation as requested "Click history to locate".
    saveSidebar(text, msgId);
    addSidebarItemToUI(text, msgId);
}

function addSidebarItemToUI(text, msgId) {
    const historyList = document.getElementById('historyList');
    const item = document.createElement('div');
    item.className = 'new-chat-btn'; // Reuse style
    item.style.border = 'none';
    item.style.marginBottom = '5px';
    item.style.padding = '8px';
    item.style.fontSize = '0.9rem';
    item.innerHTML = `<i class="fa-regular fa-message"></i> ${text.substring(0, 20)}${text.length > 20 ? '...' : ''}`;
    item.onclick = function() {
        const msgEl = document.getElementById(msgId);
        if (msgEl) {
            msgEl.scrollIntoView({behavior: 'smooth', block: 'center'});
            // Highlight effect
            msgEl.style.transition = 'background-color 0.5s';
            const originalBg = getComputedStyle(msgEl).backgroundColor; // Get computed style
            msgEl.style.backgroundColor = 'rgba(255,255,255,0.1)';
            setTimeout(() => {
                msgEl.style.backgroundColor = originalBg;
            }, 1000);
        }
    };
    historyList.prepend(item);
}

function autoResize(textarea) {
    textarea.style.height = 'auto';
    textarea.style.height = textarea.scrollHeight + 'px';
}

function getFileIcon(filename) {
    const ext = filename.split('.').pop().toLowerCase();
    if (['pdf'].includes(ext)) return '<i class="fa-solid fa-file-pdf" style="color: #e74c3c;"></i>';
    if (['doc', 'docx'].includes(ext)) return '<i class="fa-solid fa-file-word" style="color: #3498db;"></i>';
    if (['xls', 'xlsx', 'csv'].includes(ext)) return '<i class="fa-solid fa-file-excel" style="color: #2ecc71;"></i>';
    if (['ppt', 'pptx'].includes(ext)) return '<i class="fa-solid fa-file-powerpoint" style="color: #e67e22;"></i>';
    if (['txt', 'md', 'log'].includes(ext)) return '<i class="fa-solid fa-file-lines" style="color: #95a5a6;"></i>';
    if (['py', 'js', 'html', 'css', 'json', 'java', 'cpp'].includes(ext)) return '<i class="fa-solid fa-file-code" style="color: #f1c40f;"></i>';
    if (['jpg', 'jpeg', 'png', 'gif', 'webp'].includes(ext)) return '<i class="fa-solid fa-file-image" style="color: #9b59b6;"></i>';
    if (['zip', 'rar', '7z', 'tar', 'gz'].includes(ext)) return '<i class="fa-solid fa-file-zipper" style="color: #34495e;"></i>';
    return '<i class="fa-solid fa-file" style="color: #7f8c8d;"></i>';
}

function handleFiles(files) {
    const previewArea = document.getElementById('previewArea');
    
    for (let file of files) {
        const fileId = 'file-' + Date.now() + '-' + Math.floor(Math.random() * 10000);
        selectedFiles.push({ file, id: fileId });
        
        const div = document.createElement('div');
        div.className = 'preview-item';
        div.dataset.fileId = fileId;
        
        if (file.type.startsWith('image/')) {
            const img = document.createElement('img');
            img.src = URL.createObjectURL(file);
            div.appendChild(img);
        } else {
            div.innerHTML = `${getFileIcon(file.name)} ${file.name}`;
        }

        const progress = document.createElement('div');
        progress.className = 'upload-progress';
        progress.innerHTML = '<div class="upload-progress-bar"></div>';
        div.appendChild(progress);
        
        const removeBtn = document.createElement('div');
        removeBtn.className = 'remove-btn';
        removeBtn.innerHTML = '×';
        removeBtn.onclick = () => {
            if (isUploading) return;
            selectedFiles = selectedFiles.filter(f => f.id !== fileId);
            div.remove();
        };
        div.appendChild(removeBtn);
        
        previewArea.appendChild(div);
    }
}

async function sendMessage(textOverride = null) {
    if (isUploading) return;

    const input = document.getElementById('userInput');
    const text = textOverride || input.value.trim();
    
    if (!text && selectedFiles.length === 0) return;
    
    const filesSnapshot = [...selectedFiles];
    
    const welcomeScreen = document.getElementById('welcomeScreen');
    if (welcomeScreen) welcomeScreen.style.display = 'none';
    
    if (!textOverride) {
        input.value = '';
        input.style.height = 'auto';
    }
    
    const userMsgId = addMessage('user', text, filesSnapshot.map(f => f.file));
    
    const formData = new FormData();
    formData.append('text', text);
    formData.append('use_lora', selectedModel !== 'base');
    formData.append('mode', currentMode);
    formData.append('history', JSON.stringify(chatHistory));
    formData.append('style', currentMode === 'chat' ? 'auto' : selectedStyle);
    formData.append('strength', getStrengthValue());
    
    let imageAttached = false;
    filesSnapshot.forEach(({ file }) => {
        if (file.type.startsWith('image/') && !imageAttached) {
            formData.append('image', file);
            imageAttached = true;
        } else if (!file.type.startsWith('image/')) {
            formData.append('document', file);
        }
    });
    
    chatHistory.push({role: 'user', content: text, id: userMsgId});
    saveHistory();
    const sidebarText = text || '[Image Upload]';
    updateSidebarHistory(sidebarText, userMsgId);

    let placeholderContent = '<div class="typing-indicator"><span></span><span></span><span></span></div>';
    if (currentMode === 'image' || text.includes('draw') || text.includes('画') || text.includes('生成图片')) {
        placeholderContent = `
            <div class="image-generating-placeholder">
                <div class="particles">
                    <div class="particle" style="left: 20%; top: 80%; animation-delay: 0s;"></div>
                    <div class="particle" style="left: 50%; top: 60%; animation-delay: 1s;"></div>
                    <div class="particle" style="left: 80%; top: 70%; animation-delay: 2s;"></div>
                    <div class="particle" style="left: 30%; top: 40%; animation-delay: 1.5s;"></div>
                    <div class="particle" style="left: 70%; top: 30%; animation-delay: 0.5s;"></div>
                </div>
                <div class="gen-text"><i class="fa-solid fa-paintbrush"></i> Generating Image...</div>
            </div>
        `;
    }

    const botMsgId = addMessage('bot', placeholderContent);
    const botMsgContent = document.getElementById(botMsgId).querySelector('.message-content');
    let fullText = '';
    let isJsonResponse = false;
    let lastIndex = 0;

    isUploading = true;
    setSendEnabled(false);
    showUploadProgress();
    updateUploadProgress(0);

    try {
        const response = await fetch('/chat', {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }

        const contentType = response.headers.get('content-type');
        if (contentType && contentType.includes('application/json')) {
            const data = await response.json();
            finalizeResponse(data);
        } else {
            // Stream
            const reader = response.body.getReader();
            const decoder = new TextDecoder();
            botMsgContent.innerHTML = ''; // Clear placeholder
            fullText = '';

            while (true) {
                const { done, value } = await reader.read();
                if (done) break;
                const chunk = decoder.decode(value, { stream: true });
                fullText += chunk;
                botMsgContent.innerHTML = marked.parse(fullText);
                scrollToBottom();
            }
            // Final flush
            fullText += decoder.decode(); 
            botMsgContent.innerHTML = marked.parse(fullText);
            
            finalizeResponse({ type: 'text', content: fullText });
        }

    } catch (e) {
        botMsgContent.innerHTML = 'Error: ' + e.message;
        finalizeCleanup();
    }

    function finalizeResponse(data) {
        resetUploadProgress();
        isUploading = false;
        setSendEnabled(true);
        clearSelectedFilesUI();

        if (data && data.type === 'image') {
            const style = data.meta ? data.meta.style : 'Unknown';
            const imgHtml = `
                <div class="generated-image-container">
                    <div class="img-wrapper" onclick="openImageModal('data:image/png;base64,${data.data}')">
                        <img src="data:image/png;base64,${data.data}" alt="Generated Image" class="image-reveal">
                        <div class="img-overlay"><i class="fa-solid fa-magnifying-glass-plus"></i></div>
                        <div class="style-badge"><i class="fa-solid fa-palette"></i> ${style}</div>
                    </div>
                    <div class="img-controls">
                        <a href="data:image/png;base64,${data.data}" download="generated_image_${Date.now()}.png" class="download-btn">
                            <i class="fa-solid fa-download"></i> Download
                        </a>
                    </div>
                </div>
            `;
            botMsgContent.innerHTML = imgHtml;
            fullText = '[Image Generated]';
            chatHistory.push({role: 'assistant', content: fullText, id: botMsgId});
        } else if (data && data.type === 'error') {
            botMsgContent.innerHTML = data.message || 'Error occurred.';
            fullText = data.message || 'Error occurred.';
            chatHistory.push({role: 'assistant', content: fullText, id: botMsgId});
        } else {
            // Text response already handled in stream loop, just save history
            chatHistory.push({role: 'assistant', content: fullText, id: botMsgId});
        }

        saveHistory();
        addMessageActions(botMsgId, fullText);
    }

    function finalizeCleanup() {
        resetUploadProgress();
        isUploading = false;
        setSendEnabled(true);
        clearSelectedFilesUI();
    }
}

function openImageModal(src) {
    const modal = document.getElementById('imageModal');
    const modalImg = document.getElementById('modalImage');
    modal.style.display = "flex";
    modalImg.src = src;
}

function closeImageModal() {
    document.getElementById('imageModal').style.display = "none";
}

function addMessage(role, content, files = [], existingId = null) {
    const container = document.getElementById('chatContainer');
    const row = document.createElement('div');
    row.className = `message-row ${role}`;
    
    // Use a counter or random to ensure uniqueness even if called in same ms
    const id = existingId || ('msg-' + Date.now() + '-' + Math.floor(Math.random() * 10000));
    row.id = id;
    
    let fileHtml = '';
    if (files.length > 0) {
        files.forEach(f => {
            if (f.type.startsWith('image/')) {
                fileHtml += `<img src="${URL.createObjectURL(f)}" style="max-width: 200px; display: block; margin-bottom: 10px;">`;
            } else {
                fileHtml += `<div style="background: rgba(0,0,0,0.2); padding: 8px; margin-bottom: 5px; border-radius: 5px; display: flex; align-items: center; gap: 8px;">${getFileIcon(f.name)} ${f.name}</div>`;
            }
        });
    }
    
    // If content is marked markdown, parse it? 
    // The streaming does it incrementally. 
    // If reloading history, we should parse it.
    let displayContent = content;
    if (role === 'assistant' && content !== '[Image Generated]' && !content.includes('<div')) {
         // Simple check to avoid re-parsing HTML placeholders
         // But marked.parse might mess up HTML if not careful.
         // Ideally we store raw text and rendered HTML separately or just re-render.
         // For now, let's just re-render if it looks like text.
         displayContent = marked.parse(content);
    }

    row.innerHTML = `
        <div class="message-content-box">
            <div class="message-bubble-row">
                <div class="avatar"><i class="fa-solid ${role === 'user' ? 'fa-user' : 'fa-robot'}"></i></div>
                <div class="message-bubble">
                    <div class="message-content">${fileHtml}${displayContent}</div>
                </div>
            </div>
            ${role === 'bot' ? '<div class="message-actions"></div>' : ''}
        </div>
    `;
    
    container.appendChild(row);
    scrollToBottom();
    
    // If reloading history, add actions
    if (existingId && role === 'assistant') {
        addMessageActions(id, content);
    }
    
    return id;
}

function addMessageActions(msgId, content) {
    const msgRow = document.getElementById(msgId);
    if (!msgRow) return;
    const actionsDiv = msgRow.querySelector('.message-actions');
    if (!actionsDiv) return;
    
    actionsDiv.innerHTML = `
        <div class="action-btn" onclick="copyToClipboard('${msgId}')"><i class="fa-regular fa-copy"></i> Copy</div>
        <div class="action-btn" onclick="regenerateResponse()"><i class="fa-solid fa-rotate-right"></i> Regenerate</div>
    `;
}

function copyToClipboard(msgId) {
    const msgRow = document.getElementById(msgId);
    const content = msgRow.querySelector('.message-content').innerText;
    navigator.clipboard.writeText(content).then(() => {
        alert('Copied to clipboard!');
    });
}

function regenerateResponse() {
    // Find last user message
    const history = chatHistory;
    if (history.length > 0) {
        const lastUserMsg = history.slice().reverse().find(m => m.role === 'user');
        if (lastUserMsg) {
            sendMessage(lastUserMsg.content);
        }
    }
}

function scrollToBottom() {
    const container = document.getElementById('chatContainer');
    container.scrollTop = container.scrollHeight;
}

function startNewChat() {
    chatHistory = [];
    localStorage.removeItem('chatHistory');
    // We might want to keep sidebar history even if we clear chat view?
    // User said "New Chat" clears everything usually.
    // But sidebar is usually "History".
    // If we clear sidebarHistory, we lose all history navigation.
    // So let's ONLY clear the current chat view and chatHistory variable.
    // But wait, if we reload, it will load from localStorage 'chatHistory'.
    // So we MUST clear 'chatHistory' in localStorage if we want "New Chat" to be empty on reload.
    // Sidebar history should probably persist?
    // Let's keep sidebar history.
    
    document.getElementById('chatContainer').innerHTML = `
        <div class="welcome-screen" id="welcomeScreen">
            <h1>MiniPocket SNAP 5.2</h1>
            <p>Your Multimodal AI Assistant</p>
            <div class="capabilities">
                <div class="cap-card" onclick="document.getElementById('userInput').focus()"><i class="fa-solid fa-pen-nib"></i> Text Generation</div>
                <div class="cap-card" onclick="setMode('image');document.getElementById('userInput').focus()"><i class="fa-solid fa-image"></i> Image Creation</div>
                <div class="cap-card" onclick="document.getElementById('fileInput').click()"><i class="fa-solid fa-eye"></i> Visual Understanding</div>
                <div class="cap-card" onclick="document.getElementById('fileInput').click()"><i class="fa-solid fa-file-alt"></i> Document Analysis</div>
            </div>
        </div>
    `;
}

// Enter key to send
document.getElementById('userInput').addEventListener('keydown', function(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
    }
});
