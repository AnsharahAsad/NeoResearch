const uploadZone      = document.getElementById('uploadZone');
const fileInput       = document.getElementById('fileInput');
const uploadStatus    = document.getElementById('uploadStatus');
const summarizeBtn    = document.getElementById('summarizeBtn');
const summaryOutput   = document.getElementById('summaryOutput');
const notesBtn        = document.getElementById('notesBtn');
const notesOutput     = document.getElementById('notesOutput');
const chatInput       = document.getElementById('chatInput');
const sendBtn         = document.getElementById('sendBtn');
const chatHistory     = document.getElementById('chatHistory');
const agentStatus     = document.getElementById('agentStatus');
const agentStatusText = document.getElementById('agentStatusText');

const API_BASE = '/api';

let documentReady = false;
let isBusy = false;

uploadZone.addEventListener('click', () => fileInput.click());

uploadZone.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        fileInput.click();
    }
});

uploadZone.addEventListener('dragover', (event) => {
    event.preventDefault();
    uploadZone.classList.add('dragover');
});

uploadZone.addEventListener('dragleave', () => {
    uploadZone.classList.remove('dragover');
});

uploadZone.addEventListener('drop', (event) => {
    event.preventDefault();
    uploadZone.classList.remove('dragover');

    const file = event.dataTransfer.files[0];
    if (file) handleUpload(file);
});

fileInput.addEventListener('change', (event) => {
    const file = event.target.files[0];
    if (file) handleUpload(file);
});

async function handleUpload(file) {
    if (!file.name.toLowerCase().endsWith('.pdf')) {
        setUploadStatus('Only PDF files are supported.', 'error');
        return;
    }

    const MAX_MB = 50;

    if (file.size > MAX_MB * 1024 * 1024) {
        setUploadStatus(`File too large. Maximum allowed size is ${MAX_MB} MB.`, 'error');
        return;
    }

    setBusy(true, 'Parsing PDF and building FAISS index...');
    setUploadStatus(`Uploading "${file.name}"...`, 'info');

    const formData = new FormData();
    formData.append('file', file);

    try {
        const response = await fetch(`${API_BASE}/upload-pdf?replace_existing=true`, {
            method: 'POST',
            body: formData,
        });

        const data = await safeJson(response);

        if (!response.ok) {
            throw new Error(data.detail || 'Upload failed.');
        }

        documentReady = true;

        summarizeBtn.disabled = false;
        notesBtn.disabled = false;
        chatInput.disabled = false;
        sendBtn.disabled = false;

        setUploadStatus(
            `${data.filename} processed. ${data.chunks_added} chunks indexed.`,
            'success'
        );

        appendSystemMessage(
            `Document loaded: ${data.filename}. You can now ask questions from this paper.`
        );

    } catch (error) {
        documentReady = false;
        setUploadStatus(error.message, 'error');
    } finally {
        setBusy(false);
        fileInput.value = '';
    }
}

sendBtn.addEventListener('click', sendMessage);

chatInput.addEventListener('keydown', (event) => {
    if (event.key === 'Enter') sendMessage();
});

async function sendMessage() {
    const question = chatInput.value.trim();

    if (!question || isBusy) return;

    if (!documentReady) {
        appendSystemMessage('Please upload a PDF before asking questions.');
        return;
    }

    appendMessage('user', question);
    chatInput.value = '';

    setBusy(true, 'Retrieving and validating answer...');

    try {
        const response = await fetch(`${API_BASE}/ask`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ question }),
        });

        const data = await safeJson(response);

        if (!response.ok) {
            throw new Error(data.detail || 'Could not generate an answer.');
        }

        appendAIMessage(data);

    } catch (error) {
        appendMessage('ai', `Error: ${error.message}`);
    } finally {
        setBusy(false);
        chatInput.focus();
    }
}

summarizeBtn.addEventListener('click', async () => {
    if (!documentReady || isBusy) return;

    setBusy(true, 'Generating summary...');
    summarizeBtn.disabled = true;

    summaryOutput.className = 'summary-box';
    summaryOutput.textContent = 'Generating summary from indexed document content...';

    try {
        const response = await fetch(`${API_BASE}/summarize`, { method: 'POST' });
        const data = await safeJson(response);

        if (!response.ok) {
            throw new Error(data.detail || 'Could not generate summary.');
        }

        summaryOutput.textContent = data.summary || 'No summary returned.';

    } catch (error) {
        summaryOutput.textContent = `Error: ${error.message}`;
    } finally {
        summarizeBtn.disabled = false;
        setBusy(false);
    }
});

notesBtn.addEventListener('click', async () => {
    if (!documentReady || isBusy) return;

    setBusy(true, 'Generating research notes...');
    notesBtn.disabled = true;

    notesOutput.className = 'notes-box';
    notesOutput.textContent = 'Structuring notes from indexed document content...';

    try {
        const response = await fetch(`${API_BASE}/notes`, { method: 'POST' });
        const data = await safeJson(response);

        if (!response.ok) {
            throw new Error(data.detail || 'Could not generate notes.');
        }

        notesOutput.textContent = data.notes || 'No notes returned.';

    } catch (error) {
        notesOutput.textContent = `Error: ${error.message}`;
    } finally {
        notesBtn.disabled = false;
        setBusy(false);
    }
});

function appendMessage(sender, text) {
    const message = document.createElement('div');
    message.className = `msg ${sender}`;
    message.textContent = text;

    chatHistory.appendChild(message);
    scrollChat();
}

function appendSystemMessage(text) {
    const message = document.createElement('div');
    message.className = 'msg system';
    message.textContent = text;

    chatHistory.appendChild(message);
    scrollChat();
}

function appendAIMessage(data) {
    const message = document.createElement('div');
    message.className = 'msg ai';

    const answer = document.createElement('div');
    answer.className = 'answer';
    answer.textContent = data.answer || 'No answer returned.';
    message.appendChild(answer);

    const meta = document.createElement('div');
    meta.className = 'answer-meta';

    const confidenceValue =
        typeof data.confidence === 'number'
            ? Math.round(data.confidence * 100)
            : null;

    if (confidenceValue !== null) {
        const confidence = document.createElement('span');
        confidence.className = getConfidenceClass(confidenceValue);
        confidence.textContent = `Confidence: ${confidenceValue}%`;
        meta.appendChild(confidence);
    }

    const label = data.confidence_label || getFallbackLabel(confidenceValue);

    const validity = document.createElement('span');
    validity.className = getLabelClass(label);
    validity.textContent = label;
    meta.appendChild(validity);

    message.appendChild(meta);

    if (Array.isArray(data.sources) && data.sources.length) {
        const sources = document.createElement('div');
        sources.className = 'citations';

        const title = document.createElement('strong');
        title.textContent = 'Sources';
        sources.appendChild(title);

        data.sources.forEach((source) => {
            const item = document.createElement('span');
            item.className = 'citation-item';
            item.textContent = source;
            sources.appendChild(item);
        });

        message.appendChild(sources);
    }

    chatHistory.appendChild(message);
    scrollChat();
}

function getFallbackLabel(confidence) {
    if (confidence === null) return 'Needs Review';
    if (confidence >= 80) return 'Highly Grounded';
    if (confidence >= 60) return 'Grounded';
    if (confidence >= 35) return 'Partially Grounded';
    return 'Needs Review';
}

function getConfidenceClass(confidence) {
    if (confidence >= 80) return 'badge badge-high';
    if (confidence >= 60) return 'badge badge-good';
    if (confidence >= 35) return 'badge badge-partial';
    return 'badge badge-low';
}

function getLabelClass(label) {
    const normalized = label.toLowerCase();

    if (normalized.includes('highly')) return 'badge badge-high';
    if (normalized === 'grounded') return 'badge badge-good';
    if (normalized.includes('partial')) return 'badge badge-partial';
    return 'badge badge-low';
}

function setBusy(value, text = 'Working...') {
    isBusy = value;

    agentStatus.classList.toggle('hidden', !value);
    agentStatusText.textContent = text;

    if (documentReady) {
        chatInput.disabled = value;
        sendBtn.disabled = value;
    }
}

function setUploadStatus(text, type) {
    uploadStatus.textContent = text;
    uploadStatus.className = `status-indicator ${type}`;
}

async function safeJson(response) {
    try {
        return await response.json();
    } catch {
        return {};
    }
}

function scrollChat() {
    chatHistory.scrollTop = chatHistory.scrollHeight;
}