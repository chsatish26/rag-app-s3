/* =====================================================================
   RAG Chatbot — Frontend Application
   ===================================================================== */

// Detect base path for SageMaker proxy compatibility
const BASE = (() => {
  const path = window.location.pathname;
  const proxyMatch = path.match(/^(.*\/proxy\/\d+)\/?/);
  return proxyMatch ? proxyMatch[1] : '';
})();

const API = {
  config:       `${BASE}/api/config`,
  upload:       `${BASE}/api/upload`,
  s3List:       `${BASE}/api/s3/list`,
  s3Load:       `${BASE}/api/s3/load`,
  chat:         `${BASE}/api/chat`,
  historyClear: `${BASE}/api/history/clear`,
  indexClear:   `${BASE}/api/index/clear`,
};

let isLoading = false;
// Safe store for citations — keyed by message ID, never embedded in HTML
const citationsStore = {};

// ── Init ──────────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  refreshConfig();
  setupDropZone();
  setupFileInput();

  // Wire up citation modal close button safely here (not in HTML onclick)
  const modalOverlay = document.getElementById('citationModal');
  const modalClose   = document.getElementById('citationModalClose');
  if (modalOverlay) modalOverlay.addEventListener('click', (e) => {
    if (e.target === modalOverlay) closeCitationModal();
  });
  if (modalClose) modalClose.addEventListener('click', () => closeCitationModal());
});

// ── Config ────────────────────────────────────────────────────────────────────
async function refreshConfig() {
  try {
    const data = await apiFetch(API.config);
    document.getElementById('cfgProvider').textContent    = data.provider;
    document.getElementById('cfgModel').textContent       = data.model;
    document.getElementById('cfgEmbeddings').textContent  = `${data.embeddings_provider}: ${data.embeddings_model}`;
    document.getElementById('cfgChunk').textContent       = data.chunk_size;
    document.getElementById('cfgTopK').textContent        = data.top_k;
    document.getElementById('headerModel').textContent    = data.model;

    const s3Status = document.getElementById('s3BucketStatus');
    if (s3Status) {
      if (data.s3_configured) {
        s3Status.textContent = `Bucket: ${data.s3_bucket}`;
        s3Status.style.color = 'var(--green)';
      } else {
        s3Status.textContent = 'Not configured — set S3_BUCKET_NAME in .env';
        s3Status.style.color = 'var(--red)';
      }
    }
    renderIndexedFiles(data.indexed_files || []);
  } catch (e) {
    setStatus('Config error', 'red');
    console.error('Config error:', e);
  }
}

function renderIndexedFiles(files) {
  const el = document.getElementById('indexedFiles');
  if (!files || files.length === 0) {
    el.innerHTML = '<div class="empty-state-sm">No documents indexed yet</div>';
    return;
  }
  el.innerHTML = files.map(f => `
    <div class="indexed-item">
      <span class="indexed-name" title="${escapeHtml(f.filename)}">📄 ${escapeHtml(f.filename)}</span>
      <span class="indexed-chunks">${f.chunks} chunks</span>
    </div>`).join('');
}

// ── Sidebar ───────────────────────────────────────────────────────────────────
function toggleSidebar() {
  document.getElementById('sidebar').classList.toggle('collapsed');
}

function switchTab(tab, btn) {
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.add('hidden'));
  btn.classList.add('active');
  document.getElementById(`tab${tab.charAt(0).toUpperCase() + tab.slice(1)}`).classList.remove('hidden');
}

// ── File Upload ───────────────────────────────────────────────────────────────
function setupDropZone() {
  const zone = document.getElementById('dropZone');
  zone.addEventListener('click', () => document.getElementById('fileInput').click());
  zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('dragging'); });
  zone.addEventListener('dragleave', () => zone.classList.remove('dragging'));
  zone.addEventListener('drop', e => {
    e.preventDefault();
    zone.classList.remove('dragging');
    uploadFiles(Array.from(e.dataTransfer.files));
  });
}

function setupFileInput() {
  document.getElementById('fileInput').addEventListener('change', e => {
    uploadFiles(Array.from(e.target.files));
    e.target.value = '';
  });
}

async function uploadFiles(files) {
  if (!files.length) return;
  for (const file of files) {
    showToast(`Uploading ${file.name}…`, 'info');
    setStatus('Uploading...', 'yellow');
    const formData = new FormData();
    formData.append('file', file);
    try {
      const res  = await fetch(API.upload, { method: 'POST', body: formData, credentials: 'include' });
      const data = await res.json();
      if (data.success) {
        showToast(`✓ ${file.name} indexed — ${data.chunks} chunks`, 'success');
        refreshConfig();
      } else {
        showToast(`✗ ${data.error}`, 'error');
      }
    } catch (e) {
      showToast(`✗ Upload failed: ${e.message}`, 'error');
    }
  }
  setStatus('Ready', 'green');
}

// ── S3 Browser ────────────────────────────────────────────────────────────────
async function listS3Documents() {
  const listEl      = document.getElementById('s3FileList');
  const prefixInput = document.getElementById('s3PrefixInput');
  const prefix      = prefixInput ? prefixInput.value.trim() : '';

  listEl.classList.remove('hidden');
  listEl.innerHTML = '<div class="upload-progress"><div class="spinner"></div> Connecting to S3…</div>';

  try {
    const url  = prefix ? `${API.s3List}?prefix=${encodeURIComponent(prefix)}` : API.s3List;
    const data = await apiFetch(url);

    if (!data.success) {
      listEl.innerHTML = `
        <div class="s3-error-box">
          <div class="s3-error-title">⚠ S3 Error</div>
          <div class="s3-error-msg">${escapeHtml(data.error)}</div>
          <div class="s3-error-hint">Check S3_BUCKET_NAME in your .env file.</div>
        </div>`;
      return;
    }

    if (!data.files || data.files.length === 0) {
      listEl.innerHTML = `
        <div class="s3-info-box">
          <div>📂 Bucket: <strong>${escapeHtml(data.bucket)}</strong></div>
          <div>Prefix: <code>${escapeHtml(data.prefix || '(root)')}</code></div>
          <div style="margin-top:6px;color:var(--text-muted)">No supported documents found.</div>
        </div>`;
      return;
    }

    listEl.innerHTML = `
      <div class="s3-info-box" style="margin-bottom:8px">
        📂 <strong>${escapeHtml(data.bucket)}</strong> — ${data.count} file(s) found
      </div>
      ${data.files.map(f => `
        <div class="s3-file-item">
          <span class="s3-file-icon">${fileIcon(f.filename)}</span>
          <span class="s3-file-name" title="${escapeHtml(f.key)}">${escapeHtml(f.filename)}</span>
          <span class="s3-file-size">${formatBytes(f.size)}</span>
          <button class="btn-load-s3" data-key="${escapeHtml(f.key)}">Load</button>
        </div>`).join('')}`;

    listEl.querySelectorAll('.btn-load-s3').forEach(btn => {
      btn.addEventListener('click', () => loadS3File(btn.dataset.key, btn));
    });
  } catch (e) {
    listEl.innerHTML = `<div class="s3-error-box"><div class="s3-error-title">⚠ Error</div><div class="s3-error-msg">${escapeHtml(e.message)}</div></div>`;
  }
}

async function loadS3File(key, btn) {
  btn.disabled    = true;
  btn.textContent = '…';
  showToast(`Loading ${key.split('/').pop()} from S3…`, 'info');
  setStatus('Indexing...', 'yellow');
  try {
    const data = await apiFetch(API.s3Load, { method: 'POST', body: { key } });
    if (data.success) {
      showToast(`✓ Indexed ${data.chunks} chunks from ${data.filename}`, 'success');
      btn.textContent  = '✓ Done';
      btn.style.color  = 'var(--green)';
      refreshConfig();
    } else {
      showToast(`✗ ${data.error}`, 'error');
      btn.disabled    = false;
      btn.textContent = 'Load';
    }
  } catch (e) {
    showToast(`✗ ${e.message}`, 'error');
    btn.disabled    = false;
    btn.textContent = 'Load';
  }
  setStatus('Ready', 'green');
}

function fileIcon(filename) {
  const ext   = filename.split('.').pop().toLowerCase();
  const icons = { pdf:'📄', docx:'📝', doc:'📝', pptx:'📊', txt:'📃', md:'📃', xlsx:'📊', csv:'📊' };
  return icons[ext] || '📄';
}

// ── Chat ──────────────────────────────────────────────────────────────────────
function handleKeyDown(e) {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
}

function autoResize(el) {
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 160) + 'px';
}

function useChip(el) {
  const input  = document.getElementById('questionInput');
  input.value  = el.textContent;
  autoResize(input);
  input.focus();
}

async function sendMessage() {
  if (isLoading) return;
  const input    = document.getElementById('questionInput');
  const question = input.value.trim();
  if (!question) return;

  input.value = '';
  autoResize(input);

  const welcome = document.getElementById('welcomeScreen');
  if (welcome) welcome.style.display = 'none';

  appendUserMessage(question);
  const typingId = appendTypingIndicator();
  isLoading = true;
  setLoading(true);
  setStatus('Thinking...', 'yellow');

  try {
    const data = await apiFetch(API.chat, { method: 'POST', body: { question } });
    removeTypingIndicator(typingId);
    if (data.success) {
      appendDualAnswer(data);
      setStatus('Ready', 'green');
    } else {
      appendError(data.error || 'Unknown error');
      setStatus('Error', 'red');
    }
  } catch (e) {
    removeTypingIndicator(typingId);
    appendError(e.message);
    setStatus('Error', 'red');
  } finally {
    isLoading = false;
    setLoading(false);
    scrollToBottom();
  }
}

function appendUserMessage(text) {
  const container = document.getElementById('messagesContainer');
  const group     = document.createElement('div');
  group.className = 'message-group';
  group.innerHTML = `<div class="user-message"><div class="user-bubble">${escapeHtml(text)}</div></div>`;
  container.appendChild(group);
  scrollToBottom();
}

function appendTypingIndicator() {
  const container = document.getElementById('messagesContainer');
  const id        = 'typing-' + Date.now();
  const el        = document.createElement('div');
  el.id           = id;
  el.className    = 'typing-indicator';
  el.innerHTML    = '<div class="typing-dots"><span></span><span></span><span></span></div><span>Generating responses…</span>';
  container.appendChild(el);
  scrollToBottom();
  return id;
}

function removeTypingIndicator(id) {
  const el = document.getElementById(id);
  if (el) el.remove();
}

// ── Dual Answer — Citations Fix ───────────────────────────────────────────────
function appendDualAnswer(data) {
  const container   = document.getElementById('messagesContainer');
  const citations   = Array.isArray(data.citations) ? data.citations : [];
  const hasCitations = citations.length > 0;

  // Store citations in a JS object — NEVER embed in HTML attributes
  const msgId = 'msg-' + Date.now() + '-' + Math.random().toString(36).slice(2);
  citationsStore[msgId] = citations;

  // Build wrapper
  const group     = document.createElement('div');
  group.className = 'message-group';

  // Build inner HTML — avoid any dynamic class/attribute inside template that could break
  const dual = document.createElement('div');
  dual.className = 'dual-answer';

  // ── LLM card ──
  const llmCard = document.createElement('div');
  llmCard.className = 'answer-card';
  llmCard.innerHTML =
    '<div class="answer-header">' +
      '<div class="answer-label llm-label"><span class="icon">🤖</span> LLM Response</div>' +
      '<span style="font-size:10px;color:var(--text-muted)">No document context used</span>' +
    '</div>' +
    '<div class="answer-body">' + formatAnswer(data.llm_answer) + '</div>' +
    '<div class="answer-metrics">' +
      '<div class="metric-pill"><span>In</span><span class="val tokens">' + data.llm_metrics.input_tokens + ' tok</span></div>' +
      '<div class="metric-pill"><span>Out</span><span class="val tokens">' + data.llm_metrics.output_tokens + ' tok</span></div>' +
      '<div class="metric-pill"><span>Cost</span><span class="val cost">$' + data.llm_metrics.total_cost_usd + '</span></div>' +
      '<div class="metric-pill"><span>⏱</span><span class="val">' + data.llm_metrics.response_time_sec + 's</span></div>' +
    '</div>';

  // ── RAG card ──
  const ragCard = document.createElement('div');
  ragCard.className = 'answer-card rag-card';

  const ragHeader = document.createElement('div');
  ragHeader.className = 'answer-header';
  ragHeader.innerHTML =
    '<div class="answer-label rag-label"><span class="icon">📚</span> RAG Response</div>' +
    '<span style="font-size:10px;color:var(--green)">' +
      (hasCitations ? citations.length + ' sources' : 'No docs found') +
    '</span>';

  const ragBody = document.createElement('div');
  ragBody.className = 'answer-body';
  ragBody.innerHTML = formatAnswer(data.rag_answer);

  const ragMetrics = document.createElement('div');
  ragMetrics.className = 'answer-metrics';
  ragMetrics.innerHTML =
    '<div class="metric-pill"><span>In</span><span class="val tokens">' + data.rag_metrics.input_tokens + ' tok</span></div>' +
    '<div class="metric-pill"><span>Out</span><span class="val tokens">' + data.rag_metrics.output_tokens + ' tok</span></div>' +
    '<div class="metric-pill"><span>Cost</span><span class="val cost">$' + data.rag_metrics.total_cost_usd + '</span></div>' +
    '<div class="metric-pill"><span>⏱</span><span class="val">' + data.rag_metrics.response_time_sec + 's</span></div>';

  // Build citations button with addEventListener — 100% safe
  const citBtn = document.createElement('button');
  citBtn.className = 'citations-btn' + (hasCitations ? '' : ' disabled');
  citBtn.textContent = hasCitations ? '📎 Citations (' + citations.length + ')' : '📎 No Citations';
  if (hasCitations) {
    citBtn.addEventListener('click', function() {
      openCitationModal(citationsStore[msgId], 'RAG Source Citations');
    });
  } else {
    citBtn.setAttribute('disabled', 'true');
  }

  ragMetrics.appendChild(citBtn);
  ragCard.appendChild(ragHeader);
  ragCard.appendChild(ragBody);
  ragCard.appendChild(ragMetrics);

  dual.appendChild(llmCard);
  dual.appendChild(ragCard);
  group.appendChild(dual);
  container.appendChild(group);
}

function appendError(message) {
  const container = document.getElementById('messagesContainer');
  const el        = document.createElement('div');
  el.className    = 'message-group';
  el.innerHTML    = '<div style="padding:14px 18px;background:var(--red-dim);border:1px solid rgba(240,85,85,0.2);border-radius:12px;color:var(--red);font-size:13px;">⚠ Error: ' + escapeHtml(message) + '</div>';
  container.appendChild(el);
}

// ── Citation Modal ────────────────────────────────────────────────────────────
function openCitationModal(citations, title) {
  const modal   = document.getElementById('citationModal');
  const content = document.getElementById('citationContent');

  // Update modal title if provided
  const modalTitle = document.getElementById('citationModalTitle');
  if (modalTitle) modalTitle.textContent = '📎 ' + (title || 'Source Citations');

  // Clear previous content
  content.innerHTML = '';

  // Show notice banner for LLM (these docs were not used by the LLM)
  if (title && title.indexOf('not used') !== -1) {
    const notice = document.createElement('div');
    notice.className = 'citation-notice';
    notice.textContent = 'ℹ These documents were retrieved from the knowledge base but were NOT provided to the LLM. The RAG response used them — compare above to see the difference.';
    content.appendChild(notice);
  }

  if (!citations || citations.length === 0) {
    const empty = document.createElement('div');
    empty.style.cssText = 'color:var(--text-muted);font-size:13px;padding:10px;';
    empty.textContent = 'No citations available for this response.';
    content.appendChild(empty);
  } else {
    citations.forEach(function(c) {
      const item = document.createElement('div');
      item.className = 'citation-item';

      const meta = document.createElement('div');
      meta.className = 'citation-meta';
      meta.innerHTML =
        '<span class="citation-num">Source ' + c.index + '</span>' +
        '<span class="citation-source">📄 ' + escapeHtml(c.source) + '</span>' +
        (c.page  ? '<span class="citation-page">Page '  + c.page  + '</span>' : '') +
        (c.slide ? '<span class="citation-page">Slide ' + c.slide + '</span>' : '') +
        '<span class="citation-score">Score: ' + c.similarity_score + '</span>';

      const excerpt = document.createElement('div');
      excerpt.className = 'citation-excerpt';
      excerpt.textContent = c.excerpt; // textContent — safe, no XSS

      item.appendChild(meta);
      item.appendChild(excerpt);
      content.appendChild(item);
    });
  }

  modal.classList.add('open');
}

function closeCitationModal() {
  const modal = document.getElementById('citationModal');
  modal.classList.remove('open');
}

// Keep old name as alias in case called from anywhere
function showCitations(citations) { openCitationModal(citations); }

// ── Controls ──────────────────────────────────────────────────────────────────
async function clearIndex() {
  if (!confirm('Clear the entire vector store? This will remove all indexed documents.')) return;
  try {
    await apiFetch(API.indexClear, { method: 'POST' });
    showToast('Vector store cleared', 'success');
    refreshConfig();
  } catch (e) {
    showToast('Error: ' + e.message, 'error');
  }
}

async function clearHistory() {
  try {
    await apiFetch(API.historyClear, { method: 'POST' });
    document.getElementById('messagesContainer').innerHTML =
      '<div class="welcome-screen" id="welcomeScreen">' +
        '<div class="welcome-hex">⬡</div>' +
        '<h2 class="welcome-title">Conversation Cleared</h2>' +
        '<p class="welcome-desc">Start a new conversation by asking a question below.</p>' +
        '<div class="welcome-chips">' +
          '<div class="chip" onclick="useChip(this)">Summarize the uploaded document</div>' +
          '<div class="chip" onclick="useChip(this)">What are the key findings?</div>' +
          '<div class="chip" onclick="useChip(this)">List the main topics covered</div>' +
          '<div class="chip" onclick="useChip(this)">Explain the methodology</div>' +
        '</div>' +
      '</div>';
    showToast('Conversation history cleared', 'success');
  } catch (e) {
    showToast('Error: ' + e.message, 'error');
  }
}

// ── API Fetch ─────────────────────────────────────────────────────────────────
async function apiFetch(url, options) {
  options = options || {};
  var fetchConfig = {
    method: options.method || 'GET',
    headers: { 'Content-Type': 'application/json' },
    credentials: 'include',
  };
  if (options.body && typeof options.body === 'object') {
    fetchConfig.body = JSON.stringify(options.body);
  }
  var res;
  try {
    res = await fetch(url, fetchConfig);
  } catch (networkErr) {
    throw new Error('Network error: ' + networkErr.message);
  }
  var text = await res.text();
  var data;
  try {
    data = JSON.parse(text);
  } catch (_) {
    var preview = text.substring(0, 200);
    throw new Error('Server returned non-JSON (HTTP ' + res.status + '). Preview: ' + preview);
  }
  return data;
}

// ── Utilities ─────────────────────────────────────────────────────────────────
function setLoading(loading) {
  document.getElementById('sendBtn').disabled           = loading;
  document.getElementById('questionInput').disabled     = loading;
}

function setStatus(text, color) {
  document.getElementById('statusText').textContent     = text;
  document.querySelector('.status-dot .dot').className  = 'dot ' + color;
}

function scrollToBottom() {
  var c = document.getElementById('messagesContainer');
  setTimeout(function() { c.scrollTop = c.scrollHeight; }, 50);
}

function showToast(message, type) {
  type = type || 'info';
  var toast = document.getElementById('toast');
  toast.textContent = message;
  toast.className   = 'toast show ' + type;
  clearTimeout(toast._timeout);
  toast._timeout = setTimeout(function() { toast.classList.remove('show'); }, 3500);
}

function formatAnswer(text) {
  if (!text) return '';
  return escapeHtml(text)
    .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
    .replace(/`([^`]+)`/g,     '<code>$1</code>')
    .replace(/\n/g,            '<br>');
}

function escapeHtml(str) {
  if (typeof str !== 'string') return String(str || '');
  return str
    .replace(/&/g,  '&amp;')
    .replace(/</g,  '&lt;')
    .replace(/>/g,  '&gt;')
    .replace(/"/g,  '&quot;')
    .replace(/'/g,  '&#39;');
}

function formatBytes(bytes) {
  if (bytes < 1024)    return bytes + ' B';
  if (bytes < 1048576) return (bytes / 1024).toFixed(1)    + ' KB';
  return                      (bytes / 1048576).toFixed(1) + ' MB';
}
