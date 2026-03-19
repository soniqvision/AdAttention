// AdAttention - Frontend Logic

const API_URL = window.location.origin;

// Elements
const uploadSection = document.getElementById('upload-section');
const loadingSection = document.getElementById('loading-section');
const resultsSection = document.getElementById('results-section');
const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const originalImg = document.getElementById('original-img');
const heatmapImg = document.getElementById('heatmap-img');
const heatmapTitle = document.getElementById('heatmap-title');
const legendImg = document.getElementById('legend-img');
const newAnalysisBtn = document.getElementById('new-analysis-btn');
const analysisPanel = document.getElementById('analysis-panel');
const analysisContent = document.getElementById('analysis-content');
const scoreDisplay = document.getElementById('score-display');
const scoreValue = document.getElementById('score-value');
const noApiNotice = document.getElementById('no-api-notice');
const noApiMessage = document.getElementById('no-api-message');
const modeBadge = document.getElementById('mode-badge');
const tabNav = document.getElementById('tab-nav');

// State
let currentResult = null;
let selectedMode = 'auto';

// -- Mode Selection --
document.querySelectorAll('.mode-option').forEach(option => {
    option.addEventListener('click', () => {
        document.querySelectorAll('.mode-option').forEach(o => o.classList.remove('selected'));
        option.classList.add('selected');
        option.querySelector('input').checked = true;
        selectedMode = option.dataset.mode;
    });
});

// -- Event Listeners --

// Drag and drop
dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('drag-over');
});

dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('drag-over');
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) {
        uploadAndAnalyze(file);
    }
});

// Click to upload
dropZone.addEventListener('click', () => {
    fileInput.click();
});

fileInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) {
        uploadAndAnalyze(file);
    }
});

// New analysis
newAnalysisBtn.addEventListener('click', () => {
    showSection('upload');
    fileInput.value = '';
    currentResult = null;
});

// Tab navigation (for "both" mode)
document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
        document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        switchTab(btn.dataset.tab);
    });
});

// -- Functions --

function showSection(section) {
    uploadSection.classList.toggle('hidden', section !== 'upload');
    loadingSection.classList.toggle('hidden', section !== 'loading');
    resultsSection.classList.toggle('hidden', section !== 'results');
}

async function uploadAndAnalyze(file) {
    showSection('loading');

    const formData = new FormData();
    formData.append('file', file);
    formData.append('mode', selectedMode);

    try {
        const response = await fetch(`${API_URL}/api/analyze`, {
            method: 'POST',
            body: formData,
        });

        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.detail || 'Error analyzing image');
        }

        currentResult = await response.json();
        displayResults(currentResult);
        showSection('results');

    } catch (error) {
        alert('Error: ' + error.message);
        showSection('upload');
    }
}

function displayResults(result) {
    // Mode badge
    const modeLabels = {
        ml: 'Eye-Tracking (ML)',
        feature: 'Feature Analysis',
        both: 'Dual Analysis',
    };
    modeBadge.textContent = modeLabels[result.mode] || result.mode;
    modeBadge.className = 'mode-badge mode-' + result.mode;

    // Show tab nav — always show for switching between heatmap and annotated view
    tabNav.classList.remove('hidden');
    const allTabs = document.querySelectorAll('.tab-btn');
    allTabs.forEach(b => b.classList.remove('active'));

    // Show/hide tabs based on mode
    const featureTab = document.querySelector('.tab-btn[data-tab="feature"]');
    const gapTab = document.querySelector('.tab-btn[data-tab="gap"]');
    if (result.mode === 'both') {
        featureTab.style.display = '';
        gapTab.style.display = '';
    } else {
        featureTab.style.display = result.mode === 'feature' ? '' : 'none';
        gapTab.style.display = 'none';
    }

    // Default to first visible tab
    document.querySelector('.tab-btn[data-tab="ml"]').style.display =
        (result.mode === 'ml' || result.mode === 'both') ? '' : 'none';
    const firstVisible = document.querySelector('.tab-btn:not([style*="display: none"])');
    if (firstVisible) firstVisible.classList.add('active');

    // Images
    originalImg.src = 'data:image/png;base64,' + result.original;
    heatmapImg.src = 'data:image/png;base64,' + result.heatmap;
    legendImg.src = 'data:image/png;base64,' + result.heatmap_with_legend;

    // Set title based on mode
    if (result.mode === 'ml') {
        heatmapTitle.textContent = 'Eye-Tracking Heatmap (ML)';
    } else if (result.mode === 'feature') {
        heatmapTitle.textContent = 'Feature Analysis Heatmap';
    } else {
        heatmapTitle.textContent = 'Eye-Tracking Heatmap (ML)';
    }

    // Analysis
    const analysis = result.analysis;
    if (analysis && analysis.available) {
        analysisPanel.classList.remove('hidden');
        noApiNotice.classList.add('hidden');
        renderAnalysis(analysis);
    } else {
        analysisPanel.classList.add('hidden');
        if (analysis && analysis.message) {
            noApiNotice.classList.remove('hidden');
            noApiMessage.textContent = analysis.message;
        } else {
            noApiNotice.classList.add('hidden');
        }
    }
}

function switchTab(tab) {
    if (!currentResult) return;

    if (tab === 'ml') {
        const src = currentResult.heatmap_ml || currentResult.heatmap;
        heatmapImg.src = 'data:image/png;base64,' + src;
        legendImg.src = 'data:image/png;base64,' + (currentResult.heatmap_ml_legend || currentResult.heatmap_with_legend);
        heatmapTitle.textContent = 'Eye-Tracking Heatmap (ML)';
    } else if (tab === 'annotated') {
        const src = currentResult.heatmap_ml_annotated || currentResult.heatmap_feature_annotated;
        if (src) {
            heatmapImg.src = 'data:image/png;base64,' + src;
            heatmapTitle.textContent = 'Attention Distribution (%)';
        }
        legendImg.src = 'data:image/png;base64,' + (currentResult.heatmap_ml_legend || currentResult.heatmap_feature_legend || currentResult.heatmap_with_legend);
    } else if (tab === 'feature') {
        const src = currentResult.heatmap_feature || currentResult.heatmap;
        heatmapImg.src = 'data:image/png;base64,' + src;
        legendImg.src = 'data:image/png;base64,' + (currentResult.heatmap_feature_legend || currentResult.heatmap_with_legend);
        heatmapTitle.textContent = 'Feature Analysis Heatmap';
    } else if (tab === 'gap' && currentResult.heatmap_gap) {
        heatmapImg.src = 'data:image/png;base64,' + currentResult.heatmap_gap;
        legendImg.src = 'data:image/png;base64,' + currentResult.heatmap_gap;
        heatmapTitle.textContent = 'Gap Analysis (ML vs Feature disagreement)';
    }
}

function renderAnalysis(analysis) {
    // Score
    if (analysis.score_estimado != null) {
        scoreDisplay.classList.remove('hidden');
        scoreValue.textContent = analysis.score_estimado;

        const circle = document.querySelector('.score-circle');
        if (analysis.score_estimado >= 70) {
            circle.style.borderColor = '#22c55e';
            circle.style.background = 'rgba(34, 197, 94, 0.1)';
        } else if (analysis.score_estimado >= 40) {
            circle.style.borderColor = '#f59e0b';
            circle.style.background = 'rgba(245, 158, 11, 0.1)';
        } else {
            circle.style.borderColor = '#ef4444';
            circle.style.background = 'rgba(239, 68, 68, 0.1)';
        }
    } else {
        scoreDisplay.classList.add('hidden');
    }

    let html = '';

    if (analysis.resumo) {
        html += `
            <div class="analysis-section">
                <h4>Summary</h4>
                <p>${escapeHtml(analysis.resumo)}</p>
            </div>`;
    }

    if (analysis.areas_quentes) {
        html += `
            <div class="analysis-section">
                <h4>High Attention Areas (Hot)</h4>
                <p>${escapeHtml(analysis.areas_quentes)}</p>
            </div>`;
    }

    if (analysis.areas_frias) {
        html += `
            <div class="analysis-section">
                <h4>Low Attention Areas (Cold)</h4>
                <p>${escapeHtml(analysis.areas_frias)}</p>
            </div>`;
    }

    if (analysis.cta_analise) {
        html += `
            <div class="analysis-section">
                <h4>CTA Analysis</h4>
                <p>${escapeHtml(analysis.cta_analise)}</p>
            </div>`;
    }

    if (analysis.pontos_fortes && analysis.pontos_fortes.length > 0) {
        html += `
            <div class="analysis-section strengths">
                <h4>Strengths</h4>
                <ul>${analysis.pontos_fortes.map(p => `<li>${escapeHtml(p)}</li>`).join('')}</ul>
            </div>`;
    }

    if (analysis.pontos_fracos && analysis.pontos_fracos.length > 0) {
        html += `
            <div class="analysis-section weaknesses">
                <h4>Weaknesses</h4>
                <ul>${analysis.pontos_fracos.map(p => `<li>${escapeHtml(p)}</li>`).join('')}</ul>
            </div>`;
    }

    if (analysis.sugestoes && analysis.sugestoes.length > 0) {
        html += `
            <div class="analysis-section suggestions">
                <h4>Improvement Suggestions</h4>
                <ul>${analysis.sugestoes.map(s => `<li>${escapeHtml(s)}</li>`).join('')}</ul>
            </div>`;
    }

    analysisContent.innerHTML = html;
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// Check ML availability on load
fetch(`${API_URL}/api/health`)
    .then(r => r.json())
    .then(data => {
        if (!data.ml_available) {
            const mlOption = document.querySelector('.mode-option[data-mode="ml"]');
            const bothOption = document.querySelector('.mode-option[data-mode="both"]');
            if (mlOption) mlOption.classList.add('disabled');
            if (bothOption) bothOption.classList.add('disabled');
        }
    })
    .catch(() => {});
