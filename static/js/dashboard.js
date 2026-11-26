/**
 * RailSense AI - Main Dashboard Controller & Visualization Pipeline
 * Coordinates real-time sensor charts, 3D PCA cluster visualization,
 * algorithm benchmarking, DTW path alignment, and maintenance validation.
 */

let track3D = null;
let currentTab = 'dashboard';
let liveStreamInterval = null;
let liveSignalData = { time: [], amp: [] };
let selectedCondition = 'Healthy';

document.addEventListener('DOMContentLoaded', () => {
    initNavigation();
    initThreeJSTrack();
    loadDashboardStats();
    load3DClusters();
    loadAlgorithmComparison();
    loadSensorDataTable();
    loadMaintenanceLogs();
    setupEventListeners();
    startLiveVibrationStream();
});

// --- 1. Navigation Controller ---
function initNavigation() {
    const navItems = document.querySelectorAll('.nav-item');
    navItems.forEach(item => {
        item.addEventListener('click', (e) => {
            e.preventDefault();
            const targetView = item.getAttribute('data-view');
            switchView(targetView);
        });
    });
}

function switchView(viewName) {
    currentTab = viewName;
    document.querySelectorAll('.nav-item').forEach(el => el.classList.remove('active'));
    document.querySelectorAll('.view-section').forEach(el => el.classList.remove('active'));

    const activeNav = document.querySelector(`.nav-item[data-view="${viewName}"]`);
    if (activeNav) activeNav.classList.add('active');

    const activeView = document.getElementById(`view-${viewName}`);
    if (activeView) activeView.classList.add('active');

    // Trigger tab-specific loaders
    if (viewName === 'clustering') {
        load3DClusters('clusterPlotFull');
    } else if (viewName === 'comparison') {
        loadExhaustiveBenchmarks();
    } else if (viewName === 'dtw') {
        runDTWPairwiseAnalysis();
    } else if (viewName === 'euclidean') {
        runMetricAnalysis('euclidean');
    } else if (viewName === 'manhattan') {
        runMetricAnalysis('manhattan');
    } else if (viewName === 'maintenance') {
        loadMaintenanceValidation();
    }
}

// --- 2. 3D Track Environment ---
function initThreeJSTrack() {
    try {
        if (typeof RailwayTrack3D !== 'undefined' && document.getElementById('threeTrackContainer')) {
            track3D = new RailwayTrack3D('threeTrackContainer');
        }
    } catch (e) {
        console.error('Three.js 3D Track initialization error:', e);
    }
}

function simulateTrainPass() {
    if (track3D) {
        track3D.simulateTrainPassage();
        // Inject spike in vibration chart
        triggerPassSpike();
    }
}

function reset3DCamera() {
    if (track3D) {
        track3D.resetCamera();
    }
}

const CONDITION_CYCLE = ['Healthy', 'Slight Wear', 'Moderate Wear', 'Critical Defect'];
let currentConditionIdx = 0;
let currentClusterMetric = 'euclidean';

function cycleCondition() {
    currentConditionIdx = (currentConditionIdx + 1) % CONDITION_CYCLE.length;
    const nextCond = CONDITION_CYCLE[currentConditionIdx];
    applyConditionChange(nextCond);
}

function applyConditionChange(newCondition, optRecord) {
    selectedCondition = newCondition;
    
    // 1. Sync dropdown
    const condSelect = document.getElementById('liveConditionSelect');
    if (condSelect) condSelect.value = newCondition;
    
    // 2. Update Track Status Badge
    const statusBadge = document.getElementById('heroStatusText');
    if (statusBadge) {
        statusBadge.innerText = newCondition;
        if (newCondition === 'Healthy') {
            statusBadge.style.color = 'var(--neon-green)';
        } else if (newCondition === 'Slight Wear') {
            statusBadge.style.color = 'var(--neon-cyan)';
        } else if (newCondition === 'Moderate Wear') {
            statusBadge.style.color = 'var(--neon-orange)';
        } else {
            statusBadge.style.color = 'var(--neon-red)';
        }
    }
    
    // 3. Update 3D Track Visualizer
    if (track3D && typeof track3D.setCondition === 'function') {
        track3D.setCondition(newCondition);
    }
    
    // 4. Update Condition Analysis Circular Gauge
    updateConditionGauge(newCondition, optRecord);
    
    // 5. Update Maintenance Recommendation Card
    updateRecommendationCard(newCondition, optRecord);
    
    // 6. Fetch authentic waveform stream for this condition immediately
    fetch(`/api/live-stream?condition=${newCondition}`)
        .then(res => res.json())
        .then(data => {
            renderVibrationSignalChart(data.amplitude);
            const rmsLabel = document.getElementById('telemetryRMS');
            if (rmsLabel) rmsLabel.innerText = `${data.rms} g`;
            const kurtLabel = document.getElementById('telemetryKurt');
            if (kurtLabel) kurtLabel.innerText = data.kurtosis;
        })
        .catch(err => console.error('Waveform update error:', err));
}

async function switchDashboardClusterMetric(metric) {
    currentClusterMetric = metric;
    ['Euc', 'Man', 'Dtw'].forEach(m => {
        const btn = document.getElementById(`btnMetric${m}`);
        if (btn) {
            const isMatch = (m.toLowerCase() === metric.slice(0, 3).toLowerCase());
            btn.style.background = isMatch ? 'rgba(0,243,255,0.35)' : 'rgba(8,16,34,0.85)';
            btn.style.borderColor = isMatch ? 'var(--neon-cyan)' : 'var(--border-cyan)';
            btn.style.boxShadow = isMatch ? '0 0 10px rgba(0,243,255,0.4)' : 'none';
        }
    });
    await load3DClusters('clusterPlotContainer', metric);
}

// --- 3. Dashboard KPI & Status ---
async function loadDashboardStats() {
    try {
        const res = await fetch('/api/dashboard/stats');
        const data = await res.json();

        // Update counts
        const totalEl = document.getElementById('statTotalFittings');
        if (totalEl) totalEl.innerText = data.total_inspected;

        // Update Track Status Badge
        const statusBadge = document.getElementById('heroStatusText');
        const cond = data.recent_inspection ? data.recent_inspection.condition : 'Healthy';
        if (statusBadge) {
            statusBadge.innerText = cond;
            if (cond === 'Healthy') {
                statusBadge.style.color = 'var(--neon-green)';
            } else if (cond === 'Slight Wear') {
                statusBadge.style.color = 'var(--neon-cyan)';
            } else if (cond === 'Moderate Wear') {
                statusBadge.style.color = 'var(--neon-orange)';
            } else {
                statusBadge.style.color = 'var(--neon-red)';
            }
        }

        // Update Condition Analysis Gauge
        updateConditionGauge(cond, data.recent_inspection);

        // Update Maintenance Recommendation Card
        updateRecommendationCard(cond, data.recent_inspection);

        // Render Initial Vibration Signal
        if (data.recent_inspection && data.recent_inspection.signal) {
            renderVibrationSignalChart(data.recent_inspection.signal);
        }
    } catch (err) {
        console.error('Failed to load dashboard stats:', err);
    }
}

function updateConditionGauge(condition, insp) {
    const condTitle = document.getElementById('condGaugeTitle');
    const condSub = document.getElementById('condGaugeSub');
    const gaugeBar = document.getElementById('gaugeBar');

    if (condTitle) condTitle.innerText = condition;

    let offset = 40;
    let color = 'var(--neon-green)';
    let subText = 'No immediate action required';

    if (condition === 'Healthy') {
        offset = 50;
        color = 'var(--neon-green)';
        subText = 'No immediate action required. Clamping force sound.';
    } else if (condition === 'Slight Wear') {
        offset = 120;
        color = 'var(--neon-cyan)';
        subText = 'Minor toe load relaxation. Monitor next cycle.';
    } else if (condition === 'Moderate Wear') {
        offset = 180;
        color = 'var(--neon-orange)';
        subText = 'Loose clip rattle detected. Schedule replacement.';
    } else {
        offset = 240;
        color = 'var(--neon-red)';
        subText = 'CRITICAL: Severe wear / missing clip! Restrict speed.';
    }

    if (condTitle) condTitle.style.color = color;
    if (condSub) condSub.innerText = subText;
    if (gaugeBar) {
        gaugeBar.style.strokeDashoffset = offset;
        gaugeBar.style.stroke = color;
        gaugeBar.style.filter = `drop-shadow(0 0 8px ${color})`;
    }
}

function updateRecommendationCard(condition, insp) {
    const recTitle = document.getElementById('recCardTitle');
    const recDesc = document.getElementById('recCardDesc');

    if (!recTitle || !recDesc) return;

    if (condition === 'Healthy') {
        recTitle.innerText = 'Regular Inspection';
        recDesc.innerText = 'Check for early wear in fasteners. Nominal tightening torque 180 Nm verified.';
    } else if (condition === 'Slight Wear') {
        recTitle.innerText = 'Torque Retightening';
        recDesc.innerText = 'Apply calibrated torque wrench to retighten Pandrol/Vossloh clip to 180 Nm.';
    } else if (condition === 'Moderate Wear') {
        recTitle.innerText = 'Replace Clip & Pad (48h)';
        recDesc.innerText = 'Grooved rubber pad worn past 5mm threshold. Schedule renewal within 48 hours.';
    } else {
        recTitle.innerText = 'Immediate Caution Order & Replacement';
        recDesc.innerText = 'CRITICAL DEFECT: Rail clip fractured/missing. Issue 30 km/h speed restriction and replace immediately.';
    }
}

// --- 4. Vibration Signal Waveform Plotly Chart ---
function renderVibrationSignalChart(signalArray) {
    const container = document.getElementById('signalChartContainer');
    if (!container) return;

    const n = signalArray.length;
    const timeAxis = Array.from({ length: n }, (_, i) => +(i * (5.0 / n)).toFixed(2));

    const trace = {
        x: timeAxis,
        y: signalArray,
        type: 'scatter',
        mode: 'lines',
        line: {
            color: '#00f3ff',
            width: 2.2,
            shape: 'spline'
        },
        name: 'Vibration Acc (g)'
    };

    const layout = {
        paper_bgcolor: 'transparent',
        plot_bgcolor: 'transparent',
        margin: { l: 40, r: 20, t: 15, b: 35 },
        xaxis: {
            title: { text: 'Time (s)', font: { color: '#8da2c0', size: 11 } },
            color: '#536b8e',
            gridcolor: 'rgba(0, 243, 255, 0.08)',
            zerolinecolor: 'rgba(0, 243, 255, 0.25)',
            range: [0, 5]
        },
        yaxis: {
            title: { text: 'Acceleration (g)', font: { color: '#8da2c0', size: 11 } },
            color: '#536b8e',
            gridcolor: 'rgba(0, 243, 255, 0.08)',
            zerolinecolor: 'rgba(0, 243, 255, 0.25)',
            range: [-2.0, 2.0]
        },
        showlegend: false
    };

    const config = { responsive: true, displayModeBar: false };
    Plotly.newPlot(container, [trace], layout, config);
}

function startLiveVibrationStream() {
    if (liveStreamInterval) clearInterval(liveStreamInterval);

    liveStreamInterval = setInterval(async () => {
        try {
            const res = await fetch(`/api/live-stream?condition=${selectedCondition}`);
            const data = await res.json();
            renderVibrationSignalChart(data.amplitude);

            // Update mini telemetry text
            const rmsLabel = document.getElementById('telemetryRMS');
            if (rmsLabel) rmsLabel.innerText = `${data.rms} g`;
            const kurtLabel = document.getElementById('telemetryKurt');
            if (kurtLabel) kurtLabel.innerText = data.kurtosis;
        } catch (e) {
            // silent fail
        }
    }, 2500);
}

function triggerPassSpike() {
    // Inject shock spike
    const spikeWave = Array.from({ length: 100 }, (_, i) => {
        const t = i / 20;
        return +(Math.sin(2 * Math.PI * 5 * t) * Math.exp(-t * 0.8) * 1.8 + (Math.random() - 0.5) * 0.4).toFixed(3);
    });
    renderVibrationSignalChart(spikeWave);
}

// --- 5. Interactive 3D Cluster Visualization (Plotly 3D) ---
async function load3DClusters(targetId = 'clusterPlotContainer', metric = 'euclidean') {
    const container = document.getElementById(targetId);
    if (!container) return;

    try {
        const res = await fetch(`/api/clustering/run?metric=${metric}&n_clusters=4`);
        const data = await res.json();
        const points = data.pca_3d.points;

        // Group points by condition
        const healthyPts = points.filter(p => p.ground_truth === 'Healthy');
        const slightPts = points.filter(p => p.ground_truth === 'Slight Wear');
        const moderatePts = points.filter(p => p.ground_truth === 'Moderate Wear');
        const criticalPts = points.filter(p => p.ground_truth === 'Critical Defect');

        const traces = [
            {
                name: 'Healthy',
                x: healthyPts.map(p => p.x),
                y: healthyPts.map(p => p.y),
                z: healthyPts.map(p => p.z),
                text: healthyPts.map(p => `${p.sleeper_id} (${p.fitting_type})<br>RMS: ${p.rms}g<br>Kurtosis: ${p.kurtosis}`),
                mode: 'markers',
                type: 'scatter3d',
                marker: { size: 4.5, color: '#00ff88', opacity: 0.85 }
            },
            {
                name: 'Slight Wear',
                x: slightPts.map(p => p.x),
                y: slightPts.map(p => p.y),
                z: slightPts.map(p => p.z),
                text: slightPts.map(p => `${p.sleeper_id} (${p.fitting_type})<br>RMS: ${p.rms}g<br>Kurtosis: ${p.kurtosis}`),
                mode: 'markers',
                type: 'scatter3d',
                marker: { size: 5, color: '#00f3ff', opacity: 0.85 }
            },
            {
                name: 'Moderate',
                x: moderatePts.map(p => p.x),
                y: moderatePts.map(p => p.y),
                z: moderatePts.map(p => p.z),
                text: moderatePts.map(p => `${p.sleeper_id} (${p.fitting_type})<br>RMS: ${p.rms}g<br>Kurtosis: ${p.kurtosis}`),
                mode: 'markers',
                type: 'scatter3d',
                marker: { size: 5.5, color: '#1e6fff', opacity: 0.9 }
            },
            {
                name: 'Critical',
                x: criticalPts.map(p => p.x),
                y: criticalPts.map(p => p.y),
                z: criticalPts.map(p => p.z),
                text: criticalPts.map(p => `${p.sleeper_id} (${p.fitting_type})<br>RMS: ${p.rms}g<br>Kurtosis: ${p.kurtosis}`),
                mode: 'markers',
                type: 'scatter3d',
                marker: { size: 6.5, color: '#ff9900', opacity: 0.95 }
            }
        ];

        const layout = {
            paper_bgcolor: 'transparent',
            plot_bgcolor: 'transparent',
            margin: { l: 0, r: 0, t: 0, b: 0 },
            scene: {
                xaxis: { title: 'PC1', color: '#8da2c0', gridcolor: 'rgba(0, 243, 255, 0.15)', backgroundcolor: 'rgba(6, 12, 24, 0.4)' },
                yaxis: { title: 'PC2', color: '#8da2c0', gridcolor: 'rgba(0, 243, 255, 0.15)', backgroundcolor: 'rgba(6, 12, 24, 0.4)' },
                zaxis: { title: 'PC3', color: '#8da2c0', gridcolor: 'rgba(0, 243, 255, 0.15)', backgroundcolor: 'rgba(6, 12, 24, 0.4)' },
                camera: { eye: { x: 1.45, y: 1.45, z: 1.2 } }
            },
            showlegend: false
        };

        const config = { responsive: true, displayModeBar: false };
        Plotly.newPlot(container, traces, layout, config).then(() => {
            if (typeof container.on === 'function') {
                container.on('plotly_click', (eventData) => {
                    if (eventData && eventData.points && eventData.points.length > 0) {
                        const pt = eventData.points[0];
                        const groupName = pt.data.name || '';
                        let targetCond = 'Healthy';
                        if (groupName.includes('Slight')) targetCond = 'Slight Wear';
                        else if (groupName.includes('Moderate')) targetCond = 'Moderate Wear';
                        else if (groupName.includes('Critical')) targetCond = 'Critical Defect';
                        applyConditionChange(targetCond);
                    }
                });
            }
        });
    } catch (err) {
        console.error('Failed to load 3D clusters:', err);
    }
}

// --- 6. Algorithm Comparison Bar Chart ---
async function loadAlgorithmComparison() {
    const container = document.getElementById('algoChartContainer');
    if (!container) return;

    try {
        const res = await fetch('/api/benchmarks/compare-all');
        const data = await res.json();
        const b = data.benchmarks;

        const traceEuclidean = {
            x: ['Silhouette', 'DB Index', 'Accuracy', 'ARI'],
            y: [
                b.Euclidean.silhouette_score,
                +(2.0 - b.Euclidean.davies_bouldin_index).toFixed(2),
                +(b.Euclidean.accuracy / 100).toFixed(2),
                b.Euclidean.adjusted_rand_index
            ],
            name: 'Euclidean',
            type: 'bar',
            marker: { color: '#00f3ff' }
        };

        const traceManhattan = {
            x: ['Silhouette', 'DB Index', 'Accuracy', 'ARI'],
            y: [
                b.Manhattan.silhouette_score,
                +(2.0 - b.Manhattan.davies_bouldin_index).toFixed(2),
                +(b.Manhattan.accuracy / 100).toFixed(2),
                b.Manhattan.adjusted_rand_index
            ],
            name: 'Manhattan',
            type: 'bar',
            marker: { color: '#9d4edd' }
        };

        const traceDTW = {
            x: ['Silhouette', 'DB Index', 'Accuracy', 'ARI'],
            y: [
                b.DTW.silhouette_score,
                +(2.0 - b.DTW.davies_bouldin_index).toFixed(2),
                +(b.DTW.accuracy / 100).toFixed(2),
                b.DTW.adjusted_rand_index
            ],
            name: 'DTW',
            type: 'bar',
            marker: { color: '#ff9900' }
        };

        const layout = {
            barmode: 'group',
            paper_bgcolor: 'transparent',
            plot_bgcolor: 'transparent',
            margin: { l: 35, r: 15, t: 30, b: 40 },
            xaxis: {
                color: '#8da2c0',
                gridcolor: 'rgba(0, 243, 255, 0.08)',
                tickangle: 0
            },
            yaxis: {
                color: '#8da2c0',
                gridcolor: 'rgba(0, 243, 255, 0.08)',
                range: [0, 1.35]
            },
            legend: {
                orientation: 'h',
                x: 0.25,
                y: 1.18,
                font: { color: '#f0f6fc', size: 11 }
            }
        };

        const config = { responsive: true, displayModeBar: false };
        Plotly.newPlot(container, [traceEuclidean, traceManhattan, traceDTW], layout, config);
    } catch (err) {
        console.error('Failed to load algorithm comparison:', err);
    }
}

// --- 7. Sensor Data View: Table, Upload, Manual Entry ---
async function loadSensorDataTable() {
    const tbody = document.getElementById('sensorDataTableBody');
    if (!tbody) return;

    try {
        const res = await fetch('/api/sensor-data?limit=100');
        const data = await res.json();
        tbody.innerHTML = '';

        data.data.forEach(r => {
            const tr = document.createElement('tr');
            let badgeClass = 'badge-healthy';
            if (r.condition_ground_truth === 'Slight Wear') badgeClass = 'badge-slight';
            if (r.condition_ground_truth === 'Moderate Wear') badgeClass = 'badge-moderate';
            if (r.condition_ground_truth === 'Critical Defect') badgeClass = 'badge-critical';

            tr.innerHTML = `
                <td><b>${r.track_id}</b></td>
                <td>${r.sleeper_id}</td>
                <td><font color="#00f3ff">${r.fitting_id}</font></td>
                <td>${r.fitting_type}</td>
                <td>${r.rms_acceleration} g</td>
                <td>${r.kurtosis}</td>
                <td>${r.dominant_frequency_hz} Hz</td>
                <td>${r.wear_signature_index}</td>
                <td><span class="badge-tag ${badgeClass}">${r.condition_ground_truth}</span></td>
                <td><button class="ctrl-btn" onclick="inspectFittingDetail(${r.id})"><i class="fa-solid fa-chart-line"></i> Inspect</button></td>
            `;
            tbody.appendChild(tr);
        });
    } catch (err) {
        console.error('Failed to load sensor table:', err);
    }
}

async function inspectFittingDetail(id) {
    try {
        const res = await fetch(`/api/sensor-data/${id}`);
        const data = await res.json();
        if (data) {
            applyConditionChange(data.condition_ground_truth, data);
            if (data.signal) renderVibrationSignalChart(data.signal);
            switchView('dashboard');
        }
    } catch (e) {
        alert('Could not inspect fitting: ' + e);
    }
}

async function handleCSVUpload(e) {
    const file = e.target.files[0];
    if (!file) return;

    const formData = new FormData();
    formData.append('file', file);

    const uploadStatus = document.getElementById('uploadStatusMsg');
    if (uploadStatus) uploadStatus.innerHTML = '<font color="#00f3ff"><i class="fa-solid fa-spinner fa-spin"></i> Processing CSV & extracting features...</font>';

    try {
        const res = await fetch('/api/sensor-data/upload', {
            method: 'POST',
            body: formData
        });
        const result = await res.json();

        if (res.ok) {
            if (uploadStatus) uploadStatus.innerHTML = `<font color="#00ff88"><i class="fa-solid fa-circle-check"></i> ${result.message}</font>`;
            loadSensorDataTable();
            loadDashboardStats();
            load3DClusters();
            loadAlgorithmComparison();
        } else {
            if (uploadStatus) uploadStatus.innerHTML = `<font color="#ff3366"><i class="fa-solid fa-triangle-exclamation"></i> ${result.error}</font>`;
        }
    } catch (err) {
        if (uploadStatus) uploadStatus.innerHTML = `<font color="#ff3366">Upload error: ${err}</font>`;
    }
}

async function handleManualSensorSubmit(e) {
    e.preventDefault();
    const payload = {
        track_id: document.getElementById('manTrackId').value,
        sleeper_id: document.getElementById('manSleeperId').value,
        fitting_id: document.getElementById('manFittingId').value,
        fitting_type: document.getElementById('manFittingType').value,
        train_speed_kmh: parseFloat(document.getElementById('manSpeed').value),
        axle_load_tons: parseFloat(document.getElementById('manAxle').value),
        rms_acceleration: parseFloat(document.getElementById('manRMS').value),
        kurtosis: parseFloat(document.getElementById('manKurtosis').value),
        crest_factor: parseFloat(document.getElementById('manCrest').value),
        dominant_frequency_hz: parseFloat(document.getElementById('manFreq').value)
    };

    const statusMsg = document.getElementById('manualEntryStatus');
    if (statusMsg) statusMsg.innerHTML = '<font color="#00f3ff"><i class="fa-solid fa-spinner fa-spin"></i> Running condition classifier & feature extraction...</font>';

    try {
        const res = await fetch('/api/sensor-data/manual', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        const data = await res.json();

        if (res.ok) {
            if (statusMsg) {
                statusMsg.innerHTML = `<font color="#00ff88"><i class="fa-solid fa-circle-check"></i> Analysis Complete! Condition: <b>${data.predicted_condition}</b> (Severity: ${data.condition_evaluation.severity_score}%)</font>`;
            }
            loadSensorDataTable();
            loadDashboardStats();
            if (data.signal) renderVibrationSignalChart(data.signal);
        } else {
            if (statusMsg) statusMsg.innerHTML = `<font color="#ff3366">Error: ${data.error}</font>`;
        }
    } catch (err) {
        if (statusMsg) statusMsg.innerHTML = `<font color="#ff3366">Submission failed: ${err}</font>`;
    }
}

// --- 8. Dynamic Time Warping (DTW) Pairwise Alignment View ---
async function runDTWPairwiseAnalysis() {
    const dtwContainer = document.getElementById('dtwAlignmentPlot');
    if (!dtwContainer) return;

    try {
        // Fetch pair comparison (healthy baseline vs worn fitting)
        const res = await fetch('/api/similarity/compare-pair', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ id1: 1, id2: 5 })
        });
        const data = await res.json();

        // Render Warping Path & Waveform Alignment
        const s1 = data.signal1;
        const s2 = data.signal2;
        const timeX = Array.from({ length: s1.length }, (_, i) => i);

        const traceRef = {
            x: timeX,
            y: s1,
            name: 'Healthy Reference (S1)',
            type: 'scatter',
            mode: 'lines',
            line: { color: '#00ff88', width: 2 }
        };

        const traceTest = {
            x: timeX,
            y: s2,
            name: 'Inspection Test Signal (S2)',
            type: 'scatter',
            mode: 'lines',
            line: { color: '#00f3ff', width: 2, dash: 'dot' }
        };

        const layout = {
            title: { text: `DTW Warping Distance: ${data.dtw.distance} | Execution Time: ${data.dtw.execution_time_ms} ms`, font: { color: '#00f3ff', size: 13 } },
            paper_bgcolor: 'transparent',
            plot_bgcolor: 'transparent',
            margin: { l: 40, r: 20, t: 40, b: 35 },
            xaxis: { title: 'Sample Index (t)', color: '#8da2c0', gridcolor: 'rgba(0, 243, 255, 0.08)' },
            yaxis: { title: 'Vibration Acc (g)', color: '#8da2c0', gridcolor: 'rgba(0, 243, 255, 0.08)' },
            legend: { font: { color: '#ffffff' } }
        };

        Plotly.newPlot(dtwContainer, [traceRef, traceTest], layout, { responsive: true, displayModeBar: false });

        // Update metric callouts
        const dtwDistEl = document.getElementById('dtwMetricDist');
        if (dtwDistEl) dtwDistEl.innerText = data.dtw.distance;
        const eucDistEl = document.getElementById('dtwMetricEuc');
        if (eucDistEl) eucDistEl.innerText = data.euclidean.distance;
        const manDistEl = document.getElementById('dtwMetricMan');
        if (manDistEl) manDistEl.innerText = data.manhattan.distance;
    } catch (err) {
        console.error('DTW analysis error:', err);
    }
}

// --- 9. Exhaustive Comparison Dashboard View ---
async function loadExhaustiveBenchmarks() {
    const tableBody = document.getElementById('benchmarkComparisonTableBody');
    if (!tableBody) return;

    try {
        const res = await fetch('/api/benchmarks/compare-all');
        const data = await res.json();
        const b = data.benchmarks;
        tableBody.innerHTML = '';

        Object.keys(b).forEach(algo => {
            const row = b[algo];
            const tr = document.createElement('tr');
            tr.innerHTML = `
                <td><b style="color:var(--neon-cyan);">${row.algorithm}</b></td>
                <td><b>${row.silhouette_score}</b></td>
                <td>${row.davies_bouldin_index}</td>
                <td><font color="#00ff88"><b>${row.accuracy}%</b></font></td>
                <td>${row.adjusted_rand_index}</td>
                <td>${row.noise_robustness_percent}%</td>
                <td>${row.execution_time_ms} ms</td>
                <td style="font-size:11px; color:#8da2c0;">${row.advantages}</td>
            `;
            tableBody.appendChild(tr);
        });
    } catch (err) {
        console.error('Failed to load benchmarks:', err);
    }
}

// --- 10. Maintenance Log Validation View & Heatmap ---
async function loadMaintenanceValidation() {
    const cmContainer = document.getElementById('confusionMatrixContainer');
    if (!cmContainer) return;

    try {
        const res = await fetch('/api/benchmarks/compare-all');
        const data = await res.json();
        const b = data.benchmarks.DTW || data.benchmarks.Euclidean;

        if (b && b.confusion_matrix) {
            let html = '<table class="cm-table"><thead><tr><th>Actual \\ Predicted</th>';
            ['Healthy', 'Slight Wear', 'Moderate Wear', 'Critical Defect'].forEach(c => {
                html += `<th>${c}</th>`;
            });
            html += '</tr></thead><tbody>';

            b.confusion_matrix.forEach((row, rIdx) => {
                html += `<tr><th>${row[0].actual}</th>`;
                row.forEach((cell, cIdx) => {
                    const isDiag = rIdx === cIdx;
                    html += `<td class="${isDiag ? 'cm-cell-diag' : 'cm-cell-off'}">${cell.count}</td>`;
                });
                html += '</tr>';
            });
            html += '</tbody></table>';
            cmContainer.innerHTML = html;
        }
    } catch (err) {
        console.error('Failed to load validation:', err);
    }
}

async function loadMaintenanceLogs() {
    const tbody = document.getElementById('maintenanceLogTableBody');
    if (!tbody) return;

    try {
        const res = await fetch('/api/maintenance/logs?limit=50');
        const data = await res.json();
        tbody.innerHTML = '';

        data.logs.forEach(l => {
            const tr = document.createElement('tr');
            tr.innerHTML = `
                <td><b>${l.track_id}</b></td>
                <td>${l.sleeper_id}</td>
                <td><font color="#00f3ff">${l.fitting_id}</font></td>
                <td>${l.inspector_name}</td>
                <td>${l.clamping_torque_nm} Nm</td>
                <td>${l.toe_load_kn} kN</td>
                <td>${l.pad_thickness_mm} mm</td>
                <td><span class="badge-tag badge-healthy">${l.visual_rating}</span></td>
                <td style="font-size:11px;">${l.maintenance_action_taken}</td>
            `;
            tbody.appendChild(tr);
        });
    } catch (err) {
        console.error('Failed to load maintenance logs:', err);
    }
}

// --- 11. Event Listeners ---
function setupEventListeners() {
    // Condition select in live vibration widget
    const condSelect = document.getElementById('liveConditionSelect');
    if (condSelect) {
        condSelect.addEventListener('change', (e) => {
            applyConditionChange(e.target.value);
        });
    }

    // CSV file upload input
    const csvInput = document.getElementById('csvFileInput');
    if (csvInput) {
        csvInput.addEventListener('change', handleCSVUpload);
    }

    // Manual sensor entry form
    const manualForm = document.getElementById('manualSensorForm');
    if (manualForm) {
        manualForm.addEventListener('submit', handleManualSensorSubmit);
    }

    // PDF Download
    const pdfBtn = document.getElementById('btnDownloadPDF');
    if (pdfBtn) {
        pdfBtn.addEventListener('click', () => {
            window.location.href = '/api/reports/pdf';
        });
    }

    // CSV Download
    const csvBtn = document.getElementById('btnDownloadCSV');
    if (csvBtn) {
        csvBtn.addEventListener('click', () => {
            window.location.href = '/api/reports/csv';
        });
    }
}
