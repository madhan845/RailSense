/**
 * RailSense AI - Intelligent Railway Track & IoT Sensor Node Visualizer
 * Renders a high-tech perspective railway track with steel rails, sleepers,
 * elastic rail clips, mounted wireless IoT sensor puck, and animated glowing concentric telemetry waves.
 * Supports dynamic condition states: Healthy (Green/Cyan), Slight Wear (Cyan), Moderate Wear (Orange), Critical (Red).
 */

class RailwayTrack3D {
    constructor(containerId) {
        this.container = document.getElementById(containerId);
        if (!this.container) return;

        this.canvas = document.getElementById('threeTrackCanvas');
        if (!this.canvas) {
            this.canvas = document.createElement('canvas');
            this.canvas.id = 'threeTrackCanvas';
            this.container.appendChild(this.canvas);
        }

        this.ctx = this.canvas.getContext('2d');
        this.isTrainPassing = false;
        this.trainProgress = -0.5;
        this.waveTimer = 0;
        this.vibrationOffset = 0;
        this.currentCondition = 'Healthy';

        this.resize();
        window.addEventListener('resize', () => this.resize());

        // Start rendering loop
        this.animate = this.animate.bind(this);
        requestAnimationFrame(this.animate);
    }

    setCondition(condition) {
        this.currentCondition = condition || 'Healthy';
    }

    resize() {
        if (!this.container || !this.canvas) return;
        const rect = this.container.getBoundingClientRect();
        this.width = rect.width || 560;
        this.height = rect.height || 260;

        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        this.canvas.width = this.width * dpr;
        this.canvas.height = this.height * dpr;
        this.canvas.style.width = `${this.width}px`;
        this.canvas.style.height = `${this.height}px`;

        if (this.ctx) {
            this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        }
    }

    simulateTrainPassage() {
        this.isTrainPassing = true;
        this.trainProgress = -0.3;
    }

    resetCamera() {
        this.vibrationOffset = 0;
    }

    animate(timestamp) {
        if (!this.ctx) return;

        this.renderScene();
        requestAnimationFrame(this.animate);
    }

    renderScene() {
        const ctx = this.ctx;
        const w = this.width;
        const h = this.height;

        this.waveTimer += 0.025;

        // Theme colors based on active condition
        let glowColor = '#00f3ff';
        let ledColor = '#00ff88';
        let statusText = 'NODE: IOT-TRK-01 • HEALTHY • 1000 Hz';
        let torqueText = '● RETENTION TORQUE: 180 Nm (OPTIMAL)';
        let baseVib = 0;

        if (this.currentCondition === 'Slight Wear') {
            glowColor = '#00d2ff';
            ledColor = '#00f3ff';
            statusText = 'NODE: IOT-TRK-01 • SLIGHT WEAR • 1000 Hz';
            torqueText = '● RETENTION TORQUE: 135 Nm (MINOR PLAY)';
            baseVib = Math.sin(Date.now() * 0.02) * 0.8;
        } else if (this.currentCondition === 'Moderate Wear') {
            glowColor = '#ff9900';
            ledColor = '#ffaa00';
            statusText = 'NODE: IOT-TRK-01 • WARNING: CHATTER DETECTED';
            torqueText = '⚠ RETENTION TORQUE: 75 Nm (LOOSE FASTENER)';
            baseVib = Math.sin(Date.now() * 0.04) * 2.2;
        } else if (this.currentCondition === 'Critical Defect') {
            glowColor = '#ff3366';
            ledColor = '#ff2244';
            statusText = 'NODE: IOT-TRK-01 • CRITICAL: CLAMP DISPLACED';
            torqueText = '⛔ RETENTION TORQUE: 25 Nm (EMERGENCY SPEED RESTRICTION)';
            baseVib = (Math.random() - 0.5) * 4.5 + Math.sin(Date.now() * 0.06) * 3.5;
        }

        // Train passage animation progress
        if (this.isTrainPassing) {
            this.trainProgress += 0.018;
            if (this.trainProgress > 1.3) {
                this.isTrainPassing = false;
                this.trainProgress = -0.3;
                this.vibrationOffset = 0;
            } else {
                const dist = Math.abs(this.trainProgress - 0.45);
                this.vibrationOffset = Math.sin(Date.now() * 0.08) * Math.max(0, (0.35 - dist) * 14);
            }
        } else {
            this.vibrationOffset = baseVib;
        }

        // --- 1. Background (Pure Dark Navy Cyber Theme - No green layers) ---
        const bgGrad = ctx.createLinearGradient(0, 0, 0, h);
        bgGrad.addColorStop(0, '#050a17');
        bgGrad.addColorStop(0.35, '#081226');
        bgGrad.addColorStop(0.65, '#0b1936');
        bgGrad.addColorStop(1, '#060d1d');
        ctx.fillStyle = bgGrad;
        ctx.fillRect(0, 0, w, h);

        const horizonY = h * 0.28;
        const vanishX = w * 0.74;

        // Subtle electric blue cyber glow along the horizon
        const horizonGrad = ctx.createRadialGradient(vanishX, horizonY, 8, vanishX, horizonY, w * 0.65);
        horizonGrad.addColorStop(0, 'rgba(0, 243, 255, 0.22)');
        horizonGrad.addColorStop(0.5, 'rgba(30, 111, 255, 0.08)');
        horizonGrad.addColorStop(1, 'rgba(0, 0, 0, 0)');
        ctx.fillStyle = horizonGrad;
        ctx.fillRect(0, 0, w, h);

        // Perspective grid lines on horizon (Futuristic railway alignment)
        ctx.strokeStyle = 'rgba(0, 243, 255, 0.06)';
        ctx.lineWidth = 1;
        for (let gx = -100; gx <= w + 100; gx += 45) {
            ctx.beginPath();
            ctx.moveTo(vanishX, horizonY);
            ctx.lineTo(gx, h);
            ctx.stroke();
        }

        // --- 2. Ballast Bed (Dark Gravel Ground) ---
        ctx.fillStyle = '#070f20';
        ctx.beginPath();
        ctx.moveTo(0, h);
        ctx.lineTo(w, h);
        ctx.lineTo(vanishX + 15, horizonY);
        ctx.lineTo(vanishX - 45, horizonY);
        ctx.closePath();
        ctx.fill();

        // Ballast stone stipples
        ctx.fillStyle = 'rgba(0, 243, 255, 0.04)';
        for (let i = 0; i < 45; i++) {
            const bx = (i * 41) % w;
            const by = horizonY + ((i * 29) % (h - horizonY));
            ctx.fillRect(bx, by, 2, 2);
        }

        // --- 3. Concrete Sleepers (Ties) in Perspective ---
        const numSleepers = 11;
        for (let i = numSleepers; i >= 0; i--) {
            const t = Math.pow(i / numSleepers, 1.8);
            const sy = horizonY + (h - horizonY) * t;
            const sw = 90 + 390 * t;
            const sx = vanishX - (vanishX - (w * 0.42)) * t - sw * 0.45;
            const sh = 3 + 18 * t;

            // Concrete sleeper body
            const sleeperGrad = ctx.createLinearGradient(sx, sy, sx, sy + sh);
            sleeperGrad.addColorStop(0, '#1c2d4a');
            sleeperGrad.addColorStop(0.5, '#121e33');
            sleeperGrad.addColorStop(1, '#0b1322');
            ctx.fillStyle = sleeperGrad;

            ctx.beginPath();
            ctx.roundRect(sx, sy, sw, sh, 2);
            ctx.fill();

            // Sleeper top highlight
            ctx.strokeStyle = 'rgba(0, 243, 255, 0.16)';
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(sx, sy);
            ctx.lineTo(sx + sw, sy);
            ctx.stroke();
        }

        // --- 4. Running Steel Rails (Dual Rails Vanishing to Horizon) ---
        const drawRail = (bottomX, topX, railColor, highlightColor) => {
            const vib = this.vibrationOffset;
            ctx.save();
            ctx.beginPath();
            ctx.moveTo(bottomX + vib, h);
            ctx.quadraticCurveTo(
                (bottomX + topX) / 2 + 15 + vib,
                (h + horizonY) / 2,
                topX,
                horizonY
            );
            ctx.lineWidth = 9;
            ctx.strokeStyle = railColor;
            ctx.stroke();

            // Metallic rail head reflection
            ctx.lineWidth = 2.5;
            ctx.strokeStyle = highlightColor;
            ctx.stroke();
            ctx.restore();
        };

        // Left Rail (running near the sensor)
        drawRail(w * 0.22, vanishX - 22, '#284672', glowColor);
        // Right Rail
        drawRail(w * 0.62, vanishX + 18, '#284672', '#00d2ff');

        // --- 5. Intelligent IoT Vibration Sensor Node (Puck on Track) ---
        const sensorX = w * 0.38 + this.vibrationOffset;
        const sensorY = h * 0.68;

        // Mounting base plate
        ctx.fillStyle = '#0f2345';
        ctx.beginPath();
        ctx.roundRect(sensorX - 32, sensorY - 8, 64, 28, 4);
        ctx.fill();
        ctx.strokeStyle = `rgba(0, 243, 255, 0.4)`;
        ctx.lineWidth = 1.5;
        ctx.stroke();

        // Pandrol Fastener Clip (Elastic Steel Clip curving over rail foot)
        ctx.strokeStyle = this.currentCondition === 'Critical Defect' ? '#ff3366' : '#00f3ff';
        ctx.lineWidth = 4;
        ctx.beginPath();
        if (this.currentCondition === 'Critical Defect') {
            // Displaced / tilted clip showing defect
            ctx.moveTo(sensorX - 44, sensorY + 12);
            ctx.bezierCurveTo(sensorX - 52, sensorY - 10, sensorX - 25, sensorY - 26, sensorX - 5, sensorY - 14);
        } else {
            // Tightly clamped clip
            ctx.moveTo(sensorX - 38, sensorY + 8);
            ctx.bezierCurveTo(sensorX - 44, sensorY - 14, sensorX - 18, sensorY - 22, sensorX - 10, sensorY - 6);
        }
        ctx.stroke();

        // Sensor Puck Cylinder (Metallic housing)
        const puckGrad = ctx.createLinearGradient(sensorX - 20, sensorY - 28, sensorX + 20, sensorY);
        puckGrad.addColorStop(0, '#1c3664');
        puckGrad.addColorStop(0.5, '#0d1c38');
        puckGrad.addColorStop(1, '#050c1c');
        ctx.fillStyle = puckGrad;

        ctx.beginPath();
        ctx.ellipse(sensorX, sensorY - 10, 22, 14, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = glowColor;
        ctx.lineWidth = 2;
        ctx.stroke();

        // Top sensor dome & status LED
        ctx.fillStyle = ledColor;
        ctx.beginPath();
        ctx.arc(sensorX, sensorY - 12, 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.shadowColor = ledColor;
        ctx.shadowBlur = 14;
        ctx.fill();
        ctx.shadowBlur = 0; // reset shadow

        // --- 6. Concentric Glowing Wireless Telemetry Pulse Rings ---
        for (let r = 0; r < 4; r++) {
            const phase = (this.waveTimer + r * 0.35) % 1.4;
            const radiusX = 14 + phase * 62;
            const radiusY = (14 + phase * 62) * 0.48; // perspective squish
            const alpha = Math.max(0, 0.85 - phase / 1.4);

            ctx.save();
            ctx.beginPath();
            ctx.ellipse(sensorX, sensorY - 14, radiusX, radiusY, 0, 0, Math.PI * 2);
            ctx.strokeStyle = glowColor;
            ctx.globalAlpha = alpha;
            ctx.lineWidth = 2;
            ctx.shadowColor = glowColor;
            ctx.shadowBlur = 12;
            ctx.stroke();
            ctx.restore();
        }

        // --- 7. Speeding Train Simulation Overlay (Passing Wheelset) ---
        if (this.isTrainPassing) {
            const p = this.trainProgress;
            const tx = vanishX + (w * 0.42 - vanishX) * p;
            const ty = horizonY + (h - horizonY) * p;
            const tw = 40 + p * 120;
            const th = 20 + p * 60;

            ctx.save();
            const flareGrad = ctx.createRadialGradient(tx, ty, 5, tx, ty, tw * 1.5);
            flareGrad.addColorStop(0, 'rgba(255, 255, 255, 0.9)');
            flareGrad.addColorStop(0.3, glowColor);
            flareGrad.addColorStop(1, 'rgba(0, 0, 0, 0)');
            ctx.fillStyle = flareGrad;
            ctx.beginPath();
            ctx.arc(tx, ty, tw * 1.2, 0, Math.PI * 2);
            ctx.fill();

            ctx.fillStyle = '#1e3860';
            ctx.beginPath();
            ctx.roundRect(tx - tw / 2, ty - th, tw, th, 8);
            ctx.fill();
            ctx.strokeStyle = glowColor;
            ctx.lineWidth = 2;
            ctx.stroke();
            ctx.restore();
        }

        // --- 8. Heads-Up Telemetry HUD Watermark ---
        ctx.fillStyle = glowColor;
        ctx.font = '10px "Inter", sans-serif';
        ctx.fillText(statusText, sensorX + 42, sensorY - 2);
        ctx.fillStyle = ledColor;
        ctx.fillText(torqueText, sensorX + 42, sensorY + 14);
    }
}

// Global window registration
window.RailwayTrack3D = RailwayTrack3D;
