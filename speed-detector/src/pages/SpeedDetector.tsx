import { useRef, useState, useCallback, useEffect } from "react";
import * as tf from "@tensorflow/tfjs";
import * as cocoSsd from "@tensorflow-models/coco-ssd";

const SPEED_LIMIT = 80;
const VEHICLE_CLASSES = ["car", "truck", "bus", "motorcycle", "bicycle"];

interface TrackedVehicle {
  id: number;
  bbox: [number, number, number, number];
  centerX: number;
  centerY: number;
  speed: number;
  history: { x: number; y: number; t: number }[];
  class: string;
}

let nextId = 0;

function iou(
  a: [number, number, number, number],
  b: [number, number, number, number]
): number {
  const ax2 = a[0] + a[2];
  const ay2 = a[1] + a[3];
  const bx2 = b[0] + b[2];
  const by2 = b[1] + b[3];

  const ix = Math.max(0, Math.min(ax2, bx2) - Math.max(a[0], b[0]));
  const iy = Math.max(0, Math.min(ay2, by2) - Math.max(a[1], b[1]));
  const inter = ix * iy;
  const union = a[2] * a[3] + b[2] * b[3] - inter;
  return union <= 0 ? 0 : inter / union;
}

export default function SpeedDetector() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const animRef = useRef<number | null>(null);
  const modelRef = useRef<cocoSsd.ObjectDetection | null>(null);
  const trackedRef = useRef<TrackedVehicle[]>([]);
  const lastFrameTimeRef = useRef<number>(0);
  const calibrationRef = useRef<number>(0.05); // px/frame → km/h factor (tunable)

  const [status, setStatus] = useState<"idle" | "loading" | "ready" | "running" | "paused">("idle");
  const [modelLoaded, setModelLoaded] = useState(false);
  const [videoLoaded, setVideoLoaded] = useState(false);
  const [fps, setFps] = useState(0);
  const [frameCount, setFrameCount] = useState(0);
  const [calibration, setCalibration] = useState(0.05);
  const [speedLimit, setSpeedLimit] = useState(SPEED_LIMIT);
  const [violations, setViolations] = useState(0);
  const [fileName, setFileName] = useState("");
  const fpsFrames = useRef<number[]>([]);

  useEffect(() => {
    calibrationRef.current = calibration;
  }, [calibration]);

  const loadModel = useCallback(async () => {
    if (modelRef.current) return;
    setStatus("loading");
    try {
      // Try WebGL first for GPU acceleration; silently fall back to CPU
      const backends = ["webgl", "cpu"] as const;
      let backendSet = false;
      for (const b of backends) {
        try {
          const ok = await tf.setBackend(b);
          if (ok) { backendSet = true; break; }
        } catch { /* try next */ }
      }
      if (!backendSet) await tf.setBackend("cpu");
      await tf.ready();
      const model = await cocoSsd.load({ base: "mobilenet_v2" });
      modelRef.current = model;
      setModelLoaded(true);
      setStatus("ready");
    } catch (err) {
      console.error("Model load error:", err);
      setStatus("idle");
    }
  }, []);

  useEffect(() => {
    loadModel();
  }, [loadModel]);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setFileName(file.name);
    const url = URL.createObjectURL(file);
    if (videoRef.current) {
      videoRef.current.src = url;
      videoRef.current.load();
      setVideoLoaded(true);
      setStatus(modelLoaded ? "ready" : "loading");
      trackedRef.current = [];
      setFrameCount(0);
      setViolations(0);
    }
  };

  const drawFrame = useCallback(
    async (video: HTMLVideoElement, canvas: HTMLCanvasElement) => {
      const ctx = canvas.getContext("2d");
      if (!ctx || !modelRef.current) return;

      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;

      ctx.drawImage(video, 0, 0);

      const now = performance.now();
      const dt = now - lastFrameTimeRef.current;
      lastFrameTimeRef.current = now;

      // FPS calculation
      fpsFrames.current.push(now);
      fpsFrames.current = fpsFrames.current.filter((t) => now - t < 1000);
      setFps(fpsFrames.current.length);

      let detections: cocoSsd.DetectedObject[] = [];
      try {
        detections = await modelRef.current.detect(canvas);
      } catch {
        return;
      }

      const vehicles = detections.filter((d) =>
        VEHICLE_CLASSES.includes(d.class)
      );

      const currentTime = now;
      const newTracked: TrackedVehicle[] = [];
      const usedPrev = new Set<number>();

      for (const det of vehicles) {
        const [dx, dy, dw, dh] = det.bbox as [number, number, number, number];
        const cx = dx + dw / 2;
        const cy = dy + dh / 2;

        // Match to existing track by IoU
        let bestId = -1;
        let bestIou = 0.2;
        for (const prev of trackedRef.current) {
          if (usedPrev.has(prev.id)) continue;
          const score = iou(
            prev.bbox,
            [dx, dy, dw, dh]
          );
          if (score > bestIou) {
            bestIou = score;
            bestId = prev.id;
          }
        }

        if (bestId >= 0) {
          const prev = trackedRef.current.find((t) => t.id === bestId)!;
          usedPrev.add(bestId);

          const history = [
            ...prev.history,
            { x: cx, y: cy, t: currentTime },
          ].slice(-8);

          let speed = prev.speed;
          if (history.length >= 2) {
            const oldest = history[0];
            const newest = history[history.length - 1];
            const pixelDist = Math.hypot(
              newest.x - oldest.x,
              newest.y - oldest.y
            );
            const timeSec = (newest.t - oldest.t) / 1000;
            if (timeSec > 0) {
              // pixels/sec → km/h using calibration factor
              speed = (pixelDist / timeSec) * calibrationRef.current;
            }
          }

          newTracked.push({
            id: bestId,
            bbox: [dx, dy, dw, dh],
            centerX: cx,
            centerY: cy,
            speed,
            history,
            class: det.class,
          });
        } else {
          newTracked.push({
            id: nextId++,
            bbox: [dx, dy, dw, dh],
            centerX: cx,
            centerY: cy,
            speed: 0,
            history: [{ x: cx, y: cy, t: currentTime }],
            class: det.class,
          });
        }
      }

      trackedRef.current = newTracked;

      // Count violations
      const viols = newTracked.filter((v) => v.speed > speedLimit).length;
      if (viols > 0) setViolations((p) => p + 1);

      setFrameCount((p) => p + 1);

      // Draw bounding boxes
      for (const vehicle of newTracked) {
        const [bx, by, bw, bh] = vehicle.bbox;
        const speeding = vehicle.speed > speedLimit;
        const color = speeding ? "#ef4444" : "#22c55e";
        const glowColor = speeding
          ? "rgba(239,68,68,0.4)"
          : "rgba(34,197,94,0.3)";

        // Glow effect
        ctx.shadowColor = glowColor;
        ctx.shadowBlur = 12;

        // Border box
        ctx.strokeStyle = color;
        ctx.lineWidth = speeding ? 4 : 2.5;
        ctx.strokeRect(bx, by, bw, bh);

        ctx.shadowBlur = 0;

        // Label background
        const label = `${vehicle.class} · ${vehicle.speed.toFixed(0)} km/h`;
        ctx.font = "bold 14px Inter, sans-serif";
        const textWidth = ctx.measureText(label).width;
        const labelH = 22;
        const labelY = by > labelH + 2 ? by - labelH - 2 : by + bh + 2;

        ctx.fillStyle = speeding
          ? "rgba(239,68,68,0.9)"
          : "rgba(22,163,74,0.9)";
        ctx.beginPath();
        ctx.roundRect(bx, labelY, textWidth + 16, labelH, 4);
        ctx.fill();

        ctx.fillStyle = "#ffffff";
        ctx.fillText(label, bx + 8, labelY + 15);

        // Speed alert icon for violations
        if (speeding) {
          ctx.font = "bold 18px sans-serif";
          ctx.fillStyle = "#ef4444";
          ctx.fillText("⚠", bx + bw - 24, by + 20);
        }

        // Corner decorations
        const clen = 12;
        ctx.strokeStyle = color;
        ctx.lineWidth = 3;
        const corners = [
          [bx, by, 1, 1],
          [bx + bw, by, -1, 1],
          [bx, by + bh, 1, -1],
          [bx + bw, by + bh, -1, -1],
        ] as const;
        for (const [cx2, cy2, sx, sy] of corners) {
          ctx.beginPath();
          ctx.moveTo(cx2 + sx * clen, cy2);
          ctx.lineTo(cx2, cy2);
          ctx.lineTo(cx2, cy2 + sy * clen);
          ctx.stroke();
        }
      }

      // HUD overlay
      const hudX = 12;
      const hudY = 12;
      ctx.fillStyle = "rgba(0,0,0,0.55)";
      ctx.beginPath();
      ctx.roundRect(hudX, hudY, 200, 80, 8);
      ctx.fill();

      ctx.fillStyle = "#7dd3fc";
      ctx.font = "bold 12px Inter, sans-serif";
      ctx.fillText(`FPS: ${fpsFrames.current.length}`, hudX + 12, hudY + 22);
      ctx.fillText(
        `Vehicles: ${newTracked.length}`,
        hudX + 12,
        hudY + 42
      );
      ctx.fillStyle = viols > 0 ? "#ef4444" : "#22c55e";
      ctx.fillText(
        `Speeding: ${viols}`,
        hudX + 12,
        hudY + 62
      );
    },
    [speedLimit]
  );

  const loop = useCallback(async () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || video.paused || video.ended) return;
    await drawFrame(video, canvas);
    animRef.current = requestAnimationFrame(loop);
  }, [drawFrame]);

  const handlePlay = useCallback(() => {
    if (!videoRef.current || !modelRef.current) return;
    videoRef.current.play();
    setStatus("running");
    if (animRef.current) cancelAnimationFrame(animRef.current);
    lastFrameTimeRef.current = performance.now();
    animRef.current = requestAnimationFrame(loop);
  }, [loop]);

  const handlePause = useCallback(() => {
    videoRef.current?.pause();
    if (animRef.current) cancelAnimationFrame(animRef.current);
    setStatus("paused");
  }, []);

  const handleStop = useCallback(() => {
    if (animRef.current) cancelAnimationFrame(animRef.current);
    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.currentTime = 0;
    }
    trackedRef.current = [];
    const canvas = canvasRef.current;
    if (canvas) {
      const ctx = canvas.getContext("2d");
      ctx?.clearRect(0, 0, canvas.width, canvas.height);
    }
    setStatus("ready");
    setFrameCount(0);
    setViolations(0);
  }, []);

  useEffect(() => {
    return () => {
      if (animRef.current) cancelAnimationFrame(animRef.current);
    };
  }, []);

  const isRunning = status === "running";
  const canControl = videoLoaded && modelLoaded;

  return (
    <div className="min-h-screen bg-[hsl(222,47%,11%)] text-white font-sans">
      {/* Header */}
      <div className="border-b border-[hsl(217,33%,22%)] px-6 py-4 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-lg bg-[hsl(199,89%,48%)] flex items-center justify-center text-lg">
            🚗
          </div>
          <div>
            <h1 className="text-lg font-bold leading-tight">كاشف سرعة السيارات</h1>
            <p className="text-xs text-[hsl(215,20%,65%)]">
              Vehicle Speed Detection · AI-Powered · YOLO-Style
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <div
            className={`px-3 py-1 rounded-full text-xs font-semibold flex items-center gap-1.5 ${
              modelLoaded
                ? "bg-green-500/20 text-green-400"
                : "bg-yellow-500/20 text-yellow-400"
            }`}
          >
            <span
              className={`w-1.5 h-1.5 rounded-full ${
                modelLoaded ? "bg-green-400 animate-pulse" : "bg-yellow-400 animate-spin"
              }`}
            />
            {modelLoaded ? "Model Ready" : "Loading Model..."}
          </div>
        </div>
      </div>

      <div className="flex gap-0 h-[calc(100vh-65px)]">
        {/* Sidebar */}
        <div className="w-72 shrink-0 border-r border-[hsl(217,33%,22%)] p-4 overflow-y-auto flex flex-col gap-4">

          {/* Upload */}
          <div className="bg-[hsl(222,47%,14%)] rounded-xl border border-[hsl(217,33%,22%)] p-4">
            <h2 className="text-sm font-semibold text-[hsl(215,20%,80%)] mb-3 flex items-center gap-2">
              <span className="text-base">📁</span> رفع الفيديو
            </h2>
            <input
              ref={fileInputRef}
              type="file"
              accept="video/*"
              className="hidden"
              onChange={handleFileChange}
            />
            <button
              onClick={() => fileInputRef.current?.click()}
              className="w-full py-2.5 rounded-lg bg-[hsl(199,89%,48%)]/10 border border-[hsl(199,89%,48%)]/30 text-[hsl(199,89%,48%)] text-sm font-medium hover:bg-[hsl(199,89%,48%)]/20 transition-colors"
            >
              اختر ملف فيديو
            </button>
            {fileName && (
              <p className="mt-2 text-xs text-[hsl(215,20%,65%)] truncate">
                📹 {fileName}
              </p>
            )}
          </div>

          {/* Controls */}
          <div className="bg-[hsl(222,47%,14%)] rounded-xl border border-[hsl(217,33%,22%)] p-4">
            <h2 className="text-sm font-semibold text-[hsl(215,20%,80%)] mb-3 flex items-center gap-2">
              <span className="text-base">▶️</span> التحكم
            </h2>
            <div className="flex flex-col gap-2">
              <button
                onClick={handlePlay}
                disabled={!canControl || isRunning}
                className="w-full py-2 rounded-lg bg-green-600 text-white text-sm font-semibold disabled:opacity-40 hover:bg-green-500 transition-colors flex items-center justify-center gap-2"
              >
                ▶ تشغيل
              </button>
              <button
                onClick={handlePause}
                disabled={!isRunning}
                className="w-full py-2 rounded-lg bg-yellow-600 text-white text-sm font-semibold disabled:opacity-40 hover:bg-yellow-500 transition-colors flex items-center justify-center gap-2"
              >
                ⏸ إيقاف مؤقت
              </button>
              <button
                onClick={handleStop}
                disabled={!canControl}
                className="w-full py-2 rounded-lg bg-red-600 text-white text-sm font-semibold disabled:opacity-40 hover:bg-red-500 transition-colors flex items-center justify-center gap-2"
              >
                ⏹ إعادة تعيين
              </button>
            </div>
          </div>

          {/* Settings */}
          <div className="bg-[hsl(222,47%,14%)] rounded-xl border border-[hsl(217,33%,22%)] p-4">
            <h2 className="text-sm font-semibold text-[hsl(215,20%,80%)] mb-3 flex items-center gap-2">
              <span className="text-base">⚙️</span> الإعدادات
            </h2>

            <div className="space-y-4">
              <div>
                <label className="text-xs text-[hsl(215,20%,65%)] mb-1 block">
                  حد السرعة (كم/ساعة): <span className="text-white font-bold">{speedLimit}</span>
                </label>
                <input
                  type="range"
                  min="20"
                  max="200"
                  step="5"
                  value={speedLimit}
                  onChange={(e) => setSpeedLimit(Number(e.target.value))}
                  className="w-full accent-[hsl(199,89%,48%)]"
                />
                <div className="flex justify-between text-xs text-[hsl(215,20%,50%)] mt-0.5">
                  <span>20</span><span>200</span>
                </div>
              </div>

              <div>
                <label className="text-xs text-[hsl(215,20%,65%)] mb-1 block">
                  معامل المعايرة: <span className="text-white font-bold">{calibration.toFixed(3)}</span>
                </label>
                <input
                  type="range"
                  min="0.005"
                  max="0.2"
                  step="0.005"
                  value={calibration}
                  onChange={(e) => setCalibration(Number(e.target.value))}
                  className="w-full accent-[hsl(199,89%,48%)]"
                />
                <p className="text-xs text-[hsl(215,20%,50%)] mt-1">
                  اضبط حسب زاوية الكاميرا والمسافة من الطريق
                </p>
              </div>
            </div>
          </div>

          {/* Stats */}
          <div className="bg-[hsl(222,47%,14%)] rounded-xl border border-[hsl(217,33%,22%)] p-4">
            <h2 className="text-sm font-semibold text-[hsl(215,20%,80%)] mb-3 flex items-center gap-2">
              <span className="text-base">📊</span> الإحصائيات
            </h2>
            <div className="grid grid-cols-2 gap-2">
              {[
                { label: "FPS", value: fps, color: "text-[hsl(199,89%,48%)]" },
                { label: "الإطارات", value: frameCount, color: "text-purple-400" },
                {
                  label: "السيارات",
                  value: trackedRef.current.length,
                  color: "text-green-400",
                },
                { label: "انتهاكات", value: violations, color: "text-red-400" },
              ].map((s) => (
                <div
                  key={s.label}
                  className="bg-[hsl(222,47%,18%)] rounded-lg p-2.5 text-center"
                >
                  <p className={`text-lg font-bold ${s.color}`}>{s.value}</p>
                  <p className="text-xs text-[hsl(215,20%,55%)]">{s.label}</p>
                </div>
              ))}
            </div>
          </div>

          {/* Legend */}
          <div className="bg-[hsl(222,47%,14%)] rounded-xl border border-[hsl(217,33%,22%)] p-4">
            <h2 className="text-sm font-semibold text-[hsl(215,20%,80%)] mb-3">المفتاح</h2>
            <div className="space-y-2">
              <div className="flex items-center gap-2">
                <div className="w-5 h-3 border-2 border-green-500 rounded-sm" />
                <span className="text-xs text-[hsl(215,20%,65%)]">
                  سرعة طبيعية (&lt;= {speedLimit} كم/س)
                </span>
              </div>
              <div className="flex items-center gap-2">
                <div className="w-5 h-3 border-2 border-red-500 rounded-sm" />
                <span className="text-xs text-[hsl(215,20%,65%)]">
                  تجاوز السرعة (&gt; {speedLimit} كم/س)
                </span>
              </div>
            </div>
          </div>
        </div>

        {/* Main canvas area */}
        <div className="flex-1 flex flex-col items-center justify-center p-6 overflow-hidden relative">
          <video
            ref={videoRef}
            className="hidden"
            playsInline
            onEnded={() => {
              if (animRef.current) cancelAnimationFrame(animRef.current);
              setStatus("ready");
            }}
          />

          {!videoLoaded ? (
            <div
              className="w-full max-w-2xl aspect-video rounded-2xl border-2 border-dashed border-[hsl(217,33%,30%)] flex flex-col items-center justify-center gap-4 cursor-pointer hover:border-[hsl(199,89%,48%)]/60 hover:bg-[hsl(222,47%,14%)] transition-all"
              onClick={() => fileInputRef.current?.click()}
            >
              <div className="text-5xl">🎬</div>
              <div className="text-center">
                <p className="text-lg font-semibold text-[hsl(215,20%,80%)]">
                  ارفع فيديو للبدء
                </p>
                <p className="text-sm text-[hsl(215,20%,50%)] mt-1">
                  يدعم MP4، MOV، AVI، WebM
                </p>
              </div>
              <div className="px-4 py-2 rounded-lg bg-[hsl(199,89%,48%)]/10 border border-[hsl(199,89%,48%)]/30 text-[hsl(199,89%,48%)] text-sm">
                اختر ملفاً
              </div>
            </div>
          ) : (
            <div className="relative w-full h-full flex items-center justify-center">
              <canvas
                ref={canvasRef}
                className="max-w-full max-h-full rounded-xl shadow-2xl"
                style={{ background: "#0a0a14" }}
              />
              {!isRunning && status !== "running" && (
                <div className="absolute inset-0 flex items-center justify-center">
                  {status === "loading" && (
                    <div className="bg-black/70 rounded-xl px-8 py-6 text-center">
                      <div className="w-8 h-8 border-2 border-[hsl(199,89%,48%)] border-t-transparent rounded-full animate-spin mx-auto mb-3" />
                      <p className="text-sm text-[hsl(215,20%,80%)]">جاري تحميل النموذج...</p>
                    </div>
                  )}
                  {(status === "ready" || status === "paused") && (
                    <button
                      onClick={handlePlay}
                      disabled={!canControl}
                      className="bg-[hsl(199,89%,48%)] hover:bg-[hsl(199,89%,55%)] text-white rounded-full w-16 h-16 flex items-center justify-center text-2xl shadow-xl transition-all hover:scale-110 disabled:opacity-50"
                    >
                      ▶
                    </button>
                  )}
                </div>
              )}
            </div>
          )}

          {/* Bottom info bar */}
          <div className="mt-4 flex gap-4 text-xs text-[hsl(215,20%,50%)]">
            <span>🧠 COCO-SSD / MobileNet V2</span>
            <span>·</span>
            <span>🎯 يكشف: سيارات، شاحنات، حافلات، دراجات</span>
            <span>·</span>
            <span>⚡ معالجة في المتصفح</span>
          </div>
        </div>
      </div>
    </div>
  );
}
