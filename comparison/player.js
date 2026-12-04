"use strict";

const FPS = 30;
const density = document.body.dataset.mode === "density";
const vehicles = [["car", "Ô tô con"], ["motorcycle", "Xe máy"], ["truck", "Xe tải"]];
const directions = [["L-R", "Trái → phải", "lr"], ["R-L", "Phải → trái", "rl"]];
const categories = vehicles.flatMap(([vehicle]) => directions.map(([direction]) => `${vehicle}/${direction}`));
const video = document.querySelector("#media");
const toggle = document.querySelector("#toggle");
const label = document.querySelector("#toggle-label");
const slider = document.querySelector("#frame-slider");
const clock = document.querySelector("#time");
const frameNumber = document.querySelector("#frame-number");
const status = document.querySelector("#player-status");
const LAST = Number(slider.max);
const total = document.querySelector("#count");
const method = {chart: document.querySelector(".plot")};

let renderedFrame = -1;
let requestedFrame = null;
let playingRequested = false;
let scale = 4;

async function loadCurve() {
  const result = await fetch("counting-events.csv");
  if (!result.ok) throw new Error("Không đọc được CSV lượt đếm.");
  const [header, ...lines] = (await result.text()).trim().split(/\r?\n/);
  if (header !== "frame_zero_based,time_sec,track_id,vehicle,direction") throw new Error("CSV có cột không hợp lệ.");
  const increments = Array.from({length: LAST + 1}, () => Array(categories.length).fill(0));
  for (const line of lines) {
    const [frameText, , , vehicle, direction] = line.split(",");
    const frame = Number(frameText);
    const column = categories.indexOf(`${vehicle}/${direction}`);
    if (!frameText || !Number.isInteger(frame) || frame < 0 || frame > LAST || column < 0) {
      throw new Error("CSV có sự kiện không hợp lệ.");
    }
    increments[frame][column]++;
  }
  const totals = Array(categories.length).fill(0);
  method.curve = increments.map(row => row.map((value, index) => totals[index] += value));
}

async function loadDensity() {
  const [csv, info] = await Promise.all([fetch("density-frames.csv"), fetch("density-summary.json")]);
  if (!csv.ok || !info.ok) throw new Error("Không đọc được dữ liệu mật độ.");
  const summary = await info.json();
  const [header, ...lines] = (await csv.text()).trim().split(/\r?\n/);
  if (header !== "frame,source_frame,yolo,reference,absolute_error,car,motorcycle,truck" ||
      lines.length !== LAST + 1 || summary.frames !== LAST + 1) {
    throw new Error("Dữ liệu mật độ không khớp số khung.");
  }
  const values = lines.map((line, index) => {
    const [f, source, yolo, reference, , ...classes] = line.split(",").map(Number);
    if (f !== index || source !== index + summary.first_source_frame || classes.length !== vehicles.length ||
        ![yolo, reference, ...classes].every(v => Number.isInteger(v) && v >= 0) ||
        classes.reduce((sum, n) => sum + n, 0) !== yolo) {
      throw new Error(`Dữ liệu mật độ không hợp lệ ở khung ${index}.`);
    }
    return {yolo, reference, classes};
  });
  const classScale = Math.max(4, 4 * Math.ceil(Math.max(...values.flatMap(value => value.classes)) / 4));
  const columns = chartFor(document.querySelector("#density-classes"), classScale);
  const format = value => value.toLocaleString("vi-VN", {minimumFractionDigits: 2, maximumFractionDigits: 2});
  document.querySelector("#mae").textContent = format(summary.mae);
  document.querySelector("#exact").textContent = `${summary.exact}/${summary.reviewed_frames} · ${format(100 * summary.exact / summary.reviewed_frames)}%`;
  document.querySelector("#latency").textContent = format(summary.median_ms);

  const canvas = document.querySelector("#density-trend");
  const ctx = canvas.getContext("2d");
  const {width, height} = canvas;
  const left = 28, bottom = height - 24, right = width - 20;
  const range = Math.max(1, ...values.flatMap(({yolo, reference}) => [yolo, reference]));
  const x = f => left + f / LAST * (right - left);
  const y = value => bottom - value / range * (bottom - 20);
  const referenceCount = document.querySelector("#reference-count");
  const styles = getComputedStyle(document.documentElement);
  const colors = ["--blue", "--orange"].map(name => styles.getPropertyValue(name).trim());
  const background = document.createElement("canvas");
  background.width = width;
  background.height = height;
  const staticPlot = background.getContext("2d");
  staticPlot.font = "14px Segoe UI, sans-serif";
  staticPlot.textBaseline = "middle";
  for (let count = 0; count <= range; count++) {
    staticPlot.strokeStyle = "#dce5ec";
    staticPlot.beginPath();
    staticPlot.moveTo(left, y(count));
    staticPlot.lineTo(right, y(count));
    staticPlot.stroke();
    staticPlot.fillStyle = "#4d6071";
    staticPlot.fillText(count, 8, y(count));
  }
  [0, 30, 60, 90, LAST].forEach(frame => staticPlot.fillText(frame, x(frame) - 8, height - 10));
  colors.forEach((color, series) => {
    staticPlot.strokeStyle = color;
    staticPlot.lineWidth = 2.5;
    staticPlot.setLineDash(series ? [6,4] : []);
    staticPlot.beginPath();
    const key = series ? "reference" : "yolo";
    staticPlot.moveTo(x(0), y(values[0][key]));
    values.slice(1).forEach((entry, index) => {
      const f = index + 1;
      staticPlot.lineTo(x(f), y(values[f - 1][key]));
      staticPlot.lineTo(x(f), y(entry[key]));
    });
    staticPlot.stroke();
  });
  method.drawDensity = frame => {
    const {yolo, reference, classes} = values[frame];
    total.value = String(yolo);
    referenceCount.value = String(reference);
    plotCounts(columns, classes, classScale);
    ctx.clearRect(0, 0, width, height);
    ctx.drawImage(background, 0, 0);
    ctx.strokeStyle = "#18283b";
    ctx.beginPath();
    ctx.moveTo(x(frame), 12);
    ctx.lineTo(x(frame), bottom);
    ctx.stroke();
    canvas.dataset.frame = String(frame);
    canvas.setAttribute("aria-label", `Khung ${frame}. YOLO ${yolo} xe, tham chiếu ${reference} xe.`);
  };
}

function chartFor(chart, max, byDirection = false) {
  const axis = document.createElement("div");
  axis.className = "axis";
  axis.setAttribute("aria-hidden", "true");
  const bars = document.createElement("div");
  bars.className = "bars";
  for (let i = 0; i <= 4; i++) {
    const tick = document.createElement("span");
    tick.className = "tick";
    tick.textContent = String(i * max / 4);
    tick.style.setProperty("--height", `${i * 25}%`);
    axis.append(tick);
    const line = document.createElement("span");
    line.className = "gridline";
    line.style.setProperty("--offset", `${i * 22}px`);
    bars.append(line);
  }
  const columns = vehicles.flatMap(([vehicle, vehicleLabel]) => {
    const group = document.createElement("div");
    group.className = "group";
    const entries = (byDirection ? directions : [["", "", "lr"]]).map(([direction, directionLabel, style]) => {
      const column = document.createElement("div");
      column.className = `column ${style}`;
      column.dataset.category = direction ? `${vehicle}/${direction}` : vehicle;
      const output = document.createElement("output");
      output.setAttribute("aria-label", direction ? `${vehicleLabel}, ${directionLabel}` : vehicleLabel);
      output.setAttribute("aria-live", "off");
      const bar = document.createElement("i");
      bar.setAttribute("aria-hidden", "true");
      column.append(output, bar);
      group.append(column);
      return {column, output};
    });
    bars.append(group);
    return entries;
  });
  for (const [, vehicle] of vehicles) {
    const name = document.createElement("span");
    name.className = "vehicle";
    name.textContent = vehicle;
    bars.append(name);
  }
  chart.append(axis, bars);
  return columns;
}

function plotCounts(columns, values, max) {
  values.forEach((value, index) => {
    const {column, output} = columns[index];
    if (output.value !== String(value)) {
      output.value = String(value);
      column.style.setProperty("--fill", `${100 * value / max}%`);
    }
  });
}

function formatTime(frame) {
  const t = Math.round(frame * 100 / FPS);
  const seconds = String(Math.floor(t / 100)).padStart(2, "0");
  return `00:${seconds},${String(t % 100).padStart(2, "0")}`;
}

function render(frame) {
  if (frame === renderedFrame) return;
  if (density) {
    method.drawDensity(frame);
  } else {
    const counts = method.curve[frame];
    plotCounts(method.columns, counts, scale);
    const sum = String(counts.reduce((result, value) => result + value, 0));
    if (total.value !== sum) total.value = sum;
  }
  renderedFrame = frame;
  slider.value = String(frame);
  slider.setAttribute("aria-valuetext", `Khung ${frame} trên ${LAST}`);
  frameNumber.value = String(frame);
  clock.value = formatTime(frame);
}

function seek(frame) {
  playingRequested = false;
  video.pause();
  if (frame === renderedFrame && requestedFrame === null) return;
  requestedFrame = frame;
  // Seek into the interior of the sample, avoiding rounding at its timestamp boundary.
  video.currentTime = (frame + 0.5) / FPS;
}

function play() {
  playingRequested = true;
  video.play().catch(error => {
    if (error.name === "AbortError") return;
    playingRequested = false;
    status.textContent = "Không phát được video. Hãy thử mở bằng Microsoft Edge hoặc Google Chrome.";
    updateButton();
  });
}

function updateButton() {
  const playing = !video.paused && !video.ended;
  label.textContent = playing ? "Tạm dừng" : renderedFrame === LAST && video.ended ? "Phát lại" : "Phát";
  toggle.classList.toggle("playing", playing);
}

function present(mediaTime) {
  const frame = Math.max(0, Math.min(LAST, Math.round(mediaTime * FPS)));
  if (requestedFrame !== null && requestedFrame !== frame) return;
  if (requestedFrame !== null) requestedFrame = null;
  render(frame);
}

function watchFrames() {
  if (typeof video.requestVideoFrameCallback === "function") {
    const next = (_, metadata) => {
      present(metadata.mediaTime);
      video.requestVideoFrameCallback(next);
    };
    video.requestVideoFrameCallback(next);
  } else {
    const next = () => {
      if (!video.paused && !video.seeking && video.readyState >= 2) {
        const frame = Math.min(LAST, Math.floor(video.currentTime * FPS + 0.0001));
        render(frame);
      }
      requestAnimationFrame(next);
    };
    requestAnimationFrame(next);
  }
}

function waitForVideo() {
  if (video.error) return Promise.reject(new Error("Không đọc được video VnTraffic."));
  if (video.readyState >= 2) return Promise.resolve();
  return new Promise((resolve, reject) => {
    video.addEventListener("loadeddata", resolve, {once: true});
    video.addEventListener("error", () => reject(new Error("Không đọc được video VnTraffic.")), {once: true});
  });
}

async function init() {
  try {
    await Promise.all([density ? loadDensity() : loadCurve(), waitForVideo()]);
    if (video.videoWidth !== (density ? 1920 : 960) || video.videoHeight !== (density ? 1080 : 540) ||
        Math.abs(video.duration - (LAST + 1) / FPS) > 0.001) {
      throw new Error("Kích thước hoặc độ dài video VnTraffic không khớp dữ liệu.");
    }
    if (!density) {
      scale = Math.max(4, 4 * Math.ceil(Math.max(...method.curve[LAST]) / 4));
      method.columns = chartFor(method.chart, scale, true);
    }
    render(0);
    watchFrames();
    slider.addEventListener("input", () => seek(Number(slider.value)));
    toggle.addEventListener("click", () => {
      if (!video.paused || playingRequested) {
        playingRequested = false;
        video.pause();
        return;
      }
      if (video.ended || renderedFrame === LAST && requestedFrame === null) seek(0);
      play();
    });
    video.addEventListener("seeked", () => {
      if (requestedFrame !== null && Math.floor(video.currentTime * FPS) === requestedFrame) {
        render(requestedFrame);
        requestedFrame = null;
      }
    });
    video.addEventListener("play", updateButton);
    video.addEventListener("pause", () => {
      if (video.paused) playingRequested = false;
      updateButton();
    });
    video.addEventListener("ended", () => {
      playingRequested = false;
      render(LAST);
      updateButton();
    });
    slider.disabled = false;
    toggle.disabled = false;
    status.textContent = "";
  } catch (error) {
    status.textContent = error.message;
  }
}

init();
