(() => {
  "use strict";

  // Key points of interest around NTUT (monochrome dark console tags)
  const KEY_POIS = [
    { name: "NTUT Main Campus", lat: 25.04315, lon: 121.53469, kind: "campus" },
    { name: "NTUT East Campus", lat: 25.04335, lon: 121.53745, kind: "campus" },
    { name: "MRT Zhongxiao Xinsheng", lat: 25.04229, lon: 121.53284, kind: "mrt" },
    { name: "Guanghua Plaza", lat: 25.04524, lon: 121.53216, kind: "poi" },
    { name: "Huashan 1914", lat: 25.04461, lon: 121.52918, kind: "poi" },
    { name: "Zhongshan Girls' HS", lat: 25.04930, lon: 121.53807, kind: "poi" },
  ];

  let mapMeta = null;
  let roadWays = [];
  let mainRoadLabels = [];
  let pings = [];
  let telemetry = null;
  let labelNodes = [];

  const view = {
    zoom: 1.0,
    tx: 0,
    ty: 0,
    dragging: false,
    startX: 0,
    startY: 0,
    originTx: 0,
    originTy: 0,
    showOverlays: true,
  };

  const mapViewport = document.getElementById("mapViewport");
  const mapInner = document.getElementById("mapInner");
  const rulerLon = document.getElementById("rulerLon");
  const rulerLat = document.getElementById("rulerLat");
  const cursorGps = document.getElementById("cursorGps");
  const roadsCanvas = document.getElementById("roadsCanvas");
  const roadsCtx = roadsCanvas.getContext("2d");
  const labelsLayer = document.getElementById("labelsLayer");
  const historyLayer = document.getElementById("historyLayer");
  const activePing = document.getElementById("activePing");
  const pingTooltip = document.getElementById("pingTooltip");

  const btnLabels = document.getElementById("btnLabels");
  const btnZoomIn = document.getElementById("btnZoomIn");
  const btnZoomOut = document.getElementById("btnZoomOut");
  const btnZoomReset = document.getElementById("btnZoomReset");

  const statusPill = document.getElementById("statusPill");
  const statusText = document.getElementById("statusText");
  const seqTag = document.getElementById("seqTag");
  const dispPlaceTitle = document.getElementById("dispPlaceTitle");
  const dispPlaceSub = document.getElementById("dispPlaceSub");
  const dispLat = document.getElementById("dispLat");
  const dispLon = document.getElementById("dispLon");
  const dispTime = document.getElementById("dispTime");
  const btnCopy = document.getElementById("btnCopy");
  const outWarning = document.getElementById("outWarning");
  const ramPct = document.getElementById("ramPct");
  const ramFill = document.getElementById("ramFill");
  const ramSystem = document.getElementById("ramSystem");
  const ramProcess = document.getElementById("ramProcess");
  const inferLatency = document.getElementById("inferLatency");
  const inferFps = document.getElementById("inferFps");

  const coordForm = document.getElementById("coordForm");
  const inLat = document.getElementById("inLat");
  const inLon = document.getElementById("inLon");
  const btnClear = document.getElementById("btnClear");

  /**
   * GPS <-> Normalized [0..1] Web Mercator image coordinates on `ntut_map.png`.
   */
  function gpsToUV(lat, lon) {
    if (!mapMeta) return { u: 0.5, v: 0.5, rawU: 0.5, rawV: 0.5, inside: true };

    const gpx = ((lon + 180.0) / 360.0) * mapMeta.world_px;
    const rad = (lat * Math.PI) / 180.0;
    const gpy = ((1.0 - Math.asinh(Math.tan(rad)) / Math.PI) / 2.0) * mapMeta.world_px;

    const rawU = (gpx - mapMeta.crop_origin_x) / mapMeta.width_px;
    const rawV = (gpy - mapMeta.crop_origin_y) / mapMeta.height_px;
    const inside = rawU >= 0 && rawU <= 1 && rawV >= 0 && rawV <= 1;

    return {
      rawU,
      rawV,
      u: Math.min(0.985, Math.max(0.015, rawU)),
      v: Math.min(0.985, Math.max(0.015, rawV)),
      inside,
    };
  }

  function uvToGps(u, v) {
    if (!mapMeta) return [25.04345, 121.5352];
    const gpx = mapMeta.crop_origin_x + u * mapMeta.width_px;
    const gpy = mapMeta.crop_origin_y + v * mapMeta.height_px;
    const lon = (gpx / mapMeta.world_px) * 360.0 - 180.0;
    const wy = gpy / mapMeta.world_px;
    const lat = (180.0 / Math.PI) * Math.atan(Math.sinh(Math.PI * (1.0 - 2.0 * wy)));
    return [lat, lon];
  }

  function screenPxToGps(px, py, width, height) {
    const u = (px - view.tx) / (width * view.zoom);
    const v = (py - view.ty) / (height * view.zoom);
    return uvToGps(u, v);
  }

  function uvToScreenPx(u, v, width, height) {
    const dpr = window.devicePixelRatio || 1;
    const sx = u * width * view.zoom + view.tx;
    const sy = v * height * view.zoom + view.ty;
    return [Math.round(sx * dpr) / dpr, Math.round(sy * dpr) / dpr];
  }

  /**
   * Updates the tactical GPS coordinate graduations along the top & left map bezel
   * dynamically as the user zooms and pans.
   */
  function renderCoordinateBezel(width, height) {
    if (!mapMeta || width <= 0 || height <= 0) return;
    const stops = [0.15, 0.38, 0.62, 0.85];

    rulerLon.innerHTML = stops
      .map((s) => {
        const [, lon] = screenPxToGps(s * width, 0, width, height);
        return `<span class="tick-lon" style="left:${(s * 100).toFixed(1)}%">${lon.toFixed(4)}°E</span>`;
      })
      .join("");

    rulerLat.innerHTML = stops
      .map((s) => {
        const [lat] = screenPxToGps(0, s * height, width, height);
        return `<span class="tick-lat" style="top:${(s * 100).toFixed(1)}%">${lat.toFixed(4)}°</span>`;
      })
      .join("");
  }

  /**
   * Subtle neutral road highlights across all 502 OSM roads (monochrome discipline).
   */
  function drawRoadHighlights(width, height) {
    const dpr = window.devicePixelRatio || 1;
    const targetW = Math.max(1, Math.round(width * dpr));
    const targetH = Math.max(1, Math.round(height * dpr));
    if (roadsCanvas.width !== targetW || roadsCanvas.height !== targetH) {
      roadsCanvas.width = targetW;
      roadsCanvas.height = targetH;
    }

    roadsCtx.clearRect(0, 0, targetW, targetH);
    if (!view.showOverlays || !roadWays.length) return;

    roadsCtx.save();
    roadsCtx.scale(dpr, dpr);
    roadsCtx.lineCap = "round";
    roadsCtx.lineJoin = "round";

    const zScale = Math.pow(view.zoom, 0.65);
    const styles = {
      1: { stroke: "rgba(250, 250, 250, 0.20)", width: 1.8 * zScale },
      2: { stroke: "rgba(250, 250, 250, 0.30)", width: 3.1 * zScale },
      3: { stroke: "rgba(250, 250, 250, 0.40)", width: 4.8 * zScale },
    };

    for (const rank of [1, 2, 3]) {
      const st = styles[rank];
      roadsCtx.beginPath();
      for (let i = 0; i < roadWays.length; i++) {
        const w = roadWays[i];
        if (w.r !== rank) continue;
        const pts = w.p;
        for (let j = 0; j < pts.length; j++) {
          const sx = pts[j][0] * width * view.zoom + view.tx;
          const sy = pts[j][1] * height * view.zoom + view.ty;
          if (j === 0) roadsCtx.moveTo(sx, sy);
          else roadsCtx.lineTo(sx, sy);
        }
      }
      roadsCtx.strokeStyle = st.stroke;
      roadsCtx.lineWidth = st.width;
      roadsCtx.stroke();
    }

    roadsCtx.restore();
  }

  function buildLabelsDom() {
    if (!mapMeta) return;
    labelsLayer.innerHTML = "";
    labelNodes = [];

    for (const st of mainRoadLabels) {
      const el = document.createElement("div");
      el.className = "street-item";
      el.innerHTML = `<span class="street-label" style="--angle:${st.angle.toFixed(2)}deg">${st.name}</span>`;
      labelsLayer.appendChild(el);
      labelNodes.push({ el, u: st.u, v: st.v });
    }

    for (const poi of KEY_POIS) {
      const c = gpsToUV(poi.lat, poi.lon);
      const el = document.createElement("div");
      el.className = "poi-item";
      el.innerHTML = `<span class="poi-tag ${poi.kind}"><i class="poi-marker"></i>${poi.name}</span>`;
      labelsLayer.appendChild(el);
      labelNodes.push({ el, u: c.rawU, v: c.rawV });
    }
  }

  function positionAllOverlays(animatePing = false) {
    const rect = mapViewport.getBoundingClientRect();
    const w = rect.width;
    const h = rect.height;

    renderCoordinateBezel(w, h);
    drawRoadHighlights(w, h);

    for (const item of labelNodes) {
      const [sx, sy] = uvToScreenPx(item.u, item.v, w, h);
      item.el.style.transform = `translate3d(${sx}px, ${sy}px, 0)`;
    }

    const pastEls = historyLayer.children;
    for (let i = 0; i < pastEls.length; i++) {
      const el = pastEls[i];
      const u = parseFloat(el.dataset.u);
      const v = parseFloat(el.dataset.v);
      const [sx, sy] = uvToScreenPx(u, v, w, h);
      el.style.transform = `translate3d(${sx}px, ${sy}px, 0)`;
    }

    if (pings.length > 0) {
      const current = pings[pings.length - 1];
      const pos = gpsToUV(current.lat, current.lon);
      const [sx, sy] = uvToScreenPx(pos.u, pos.v, w, h);
      activePing.classList.toggle("animate-move", animatePing);
      activePing.style.transform = `translate3d(${sx}px, ${sy}px, 0)`;
    }
  }

  // ==========================================================================
  // Zoom, Pan & Live Cursor Readout
  // ==========================================================================
  function clampTransform() {
    const rect = mapViewport.getBoundingClientRect();
    const minTx = Math.min(0, rect.width - rect.width * view.zoom);
    const minTy = Math.min(0, rect.height - rect.height * view.zoom);
    view.tx = Math.min(0, Math.max(minTx, view.tx));
    view.ty = Math.min(0, Math.max(minTy, view.ty));
  }

  function applyTransform() {
    clampTransform();
    mapInner.style.transform = `translate3d(${view.tx.toFixed(2)}px, ${view.ty.toFixed(2)}px, 0) scale(${view.zoom.toFixed(4)})`;
    btnZoomReset.textContent = `${view.zoom.toFixed(1)}×`;
    mapViewport.classList.toggle("zoomed", view.zoom > 1.01);
    positionAllOverlays(false);
  }

  function zoomAt(nextZoom, pivotX, pivotY) {
    const clamped = Math.min(6.0, Math.max(1.0, nextZoom));
    const ratio = clamped / view.zoom;
    view.tx = pivotX - (pivotX - view.tx) * ratio;
    view.ty = pivotY - (pivotY - view.ty) * ratio;
    view.zoom = clamped;
    applyTransform();
  }

  mapViewport.addEventListener(
    "wheel",
    (ev) => {
      ev.preventDefault();
      const rect = mapViewport.getBoundingClientRect();
      const factor = ev.deltaY < 0 ? 1.22 : 1 / 1.22;
      zoomAt(view.zoom * factor, ev.clientX - rect.left, ev.clientY - rect.top);
    },
    { passive: false }
  );

  mapViewport.addEventListener("dblclick", (ev) => {
    if (ev.target.closest(".map-toolbar")) return;
    const rect = mapViewport.getBoundingClientRect();
    if (view.zoom >= 5.5) {
      view.zoom = 1.0;
      view.tx = 0;
      view.ty = 0;
      applyTransform();
    } else {
      zoomAt(view.zoom * 1.65, ev.clientX - rect.left, ev.clientY - rect.top);
    }
  });

  mapViewport.addEventListener("mousedown", (ev) => {
    if (ev.button !== 0 || ev.target.closest(".map-toolbar")) return;
    view.dragging = true;
    view.startX = ev.clientX;
    view.startY = ev.clientY;
    view.originTx = view.tx;
    view.originTy = view.ty;
    mapViewport.classList.add("dragging");
  });

  window.addEventListener("mousemove", (ev) => {
    const rect = mapViewport.getBoundingClientRect();
    const px = ev.clientX - rect.left;
    const py = ev.clientY - rect.top;
    if (mapMeta && px >= 0 && px <= rect.width && py >= 0 && py <= rect.height) {
      const [lat, lon] = screenPxToGps(px, py, rect.width, rect.height);
      cursorGps.textContent = `${lat.toFixed(6)}°N  ${lon.toFixed(6)}°E`;
    }

    if (!view.dragging) return;
    view.tx = view.originTx + (ev.clientX - view.startX);
    view.ty = view.originTy + (ev.clientY - view.startY);
    applyTransform();
  });

  window.addEventListener("mouseup", () => {
    if (!view.dragging) return;
    view.dragging = false;
    mapViewport.classList.remove("dragging");
  });

  window.addEventListener("resize", applyTransform);

  btnZoomIn.addEventListener("click", () => {
    const rect = mapViewport.getBoundingClientRect();
    zoomAt(view.zoom * 1.4, rect.width / 2, rect.height / 2);
  });

  btnZoomOut.addEventListener("click", () => {
    const rect = mapViewport.getBoundingClientRect();
    zoomAt(view.zoom / 1.4, rect.width / 2, rect.height / 2);
  });

  btnZoomReset.addEventListener("click", () => {
    view.zoom = 1.0;
    view.tx = 0;
    view.ty = 0;
    applyTransform();
  });

  btnLabels.addEventListener("click", () => {
    view.showOverlays = !view.showOverlays;
    labelsLayer.hidden = !view.showOverlays;
    roadsCanvas.hidden = !view.showOverlays;
    btnLabels.classList.toggle("active", view.showOverlays);
    positionAllOverlays(false);
  });

  // ==========================================================================
  // Graphite Inspector Rail Rendering
  // ==========================================================================
  function splitAddress(address) {
    if (!address || address === "Finding nearest address…") {
      return { title: "Resolving nearest address…", sub: "Taipei, Taiwan" };
    }
    const parts = address.split(",").map((s) => s.trim()).filter(Boolean);
    if (parts.length <= 1) {
      return { title: address, sub: "Taipei" };
    }
    if (/^No\.\s*\S+$/i.test(parts[0]) && parts.length >= 2) {
      return {
        title: `${parts[0]}, ${parts[1]}`,
        sub: parts.slice(2).join(", ") || "Taipei",
      };
    }
    return {
      title: parts[0],
      sub: parts.slice(1).join(", "),
    };
  }

  function render(animatePing = false) {
    btnClear.hidden = pings.length === 0;

    if (!pings.length) {
      activePing.hidden = true;
      historyLayer.innerHTML = "";
      seqTag.textContent = "STANDBY";
      seqTag.classList.remove("active");
      dispPlaceTitle.textContent = "Awaiting target fix";
      dispPlaceSub.textContent =
        "Push a GPS coordinate to place a target marker and resolve the nearest street address.";
      dispLat.textContent = "—";
      dispLon.textContent = "—";
      dispTime.textContent = "—";
      btnCopy.hidden = true;
      outWarning.hidden = true;
      positionAllOverlays(false);
      return;
    }

    historyLayer.innerHTML = pings
      .slice(0, -1)
      .map((p) => {
        const pos = gpsToUV(p.lat, p.lon);
        return `<div class="past-ping-item" data-u="${pos.u}" data-v="${pos.v}"><span class="past-ping" title="#${p.seq}: ${p.lat}, ${p.lon}"></span></div>`;
      })
      .join("");

    const current = pings[pings.length - 1];
    const pos = gpsToUV(current.lat, current.lon);
    const addr = splitAddress(current.address);

    activePing.hidden = false;
    pingTooltip.textContent = `${current.lat.toFixed(5)}, ${current.lon.toFixed(5)}`;

    seqTag.textContent = `FIX #${String(current.seq).padStart(2, "0")}`;
    seqTag.classList.add("active");
    dispPlaceTitle.textContent = addr.title;
    dispPlaceSub.textContent = addr.sub;
    dispLat.textContent = `${current.lat.toFixed(6)}° N`;
    dispLon.textContent = `${current.lon.toFixed(6)}° E`;
    const timeStr = current.time_local || "LIVE";
    dispTime.textContent =
      telemetry && typeof telemetry.infer_ms === "number"
        ? `${timeStr} · ${telemetry.infer_ms.toFixed(0)} ms`
        : timeStr;
    btnCopy.hidden = false;
    outWarning.hidden = pos.inside;

    positionAllOverlays(animatePing);
  }

  function renderTelemetry() {
    const latency = telemetry && (typeof telemetry.latency_ms === "number" ? telemetry.latency_ms : null);
    const fps = telemetry && (typeof telemetry.fps === "number" ? telemetry.fps : null);
    inferLatency.textContent = latency !== null ? `${latency.toFixed(0)} ms` : "—";
    inferFps.textContent = fps !== null ? `${fps.toFixed(1)} FPS` : "—";

    if (!telemetry || typeof telemetry.ram_used_mb !== "number") {
      ramPct.textContent = "IDLE";
      ramPct.removeAttribute("data-level");
      ramFill.style.width = "0%";
      ramFill.dataset.level = "nominal";
      ramSystem.textContent = "—";
      ramProcess.textContent = "—";
      return;
    }

    const total = telemetry.ram_total_mb;
    const used = telemetry.ram_used_mb;
    const pct =
      typeof telemetry.ram_pct === "number"
        ? telemetry.ram_pct
        : total > 0
          ? (100 * used) / total
          : 0;
    const clampedPct = Math.max(0, Math.min(100, pct));
    const level = clampedPct >= 90 ? "critical" : clampedPct >= 75 ? "warn" : "nominal";

    ramPct.textContent = `${clampedPct.toFixed(1)}%`;
    ramPct.dataset.level = level;
    ramFill.style.width = `${clampedPct.toFixed(1)}%`;
    ramFill.dataset.level = level;
    ramSystem.textContent =
      typeof total === "number"
        ? `${Math.round(used).toLocaleString()} / ${Math.round(total).toLocaleString()} MB`
        : `${Math.round(used).toLocaleString()} MB`;
    ramProcess.textContent =
      typeof telemetry.proc_rss_mb === "number"
        ? `${telemetry.proc_rss_mb.toFixed(1)} MB`
        : "—";
  }

  btnCopy.addEventListener("click", () => {
    if (!pings.length) return;
    const c = pings[pings.length - 1];
    navigator.clipboard.writeText(`${c.lat.toFixed(6)}, ${c.lon.toFixed(6)}`).then(() => {
      btnCopy.textContent = "COPIED";
      setTimeout(() => (btnCopy.textContent = "COPY"), 1200);
    });
  });

  inLat.addEventListener("input", () => {
    const val = inLat.value.trim();
    if (val.includes(",")) {
      const parts = val.split(",").map((s) => s.trim());
      if (parts.length >= 2 && parts[0] && parts[1]) {
        inLat.value = parts[0];
        inLon.value = parts[1];
      }
    }
  });

  coordForm.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const lat = parseFloat(inLat.value.trim());
    const lon = parseFloat(inLon.value.trim());
    if (!Number.isFinite(lat) || !Number.isFinite(lon)) return;

    await fetch("/api/position", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ lat, lon }),
    });
  });

  btnClear.addEventListener("click", async () => {
    await fetch("/api/clear", { method: "POST" });
  });

  fetch("/roads.json")
    .then((r) => (r.ok ? r.json() : null))
    .then((data) => {
      if (!data) return;
      roadWays = Array.isArray(data.ways) ? data.ways : [];
      mainRoadLabels = Array.isArray(data.main_labels) ? data.main_labels : [];
      buildLabelsDom();
      positionAllOverlays(false);
    })
    .catch(() => {});

  function connectStream() {
    const es = new EventSource("/api/events");
    es.onopen = () => {
      statusPill.dataset.state = "live";
      statusText.textContent = "LIVE";
    };

    es.addEventListener("snapshot", (ev) => {
      const data = JSON.parse(ev.data);
      mapMeta = data.map;
      buildLabelsDom();
      pings = Array.isArray(data.pings) ? data.pings : [];
      telemetry = data.telemetry || null;
      render(false);
      renderTelemetry();
    });

    es.addEventListener("ping", (ev) => {
      const ping = JSON.parse(ev.data);
      if (!pings.length || pings[pings.length - 1].seq !== ping.seq) {
        pings.push(ping);
      }
      if (ping.telemetry) {
        telemetry = ping.telemetry;
        renderTelemetry();
      }
      render(true);
    });

    es.addEventListener("telemetry", (ev) => {
      telemetry = JSON.parse(ev.data);
      renderTelemetry();
    });

    es.addEventListener("address", (ev) => {
      const upd = JSON.parse(ev.data);
      for (const p of pings) {
        if (p.seq === upd.seq) {
          p.address = upd.address;
          p.address_pending = false;
        }
      }
      render(false);
    });

    es.addEventListener("clear", () => {
      pings = [];
      render(false);
    });

    es.onerror = () => {
      statusPill.dataset.state = "offline";
      statusText.textContent = "OFFLINE";
      es.close();
      setTimeout(connectStream, 2000);
    };
  }

  connectStream();
})();
