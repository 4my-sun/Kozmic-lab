(() => {
  const PIGMENTS = {
    red: "url(#wash-red) #D44530",
    blue: "url(#wash-blue) #2A75C7",
    green: "url(#wash-green) #3B8A4E",
    yellow: "url(#wash-yellow) #E9B83B",
    white: "url(#wash-white) #FCFBF8",
    black: "url(#wash-black) #22201E",
  };

  let selectedColour = "green";
  let selectedShape = "star";
  let lastJournalId = 0;
  const openInspectIds = new Set();

  const els = {
    metaTick: document.getElementById("meta-tick"),
    metaBridge: document.getElementById("meta-bridge"),
    topStatusText: document.getElementById("top-status-text"),
    topStatusDot: document.getElementById("top-status-dot"),
    btnPause: document.getElementById("btn-pause"),
    btnSaveReload: document.getElementById("btn-save-reload"),
    btnReset: document.getElementById("btn-reset"),
    sunMoonSvg: document.getElementById("sun-moon-svg"),
    sleepSwitchBtn: document.getElementById("sleep-switch-btn"),
    sleepSublabel: document.getElementById("sleep-sublabel"),
    btnPlace: document.getElementById("btn-place"),
    btnPulse: document.getElementById("btn-pulse"),
    btnClear: document.getElementById("btn-clear"),
    btnAuto: document.getElementById("btn-auto"),
    windowStimulus: document.getElementById("window-stimulus"),
    windowCaption: document.getElementById("window-caption"),
    eyesBtn: document.getElementById("eyes-btn"),
    eyesSvg: document.getElementById("tiko-eyes-svg"),
    eyesCaption: document.getElementById("eyes-caption"),
    promptSlotValue: document.getElementById("prompt-slot-value"),
    bridgePill: document.getElementById("bridge-pill"),
    surprisePath: document.getElementById("surprise-path"),
    surprisePeakDot: document.getElementById("surprise-peak-dot"),
    surpriseCaption: document.getElementById("surprise-caption"),
    traceBar: document.getElementById("trace-bar"),
    traceCaption: document.getElementById("trace-caption"),
    gemmaStatusPill: document.getElementById("gemma-status-pill"),
    journalStream: document.getElementById("journal-stream"),
    sleepBanner: document.getElementById("sleep-banner"),
    btnWakeBanner: document.getElementById("btn-wake-banner"),
    chatForm: document.getElementById("chat-form"),
    chatInput: document.getElementById("chat-input"),
  };

  // Build 44 cells for Cadence associative trace once
  const traceCells = [];
  for (let i = 0; i < 44; i++) {
    const cell = document.createElement("div");
    cell.className = "trace-cell";
    els.traceBar.appendChild(cell);
    traceCells.push(cell);
  }

  function syncPaletteSelection() {
    document.querySelectorAll(".swatch-btn").forEach((btn) => {
      btn.classList.toggle("selected", btn.dataset.colour === selectedColour);
      btn.setAttribute("aria-pressed", String(btn.dataset.colour === selectedColour));
    });
    document.querySelectorAll(".shape-btn").forEach((btn) => {
      btn.classList.toggle("selected", btn.dataset.shape === selectedShape);
      btn.setAttribute("aria-pressed", String(btn.dataset.shape === selectedShape));
    });
  }
  syncPaletteSelection();

  document.querySelectorAll(".swatch-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      selectedColour = btn.dataset.colour;
      syncPaletteSelection();
    });
  });

  document.querySelectorAll(".shape-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      selectedShape = btn.dataset.shape;
      syncPaletteSelection();
    });
  });

  async function postJson(url, body = null) {
    const opts = { method: "POST", headers: {} };
    if (body !== null) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
    const res = await fetch(url, opts);
    if (!res.ok) {
      const txt = await res.text();
      throw new Error(txt || res.statusText);
    }
    return res.json();
  }

  function renderWindowStimulus(item, pulseRemaining) {
    if (!item) {
      els.windowStimulus.innerHTML = "";
      els.windowCaption.textContent = "EMPTY · QUIET";
      return;
    }
    const [colour, shape] = item;
    const paint = PIGMENTS[colour] || PIGMENTS.green;
    let svgShape = "";
    if (shape === "circle") {
      svgShape = `<circle cx="0" cy="0" r="24" fill="${paint}" stroke="#1C1A18" stroke-width="2" />`;
    } else if (shape === "square") {
      svgShape = `<rect x="-22" y="-22" width="44" height="44" rx="2" fill="${paint}" stroke="#1C1A18" stroke-width="2" />`;
    } else if (shape === "triangle") {
      svgShape = `<polygon points="0,-26 26,21 -26,21" fill="${paint}" stroke="#1C1A18" stroke-width="2" stroke-linejoin="round" />`;
    } else if (shape === "star") {
      svgShape = `<polygon points="0,-28 7.6,-9.6 27,-7.6 12.2,5.6 16.4,25 0,15 -16.4,25 -12.2,5.6 -27,-7.6 -7.6,-9.6" fill="${paint}" stroke="#1C1A18" stroke-width="1.9" stroke-linejoin="round" />`;
    } else {
      svgShape = `<polygon points="0,-27 24,0 0,27 -24,0" fill="${paint}" stroke="#1C1A18" stroke-width="2" stroke-linejoin="round" />`;
    }
    els.windowStimulus.innerHTML = svgShape;
    const label = `${colour.toUpperCase()} ${shape.toUpperCase()}`;
    els.windowCaption.textContent = pulseRemaining > 0 ? `${label} · ${pulseRemaining.toFixed(1)}s` : label;
  }

  function renderSurprise(history, currentMax, threshold) {
    const w = 218;
    const baseY = 56;
    const topY = 8;
    const maxScale = Math.max(2.8, threshold * 1.5);
    const threshY = baseY - (threshold / maxScale) * (baseY - topY);

    if (!history || history.length < 2) {
      els.surprisePath.setAttribute("d", `M6 ${baseY} L224 ${baseY}`);
      els.surprisePeakDot.setAttribute("opacity", "0");
    } else {
      const n = history.length;
      const pts = history.map((h, idx) => {
        const x = 6 + (idx / Math.max(1, n - 1)) * w;
        const clamped = Math.min(maxScale, Math.max(0, h.max));
        const y = baseY - (clamped / maxScale) * (baseY - topY);
        return { x, y, knock: h.knock };
      });
      const d = pts.map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(" ");
      els.surprisePath.setAttribute("d", d);

      const lastKnock = [...pts].reverse().find((p) => p.knock);
      if (lastKnock) {
        els.surprisePeakDot.setAttribute("cx", lastKnock.x.toFixed(1));
        els.surprisePeakDot.setAttribute("cy", lastKnock.y.toFixed(1));
        els.surprisePeakDot.setAttribute("opacity", "1");
      } else {
        els.surprisePeakDot.setAttribute("opacity", "0");
      }
    }

    const thLine = document.querySelector("#surprise-svg line");
    if (thLine) {
      thLine.setAttribute("y1", threshY.toFixed(1));
      thLine.setAttribute("y2", threshY.toFixed(1));
    }

    if (currentMax >= threshold) {
      els.surpriseCaption.textContent = `${currentMax.toFixed(2)} → KNOCKED GEMMA`;
    } else if (currentMax > 0.05) {
      els.surpriseCaption.textContent = `${currentMax.toFixed(2)} · SETTLING`;
    } else {
      els.surpriseCaption.textContent = `0.00 · HABITUATED`;
    }
  }

  function renderTrace(cells, norm, active) {
    for (let i = 0; i < traceCells.length; i++) {
      const val = cells[i] || 0;
      const mag = Math.min(1, Math.abs(val) / 1.5);
      if (mag < 0.04) {
        traceCells[i].style.background = "rgba(28, 26, 24, 0.06)";
      } else if (i < 24) {
        traceCells[i].style.background = `rgba(42, 117, 199, ${(0.25 + 0.7 * mag).toFixed(2)})`;
      } else {
        traceCells[i].style.background = `rgba(59, 138, 78, ${(0.25 + 0.7 * mag).toFixed(2)})`;
      }
    }
    els.traceCaption.textContent = active
      ? `BOUND MEMORY · NORM ${norm.toFixed(2)} (PERSISTS WHEN BLANK)`
      : "BOUND MEMORY · EMPTY";
  }

  function escapeHtml(s) {
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function renderJournal(entries) {
    const stickToBottom =
      els.journalStream.scrollHeight - els.journalStream.scrollTop - els.journalStream.clientHeight < 60;

    const newestId = entries.length ? entries[entries.length - 1].id : 0;
    if (newestId === lastJournalId && entries.length > 0) {
      return;
    }
    lastJournalId = newestId;

    els.journalStream.innerHTML = entries
      .map((entry) => {
        const inspectHtml = entry.inspect
          ? `<button class="inspect-btn" type="button" data-inspect-id="${entry.id}">INSPECT</button>`
          : "";
        const isOpen = openInspectIds.has(entry.id);
        const drawerHtml = entry.inspect
          ? `<div class="inspect-drawer ${isOpen ? "" : "hidden"}" id="inspect-${entry.id}">
               <div><strong>Prompt slot:</strong> <code>${escapeHtml(entry.inspect.prompt_slot_text)}</code></div>
               <div><strong>Bridge:</strong> ${entry.inspect.injected ? `Layer ${entry.inspect.layer} · ${entry.inspect.method} · gain ${entry.inspect.gain}` : "None (blank memory)"}</div>
               <div><strong>Cadence norm:</strong> ${entry.inspect.memory_norm} · <strong>Latency:</strong> ${entry.inspect.latency_ms} ms (${entry.inspect.tokens} tok)${entry.inspect.is_held_out !== null ? ` · <strong>Held-out pair:</strong> ${entry.inspect.is_held_out ? "yes" : "no"}` : ""}</div>
             </div>`
          : "";

        if (entry.kind === "telemetry" || entry.kind === "system" || entry.kind === "world" || entry.kind === "error") {
          return `<div class="entry ${entry.kind}">
            <div>T${String(entry.tick).padStart(3, "0")} · ${escapeHtml(entry.speaker)} — ${escapeHtml(entry.text)}</div>
          </div>`;
        }

        const label = `${escapeHtml(entry.speaker || "HUMAN")}:`;
        const textBody = entry.kind === "tiko" ? `"${escapeHtml(entry.text)}"` : escapeHtml(entry.text);
        return `<div class="entry ${entry.kind}">
          <div class="entry-head">
            <span class="speaker-tag">${label}</span>
          </div>
          <div class="entry-body">${textBody}</div> ${inspectHtml}
          ${drawerHtml}
        </div>`;
      })
      .join("");

    els.journalStream.querySelectorAll(".inspect-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = Number(btn.dataset.inspectId);
        const target = document.getElementById(`inspect-${id}`);
        if (!target) return;
        const willOpen = target.classList.contains("hidden");
        target.classList.toggle("hidden", !willOpen);
        if (willOpen) openInspectIds.add(id);
        else openInspectIds.delete(id);
      });
    });

    if (stickToBottom) {
      els.journalStream.scrollTop = els.journalStream.scrollHeight;
    }
  }

  function renderState(s) {
    els.metaTick.textContent = `TICK ${String(s.tick).padStart(3, "0")}`;
    els.metaBridge.textContent = `LAYER ${s.layer} · ${s.method.toUpperCase()} ${s.rank}D`;

    const isAsleep = s.tiko_state === "asleep";
    const isBusy = s.gemma_busy;

    els.topStatusText.textContent = isAsleep ? "ASLEEP" : isBusy ? "THINKING" : "AWAKE";
    els.topStatusDot.className = `status-dot ${isAsleep ? "asleep" : isBusy ? "thinking" : "awake"}`;

    els.sunMoonSvg.classList.toggle("asleep", isAsleep);
    els.sleepSublabel.textContent = isAsleep
      ? "RESTING ([SLEEP]) · CLICK TO WAKE"
      : "TIKO MAY REST ANYTIME ([SLEEP])";

    els.eyesSvg.classList.toggle("asleep", isAsleep);
    els.eyesSvg.classList.toggle("thinking", !isAsleep && isBusy);
    els.eyesCaption.textContent = isAsleep ? "TIKO · ASLEEP" : isBusy ? "TIKO · THINKING" : "TIKO · AWAKE";

    els.bridgePill.textContent = s.memory_active ? `LAYER ${s.layer} · VECTOR ACTIVE` : "BLANK · NO INJECTION";
    els.bridgePill.className = `bridge-pill ${s.memory_active ? "active" : "blank"}`;

    els.btnPause.textContent = s.paused ? "RESUME" : "PAUSE";
    els.btnPause.classList.toggle("active", s.paused);

    els.btnAuto.textContent = s.auto_world_active ? "STOP AUTO" : "AUTO 1 MIN";
    els.btnAuto.classList.toggle("running", s.auto_world_active);

    if (isAsleep) {
      els.gemmaStatusPill.textContent = "ASLEEP · [SLEEP]";
      els.gemmaStatusPill.className = "gemma-status asleep";
    } else if (isBusy) {
      els.gemmaStatusPill.textContent = "INFERENCE...";
      els.gemmaStatusPill.className = "gemma-status inference";
    } else {
      els.gemmaStatusPill.textContent = "IDLE · 0 TOK/S";
      els.gemmaStatusPill.className = "gemma-status";
    }
    els.sleepBanner.classList.toggle("hidden", !isAsleep);

    renderWindowStimulus(s.current_item, s.pulse_remaining_seconds);
    renderSurprise(s.surprise_history, s.surprise_max, s.surprise_threshold);
    renderTrace(s.memory_cells, s.memory_norm, s.memory_active);
    renderJournal(s.journal);
  }

  // Subtle natural blink while awake
  setInterval(() => {
    if (!els.eyesSvg.classList.contains("asleep") && !els.eyesSvg.classList.contains("thinking")) {
      els.eyesSvg.classList.add("blinking");
      setTimeout(() => els.eyesSvg.classList.remove("blinking"), 150);
    }
  }, 4200);

  // Controls
  els.btnPlace.addEventListener("click", () => {
    postJson("/api/stimulus", { colour: selectedColour, shape: selectedShape, mode: "place" }).then(renderState);
  });
  els.btnPulse.addEventListener("click", () => {
    postJson("/api/stimulus", {
      colour: selectedColour,
      shape: selectedShape,
      mode: "pulse",
      pulse_seconds: 3.0,
    }).then(renderState);
  });
  els.btnClear.addEventListener("click", () => postJson("/api/clear").then(renderState));
  els.btnAuto.addEventListener("click", () => postJson("/api/auto-world").then(renderState));
  els.btnPause.addEventListener("click", () => postJson("/api/pause").then(renderState));
  els.btnSaveReload.addEventListener("click", () => postJson("/api/save-reload").then(renderState));
  els.btnReset.addEventListener("click", () => {
    lastJournalId = 0;
    postJson("/api/reset").then(renderState);
  });
  els.sleepSwitchBtn.addEventListener("click", () => postJson("/api/wake").then(renderState));
  els.eyesBtn.addEventListener("click", () => postJson("/api/wake").then(renderState));
  els.btnWakeBanner.addEventListener("click", () => postJson("/api/wake").then(renderState));

  els.chatForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const msg = els.chatInput.value.trim();
    if (!msg) return;
    els.chatInput.value = "";
    try {
      const speakerParam = new URLSearchParams(window.location.search).get("speaker");
      const payload = speakerParam ? { message: msg, speaker: speakerParam } : { message: msg };
      const state = await postJson("/api/chat", payload);
      renderState(state);
    } catch (err) {
      console.error(err);
    }
  });

  // Live SSE stream
  function connectEvents() {
    const es = new EventSource("/api/events");
    es.onmessage = (evt) => {
      try {
        renderState(JSON.parse(evt.data));
      } catch (err) {
        console.error(err);
      }
    };
    es.onerror = () => {
      es.close();
      setTimeout(connectEvents, 1500);
    };
  }

  fetch("/api/state").then((r) => r.json()).then(renderState).catch(console.error);
  connectEvents();
})();
