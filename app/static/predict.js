// Sends the form to /api/predict when a value changes and shows the result.
(function () {
  const form = document.getElementById("form"), out = document.getElementById("result");
  const sliders = ["Traditional_Study_Hours", "Weekly_GenAI_Hours", "Tool_Diversity", "Perceived_AI_Dependency"];
  const f2 = (v) => v.toFixed(2), sg = (v) => (v >= 0 ? "+" : "\u2212") + Math.abs(v).toFixed(2);
  const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  function scale(r) {
    const L = 20, R = 540, x = (v) => (L + (v - 1) / 3 * (R - L)).toFixed(1);
    let s = `<svg class="scale w-100" viewBox="0 0 560 70" role="img" aria-label="Predicted GPA ${f2(r.pred)}, likely range ${f2(r.lo)} to ${f2(r.hi)}">`;
    s += `<rect x="${L}" y="22" width="${R - L}" height="10" rx="5" fill="#e9ecef"/>`;
    s += `<rect x="${x(r.lo)}" y="22" width="${Math.max(3, (r.hi - r.lo) / 3 * (R - L)).toFixed(1)}" height="10" rx="5" fill="#9ec5fe"/>`;
    s += `<circle cx="${x(r.pred_no)}" cy="27" r="5" fill="#fff" stroke="#6c757d" stroke-width="1.5"/>`;
    s += `<circle cx="${x(r.pred)}" cy="27" r="7" fill="#0d6efd"/>`;
    s += `<line x1="${x(r.prior)}" x2="${x(r.prior)}" y1="14" y2="40" stroke="#212529" stroke-width="1.5" stroke-dasharray="3 2"/>`;
    [1, 1.5, 2, 2.5, 3, 3.5, 4].forEach((v) => { s += `<text x="${x(v)}" y="58" text-anchor="middle">${v.toFixed(1)}</text>`; });
    s += `</svg><div class="d-flex flex-wrap gap-3 small text-muted">
      <span><span class="d-inline-block rounded-circle bg-primary" style="width:10px;height:10px"></span> Prediction</span>
      <span><span class="d-inline-block rounded" style="width:18px;height:8px;background:#9ec5fe"></span> Likely range (90%)</span>
      <span><span class="d-inline-block rounded-circle border border-secondary" style="width:10px;height:10px"></span> Without GenAI habits</span>
      <span>┆ Prior GPA</span></div>`;
    return s;
  }
  function render(r) {
    const mx = Math.max(0.05, ...r.drivers.map((d) => Math.abs(d.effect)));
    let h = `<div class="d-flex align-items-baseline gap-3 flex-wrap"><span class="big-gpa tabular">${f2(r.pred)}</span>
      <span class="text-muted">likely ${f2(r.lo)} to ${f2(r.hi)} · ${sg(r.pred - r.prior)} from prior GPA ${f2(r.prior)}</span></div>`;
    h += `<div class="mt-3">${scale(r)}</div>`;
    h += `<table class="table table-sm mt-3 mb-0"><tr><td>With GenAI habits</td><td class="text-end tabular">${f2(r.pred)}</td></tr>
      <tr><td>Without GenAI habits</td><td class="text-end tabular">${f2(r.pred_no)}</td></tr>
      <tr><td>Difference</td><td class="text-end tabular fw-semibold">${sg(r.pred - r.pred_no)}</td></tr></table>`;
    r.warnings.forEach((w) => { h += `<div class="alert alert-warning small mt-3 mb-0">${esc(w)}</div>`; });
    h += `<h6 class="mt-4 mb-1">Main factors for this student</h6><p class="small text-muted mb-2">Change in the prediction compared with a typical value for each input.</p>`;
    r.drivers.forEach((d) => {
      const w = Math.abs(d.effect) / mx * 50, left = d.effect >= 0 ? 50 : 50 - w, col = d.effect >= 0 ? "#198754" : "#dc3545";
      h += `<div class="factor"><span>${esc(d.name)}</span><span class="track" aria-hidden="true"><span class="fill" style="left:${left}%;width:${w}%;background:${col}"></span></span><span class="val">${sg(d.effect)}</span></div>`;
    });
    h += `<div class="alert alert-light border small mt-3 mb-0">These are patterns in the training data, not advice on what a student should change.</div>`;
    out.innerHTML = h;
  }
  let timer = null, seq = 0;
  function update() {
    sliders.forEach((k) => {
      const el = document.getElementById(k);
      document.getElementById("o-" + k).textContent = el.step === "1" ? el.value : Number(el.value).toFixed(1);
    });
    clearTimeout(timer);
    timer = setTimeout(async () => {
      const my = ++seq, data = {};
      new FormData(form).forEach((v, k) => { data[k] = v; });
      try {
        const res = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });
        const body = await res.json();
        if (my !== seq) return;
        if (!res.ok) { out.innerHTML = body.errors.map((e) => `<div class="alert alert-danger small mb-2">${esc(e)}</div>`).join(""); return; }
        render(body);
      } catch (e) {
        out.innerHTML = `<div class="alert alert-danger small mb-0">Could not reach the app. Check that app.py is still running.</div>`;
      }
    }, 120);
  }
  form.addEventListener("input", update);
  form.addEventListener("change", update);
  update();
})();
