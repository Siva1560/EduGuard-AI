const $ = s => document.querySelector(s);
const esc = v => String(v).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const PAGES = ["Dashboard", "Student analysis", "What-if simulator", "Career guidance", "Mentor chat", "Mock interview", "Mentor follow-ups", "Model lab", "Messages"];
const STUDENT_PAGES = ["My progress", "What-if simulator", "Career guidance", "Mentor chat", "Mock interview", "My follow-ups"];
let students = [], features = {}, page = PAGES[0], picked = 0, role = "teacher";

function toast(msg) {
  const t = $("#toast"); t.textContent = msg; t.className = "show";
  setTimeout(() => t.className = "", 2500);
}
async function api(path, body, raw) {
  const res = await fetch("/api/" + path, body === undefined ? {} :
    { method: "POST", body: raw ? body : JSON.stringify(body), headers: { "Content-Type": raw ? "text/csv" : "application/json" } });
  if (!res.ok) {
    const e = await res.json().catch(() => ({}));
    if (res.status === 401 && path !== "login" && path !== "me") showLogin();
    const msg = typeof e.detail === "string" ? e.detail : "Please check the values entered.";
    if (!(res.status === 401 && path === "me")) toast(msg);
    throw new Error(msg);
  }
  return /pdf|csv/.test(res.headers.get("content-type")) ? res.blob() : res.json();
}
function showHome() { $("#app").hidden = true; $("#site").hidden = false; }
function showLogin() { showHome(); $("#login").hidden = false; $("#user").focus(); }
async function start() {
  const data = await api("me");
  students = data.students; features = data.features; role = data.role; picked = 0;
  page = role === "teacher" ? PAGES[0] : STUDENT_PAGES[0];
  $(".upload").hidden = role !== "teacher";
  $("#login").hidden = true; $("#site").hidden = true; $("#app").hidden = false;
  window.scrollTo(0, 0);
  draw();
}
async function refresh() { students = (await api("me")).students; draw(); }
async function save(blob, name) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob); link.download = name; link.click(); URL.revokeObjectURL(link.href);
}
const tag = c => c ? `<span class="tag ${c === "Falling" ? "good" : "warn"}">${c}</span>` : "";
const decided = r => r ? `<span class="tag ${r.decision === "Confirmed" ? "warn" : "good"}">${r.decision}</span>` : "";
const badge = l => `<span class="badge ${l}">${l}</span>`;
const bar = (label, pct, text, cls = "") =>
  `<div class="row"><span>${esc(label)}</span><div class="track"><i class="${cls}" style="width:${pct}%"></i></div><span>${text}</span></div>`;
const table = (heads, rows) =>
  `<div class="scroll"><table><tr>${heads.map(h => `<th>${h}</th>`).join("")}</tr>${rows.map(r => `<tr>${r.map(c => `<td>${c}</td>`).join("")}</tr>`).join("")}</table></div>`;
const values = s => Object.fromEntries(Object.keys(features).map(k => [k, s[k]]));
const ring = a => `<div class="ring" style="--p:${a.risk_percent};--c:var(--${{High:"high",Medium:"med",Low:"low"}[a.risk_level]})"><span>${a.risk_percent}%</span></div>${badge(a.risk_level)}`;
const picker = () => role === "student" ? `<div id="body"></div>` : `<div class="card"><label>Student (highest risk first)<select id="pick">${students.map((s, i) =>
  `<option value="${i}" ${i === picked ? "selected" : ""}>${esc(s.student)}</option>`).join("")}</select></label></div><div id="body"></div>`;

const views = {
  "Dashboard"() {
    const count = l => students.filter(s => s.risk_level === l).length;
    const sections = [...new Set(students.map(s => s.section))].sort();
    const high = count("High"), med = count("Medium"), low = count("Low"), n = students.length || 1;
    const top = students.filter(s => s.risk_level !== "Low").slice(0, 3);
    const changes = students.filter(s => s.change === "New flag" || s.change === "Rising");
    $("#view").innerHTML = `<div class="banner"><div><h2>Welcome, teacher 👋</h2><p>${high + med} of ${students.length} students may need support.</p></div>
      <span><button id="review">Review the top student →</button> <button id="export" class="ghost2">Download class CSV</button></span></div>
      <div class="cards stat">${[["👥", "Students", students.length, "all"], ["🚨", "High risk", high, "h"], ["⚠️", "Medium risk", med, "m"], ["✅", "Low risk", low, "l"]]
      .map(([i, t, v, c]) => `<div class="card ${c}"><span>${i}</span>${t}<b class="big">${v}</b></div>`).join("")}</div>
      <div class="two"><div class="card center"><h3>Class risk mix</h3>
        <div class="donut" style="--a:${100 * high / n}%;--b:${100 * (high + med) / n}%"><span>${Math.round(100 * (high + med) / n)}%<small>flagged</small></span></div>
        <p><span class="badge High">High ${high}</span> <span class="badge Medium">Medium ${med}</span> <span class="badge Low">Low ${low}</span></p></div>
      <div class="card"><h3>Priority students</h3>${top.map(s => `<button class="person" data-go="${students.indexOf(s)}"><i>${esc(s.student.slice(-2))}</i>
        <span><b>${esc(s.student)}</b><small>Section ${esc(s.section)} · ${s.sem2_approved}/${s.sem2_enrolled} units passed</small></span>${badge(s.risk_level)}</button>`).join("") || "Nobody is flagged."}</div></div>
      <div class="card"><h3>Changed since the last upload</h3>${changes.map(s => `<button class="person" data-go="${students.indexOf(s)}"><i>${esc(s.student.slice(-2))}</i>
        <span><b>${esc(s.student)}</b><small>${s.risk_percent}% risk now</small></span>${tag(s.change)}</button>`).join("") ||
        "<p class='muted'>Nothing new. Upload next semester's results and students who newly cross into Medium or High risk, or whose risk jumps by 10+ points, appear here.</p>"}</div>
      <div class="card"><h3>Students flagged by section</h3>${sections.map(sec => {
        const all = students.filter(s => s.section === sec), f = all.filter(s => s.risk_level !== "Low").length;
        return bar("Section " + sec, 100 * f / all.length, `${f}/${all.length}`);
      }).join("")}</div>
      <div class="card"><h3>Who needs help first</h3><input id="search" placeholder="Search by student name"><div id="list"></div></div>`;
    const list = () => {
      const q = $("#search").value.toLowerCase();
      $("#list").innerHTML = table(["Student", "Section", "Sem 1 passed", "Sem 2 passed", "Sem 2 grade", "Risk", "Level", "Rules", "Trend", "Change", "Mentor"],
        students.filter(s => s.student.toLowerCase().includes(q)).map(s =>
          [esc(s.student), esc(s.section), `${s.sem1_approved}/${s.sem1_enrolled}`, `${s.sem2_approved}/${s.sem2_enrolled}`, s.sem2_grade.toFixed(1), s.risk_percent + "%", badge(s.risk_level), s.n_flags, s.trend, tag(s.change), decided(s.review)]));
    };
    $("#search").oninput = list; list();
    const open = i => { picked = i; page = "Student analysis"; draw(); window.scrollTo(0, 0); };
    document.querySelectorAll("[data-go]").forEach(b => b.onclick = () => open(Number(b.dataset.go)));
    $("#review").onclick = () => open(0);
    $("#export").onclick = async () => save(await api("export"), "eduguard_class.csv");
  },
  async "Student analysis"() {
    const s = students[picked], a = await api("analyze", values(s));
    if (page !== "Student analysis" && page !== "My progress") return;
    const max = Math.max(...a.why.map(w => Math.abs(w.value)), 0.1);
    $("#body").innerHTML = `<div class="two"><div class="card center"><h3>Current risk</h3>${ring(a)}</div>
      <div class="card"><h3>4-week plan</h3><ul class="plan">${a.plan.map(p => `<li><b>${p.week}:</b> ${esc(p.action)}</li>`).join("") || "<li>Keep the current routine.</li>"}</ul>
      <button id="pdf">Download PDF report</button><p id="code" class="muted"></p></div></div>
      <div class="two"><div class="card"><h3>Simple checks (no AI)</h3><p class="muted">Plain rules anyone can verify. They run next to the model, not inside it.</p>
        <ul class="plan">${a.flags.map(f => `<li>${esc(f)}</li>`).join("") || "<li>No rule triggered.</li>"}</ul>
        <p><b>Trend:</b> ${esc(a.trend)}</p><p><b>${esc(a.signal)}</b></p></div>
      ${role === "teacher" ? `<div class="card"><h3>Your decision</h3><p class="muted">The model and rules only suggest. The mentor decides what happens next.</p>
        <p>${s.review ? `Current: ${decided(s.review)} on ${esc(s.review.at)}${s.review.reason ? " - " + esc(s.review.reason) : ""}` : "Not reviewed yet."}</p>
        <form id="decide" class="stack"><label>Decision<select name="decision"><option>Confirmed</option><option>Dismissed</option></select></label>
        <label>Reason (optional)<input name="reason" maxlength="300" placeholder="e.g. spoke to the student, family issue"></label><button>Save decision</button></form></div>` : ""}</div>
      <div class="card"><h3>What drives this risk</h3><p class="muted">Red raises risk, green lowers it, compared with a typical student.</p>
      ${a.why.map(w => bar(w.label, 100 * Math.abs(w.value) / max, w.value.toFixed(1), w.value > 0 ? "up" : "down")).join("")}</div>`;
    if (role === "teacher") api("code/" + encodeURIComponent(s.student)).then(r => {
      if ($("#code")) $("#code").textContent = `Student login: ${s.student} / ${r.code}`;
    });
    $("#pdf").onclick = async () => save(await api("report/" + encodeURIComponent(s.student), values(s)), "report.pdf");
    if ($("#decide")) $("#decide").onsubmit = async e => {
      e.preventDefault();
      await api("review", { student: s.student, ...Object.fromEntries(new FormData(e.target)) });
      toast("Decision saved"); refresh();
    };
  },
  "What-if simulator"() {
    const s = students[picked], now = values(s);
    $("#body").innerHTML = `<div class="two"><div class="card">${Object.entries(features).map(([k, f]) =>
      `<label>${f.label}: <b id="v_${k}">${s[k]}</b><input type="range" data-k="${k}" min="${f.min}" max="${f.max}" step="${k.endsWith("grade") ? 0.1 : 1}" value="${s[k]}"></label>`).join("")}</div>
      <div class="card center"><h3>Simulated risk</h3><div id="sim">${ring(s)}</div><p id="diff" class="muted">Current: ${s.risk_percent}%. Move a slider.</p>
      <small>An estimate from the model, not a guarantee.</small></div></div>`;
    let timer, latest = 0;
    document.querySelectorAll("[data-k]").forEach(el => el.oninput = () => {
      now[el.dataset.k] = Number(el.value); $("#v_" + el.dataset.k).textContent = el.value;
      for (const sem of ["sem1", "sem2"]) if (now[sem + "_approved"] > now[sem + "_enrolled"]) {
        now[sem + "_approved"] = now[sem + "_enrolled"];
        document.querySelector(`[data-k="${sem}_approved"]`).value = now[sem + "_approved"];
        $(`#v_${sem}_approved`).textContent = now[sem + "_approved"];
      }
      clearTimeout(timer);
      timer = setTimeout(async () => {
        const id = ++latest, a = await api("analyze", now);
        if (id !== latest || !$("#sim")) return;
        $("#sim").innerHTML = ring(a);
        const d = a.risk_percent - s.risk_percent;
        $("#diff").textContent = `Current: ${s.risk_percent}%. Change: ${d > 0 ? "+" : ""}${d.toFixed(1)} points.`;
      }, 250);
    });
  },
  "Career guidance"() {
    const skills = { maths: 60, programming: 60, communication: 60 };
    $("#view").innerHTML = `<div class="two"><div class="card"><h3>Rate your skills</h3>${Object.keys(skills).map(k =>
      `<label>${k[0].toUpperCase() + k.slice(1)}: <b id="s_${k}">60</b><input type="range" data-s="${k}" min="0" max="100" value="60"></label>`).join("")}</div>
      <div class="card"><h3>Top 3 career matches</h3><div id="matches"></div>
      <p class="muted">A rule-based self-assessment. It does not use the dataset.</p></div></div>`;
    const show = async () => {
      const list = await api("careers", skills);
      if ($("#matches")) $("#matches").innerHTML = list.map(c => bar(c.name, c.score, c.score)).join("");
    };
    document.querySelectorAll("[data-s]").forEach(el => el.oninput = () => {
      skills[el.dataset.s] = Number(el.value); $("#s_" + el.dataset.s).textContent = el.value; show();
    });
    show();
  },
  "Mentor chat"() {
    const s = students[picked];
    $("#body").innerHTML = `<div class="card"><div id="log" class="chat"><p class="bot">Hello. Ask me about risk, reasons, study plans, exams, fees or time.</p></div>
      <div class="chips">${["Why is my risk high?", "How can I improve?", "Exam tips"].map(q => `<button type="button">${q}</button>`).join("")}</div>
      <form id="ask" class="send"><input id="msg" placeholder="Type your question" maxlength="500" required><button>Send</button></form>
      <p class="muted">An automated helper with set answers, not a person or counsellor. Chats are not saved.</p></div>`;
    const send = async text => {
      const log = $("#log"), add = (cls, t) => { log.insertAdjacentHTML("beforeend", `<p class="${cls}">${esc(t)}</p>`); log.scrollTop = log.scrollHeight; };
      add("me", text);
      const r = await api("chat", { message: text, student: values(s) });
      if (log.isConnected) add("bot", r.reply);
    };
    $("#ask").onsubmit = e => { e.preventDefault(); const t = $("#msg").value.trim(); $("#msg").value = ""; if (t) send(t); };
    document.querySelectorAll(".chips button").forEach(b => b.onclick = () => send(b.textContent));
  },
  async "Mock interview"() {
    const bank = await api("interview");
    if (page !== "Mock interview") return;
    $("#view").innerHTML = `<div class="card"><label>Role<select id="irole">${Object.keys(bank).map(r => `<option>${r}</option>`).join("")}</select></label>
      <label>Question<select id="iq"></select></label><label>Your answer<textarea id="ans" rows="6" maxlength="2000"></textarea></label><br>
      <button id="check">Get feedback</button></div><div id="fb"></div>`;
    const fill = () => { $("#iq").innerHTML = bank[$("#irole").value].map((q, i) => `<option value="${i}">${esc(q)}</option>`).join(""); $("#fb").innerHTML = ""; };
    $("#irole").onchange = fill; fill();
    $("#iq").onchange = () => $("#fb").innerHTML = "";
    $("#check").onclick = async () => {
      const r = await api("interview", { role: $("#irole").value, index: Number($("#iq").value), answer: $("#ans").value });
      if ($("#fb")) $("#fb").innerHTML = `<div class="card"><h3>Score: ${r.score}/10</h3><p><b>Covered:</b> ${r.covered.join(", ") || "none yet"}</p>
        <p><b>Missing:</b> ${r.missing.join(", ") || "nothing"}</p><p>${r.tip}</p><p class="muted">Keyword-based practice feedback. It does not judge correctness.</p></div>`;
    };
  },
  async "My follow-ups"() {
    const log = await api("followups");
    if (page !== "My follow-ups") return;
    $("#view").innerHTML = `<div class="card">${log.length ? table(["Mentor", "Action", "Review", "Status"],
      log.map(f => [esc(f.mentor), esc(f.note), esc(f.due), f.status])) : "No follow-ups yet."}</div>`;
  },
  async "Mentor follow-ups"() {
    const log = await api("followups");
    if (page !== "Mentor follow-ups") return;
    $("#view").innerHTML = `<div class="card"><form id="follow" class="stack">
      <label>Student<select name="student">${students.map(s => `<option>${esc(s.student)}</option>`).join("")}</select></label>
      <label>Mentor name<input name="mentor" required maxlength="100"></label>
      <label>Action agreed<textarea name="note" required maxlength="500"></textarea></label>
      <label>Review date<input name="due" type="date" required></label><button>Save follow-up</button></form></div>
      <div class="card">${log.length ? table(["Student", "Mentor", "Action", "Review", "Status"], log.map(f =>
        [esc(f.student), esc(f.mentor), esc(f.note), esc(f.due), f.status === "Open" ? `<button data-done="${f.id}">Mark done</button>` : "Done"])) : "No follow-ups yet."}</div>`;
    $("#follow").onsubmit = async e => {
      e.preventDefault(); await api("followups", Object.fromEntries(new FormData(e.target)));
      toast("Saved"); draw();
    };
    document.querySelectorAll("[data-done]").forEach(b => b.onclick = async () => { await api(`followups/${b.dataset.done}/done`, {}); draw(); });
  },
  async "Model lab"() {
    const m = await api("models");
    if (page !== "Model lab") return;
    const heads = Object.keys(m.table[0]), [[tn, fp], [fn, tp]] = m.matrix;
    $("#view").innerHTML = `<div class="card"><h3>Selected model: ${esc(m.name)}</h3>${table(heads, m.table.map(r => heads.map(h => r[h])))}</div>
      <div class="card"><h3>Confusion matrix (test data)</h3>${table(["", "Not flagged", "Flagged"], [["Not at risk", tn, fp], ["At risk", fn, tp]])}
      <p class="muted">Real public data from one institution (UCI 697). Scores may differ at your college.</p></div>
      <div class="card"><h3>Does it work equally well across ages?</h3>${table(Object.keys(m.groups[0]), m.groups.map(Object.values))}
      <p class="muted">Age is a model input. If recall or precision differs a lot between groups, treat flags for the weaker group with extra care.</p></div>
      <div class="card"><h3>How much depends on which inputs</h3>${table(Object.keys(m.checks[0]), m.checks.map(Object.values))}</div>`;
  }
};
views["Messages"] = async () => {
  const list = await api("contact");
  if (page !== "Messages") return;
  $("#view").innerHTML = `<div class="card">${list.length ? table(["Name", "Email", "Message", "Received"],
    list.map(m => [esc(m.name), esc(m.email), esc(m.message), esc(m.sent)])) : "No messages yet."}</div>`;
};
views["My progress"] = views["Student analysis"];
const ICONS = { "Dashboard": "📊", "Student analysis": "🔍", "My progress": "📈", "What-if simulator": "🎛️", "Career guidance": "🧭",
  "Mentor chat": "💬", "Mock interview": "🎤", "Mentor follow-ups": "🤝", "My follow-ups": "🤝", "Model lab": "🧪", "Messages": "✉️" };
function draw() {
  const pages = role === "teacher" ? PAGES : STUDENT_PAGES;
  $("#title").textContent = page;
  $("#nav").innerHTML = pages.map(p => `<button data-page="${p}" data-icon="${ICONS[p]}" class="${p === page ? "on" : ""}">${p}</button>`).join("");
  document.querySelectorAll("#nav button").forEach(b => b.onclick = () => { page = b.dataset.page; draw(); });
  const needsPick = ["Student analysis", "My progress", "What-if simulator", "Mentor chat"].includes(page);
  $("#view").innerHTML = needsPick ? picker() : "";
  if (needsPick && role === "teacher") $("#pick").onchange = e => { picked = Number(e.target.value); draw(); };
  views[page]();
}
$("#loginForm").onsubmit = async e => {
  e.preventDefault(); $("#loginError").textContent = "";
  try { await api("login", { username: $("#user").value, password: $("#pass").value }); $("#pass").value = ""; await start(); }
  catch (err) { $("#loginError").textContent = err.message; }
};
$("#logout").onclick = async () => { await api("logout", {}); students = []; $("#view").innerHTML = ""; showHome(); };
document.querySelectorAll("[data-login]").forEach(b => b.onclick = () => students.length ? start() : showLogin());
$("#closeLogin").onclick = () => $("#login").hidden = true;
document.addEventListener("keydown", e => { if (e.key === "Escape") $("#login").hidden = true; });
$("#showPass").onchange = e => $("#pass").type = e.target.checked ? "text" : "password";
$("#contactForm").onsubmit = async e => {
  e.preventDefault(); const form = e.target;
  try { await api("contact", Object.fromEntries(new FormData(form))); form.reset(); toast("Message sent. Thank you!"); }
  catch { /* api() already showed the message */ }
};
$("#csv").onchange = async e => {
  const file = e.target.files[0]; e.target.value = "";
  if (!file) return;
  try { const r = await api("upload", file, true); toast(`${r.rows} students loaded`); await start(); }
  catch { /* api() already showed the message */ }
};
start().catch(showHome);

fetch("/api/stats").then(r => r.json()).then(t => {
  $("#stRecords").textContent = t.records.toLocaleString();
  $("#stRecall").textContent = Math.round(100 * t.recall) + "%";
  $("#stPrecision").textContent = Math.round(100 * t.precision) + "%";
}).catch(() => {});
