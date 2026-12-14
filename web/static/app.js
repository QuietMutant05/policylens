let ST = null, TEXT = "", LAB = null;
const CAT_SHORT = {"First Party Collection/Use": "What they collect", "Third Party Sharing/Collection": "Sharing",
  "User Choice/Control": "Your choices", "International and Specific Audiences": "Children and regions",
  "Data Security": "Security", "User Access, Edit and Deletion": "Your rights", "Policy Change": "Policy changes",
  "Data Retention": "How long it's kept", "Do Not Track": "Do Not Track"};
const ORDER = ["What they collect", "What they share with others", "Who they share with", "Why they use it",
  "Your choices", "Your rights", "How long they keep it", "Security", "Policy changes", "Special groups", "Do Not Track"];

function words(t) { return (t.trim().match(/\S+/g) || []).length; }
function rank(k) { const i = ORDER.indexOf(k); return i < 0 ? 99 : i; }

function flagRow(it, color) {
  return `<div class="flag"><span class="dot" style="background:${color}"></span><div><div>${esc(it.text)}</div>
    <div class="q">${it.evidence ? "“" + esc(it.evidence) + "”" : "The policy doesn't mention this anywhere."}</div></div></div>`;
}

function render(L) {
  LAB = L;
  const v = $("#verdict");
  v.textContent = L.verdict;
  v.className = "verdict " + (L.risks.length <= 1 ? "good" : L.risks.length <= 3 ? "mid" : "bad");
  $("#flags").innerHTML = (L.risks.length ? `<div class="faint" style="margin:2px 0 6px">Watch out for</div>` + L.risks.map(r => flagRow(r, "#ff453a")).join("") : "")
    + (L.good.length ? `<div class="faint" style="margin:8px 0 6px">Good signs</div>` + L.good.map(r => flagRow(r, "#30b158")).join("") : "")
    + `<div class="faint" style="margin-top:6px">Tap a line to see the sentence behind it.</div>`;
  $$("#flags .flag").forEach(f => f.addEventListener("click", () => f.classList.toggle("open")));
  ring($("#ringBox"), [{value: L.good.length, color: "#30b158"}, {value: L.risks.length, color: "#ff453a"}],
    `${L.risks.length}`, "risk flags", 104, 13);
  $("#ringBox").insertAdjacentHTML("beforeend", `<div class="legend" style="flex-direction:column;align-items:flex-start"><span><i style="background:#30b158"></i>${L.good.length} good signs</span><span><i style="background:#ff453a"></i>${L.risks.length} risks</span></div>`);
  $("#timeBox").innerHTML = `<div class="big">${L.minutes_to_read} min</div><div class="faint">to read all ${L.words.toLocaleString()} words yourself</div><div class="mid" style="margin-top:6px">under 1 second</div><div class="faint">for PolicyLens</div>`;

  const keys = Object.keys(L.sections).sort((a, b) => rank(a) - rank(b));
  $("#sections").innerHTML = keys.length ? keys.map(k => `<div class="sec"><h5>${esc(k)}</h5>${L.sections[k].map((it, i) =>
      `<span class="it ${it.negated ? "neg" : ""}" data-k="${esc(k)}" data-i="${i}" title="${it.negated ? "The policy says it does not do this" : "Confidence " + Math.round(it.confidence * 100) + "%"}">${esc(it.text)}</span>`).join("")}</div>`).join("")
    : `<div class="empty">Nothing recognisable found. Is this a privacy policy?</div>`;
  $("#evidence").hidden = true;
  $$("#sections .it").forEach(s => s.addEventListener("click", () => {
    $$("#sections .it").forEach(x => x.classList.remove("sel"));
    s.classList.add("sel");
    const it = L.sections[s.dataset.k][+s.dataset.i];
    const e = $("#evidence");
    e.hidden = false;
    e.innerHTML = `<b>${esc(s.dataset.k)}: ${esc(it.text)}</b>${it.negated ? ` <span class="pill">says it doesn't</span>` : ""} <span class="faint">· ${Math.round(it.confidence * 100)}% sure</span><div style="margin-top:4px">“${esc(it.evidence)}”</div>`;
  }));

  const counts = Object.entries(L.category_counts).filter(([, n]) => n > 0).sort((a, b) => b[1] - a[1]);
  hbars($("#topicBars"), counts.map(([c, n]) => ({label: CAT_SHORT[c] || c, value: n, color: "#30b158"})), {fmt: n => `${n} para${n > 1 ? "s" : ""}`});
  $("#paras").innerHTML = L.paragraphs.map((p, i) => `<div class="para"><div class="t">${i + 1}. ${esc(p.text)}</div><div class="tg">${p.tags.filter(t => !t.includes(": ")).map(t => `<span>${esc(CAT_SHORT[t] || t)}</span>`).join("") || "<span>no practice found</span>"}</div></div>`).join("");
  $$("#paras .para").forEach(p => p.addEventListener("click", () => p.classList.toggle("open")));
}

async function analyse() {
  TEXT = $("#policy").value;
  if (words(TEXT) < 15) { notify("Paste a longer policy", "Give it at least a few sentences.", "#ff9f0a"); return; }
  $("#go").disabled = true;
  try {
    render(await api("/api/label", {text: TEXT}));
    $("#askOut").innerHTML = `<div class="empty">Ask anything about this policy.</div>`;
  } catch (e) { notify("Couldn't read it", e.message, "#ff453a"); }
  finally { $("#go").disabled = false; }
}

async function ask(q) {
  q = (q ?? $("#q").value).trim();
  if (q.length < 3) return;
  if (!LAB || TEXT !== $("#policy").value) await analyse();
  if (!LAB) return;
  $("#q").value = q;
  $("#askOut").innerHTML = `<div class="empty"><span class="spin"></span> Reading every sentence…</div>`;
  try {
    const r = await api("/api/ask", {question: q, text: TEXT});
    const list = r.answered ? r.answer : r.closest;
    const head = r.answered
      ? `Found ${r.answer.length} sentence${r.answer.length > 1 ? "s" : ""} that answer this, out of ${r.sentences}.`
      : `The policy may not answer this. The closest of its ${r.sentences} sentences:`;
    $("#askOut").innerHTML = `<div class="faint" style="margin-bottom:6px">${head}</div>`
      + list.map(s => `<div class="ansS ${r.answered ? "top" : ""}">${esc(s.sentence)}<div class="conf"><i style="width:${Math.max(3, s.confidence * 100)}%;background:${r.answered ? "#30b158" : "#8e8e93"}"></i></div><div class="faint">match ${Math.round(s.confidence * 100)}% · sentence ${s.index + 1}</div></div>`).join("");
  } catch (e) { $("#askOut").innerHTML = `<div class="empty">${esc(e.message)}</div>`; }
}

(async function boot() {
  startClock($("#clock"));
  try { ST = await api("/api/status"); } catch (e) { notify("The site couldn't load", e.message, "#ff453a"); return; }
  const m = ST.metrics;
  $("#accBox").innerHTML = `<div class="big">${fmtPct(m.tagger.category_macro_f1, 0)}</div><div class="faint">topic tagging score (F1) on ${m.tagger.test_paragraphs} paragraphs from ${m.tagger.test_policies} policies it never saw</div>
    <div class="mid" style="margin-top:6px">${fmtPct(m.qa.top3_contains_answer.model, 0)}</div><div class="faint">of questions have an expert's answer in its top 3 sentences</div>`;
  $("#honestBody").innerHTML = `
    <h4>The label: tagging paragraphs</h4>
    <p>Average F1 across the 9 practice categories is <b>${fmtPct(m.tagger.category_macro_f1, 1)}</b>, and ${fmtPct(m.tagger.attribute_macro_f1, 1)} across the 24 details, on ${m.tagger.test_paragraphs} paragraphs from ${m.tagger.test_policies} policies held out from training.</p>
    <div id="catBars"></div>
    <h4>Answering questions</h4>
    <p>On ${m.qa.test_questions} questions about ${m.qa.test_policies} unseen app policies, its first sentence is a correct answer for <b>${fmtPct(m.qa.top1_correct.model, 1)}</b> of the answerable ones (plain keyword search: ${fmtPct(m.qa.top1_correct.bm25, 1)}), and an answer is in its top 3 for <b>${fmtPct(m.qa.top3_contains_answer.model, 1)}</b> (keyword search: ${fmtPct(m.qa.top3_contains_answer.bm25, 1)}).</p>`;
  hbars($("#catBars"), Object.entries(m.tagger.per_category).sort((a, b) => b[1] - a[1]).map(([c, v]) => ({label: CAT_SHORT[c] || c, value: v, color: "#5e5ce6"})), {max: 1, fmt: v => fmtPct(v, 0)});
  $("#samples").innerHTML = ST.samples.map(s => `<button class="chip" data-k="${s.key}">${esc(s.name)}</button>`).join("") + `<span class="faint" style="align-self:center">made-up examples</span>`;
  $$("#samples .chip").forEach(c => c.addEventListener("click", () => {
    $("#policy").value = ST.samples.find(s => s.key === c.dataset.k).text;
    $("#wc").textContent = words($("#policy").value) + " words";
    analyse();
  }));
  $("#policy").addEventListener("input", () => { $("#wc").textContent = words($("#policy").value) + " words"; });
  $("#go").addEventListener("click", analyse);
  $("#qChips").innerHTML = ST.questions.map(q => `<button class="chip">${esc(q)}</button>`).join("");
  $$("#qChips .chip").forEach(c => c.addEventListener("click", () => ask(c.textContent)));
  $("#q").addEventListener("keydown", e => { if (e.key === "Enter") ask(); });
  $("#policy").value = ST.samples.find(s => s.key === "pulse").text;
  $("#wc").textContent = words($("#policy").value) + " words";
  await analyse();
  ask(ST.questions[0]);
})();
document.addEventListener("click", e => { if (e.target.closest("a[data-open]")) e.preventDefault(); });
