let KNOWN_SYMPTOMS = [];
const chips = new Set();

async function loadSymptoms() {
  const res = await fetch("/symptoms");
  const data = await res.json();
  KNOWN_SYMPTOMS = data.symptoms || [];
  renderSuggestions("");
}

function renderSuggestions(filterText) {
  const box = document.getElementById("suggestions");
  box.innerHTML = "";
  let pool = KNOWN_SYMPTOMS;
  if (filterText) {
    const f = filterText.toLowerCase();
    pool = KNOWN_SYMPTOMS.filter((s) => s.toLowerCase().includes(f));
  }
  pool.slice(0, 24).forEach((s) => {
    const el = document.createElement("div");
    el.className = "suggestion";
    el.textContent = s;
    el.onclick = () => addChip(s);
    box.appendChild(el);
  });
}

function addChip(symptom) {
  const clean = (symptom || "").trim();
  if (!clean || chips.has(clean)) return;
  chips.add(clean);
  const chipEl = document.createElement("span");
  chipEl.className = "chip";
  chipEl.innerHTML = `${clean} <span class="x" title="remove">✕</span>`;
  chipEl.querySelector(".x").onclick = () => {
    chips.delete(clean);
    chipEl.remove();
  };
  document.getElementById("chips").appendChild(chipEl);
}

async function predict() {
  const payload = { symptoms: Array.from(chips) };
  const res = await fetch("/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  showResults(data);
}

function showResults(data) {
  const wrap = document.getElementById("results");
  const list = document.getElementById("results-list");
  list.innerHTML = "";
  if (!data || !data.results || data.results.length === 0) {
    list.innerHTML = `<div class="card"><p>No strong matches yet. Try adding a few more common symptoms.</p></div>`;
    wrap.classList.remove("hidden");
    return;
  }
  data.results.forEach((r) => {
    const card = document.createElement("div");
    card.className = "card";
    const disease = document.createElement("h3");
    disease.textContent = r.disease;
    const meta = document.createElement("p");
    meta.className = "meta";
    meta.textContent = `Match score ${r.score} • Symptoms matched ${r.matches}`;
    const spec = document.createElement("p");
    spec.innerHTML = `<strong>Specialist:</strong> ${r.specialist || "—"}`;

    card.appendChild(disease);
    card.appendChild(meta);
    card.appendChild(spec);

    if (Array.isArray(r.doctors) && r.doctors.length) {
      r.doctors.forEach((d) => {
        const dEl = document.createElement("div");
        dEl.className = "doctor";
        dEl.innerHTML = `
          <span><strong>${d["Doctor Name"]}</strong></span>
          <span>${d["Specialization"]}</span>
          <span style="grid-column: 1 / -1;">🏥 ${d["Hospital/Clinic"]}</span>
        `;
        card.appendChild(dEl);
      });
    } else {
      const none = document.createElement("p");
      none.textContent =
        "No exact doctor match found for this specialty in your list.";
      card.appendChild(none);
    }

    list.appendChild(card);
  });
  wrap.classList.remove("hidden");
}

document.addEventListener("DOMContentLoaded", () => {
  const input = document.getElementById("symptom-input");
  const addBtn = document.getElementById("add-btn");
  const predictBtn = document.getElementById("predict-btn");
  const clearBtn = document.getElementById("clear-btn");

  loadSymptoms();

  input.addEventListener("input", (e) => renderSuggestions(e.target.value));
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      if (KNOWN_SYMPTOMS.length) {
        // prefer exact if exists, else take first suggestion containing text
        const typed = input.value.trim();
        let toAdd = typed;
        if (!KNOWN_SYMPTOMS.includes(typed)) {
          const first = KNOWN_SYMPTOMS.find((s) =>
            s.toLowerCase().includes(typed.toLowerCase())
          );
          if (first) toAdd = first;
        }
        addChip(toAdd);
        input.value = "";
        renderSuggestions("");
      }
    }
  });
  addBtn.onclick = () => {
    const v = input.value.trim();
    if (v) addChip(v);
    input.value = "";
  };
  predictBtn.onclick = predict;
  clearBtn.onclick = () => {
    chips.clear();
    document.getElementById("chips").innerHTML = "";
    document.getElementById("results-list").innerHTML = "";
    document.getElementById("results").classList.add("hidden");
  };
});
