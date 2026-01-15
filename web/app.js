/* global Plotly, L */

const heroMetrics = document.getElementById("hero-metrics");
const kneeStat = document.getElementById("knee-stat");
const kneeSub = document.getElementById("knee-sub");
const decisionNotes = document.getElementById("decision-notes");
const storyGrid = document.getElementById("story-grid");

function showBanner(message) {
  const banner = document.createElement("div");
  banner.style.background = "rgba(255,122,61,0.2)";
  banner.style.border = "1px solid rgba(255,122,61,0.4)";
  banner.style.color = "#f2f5f5";
  banner.style.padding = "10px 14px";
  banner.style.margin = "12px 8vw";
  banner.style.borderRadius = "10px";
  banner.textContent = message;
  document.body.insertBefore(banner, document.body.firstChild);
}

const storyText = {
  simple:
    "You’re looking at trade-offs: higher impact usually means less fairness. The knee solution is the balanced option that delivers strong impact without concentrating benefits in a few areas.",
  technical:
    "Objective 1 maximizes exposure-weighted benefit; Objective 2 minimizes Gini inequality. The knee solution minimizes normalized distance to the utopia point on the non-dominated front.",
};

const storySteps = {
  simple: [
    {
      title: "Start with open data",
      body: "We gather public transit stops, district boundaries, and noise maps so everyone can see what the model sees.",
    },
    {
      title: "Focus on people most affected",
      body: "Stops in noisier areas get more attention—especially where more residents are nearby.",
    },
    {
      title: "Don’t hide the trade‑offs",
      body: "Instead of one score, we show the full spectrum: impact vs. fairness across districts.",
    },
    {
      title: "Pick a balanced option",
      body: "The knee solution is the ‘best compromise’—high impact without concentrating benefits in one place.",
    },
    {
      title: "Check equity before approval",
      body: "We review how benefits are distributed to avoid leaving any district behind.",
    },
  ],
  technical: [
    {
      title: "Data ingestion",
      body: "GTFS stops + district polygons + NRW noise WMS. All transformed to EPSG:25832 for spatial joins.",
    },
    {
      title: "Exposure‑weighted impact",
      body: "Objective 1 uses Lden/Lnight thresholds × population weight to prioritize high‑exposure stops.",
    },
    {
      title: "Multi‑objective search",
      body: "NSGA‑II/III and HV‑FairSwap generate Pareto fronts under budget and cardinality constraints.",
    },
    {
      title: "Knee selection",
      body: "We choose the point closest to the utopia vector after normalization for impact and Gini.",
    },
    {
      title: "Equity diagnostics",
      body: "District‑level benefit is normalized by population; Gini tracks inequality across regions.",
    },
  ],
};

function formatNumber(num) {
  return new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 }).format(num);
}

function renderHero(data) {
  const meta = data.meta;
  heroMetrics.innerHTML = "";
  const items = [
    { label: "Stops", value: meta.n_stops },
    { label: "Districts", value: meta.n_districts },
    { label: "Budget (€)", value: formatNumber(meta.budget) },
    { label: "Selected Stops", value: data.knee.n_selected },
  ];
  items.forEach((it) => {
    const div = document.createElement("div");
    div.className = "metric";
    div.innerHTML = `<div class="label">${it.label}</div><div class="value">${it.value}</div>`;
    heroMetrics.appendChild(div);
  });

  kneeStat.textContent = `${formatNumber(data.knee.impact)} impact`;
  kneeSub.textContent = `Gini ${formatNumber(data.knee.gini)} • €${formatNumber(data.knee.budget_used)} used`;
  decisionNotes.textContent = storyText.simple;
}

function renderStory(mode) {
  storyGrid.innerHTML = "";
  const steps = storySteps[mode];
  steps.forEach((step, idx) => {
    const card = document.createElement("div");
    card.className = "story-card";
    card.innerHTML = `
      <div class="story-step">${idx + 1}</div>
      <div class="story-title">${step.title}</div>
      <div class="story-body">${step.body}</div>
    `;
    storyGrid.appendChild(card);
  });

  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("visible");
        }
      });
    },
    { threshold: 0.2 }
  );
  document.querySelectorAll(".story-card").forEach((el) => observer.observe(el));
}

function renderPareto(data) {
  const container = document.getElementById("pareto-chart");
  const toggles = document.getElementById("algo-toggles");
  const algorithms = Object.keys(data.pareto);
  const active = new Set(["hv_fairswap", "nsga2"]);

  toggles.innerHTML = "";
  algorithms.forEach((algo) => {
    const btn = document.createElement("button");
    btn.className = "toggle" + (active.has(algo) ? " active" : "");
    btn.textContent = algo;
    btn.onclick = () => {
      if (active.has(algo)) {
        active.delete(algo);
        btn.classList.remove("active");
      } else {
        active.add(algo);
        btn.classList.add("active");
      }
      draw();
    };
    toggles.appendChild(btn);
  });

  function draw() {
    const traces = [];
    algorithms.forEach((algo) => {
      if (!active.has(algo)) return;
      const pts = data.pareto[algo] || [];
      traces.push({
        x: pts.map((p) => p.impact),
        y: pts.map((p) => p.gini),
        mode: "markers",
        type: "scatter",
        name: algo,
        marker: { size: 7 },
      });
    });

    const layout = {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      font: { color: "#f2f5f5" },
      xaxis: { title: "Impact (higher is better)", gridcolor: "#243038" },
      yaxis: { title: "Equity Gini (lower is better)", gridcolor: "#243038" },
      margin: { t: 20, r: 20, b: 40, l: 50 },
      legend: { orientation: "h" },
    };
    if (window.Plotly) {
      Plotly.newPlot(container, traces, layout, { displayModeBar: false });
    }
  }

  draw();
}

function renderEquity(data) {
  const el = document.getElementById("equity-chart");
  const dist = data.equity;
  const trace = {
    x: dist.districts.map((d) => `D${d}`),
    y: dist.values,
    type: "bar",
    marker: { color: "#55c4b7" },
  };
  const layout = {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: "#f2f5f5" },
    xaxis: { title: "District", gridcolor: "#243038" },
    yaxis: { title: "Normalized benefit", gridcolor: "#243038" },
    margin: { t: 20, r: 20, b: 40, l: 50 },
  };
  if (window.Plotly) {
    Plotly.newPlot(el, [trace], layout, { displayModeBar: false });
  }
}

function renderHypervolume(data) {
  const el = document.getElementById("hv-chart");
  const records = data.hypervolume || [];
  const byAlgo = {};
  records.forEach((r) => {
    byAlgo[r.algorithm] = byAlgo[r.algorithm] || [];
    byAlgo[r.algorithm].push(r.hypervolume);
  });

  const traces = Object.keys(byAlgo).map((algo) => ({
    y: byAlgo[algo],
    type: "box",
    name: algo,
    boxpoints: false,
  }));

  const layout = {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: "#f2f5f5" },
    yaxis: { title: "Hypervolume", gridcolor: "#243038" },
    margin: { t: 20, r: 20, b: 40, l: 50 },
  };
  if (window.Plotly) {
    Plotly.newPlot(el, traces, layout, { displayModeBar: false });
  }
}

function renderMap(data) {
  const mapEl = document.getElementById("map");
  if (!window.L) {
    mapEl.textContent = "Map library failed to load.";
    return;
  }
  const map = L.map(mapEl, { scrollWheelZoom: false }).setView([50.78, 6.09], 12);
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19,
    attribution: "&copy; OpenStreetMap",
  }).addTo(map);

  const selected = data.stops.filter((s) => s.selected);
  const others = data.stops.filter((s) => !s.selected);

  const selGroup = L.layerGroup();
  selected.forEach((s) => {
    L.circleMarker([s.lat, s.lon], { radius: 6, color: "#d32f2f", fillOpacity: 0.9 })
      .bindPopup(`District ${s.district}<br>Impact ${formatNumber(s.impact)}`)
      .addTo(selGroup);
  });
  selGroup.addTo(map);

  const otherGroup = L.layerGroup();
  others.forEach((s) => {
    L.circleMarker([s.lat, s.lon], { radius: 3, color: "#9aa0a6", fillOpacity: 0.5 })
      .addTo(otherGroup);
  });
  otherGroup.addTo(map);

  const all = selected.concat(others);
  const bounds = L.latLngBounds(all.map((s) => [s.lat, s.lon]));
  map.fitBounds(bounds, { padding: [20, 20] });
}

function renderSpark(data) {
  const el = document.getElementById("hv-spark");
  const records = data.hypervolume || [];
  const hv = records.filter((r) => r.algorithm === "hv_fairswap").map((r) => r.hypervolume);
  if (!hv.length) return;
  const trace = {
    y: hv,
    type: "scatter",
    mode: "lines",
    line: { color: "#ff7a3d" },
  };
  const layout = {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    margin: { t: 10, r: 10, b: 10, l: 10 },
    xaxis: { visible: false },
    yaxis: { visible: false },
  };
  if (window.Plotly) {
    Plotly.newPlot(el, [trace], layout, { displayModeBar: false });
  }
}

function wireStoryButtons() {
  document.getElementById("btn-story").onclick = () => {
    decisionNotes.textContent = storyText.simple;
    renderStory("simple");
  };
  document.getElementById("btn-tech").onclick = () => {
    decisionNotes.textContent = storyText.technical;
    renderStory("technical");
  };
}

function init(data) {
  renderHero(data);
  renderSpark(data);
  renderStory("simple");
  renderPareto(data);
  renderEquity(data);
  renderHypervolume(data);
  renderMap(data);
  wireStoryButtons();
}

async function boot() {
  try {
    if (window.DASHBOARD_DATA) {
      init(window.DASHBOARD_DATA);
      return;
    }
    const res = await fetch("dashboard_data.json");
    if (!res.ok) throw new Error("dashboard_data.json not found");
    const data = await res.json();
    init(data);
  } catch (err) {
    showBanner("Dashboard data failed to load. Run the build step to generate web/data.js or web/dashboard_data.json.");
    renderStory("simple");
    wireStoryButtons();
  }
}

boot();
