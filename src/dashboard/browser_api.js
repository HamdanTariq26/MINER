"use strict";

window.minerDashboard = (() => {
  const results = JSON.parse(document.getElementById("miner-results").textContent);
  const operations = results.operations;

  const css = getComputedStyle(document.documentElement);
  const theme = Object.freeze({
    ink: css.getPropertyValue("--ink").trim() || "#262523",
    muted: css.getPropertyValue("--muted").trim() || "#5c5953",
    line: css.getPropertyValue("--line").trim() || "#dfdcd6",
    series: Object.freeze(["#386568", "#986047", "#656b86", "#8a743e", "#78637e", "#557559"]),
  });
  if (window.Chart) {
    Chart.defaults.color = theme.muted;
    Chart.defaults.borderColor = theme.line;
    Chart.defaults.font.family = css.fontFamily;
  }
  function renderMatrix(container, {columns, matrix}, format = value => value.toFixed(2)) {
    if (!Array.isArray(columns) || !Array.isArray(matrix) ||
        matrix.length !== columns.length ||
        !matrix.every(row => Array.isArray(row) && row.length === columns.length)) {
      throw new Error("Matrix dimensions must match the column labels.");
    }
    const table = document.createElement("table");
    table.className = "miner-matrix";
    const heading = table.createTHead().insertRow();
    heading.insertCell();
    function header(row, label, scope) {
      const cell = document.createElement("th");
      cell.scope = scope;
      cell.textContent = label;
      row.append(cell);
    }
    for (const label of columns) header(heading, label, "col");

    const body = table.createTBody();
    matrix.forEach((values, index) => {
      const row = body.insertRow();
      header(row, columns[index], "row");
      for (const value of values) {
        const cell = row.insertCell();
        cell.textContent = Number.isFinite(value) ? format(value) : "â€”";
        if (Number.isFinite(value)) cell.dataset.value = value;
      }
    });
    container.replaceChildren(table);
    return table;
  }

  function rows(index, path, fields) {
    const output = operations[index]?.output;
    const data = path.reduce((value, key) => value?.[key], output);
    if (!Array.isArray(data) || !data.length ||
        data.some(row => !row || typeof row !== "object" ||
                         fields.some(field => !Object.hasOwn(row, field)))) {
      throw new Error("This dashboard view references unavailable rows or fields.");
    }
    return data;
  }

  function displayError(message) {
    const notice = document.createElement("p");
    notice.setAttribute("role", "alert");
    notice.textContent = "A dashboard view could not render. " + message;
    (document.getElementById("miner-preview") || document.body).prepend(notice);
  }
  function mountCharts(hosted = false) {
    const root = document.getElementById("miner-preview");
    root.addEventListener("click", event => {
      const tab = event.target.closest("button[data-miner-view]");
      if (!tab) return;
      for (const button of root.querySelectorAll("button[data-miner-view]")) {
        button.setAttribute("aria-pressed", String(tab === button));
      }
      for (const panel of root.querySelectorAll("[data-miner-panel]")) {
        panel.hidden = panel.id !== tab.dataset.minerView;
      }
    });
    if (hosted && window.parent !== window) {
      const observer = new ResizeObserver(() => {
        const height = Math.ceil(root.getBoundingClientRect().height);
        if (height) window.parent.postMessage({type: "miner-dashboard-height", height}, "*");
      });
      observer.observe(root, {box: "border-box"});
    }
    const charts = JSON.parse(document.getElementById("miner-chart-data")?.textContent || "[]");
    for (const view of charts) {
      try {
        const canvas = document.getElementById(view.id);
        if (!(canvas instanceof HTMLCanvasElement)) throw new Error("A chart canvas is missing.");
        const frame = document.createElement("div");
        frame.className = "miner-chart-frame";
        canvas.before(frame);
        frame.append(canvas);
        if (view.evidence?.length) {
          const evidence = document.createElement("ul");
          evidence.className = "miner-chart-evidence";
          const format = new Intl.NumberFormat(undefined, {maximumSignificantDigits: 6});
          for (const {field, min, max} of view.evidence) {
            const item = document.createElement("li");
            const describe = bound => {
              const groups = bound.groups.map(group => group ?? "Missing").join(", ");
              const more = bound.group_count - bound.groups.length;
              return format.format(bound.value) + " at " + groups + (more ? " and " + more + " more" : "");
            };
            item.textContent = field + (min.value === max.value
              ? " · " + describe(max)
              : " · Min " + describe(min) + " · Max " + describe(max));
            evidence.append(item);
          }
          frame.after(evidence);
        }
        const scatter = view.type === "scatter";
        const pie = view.type === "pie";
        const dataset = view.fields.slice(1).map((name, index) => {
          const color = theme.series[index % theme.series.length];
          return {
            label: name,
            data: view.rows.map(row => scatter ? {x: row[0], y: row[index + 1]} : row[index + 1]),
            borderColor: color,
            backgroundColor: pie ? view.rows.map((_, i) => theme.series[i % theme.series.length]) : color,
          };
        });
        canvas.setAttribute("role", "img");
        canvas.setAttribute("aria-label", view.fields.join(", "));
        new Chart(canvas, {
          type: view.type,
          data: {labels: scatter ? undefined : view.rows.map(row => String(row[0] ?? "")), datasets: dataset},
          options: {
            animation: false,
            responsive: true,
            maintainAspectRatio: false,
            scales: pie ? undefined : {
              x: {title: {display: Boolean(view.x_label), text: view.x_label}},
              y: {title: {display: Boolean(view.y_label), text: view.y_label}},
            },
          },
        });
      } catch (error) {
        displayError(error.message);
      }
    }
    window.dispatchEvent(new Event("miner:charts-ready"));
  }

  window.addEventListener("error", event => {
    if (event.message) displayError(event.message);
  });
  window.addEventListener("unhandledrejection", () => displayError("An interactive operation failed."));

  return Object.freeze({
    theme,
    mountCharts,
    rows,
    byTool: tool => operations.filter(operation => operation.tool === tool),
    candidates: () => operations.filter(operation => operation.output?.model && operation.output?.metrics),
    selected: () => operations.find(operation => operation.attempt_id === results.selected_attempt_id) ?? null,
    renderMatrix,
  });
})();
