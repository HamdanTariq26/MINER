"use strict";

window.minerDashboard = (() => {
  const results = JSON.parse(document.getElementById("miner-results").textContent);
  const operations = results.operations;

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
        cell.textContent = Number.isFinite(value) ? format(value) : "—";
        if (Number.isFinite(value)) cell.dataset.value = value;
      }
    });
    container.replaceChildren(table);
    return table;
  }

  return Object.freeze({
    byTool: tool => operations.filter(operation => operation.tool === tool),
    candidates: () => operations.filter(operation => operation.output?.model && operation.output?.metrics),
    selected: () => operations.find(operation => operation.attempt_id === results.selected_attempt_id) ?? null,
    renderMatrix,
  });
})();
