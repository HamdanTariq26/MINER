const byId = id => document.getElementById(id);
const storageKey = "miner.chats";
const roleNames = {main: "Main model", mining: "Data mining", dashboard: "Dashboard"};
const artifactId = /^[a-f0-9]{32}$/;
let chats;
try {
  chats = JSON.parse(localStorage.getItem(storageKey) || "[]");
} catch {
  chats = [];
}
for (const chat of chats) {
  if (Object.hasOwn(chat, "pendingAttachment")) continue;
  const lastUser = chat.messages.findLast(message => message.role === "user");
  if (chat.dataset && lastUser && chat.result) {
    lastUser.attachment ??= chat.dataset;
    chat.pendingAttachment = null;
  } else {
    chat.pendingAttachment = chat.dataset;
    chat.dataset = null;
  }
}
let current = chats[0] || blankChat();
let busy = false;
let settings;
let models = [];

function blankChat() {
  return {title: "New chat", messages: [], dataset: null, pendingAttachment: null, result: null};
}

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function request(path, options = {}) {
  return fetch(path, {
    ...options,
    headers: {"X-MINER-Request": "1", ...options.headers},
  });
}

async function jsonResponse(response) {
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Request failed.");
  return data;
}

function jsonPost(path, data) {
  return request(path, {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data),
  });
}

function persist() {
  try {
    localStorage.setItem(storageKey, JSON.stringify(chats));
  } catch {
    byId("notice").textContent = "Browser storage is full. This chat is available until you close the page.";
  }
}

function retainChat() {
  chats = [current, ...chats.filter(chat => chat !== current)];
}

function sidebar(open) {
  byId("sidebar").classList.toggle("open", open);
  byId("menu").setAttribute("aria-expanded", open);
}

function renderChat() {
  byId("chat-title").textContent = current.title;
  byId("welcome").hidden = current.messages.length > 0;
  byId("messages").replaceChildren(...current.messages.map(message => messageView(message).node));
  const items = chats.map(chat => {
    const button = element("button", chat.title, "history-item");
    button.title = chat.title;
    button.setAttribute("aria-current", chat === current);
    button.addEventListener("click", () => {
      if (busy) return;
      current = chat;
      byId("prompt").value = "";
      sizePrompt();
      sidebar(false);
      renderChat();
    });
    const remove = element("button", "Delete", "history-delete");
    remove.type = "button";
    remove.disabled = busy;
    remove.setAttribute("aria-label", "Delete chat " + chat.title);
    remove.addEventListener("click", () => {
      if (busy || !window.confirm("Delete this chat?")) return;
      chats = chats.filter(item => item !== chat);
      if (current === chat) {
        current = chats[0] || blankChat();
        byId("prompt").value = "";
        sizePrompt();
      }
      byId("notice").textContent = "";
      persist();
      renderChat();
    });
    const row = element("div", undefined, "history-row");
    row.append(button, remove);
    return row;
  });
  byId("history").replaceChildren(...items);
  renderAttachment();
  scrollEnd();
}

function scrollEnd() {
  const scroll = byId("scroll");
  scroll.scrollTop = scroll.scrollHeight;
}

function renderAttachment() {
  const box = byId("attachment");
  box.replaceChildren();
  box.hidden = !current.pendingAttachment;
  if (!current.pendingAttachment) return;
  const name = element("span", current.pendingAttachment.name);
  const remove = element("button", "×");
  remove.type = "button";
  remove.setAttribute("aria-label", "Detach dataset");
  remove.addEventListener("click", () => {
    if (busy) return;
    current.pendingAttachment = null;
    renderAttachment();
    persist();
  });
  box.append(name, remove);
}

function inlineMarkdown(target, line) {
  for (const part of line.split(/(\*\*[^*]+\*\*|\*[^*\s](?:[^*]*[^*\s])?\*|\x60[^\x60]+\x60)/g)) {
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      target.append(element("strong", part.slice(2, -2)));
    } else if (part.startsWith("*") && part.endsWith("*") && part.length > 2) {
      target.append(element("em", part.slice(1, -1)));
    } else if (part.startsWith("\x60") && part.endsWith("\x60") && part.length > 2) {
      target.append(element("code", part.slice(1, -1)));
    } else {
      target.append(document.createTextNode(part));
    }
  }
}

function tableCells(line) {
  return line.trim().replace(/^\||\|$/g, "").split("|").map(cell => cell.trim());
}

function appendTableRow(section, tag, cells) {
  const row = element("tr");
  for (const text of cells) {
    const cell = element(tag);
    inlineMarkdown(cell, text);
    row.append(cell);
  }
  section.append(row);
}

function renderMarkdown(target, text) {
  target.replaceChildren();
  target.classList.add("formatted");
  let block;
  let code = null;
  const lines = text.split(/\r?\n/);
  for (let index = 0; index < lines.length; index++) {
    const line = lines[index];
    if (line.startsWith("\x60\x60\x60")) {
      if (code) {
        target.append(element("pre", code.join("\n")));
        code = null;
      } else {
        code = [];
      }
      block = null;
    } else if (code) {
      code.push(line);
    } else if (line.includes("|") && /^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$/.test(lines[index + 1] || "")) {
      const wrapper = element("div", undefined, "table-wrap");
      const table = element("table");
      const head = element("thead");
      const body = element("tbody");
      appendTableRow(head, "th", tableCells(line));
      index++;
      while (lines[index + 1]?.includes("|")) {
        appendTableRow(body, "td", tableCells(lines[++index]));
      }
      table.append(head, body);
      wrapper.append(table);
      target.append(wrapper);
      block = null;
    } else if (!line.trim()) {
      block = null;
    } else if (/^\s*([-*_])(?:\s*\1){2,}\s*$/.test(line)) {
      target.append(element("hr"));
      block = null;
    } else if (/^#{1,6} /.test(line)) {
      const heading = element("h3");
      inlineMarkdown(heading, line.replace(/^#+ /, ""));
      target.append(heading);
      block = null;
    } else {
      const item = line.match(/^(\s*[-*]|\s*\d+\.)\s+(.+)$/);
      const tag = item ? (item[1].trim().endsWith(".") ? "ol" : "ul") : "p";
      if (block?.localName !== tag) {
        block = element(tag);
        target.append(block);
      }
      if (item) {
        const li = element("li");
        inlineMarkdown(li, item[2]);
        block.append(li);
      } else {
        if (block.hasChildNodes()) block.append(" ");
        inlineMarkdown(block, line);
      }
    }
  }
  if (code) target.append(element("pre", code.join("\n")));
}

window.addEventListener("message", event => {
  if (event.origin !== "null" || event.data?.type !== "miner-dashboard-height") return;
  const height = event.data.height;
  if (!Number.isSafeInteger(height) || height < 1 || height > 100000) return;
  for (const frame of document.querySelectorAll(".inline-dashboard iframe")) {
    if (frame.contentWindow === event.source) {
      frame.style.height = height + "px";
      break;
    }
  }
});

function renderDashboard(panel, message) {
  if (!message.inlineDashboard || !artifactId.test(message.dashboard || "")) return;
  const frame = element("iframe");
  frame.setAttribute("sandbox", "allow-scripts");
  frame.referrerPolicy = "no-referrer";
  frame.title = message.dashboardTitle || "Interactive dashboard";
  frame.src = "/runs/" + message.dashboard + "/dashboard.html";
  panel.replaceChildren(frame);
  panel.hidden = false;
}

function formatTime(seconds) {
  if (seconds < 60) return seconds.toFixed(seconds < 10 ? 1 : 0) + " s";
  return Math.floor(seconds / 60) + "m " + Math.floor(seconds % 60) + "s";
}

function renderTiming(stage, timingList, timing) {
  if (!Number.isFinite(timing?.total_seconds)) return;
  stage.textContent = "Activity · " + formatTime(timing.total_seconds);
  const labels = {
    profiling: "Load and profile", planning: "Main model planning", mining: "Mining model and tools",
    dashboard: "Dashboard model", reply: "Final reply",
  };
  for (const [key, label] of Object.entries(labels)) {
    const seconds = timing.phases?.[key];
    if (Number.isFinite(seconds)) timingList.append(element("li", label + " · " + formatTime(seconds)));
  }
  timingList.hidden = !timingList.childElementCount;
}

function messageView(message, live = false) {
  const node = element("article", undefined, "message " + message.role);
  if (message.role === "user") {
    if (message.attachment?.name) {
      const file = element("div", message.attachment.name, "message-attachment");
      file.setAttribute("aria-label", "Attached file " + message.attachment.name);
      node.append(file);
    }
    if (message.content) node.append(element("div", message.content));
    return {node};
  }
  const progress = element("details", undefined, "progress");
  progress.classList.toggle("live", live);
  progress.hidden = !message.stages?.length && !live;
  const stage = element("summary", live ? "Preparing request" : "Activity");
  if (live) stage.setAttribute("aria-live", "polite");
  const steps = element("ul");
  steps.replaceChildren(...(message.stages || []).map(text => element("li", text)));
  const timingList = element("ul", undefined, "phase-timing");
  timingList.hidden = true;
  renderTiming(stage, timingList, message.timing);
  progress.append(stage, timingList, steps);
  const content = element("div", undefined, "content");
  if (live) content.textContent = message.content;
  else renderMarkdown(content, message.content);
  const error = element("p", message.error, "error");
  error.hidden = !message.error;
  const dashboard = element("section", undefined, "inline-dashboard");
  dashboard.hidden = true;
  renderDashboard(dashboard, message);
  node.append(element("div", "MINER", "actor"), progress, dashboard, content, error);
  return {node, progress, stage, steps, content, error, dashboard, timingList};
}

function handleEvent(packet, answer, view) {
  switch (packet.type) {
    case "status":
      if (answer.stages.at(-1) !== packet.text) {
        answer.stages.push(packet.text);
        view.steps.append(element("li", packet.text));
      }
      view.stage.textContent = packet.text;
      view.progress.hidden = false;
      break;
    case "text":
      answer.content += packet.text;
      view.content.textContent = answer.content;
      break;
    case "result":
      current.result = answer.result = packet.id;
      persist();
      break;
    case "dashboard":
      answer.dashboard = packet.id;
      answer.inlineDashboard = packet.inline === true;
      answer.dashboardTitle = packet.title;
      persist();
      renderDashboard(view.dashboard, answer);
      break;
    case "timing":
      answer.timing = {total_seconds: packet.total_seconds, phases: packet.phases};
      renderTiming(view.stage, view.timingList, answer.timing);
      break;
    case "error":
      throw new Error(packet.text);
  }
}

async function readEvents(response, receive) {
  if (!response.ok) await jsonResponse(response);
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let pending = "";
  let completed = false;
  try {
    while (true) {
      const {value, done} = await reader.read();
      pending += decoder.decode(value, {stream: !done});
      const lines = pending.split("\n");
      pending = lines.pop();
      for (const line of lines) {
        if (!line) continue;
        const packet = JSON.parse(line);
        if (packet.type === "done") completed = true;
        else receive(packet);
      }
      if (done) break;
    }
  } finally {
    await reader.cancel();
  }
  if (!completed) throw new Error("The connection closed before MINER finished.");
}

function recentMessages() {
  let remaining = settings.history_chars ?? Infinity;
  const selected = [];
  for (const message of current.messages.slice(0, -1).reverse()) {
    const content = message.content || (message.attachment ? "Analyze the attached dataset." : "");
    if (!content) continue;
    if (selected.length && (remaining < content.length || selected.length >= 100)) break;
    selected.unshift({role: message.role, content});
    remaining -= content.length + 32;
  }
  return selected;
}

function setBusy(active) {
  busy = active;
  for (const id of ["send", "new-chat", "file"]) byId(id).disabled = active;
  for (const button of document.querySelectorAll(".history-delete")) button.disabled = active;
}

byId("composer").addEventListener("submit", async event => {
  event.preventDefault();
  const prompt = byId("prompt");
  const content = prompt.value.trim();
  const attachment = current.pendingAttachment;
  if ((!content && !attachment) || busy) return;
  if (!settings?.roles.main.model) {
    await openSettings();
    byId("settings-status").textContent = "Choose a main model to start chatting.";
    return;
  }
  if (!current.messages.length) current.title = (content || attachment.name).split(/\s+/).join(" ").slice(0, 52);
  if (attachment) {
    if (current.dataset?.id !== attachment.id) current.result = null;
    current.dataset = attachment;
    current.pendingAttachment = null;
  }
  current.messages.push({role: "user", content, ...(attachment ? {attachment} : {})});
  const answer = {role: "assistant", content: "", stages: []};
  current.messages.push(answer);
  retainChat();
  persist();
  prompt.value = "";
  sizePrompt();
  byId("notice").textContent = "";
  setBusy(true);
  renderChat();
  const view = messageView(answer, true);
  byId("messages").lastElementChild.replaceWith(view.node);
  scrollEnd();
  try {
    const response = await jsonPost("/api/chat", {
      messages: recentMessages(), dataset: current.dataset?.id ?? null, result: current.result,
    });
    await readEvents(response, packet => {
      const scroll = byId("scroll");
      const follow = scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 100;
      handleEvent(packet, answer, view);
      if (follow) scrollEnd();
    });
  } catch (error) {
    answer.error = error.message;
  } finally {
    view.progress.classList.remove("live");
    view.stage.removeAttribute("aria-live");
    if (!answer.timing) view.stage.textContent = "Activity";
    if (!answer.stages.length) view.progress.hidden = true;
    renderMarkdown(view.content, answer.content);
    view.error.hidden = !answer.error;
    if (answer.error) view.error.textContent = answer.error;
    persist();
    setBusy(false);
    prompt.focus();
  }
});

function sizePrompt() {
  const prompt = byId("prompt");
  prompt.rows = Math.max(1, Math.min(6, prompt.value.split("\n").length));
}
byId("prompt").addEventListener("input", sizePrompt);
byId("prompt").addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    byId("composer").requestSubmit();
  }
});

byId("file").addEventListener("change", async event => {
  const file = event.target.files[0];
  if (!file || busy) return;
  setBusy(true);
  byId("notice").textContent = "Attaching " + file.name + "…";
  try {
    current.pendingAttachment = await jsonResponse(await request("/api/upload", {
      method: "POST", headers: {"X-MINER-Filename": encodeURIComponent(file.name)}, body: file,
    }));
    retainChat();
    persist();
    renderChat();
    byId("notice").textContent = "";
  } catch (error) {
    byId("notice").textContent = error.message;
  } finally {
    event.target.value = "";
    setBusy(false);
    byId("prompt").focus();
  }
});

byId("new-chat").addEventListener("click", () => {
  if (busy) return;
  current = blankChat();
  byId("prompt").value = "";
  byId("notice").textContent = "";
  sidebar(false);
  renderChat();
  byId("prompt").focus();
});

byId("menu").addEventListener("click", () => sidebar(!byId("sidebar").classList.contains("open")));

function field(label, input) {
  const wrapper = element("label", label);
  wrapper.append(input);
  return wrapper;
}

function input(type, name, value = "") {
  const control = element("input");
  control.type = type;
  control.name = name;
  control.value = value;
  return control;
}

function select(name, options, value) {
  const control = element("select");
  control.name = name;
  for (const [key, label] of options) {
    const option = element("option", label);
    option.value = key;
    control.append(option);
  }
  control.value = value;
  return control;
}

function fillOllamaDropdown(control, currentValue) {
  control.replaceChildren(new Option("Choose an installed model", ""));
  for (const name of models) control.add(new Option(name, name));
  if (currentValue && !models.includes(currentValue)) {
    control.add(new Option(currentValue, currentValue));
  }
  control.value = currentValue;
}

function apiFields(role, connection) {
  const group = element("div", undefined, "api-fields");
  const columns = element("div", undefined, "columns");
  const url = input("url", role + "-url", connection.url);
  url.placeholder = "https://provider.example/v1";
  const key = input("password", role + "-key");
  key.placeholder = connection.has_key ? "Saved on this computer" : "Optional";
  key.autocomplete = "off";
  columns.append(field("Base API URL", url), field("API key", key));
  const outputParameter = select(role + "-output-parameter", [
    ["max_tokens", "max_tokens"], ["max_completion_tokens", "max_completion_tokens"],
  ], connection.output_parameter || "max_tokens");
  const jsonMode = input("checkbox", role + "-json");
  jsonMode.checked = connection.json_mode;
  const jsonLabel = field("Use JSON mode for tool decisions", jsonMode);
  jsonLabel.className = "check";
  jsonLabel.prepend(jsonMode);
  group.append(columns, field("API output limit parameter", outputParameter), jsonLabel);
  if (connection.has_key) {
    const clear = input("checkbox", role + "-clear");
    const clearLabel = field("Remove saved key", clear);
    clearLabel.className = "check";
    clearLabel.prepend(clear);
    group.append(clearLabel);
  }
  return group;
}

function renderSettings() {
  byId("roles").replaceChildren(...Object.entries(settings.roles).map(([role, profile]) => {
    const group = element("fieldset");
    const columns = element("div", undefined, "columns");
    const provider = select(role + "-provider", [
      ["ollama", "Local Ollama"], ["api", "OpenAI-compatible API"],
    ], profile.provider);
    const ollama = element("select");
    ollama.name = role + "-ollama";
    fillOllamaDropdown(ollama, profile.provider === "ollama" ? profile.model : "");
    const remote = input("text", role + "-remote", profile.provider !== "ollama" ? profile.model : "");
    remote.placeholder = "Provider model ID";
    const localField = field("Installed model", ollama);
    const remoteField = field("Model ID", remote);
    const api = apiFields(role, settings.providers[role]);
    const showModel = () => {
      localField.hidden = provider.value !== "ollama";
      remoteField.hidden = provider.value === "ollama";
      api.hidden = provider.value === "ollama";
      for (const control of api.querySelectorAll("input, select")) control.disabled = api.hidden;
    };
    provider.addEventListener("change", showModel);
    showModel();
    columns.append(field("Provider", provider), localField, remoteField);
    const limits = element("div", undefined, "columns");
    const context = input("number", role + "-context", profile.context ?? "");
    context.min = 2048;
    const output = input("number", role + "-output", profile.output ?? "");
    output.min = 1;
    const hint = element("p", undefined, "setting-note");
    const updateLimits = async () => {
      const local = provider.value === "ollama";
      const model = ollama.value;
      context.placeholder = local ? "Model maximum" : "32,768 default";
      output.placeholder = local ? "Available context" : "Provider default";
      hint.textContent = local ? "" : "Enter the context and output limits published by your API provider.";
      if (!local || !model) return;
      try {
        const metadata = await jsonResponse(await request("/api/model-limits?model=" + encodeURIComponent(model)));
        if (provider.value !== "ollama" || ollama.value !== model) return;
        if (metadata.context) {
          const maximum = metadata.context.toLocaleString();
          context.placeholder = maximum + " maximum";
          hint.textContent = "Model context " + maximum + " tokens. Output uses the space left after the input.";
        } else {
          hint.textContent = "Model context is unavailable. MINER uses 32,768 tokens when left blank.";
        }
        if (metadata.output) output.placeholder = metadata.output.toLocaleString() + " maximum";
      } catch {
        if (provider.value === "ollama" && ollama.value === model) {
          hint.textContent = "Could not read the Ollama model limits.";
        }
      }
    };
    ollama.addEventListener("change", updateLimits);
    provider.addEventListener("change", updateLimits);
    updateLimits();
    limits.append(field("Context limit (tokens)", context), field("Output limit (tokens)", output));
    group.append(element("legend", roleNames[role]), columns, api, limits, hint);
    return group;
  }));
  byId("history-limit").value = settings.history_chars ?? "";
  byId("tool-turns").value = settings.tool_turns;
}

async function refreshModels() {
  byId("refresh").disabled = true;
  byId("ollama-status").textContent = "Checking Ollama…";
  try {
    ({models} = await jsonResponse(await request("/api/models")));
    const form = byId("settings-form");
    for (const role of Object.keys(roleNames)) {
      const old = form.elements[role + "-ollama"];
      if (old) fillOllamaDropdown(old, old.value);
    }
    byId("ollama-status").textContent = models.length
      ? models.length + " installed " + (models.length === 1 ? "model" : "models")
      : "No models found. Start Ollama and make sure a model is installed.";
  } catch (error) {
    byId("ollama-status").textContent = error.message;
  } finally {
    byId("refresh").disabled = false;
  }
}

async function loadSettings() {
  const config = await jsonResponse(await request("/api/settings"));
  if (!Object.keys(roleNames).every(role => config.providers?.[role])) {
    throw new Error("Restart MINER, then reload this page to open the updated Settings.");
  }
  return config;
}

async function openSettings() {
  const dialog = byId("settings");
  if (dialog.open) return;
  dialog.showModal();
  byId("settings-status").textContent = "";
  byId("save-settings").disabled = true;
  try {
    settings = await loadSettings();
    renderSettings();
    byId("save-settings").disabled = false;
    await refreshModels();
  } catch (error) {
    byId("settings-status").textContent = error.message;
  }
}

byId("settings-open").addEventListener("click", openSettings);
byId("settings-close").addEventListener("click", () => byId("settings").close());
byId("refresh").addEventListener("click", refreshModels);
byId("settings").addEventListener("close", () => {
  for (const field of byId("roles").querySelectorAll("input[type=password]")) field.value = "";
});

byId("settings-form").addEventListener("submit", async event => {
  event.preventDefault();
  const fields = event.currentTarget.elements;
  const roles = Object.fromEntries(Object.keys(roleNames).map(role => {
    const provider = fields[role + "-provider"].value;
    return [role, {
      provider, model: fields[role + (provider === "ollama" ? "-ollama" : "-remote")].value,
      context: fields[role + "-context"].valueAsNumber || null,
      output: fields[role + "-output"].valueAsNumber || null,
    }];
  }));
  const providers = Object.fromEntries(Object.keys(roleNames).map(role => [role, {
    url: fields[role + "-url"].value, key: fields[role + "-key"].value,
    json_mode: fields[role + "-json"].checked, clear: fields[role + "-clear"]?.checked,
    output_parameter: fields[role + "-output-parameter"].value,
  }]));
  byId("save-settings").disabled = true;
  byId("settings-status").textContent = "";
  try {
    settings = await jsonResponse(await jsonPost("/api/settings", {
      roles, providers, history_chars: byId("history-limit").valueAsNumber || null,
      tool_turns: Number(byId("tool-turns").value),
    }));
    byId("settings").close();
    renderSettings();
  } catch (error) {
    byId("settings-status").textContent = error.message;
  } finally {
    byId("save-settings").disabled = false;
  }
});

renderChat();
try {
  settings = await loadSettings();
} catch (error) {
  byId("notice").textContent = error.message;
}
