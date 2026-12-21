const el = id => document.getElementById(id);
const tips = [
  "Avoid smoking and secondhand smoke.", "Keep children away from secondhand smoke.",
  "Stay moderately active in ways that suit your health.", "Drink enough water throughout the day.",
  "Slow breathing can help you relax.", "Wash your hands regularly.",
  "Ask your clinician about flu and pneumococcal vaccines.", "Keep rooms ventilated and avoid indoor smoke.",
  "Consider a suitable mask in dusty places.", "Eat a varied diet with fruits and vegetables.",
  "Get enough sleep.", "Seek medical care for a persistent cough, fever or breathing problems."
];
function initTicker() {
  const track = el("track");
  for (let copy = 0; copy < 2; copy++) {
    const group = document.createElement("div");
    group.className = "tipGroup";
    if (copy) group.setAttribute("aria-hidden", "true");
    for (const tip of tips) {
      const span = document.createElement("span");
      span.textContent = tip;
      group.append(span);
    }
    track.append(group);
  }
  const resize = () => track.style.setProperty("--duration", Math.max(20, track.firstElementChild.offsetWidth / 50) + "s");
  resize(); window.addEventListener("resize", resize);
}
function toast(message) {
  el("toast").textContent = message;
  el("toast").classList.add("show");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => el("toast").classList.remove("show"), 3000);
}
function preference(key, value) {
  try {
    if (value !== undefined) localStorage.setItem(key, value);
    return localStorage.getItem(key);
  } catch { return null; }
}
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
if (!reduced) {
  const points = [[120,38],[120,51],[120,64],[120,77],[111,96],[103,105],[94,115],[85,125],
    [75,140],[88,151],[129,96],[137,105],[146,115],[155,125],[165,140],[152,151]];
  points.forEach(([x,y], index) => {
    const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    dot.setAttribute("cx", x); dot.setAttribute("cy", y); dot.setAttribute("r", "1.6");
    dot.style.animationDelay = (index * .09) + "s"; el("airflow").append(dot);
  });
}
try {
  if (!reduced) {
    const start = performance.now();
    el("opening").hidden = false;
    document.body.classList.add("loading");
    const ready = Promise.allSettled([document.fonts.ready, fetch("/api/health", {signal:AbortSignal.timeout(2400)})]);
    Promise.race([ready, new Promise(resolve => setTimeout(resolve, 2500))]).finally(() => {
      setTimeout(() => {
        el("opening").classList.add("leaving");
        setTimeout(() => { el("opening").hidden = true; document.body.classList.remove("loading"); }, 400);
      }, Math.max(0, 1800 - (performance.now() - start)));
    });
    setTimeout(() => { el("opening").hidden = true; document.body.classList.remove("loading"); }, 3200);
  }
  initTicker();
} catch { el("opening").hidden = true; document.body.classList.remove("loading"); }
el("menu").onclick = () => {
  const open = el("nav").classList.toggle("open");
  el("menu").setAttribute("aria-expanded", String(open));
};
el("nav").querySelectorAll("a").forEach(a => a.onclick = () => {
  el("nav").classList.remove("open"); el("menu").setAttribute("aria-expanded","false");
});
el("info").onclick = () => el("limitations").showModal();
el("closeInfo").onclick = () => el("limitations").close();
el("closeViewer").onclick = () => el("viewer").close();
for (const dialog of document.querySelectorAll("dialog")) {
  dialog.addEventListener("click", e => { if (e.target === dialog) dialog.close(); });
}
function viewImage(src) {
  if (!src) return;
  el("largeImage").src = src; el("viewer").showModal();
}
el("viewOriginal").onclick = () => viewImage(el("original").src);
el("viewMap").onclick = () => viewImage(el("map").src);
let selected = null, objectUrl = null, pending = false;
let lastScreening = null, chatScan = null, shareScan = false;
function detachScan() {
  chatScan = null; shareScan = false;
  el("chatScan").hidden = true;
  el("chatScanImage").removeAttribute("src");
  updateShareButton();
}
function updateShareButton() {
  el("shareScan").setAttribute("aria-pressed", String(shareScan));
  el("shareScan").textContent = shareScan ? "Image sharing selected" : "Include image in next message";
  el("shareNote").textContent = shareScan
    ? "Your next message will share this X-ray with an external visual service. Avoid images with identifying details. Select again to cancel."
    : "The screening summary is included in chat. The image stays here unless you choose to share it.";
}
function attachScan() {
  if (!lastScreening || !selected || !objectUrl) return;
  chatScan = {file: selected, url: objectUrl, prediction: lastScreening};
  shareScan = false;
  el("chatScanImage").src = objectUrl;
  el("chatScanResult").textContent = labels[lastScreening]?.[0] || "Screening unavailable";
  el("chatScan").hidden = false;
  updateShareButton();
  showSuggestions();
}
el("detachScan").onclick = detachScan;
el("shareScan").onclick = () => {
  if (!chatScan || chatting) return;
  shareScan = !shareScan; updateShareButton();
};
function choose(file) {
  if (!file || pending) return;
  if (!["image/jpeg","image/png"].includes(file.type) || file.size > 10485760) {
    toast("Choose a JPG or PNG under 10 MB."); return;
  }
  detachScan(); lastScreening = null;
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  selected = file; objectUrl = URL.createObjectURL(file);
  el("preview").src = objectUrl;
  el("fileName").textContent = file.name;
  el("fileSize").textContent = (file.size / 1024).toFixed(0) + " KB";
  el("previewBox").hidden = false; el("drop").hidden = true;
  el("result").hidden = true; el("status").textContent = "Image ready for screening.";
  el("analyze").disabled = false; toast("Image selected");
}
el("browse").onclick = el("replace").onclick = () => { el("file").value = ""; el("file").click(); };
el("file").onchange = e => choose(e.target.files[0]);
const drop = el("drop");
for (const type of ["dragenter","dragover","dragleave","drop"]) {
  drop.addEventListener(type, e => {
    e.preventDefault(); drop.classList.toggle("over", type === "dragenter" || type === "dragover");
    el("dropText").textContent = drop.classList.contains("over") ? "Release to scan" : "Drop your X-ray here";
    if (type === "drop") choose(e.dataTransfer.files[0]);
  });
}
el("remove").onclick = () => {
  if (pending) return;
  detachScan(); lastScreening = null;
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  selected = objectUrl = null; el("file").value = "";
  el("preview").removeAttribute("src"); el("original").removeAttribute("src"); el("map").removeAttribute("src");
  el("previewBox").hidden = el("result").hidden = true; drop.hidden = false;
  el("analyze").disabled = true; el("status").textContent = "";
};
const labels = {
  NORMAL: ["No pneumonia flag", "The model did not flag pneumonia. This cannot rule it out."],
  PNEUMONIA: ["Pneumonia flagged", "A qualified clinician should review this X-ray."],
  "CONSULT A DOCTOR": ["Clinical review recommended", "The model is uncertain. Please seek professional review."],
  "UNSUPPORTED IMAGE": ["Image not supported", "Please check that this is a clear chest X-ray."]
};
el("analyze").onclick = async () => {
  if (!selected || pending) return;
  pending = true; el("screen").classList.add("scanning");
  for (const id of ["analyze","replace","remove"]) el(id).disabled = true;
  el("progress").hidden = false; el("result").hidden = true;
  el("status").textContent = "Analyzing X-ray...";
  const messages = ["Checking your image", "Preparing the screening result"];
  let step = 0; el("waitTip").textContent = messages[0];
  const timer = setInterval(() => { el("waitTip").textContent = messages[++step % messages.length]; }, 3500);
  const data = new FormData(); data.append("file", selected);
  try {
    const response = await fetch("/api/predict", {method:"POST", body:data});
    if (!response.ok) throw Error(response.status === 400 ? "This image could not be read." : "Screening is unavailable. Please try again.");
    const result = await response.json();
    lastScreening = result.prediction;
    const label = labels[result.prediction];
    el("result").dataset.state = result.prediction;
    el("resultIcon").textContent = ({NORMAL:"✓", PNEUMONIA:"!", "CONSULT A DOCTOR":"i"})[result.prediction] || "i";
    el("answer").textContent = label ? label[0] : "Screening unavailable";
    el("reason").textContent = result.reason || (label ? label[1] : "Please try again.");
    el("original").src = objectUrl;
    el("mapBox").hidden = !result.gradcam_image;
    el("mapNote").hidden = result.prediction === "UNSUPPORTED IMAGE";
    el("mapNote").classList.toggle("noMap", !result.gradcam_image);
    el("mapExplanation").textContent = result.gradcam_image
      ? "Colors show relative model activation for the " + (result.attention_target === "NORMAL" ? "normal" : "pneumonia") + " category. Highlighted areas can extend outside the lungs and cannot confirm disease."
      : "A focus map is unavailable for this image. This does not rule out pneumonia.";
    if (result.gradcam_image) el("map").src = result.gradcam_image;
    else el("map").removeAttribute("src");
    el("result").hidden = false; el("status").textContent = "Screening complete.";
  } catch (error) {
    el("status").textContent = error.message || "Screening unavailable.";
    toast("Analysis failed. Please try again.");
  } finally {
    clearInterval(timer); pending = false; el("screen").classList.remove("scanning");
    el("progress").hidden = true;
    for (const id of ["analyze","replace","remove"]) el(id).disabled = false;
  }
};
let chatHistory = [], chatting = false, chatOpen = false;
const suggestions = ["What are pneumonia symptoms?", "Khansi aur bukhar mein kya karun?", "What does an uncertain result mean?"];
function showSuggestions() {
  el("suggestions").replaceChildren();
  if (chatHistory.length && !chatScan) return;
  const prompts = chatScan
    ? ["What does this screening result mean?", "Which symptoms should I discuss with a clinician?", "What are some balanced meal ideas?"]
    : suggestions;
  for (const text of prompts) {
    const button = document.createElement("button"); button.textContent = text;
    button.onclick = () => { el("message").value = text; updateCount(); el("message").focus(); };
    el("suggestions").append(button);
  }
}
function setChat(open) {
  chatOpen = open; el("chat").hidden = !open;
  document.body.classList.toggle("chat-open", open);
  el("toggle").setAttribute("aria-expanded", String(open));
  if (open) {
    if (window.matchMedia("(pointer: fine)").matches) el("message").focus();
    el("toggle").classList.remove("unread");
    scrollChat();
  }
  else el("toggle").focus();
}
el("toggle").onclick = () => setChat(!chatOpen);
el("close").onclick = () => setChat(false);
el("navAssistant").onclick = () => { el("nav").classList.remove("open"); el("menu").setAttribute("aria-expanded","false"); setChat(true); };
el("ask").onclick = () => {
  attachScan(); setChat(true);
  el("message").value = "What does my result mean?"; updateCount();
};
el("another").onclick = () => { el("remove").click(); el("browse").focus(); };
document.addEventListener("keydown", e => { if (e.key === "Escape" && chatOpen) setChat(false); });
el("clear").onclick = () => {
  if (chatting) return;
  chatHistory = []; el("messages").replaceChildren(); el("emergency").hidden = true;
  detachScan();
  bubble("How can I help?", false); showSuggestions();
};
function bubble(text, user) {
  const p = document.createElement("p");
  p.className = user ? "userBubble" : "assistantBubble";
  if (user) p.textContent = text; else formatReply(p, text);
  el("messages").append(p); scrollChat();
  return p;
}
function cleanReply(text) {
  return plainPunctuation(text).replace(/^\s{0,3}#{1,6}\s*/gm, "")
    .replace(/^\s*[-*+]\s+/gm, "• ").replace(/\*\*|__/g, "").trim();
}
function plainPunctuation(text) {
  return String(text).replace(/[\u2013\u2014\u2015]/g, ", ");
}
function formatReply(element, text) {
  element.replaceChildren();
  const source = plainPunctuation(text).replace(/^\s{0,3}#{1,6}\s*/gm, "")
    .replace(/^\s*[-*+]\s+/gm, "• ").trim();
  const parts = source.split(/(\*\*[^*\n]+\*\*|__[^_\n]+__)/g);
  for (const part of parts) {
    if ((part.startsWith("**") && part.endsWith("**")) ||
        (part.startsWith("__") && part.endsWith("__"))) {
      const strong = document.createElement("strong");
      strong.textContent = part.slice(2, -2); element.append(strong);
    } else element.append(document.createTextNode(part.replace(/\*\*|__/g, "")));
  }
}
function scrollChat() {
  const body = document.querySelector(".chatBody");
  body.scrollTop = body.scrollHeight;
}
let finishReveal = null;
function revealReply(text) {
  const p = bubble(text, false);
  if (reduced || !chatOpen) return p;
  if (finishReveal) finishReveal();
  const words = cleanReply(text).split(/\s+/);
  let count = 0;
  p.setAttribute("aria-label", text);
  p.textContent = "";
  const timer = setInterval(() => {
    p.textContent = words.slice(0, ++count).join(" ");
    scrollChat();
    if (count >= words.length) finishReveal();
  }, Math.min(45, 1400 / Math.max(1, words.length)));
  finishReveal = () => {
    clearInterval(timer); formatReply(p, text); finishReveal = null;
    document.removeEventListener("click", finishRevealHandler);
    document.removeEventListener("keydown", finishRevealHandler);
  };
  document.addEventListener("click", finishRevealHandler);
  document.addEventListener("keydown", finishRevealHandler);
  return p;
}
function finishRevealHandler() { if (finishReveal) finishReveal(); }
function updateCount() {
  el("counter").textContent = el("message").value.length + " / 1500";
}
el("message").oninput = updateCount;
el("message").onkeydown = e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); el("chatForm").requestSubmit(); }
};
el("chatForm").onsubmit = async e => {
  e.preventDefault(); const message = el("message").value.trim();
  if (!message || chatting) return;
  const context = chatScan;
  const includeImage = Boolean(context && shareScan);
  chatting = true; el("chatForm").querySelector("button").disabled = true;
  const sentBubble = bubble(message, true);
  el("message").value = ""; updateCount(); el("suggestions").replaceChildren();
  const typing = bubble("PneumoScan Assistant is typing...", false);
  typing.classList.add("typing");
  try {
    let response;
    if (includeImage) {
      const form = new FormData();
      form.append("file", context.file); form.append("message", message);
      form.append("history", JSON.stringify(chatHistory)); form.append("screening", context.prediction);
      form.append("share_image", "true");
      response = await fetch("/api/chat/image", {method:"POST", body:form});
    } else {
      response = await fetch("/api/chat", {method:"POST", headers:{"Content-Type":"application/json"},
        body:JSON.stringify({message, history:chatHistory, screening:context?.prediction || null})});
    }
    if (!response.ok) {
      const detail = await response.json().catch(() => ({}));
      throw Error(includeImage && typeof detail.detail === "string" ? detail.detail : "Assistant is temporarily unavailable.");
    }
    const result = await response.json(); typing.remove();
    if (chatScan === context) { shareScan = false; updateShareButton(); }
    if (result.emergency) bubble(result.reply, false); else revealReply(result.reply);
    el("emergency").hidden = !result.emergency;
    chatHistory.push({role:"user",content:message},{role:"assistant",content:result.reply.slice(0,4000)});
    chatHistory = chatHistory.slice(-12);
    if (!chatOpen) el("toggle").classList.add("unread");
  } catch (failure) {
    typing.remove(); const error = bubble(includeImage
      ? (failure.message || "Image review is temporarily unavailable.") + " You can retry or send without the image."
      : "Assistant unavailable. Please try again.", false);
    if (chatScan === context) { shareScan = false; updateShareButton(); }
    const retry = document.createElement("button"); retry.textContent = includeImage ? "Retry with image" : "Retry";
    retry.onclick = () => {
      el("message").value = message; updateCount(); error.remove(); retry.remove(); sentBubble.remove();
      if (includeImage && chatScan === context) {
        shareScan = true; updateShareButton(); el("chatForm").requestSubmit();
      } else el("message").focus();
    };
    el("messages").append(retry); toast("Chat unavailable");
  } finally { chatting = false; el("chatForm").querySelector("button").disabled = false; }
};
showSuggestions();
if (!preference("welcomeSeen")) {
  setTimeout(() => { if (!chatOpen && !document.querySelector("dialog[open]")) {
    el("limitations").showModal(); preference("welcomeSeen","yes");
  } }, 1100);
}
el("year").textContent = String(new Date().getFullYear());
if ("IntersectionObserver" in window && !reduced) {
  const cards = document.querySelector(".steps");
  cards.classList.add("revealReady");
  const reveal = new IntersectionObserver(entries => {
    for (const entry of entries) if (entry.isIntersecting) {
      entry.target.querySelectorAll("article").forEach((card, index) => {
        setTimeout(() => card.classList.add("visible"), index * 80);
      });
      reveal.disconnect();
    }
  }, {threshold: .1});
  reveal.observe(cards);
}
if ("IntersectionObserver" in window) {
  const navObserver = new IntersectionObserver(entries => {
    for (const entry of entries) if (entry.isIntersecting) {
      document.querySelectorAll("nav a").forEach(a => a.classList.toggle("active", a.hash === "#" + entry.target.id));
    }
  }, {rootMargin:"-20% 0px -55% 0px"});
  for (const id of ["home","screen","how","about"]) navObserver.observe(el(id));
}
if (!reduced) {
  let inward = true;
  setInterval(() => {
    if (el("opening").hidden) return;
    inward = !inward; el("breathLabel").textContent = inward ? "Breathe in..." : "Breathe out...";
  }, 900);
}
