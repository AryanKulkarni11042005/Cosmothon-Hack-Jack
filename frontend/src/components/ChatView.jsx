import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { ArrowUp, Check, ChevronDown, Copy, Download, MapPin, PanelLeftOpen, RotateCcw, SlidersHorizontal, Square } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { toast } from "sonner";
import clsx from "clsx";
import { BRAND, toolLabel } from "../brand";
import Markdown from "./Markdown";
import PixelIcon from "./PixelIcon";
import { EASE, SplitWordReveal, TextSwap } from "./TextMotion";
import ToolCards from "./ToolCards";

function exportChatMarkdown(title, messages) {
  const safeName = (title || "quasar-chat")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 48) || "quasar-chat";
  const lines = [`# ${title || "Quasar Chat"}`, ""];
  for (const m of messages || []) {
    if (m.role === "user") {
      lines.push("## You", "", m.content || "", "");
    } else if (m.role === "assistant") {
      lines.push("## Quasar", "", m.content || "", "");
      if (m.sources?.length) {
        lines.push("**Sources**");
        m.sources.forEach((s, i) => {
          const label = s.title || s.source || `Source ${i + 1}`;
          lines.push(s.url ? `${i + 1}. [${label}](${s.url})` : `${i + 1}. ${label}`);
        });
        lines.push("");
      }
    }
  }
  const blob = new Blob([lines.join("\n")], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${safeName}.md`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

const WELCOME_TITLE = "What are we looking at tonight?";

const STARTERS = [
  "Which planets can I see tonight?",
  "Why does Mars look red?",
  "200 mm aperture, 1200 mm focal length, 25 mm eyepiece: what magnification?",
  "Tell me about M42. Can a beginner find it?",
];

const SOURCE_NAMES = {
  wikipedia: "Wikipedia",
  nasa: "NASA",
  arxiv: "arXiv",
  orbit: "Web article (ORBIT)",
  web: "Live web",
};

const CONFIDENCE_LABELS = {
  high: "High confidence",
  medium: "Medium confidence",
  low: "Low confidence",
};

const ABSTENTION_RE =
  /i(?:'m|\s+am)\s+not\s+sure|i\s+do(?:n't|\s+not)\s+know|doesn't\s+cover\s+that|doesn't\s+have\s+(?:reliable\s+)?information|can't\s+answer\s+(?:it\s+)?reliably|cannot\s+answer\s+(?:it\s+)?reliably|couldn't\s+put\s+an\s+answer\s+together/i;

function sourceMeta(s) {
  const base = SOURCE_NAMES[s.source] || s.source;
  return s.source === "web" && s.domain ? `${base} · ${s.domain}` : base;
}

// ORBIT web passages have no title: use their opening words instead of the chunk id.
function sourceTitle(s) {
  if (s.title) return s.title;
  const text = (s.text || "").replace(/\s+/g, " ").trim();
  if (!text) return "Untitled passage";
  const cut = text.length > 80 ? `${text.slice(0, 80).replace(/\s+\S*$/, "")}...` : text;
  return `"${cut}"`;
}

function friendlyStatus(text) {
  const t = (text || "").replace(/\.+$/, "").trim();
  if (/corpus/i.test(t)) return "Searching the astronomy library";
  if (/live web/i.test(t)) return "Searching the live web";
  if (/tools are needed/i.test(t)) return "Checking whether a tool is needed";
  if (/offline fallback/i.test(t)) return "Model offline, answering from the library";
  if (/streaming answer/i.test(t)) return "Writing";
  return t || "Thinking";
}

function CopyButton({ text }) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      type="button"
      className="icon-btn tiny"
      title={copied ? "Copied" : "Copy"}
      aria-label="Copy answer"
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(text);
          setCopied(true);
          setTimeout(() => setCopied(false), 1400);
        } catch {
          toast.error("Could not copy to the clipboard");
        }
      }}
    >
      {copied ? <Check size={14} /> : <Copy size={14} />}
    </button>
  );
}

function Activity({ msg, live, statusText }) {
  const sources = msg.sources || [];
  const ragCount = sources.filter((s) => s.retrieval !== "tavily").length;
  const webCount = sources.filter((s) => s.retrieval === "tavily").length;
  const tools = msg.toolCalls || [];
  const showLive = live && !msg.content;
  if (!sources.length && !tools.length && !showLive) return null;
  return (
    <div className="activity" aria-live="polite">
      {ragCount > 0 && (
        <span className="step">
          <PixelIcon name="book" size={12} />
          Searched the astronomy library
          <span className="step-meta">{ragCount} sources</span>
        </span>
      )}
      {webCount > 0 && (
        <span className="step">
          <PixelIcon name="spark" size={12} />
          Searched the live web
          <span className="step-meta">{webCount} sources</span>
        </span>
      )}
      {tools.map((t, i) => {
        const { label, icon } = toolLabel(t.tool);
        return (
          <span key={`${t.tool}-${i}`} className="step tool">
            <PixelIcon name={icon} size={12} />
            Used {label}
            <code className="step-code">{t.tool}</code>
          </span>
        );
      })}
      {showLive && (
        <span className="step live">
          <span className="pixel-loader" aria-hidden="true">
            <i />
            <i />
            <i />
          </span>
          <TextSwap text={friendlyStatus(statusText)} distance={5} duration={0.18} />
        </span>
      )}
    </div>
  );
}

function Sources({ sources, open, onToggle, highlighted, refs }) {
  if (!sources?.length) return null;
  return (
    <div className="sources">
      <button type="button" className="sources-toggle" aria-expanded={open} onClick={onToggle}>
        <ChevronDown size={14} className={clsx("chev", open && "open")} />
        {sources.length} sources
      </button>
      <AnimatePresence initial={false}>
        {open && (
          <motion.ol
            className="sources-list"
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.18, ease: EASE }}
          >
            {sources.map((s, i) => (
              <li
                key={s.chunk_id || i}
                ref={(el) => {
                  refs.current[i] = el;
                }}
                className={clsx("source", highlighted === i && "highlighted")}
              >
                <span className="source-num">{i + 1}</span>
                <div className="source-body">
                  {s.url ? (
                    <a href={s.url} target="_blank" rel="noreferrer" className="source-title">
                      {sourceTitle(s)}
                    </a>
                  ) : (
                    <span className="source-title">{sourceTitle(s)}</span>
                  )}
                  <div className="source-meta-row">
                    <span className="source-meta">{sourceMeta(s)}</span>
                    {s.confidence && (
                      <span className={clsx("source-conf", s.confidence)}>
                        {CONFIDENCE_LABELS[s.confidence] || s.confidence}
                      </span>
                    )}
                  </div>
                </div>
              </li>
            ))}
          </motion.ol>
        )}
      </AnimatePresence>
    </div>
  );
}

function AssistantMessage({
  msg,
  idx,
  isLast,
  streaming,
  statusText,
  onRegenerate,
  onSearchWeb,
  webAvailable,
  animate,
}) {
  const [sourcesOpen, setSourcesOpen] = useState(false);
  const [highlighted, setHighlighted] = useState(null);
  const sourceRefs = useRef({});
  const live = streaming && isLast;
  const claims = msg.claims || [];
  const verified = claims.filter((c) => c.badge === "verified").length;

  function onCite(n) {
    setSourcesOpen(true);
    setHighlighted(n - 1);
    setTimeout(() => sourceRefs.current[n - 1]?.scrollIntoView({ behavior: "smooth", block: "nearest" }), 80);
    setTimeout(() => setHighlighted(null), 2000);
  }

  return (
    <motion.div
      className="msg assistant"
      initial={animate ? { opacity: 0, y: 6 } : false}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.2, ease: EASE }}
    >
      <img src={BRAND.logo} alt="" className="msg-avatar" />
      <div className="msg-body">
        <Activity msg={msg} live={live} statusText={statusText} />
        <ToolCards toolCalls={msg.toolCalls} />
        {msg.content ? <Markdown text={msg.content} onCiteClick={onCite} /> : null}
        {msg.error && (
          <div className="msg-error" role="alert">
            <PixelIcon name="warn" size={12} />
            {msg.error}
          </div>
        )}
        {msg.stopped && !msg.content && <div className="msg-note">Stopped.</div>}
        {!live &&
          !streaming &&
          isLast &&
          webAvailable &&
          !msg.usedWeb &&
          !(msg.sources || []).some((s) => s.retrieval === "tavily") &&
          (msg.offerWebSearch || ABSTENTION_RE.test(msg.content || "")) && (
            <button type="button" className="web-offer-link" onClick={() => onSearchWeb(idx)}>
              Want to look on the internet for your answer?
            </button>
          )}

        {!live && (msg.content || msg.sources?.length) ? (
          <div className="msg-foot">
            <Sources
              sources={msg.sources}
              open={sourcesOpen}
              onToggle={() => setSourcesOpen((o) => !o)}
              highlighted={highlighted}
              refs={sourceRefs}
            />
            {/* The claim check matches words against library passages; it cannot verify tool numbers, so it is
                only shown for answers that used passages. */}
            {claims.length > 0 && msg.sources?.length > 0 && (
              <span
                className={clsx("claims", verified < claims.length && "partial")}
                title="Sentences checked against the sources and tool results"
              >
                <PixelIcon name={verified === claims.length ? "check" : "warn"} size={11} />
                {verified} of {claims.length} statements matched the sources
              </span>
            )}
            <div className="msg-actions">
              {msg.content && <CopyButton text={msg.content} />}
              {isLast && (
                <button
                  type="button"
                  className="icon-btn tiny"
                  title="Regenerate"
                  aria-label="Regenerate answer"
                  onClick={onRegenerate}
                  data-idx={idx}
                >
                  <RotateCcw size={14} />
                </button>
              )}
            </div>
          </div>
        ) : null}
      </div>
    </motion.div>
  );
}

function ModelPicker({ models, model, onChoose, disabled }) {
  const [open, setOpen] = useState(false);
  const wrapRef = useRef(null);
  const current = models.find((m) => m.id === model);

  useEffect(() => {
    if (!open) return undefined;
    const onDown = (e) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target)) setOpen(false);
    };
    const onKey = (e) => e.key === "Escape" && setOpen(false);
    document.addEventListener("pointerdown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("pointerdown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  if (!models.length) return <span className="model-btn static">{BRAND.model}</span>;

  return (
    <div ref={wrapRef} className="popover-wrap">
      <button
        type="button"
        className="model-btn"
        aria-haspopup="listbox"
        aria-expanded={open}
        title={disabled ? "Wait for the answer to finish" : "Choose the model"}
        disabled={disabled}
        onClick={() => setOpen((o) => !o)}
      >
        <span className={clsx("status-dot", current?.reachable && "live")} aria-hidden="true" />
        {current?.label || "Choose model"}
        <ChevronDown size={14} className={clsx("chev-down", open && "open")} />
      </button>
      <AnimatePresence>
        {open && (
          <motion.ul
            className="popover left model-menu"
            role="listbox"
            aria-label="Model"
            initial={{ opacity: 0, y: -4 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -4 }}
            transition={{ duration: 0.14, ease: EASE }}
          >
            {models.map((m) => (
              <li key={m.id}>
                <button
                  type="button"
                  role="option"
                  aria-selected={m.id === model}
                  className={clsx("model-option", m.id === model && "selected")}
                  onClick={() => {
                    onChoose(m.id);
                    setOpen(false);
                    if (!m.reachable) toast.error(`${m.label} is offline: start its llama-server first`);
                  }}
                >
                  <span className="model-option-head">
                    <span className={clsx("status-dot", m.reachable && "live")} aria-hidden="true" />
                    <span className="model-option-label">{m.label}</span>
                    {m.id === model && <Check size={14} className="model-option-check" />}
                  </span>
                  <span className="model-option-desc">
                    {m.description}
                    {m.reachable ? "" : " · offline"}
                  </span>
                </button>
              </li>
            ))}
          </motion.ul>
        )}
      </AnimatePresence>
    </div>
  );
}

function LocationChip({ location, onUpdateLocation }) {
  const [open, setOpen] = useState(false);
  const [draft, setDraft] = useState({ lat: location.lat, lon: location.lon, name: location.name || "" });
  const wrapRef = useRef(null);

  useEffect(
    () => setDraft({ lat: location.lat, lon: location.lon, name: location.name || "" }),
    [location.lat, location.lon, location.name],
  );

  useEffect(() => {
    if (!open) return undefined;
    const onDown = (e) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target)) setOpen(false);
    };
    const onKey = (e) => e.key === "Escape" && setOpen(false);
    document.addEventListener("pointerdown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("pointerdown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  function useGPS() {
    if (!navigator.geolocation) {
      toast.error("This browser has no location access");
      return;
    }
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        // GPS gives coordinates only; the model then says "your area" (as trained for coordinates-only locations)
        onUpdateLocation({ lat: Number(pos.coords.latitude.toFixed(4)), lon: Number(pos.coords.longitude.toFixed(4)), name: "" });
        setOpen(false);
      },
      (err) => toast.error(`Location error: ${err.message}`),
    );
  }

  function apply(e) {
    e.preventDefault();
    const lat = Number(draft.lat);
    const lon = Number(draft.lon);
    if (!Number.isFinite(lat) || lat < -90 || lat > 90 || !Number.isFinite(lon) || lon < -180 || lon > 180) {
      toast.error("Latitude must be -90 to 90 and longitude -180 to 180");
      return;
    }
    onUpdateLocation({ lat: Number(lat.toFixed(4)), lon: Number(lon.toFixed(4)), name: draft.name.trim() });
    setOpen(false);
  }

  return (
    <div ref={wrapRef} className="popover-wrap">
      <button type="button" className="chip" title="Observer location for sky questions" onClick={() => setOpen((o) => !o)}>
        <MapPin size={13} />
        {location.name ? (
          <span>{location.name}</span>
        ) : (
          <span className="num">
            {location.lat.toFixed(2)}, {location.lon.toFixed(2)}
          </span>
        )}
      </button>
      <AnimatePresence>
        {open && (
          <motion.form
            className="popover right"
            onSubmit={apply}
            initial={{ opacity: 0, y: -4 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -4 }}
            transition={{ duration: 0.14, ease: EASE }}
          >
            <div className="popover-title">Observer location</div>
            <button type="button" className="btn-ghost full" onClick={useGPS}>
              <MapPin size={14} /> Use my location
            </button>
            <label className="field-group place-field">
              <span>Place name (optional)</span>
              <input
                type="text"
                maxLength={60}
                placeholder="e.g. Pune"
                value={draft.name}
                onChange={(e) => setDraft((d) => ({ ...d, name: e.target.value }))}
              />
            </label>
            <div className="field-row">
              <label className="field-group">
                <span>Latitude</span>
                <input type="number" step="0.01" value={draft.lat} onChange={(e) => setDraft((d) => ({ ...d, lat: e.target.value }))} />
              </label>
              <label className="field-group">
                <span>Longitude</span>
                <input type="number" step="0.01" value={draft.lon} onChange={(e) => setDraft((d) => ({ ...d, lon: e.target.value }))} />
              </label>
            </div>
            <button type="submit" className="btn-primary full">
              Save
            </button>
          </motion.form>
        )}
      </AnimatePresence>
    </div>
  );
}

function Composer({ chat, autoFocus }) {
  const [input, setInput] = useState("");
  const [optsOpen, setOptsOpen] = useState(false);
  const taRef = useRef(null);
  const optsRef = useRef(null);

  useLayoutEffect(() => {
    const el = taRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
  }, [input]);

  useEffect(() => {
    if (autoFocus) taRef.current?.focus();
  }, [autoFocus]);

  useEffect(() => {
    if (!optsOpen) return undefined;
    const onDown = (e) => {
      if (optsRef.current && !optsRef.current.contains(e.target)) setOptsOpen(false);
    };
    document.addEventListener("pointerdown", onDown);
    return () => document.removeEventListener("pointerdown", onDown);
  }, [optsOpen]);

  function submit() {
    const text = input.trim();
    if (!text || chat.streaming) return;
    setInput("");
    chat.send(text);
  }

  return (
    <div className="composer">
      <textarea
        ref={taRef}
        rows={1}
        enterKeyHint="send"
        aria-label="Message Quasar"
        placeholder="Ask about planets, stars, tonight's sky or your telescope"
        value={input}
        onChange={(e) => setInput(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault();
            submit();
          }
        }}
      />
      <div className="composer-bar">
        <div ref={optsRef} className="popover-wrap">
          <button
            type="button"
            className={clsx("icon-btn", optsOpen && "on")}
            title="Answer sources"
            aria-label="Answer sources"
            aria-expanded={optsOpen}
            onClick={() => setOptsOpen((o) => !o)}
          >
            <SlidersHorizontal size={16} />
          </button>
          <AnimatePresence>
            {optsOpen && (
              <motion.div
                className="popover up"
                initial={{ opacity: 0, y: 4 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: 4 }}
                transition={{ duration: 0.14, ease: EASE }}
              >
                <div className="popover-title">Quasar can use</div>
                <label className="switch-row">
                  <span>
                    <PixelIcon name="book" size={12} /> Astronomy library
                  </span>
                  <input type="checkbox" className="switch" checked={chat.useRag} onChange={(e) => chat.setUseRag(e.target.checked)} />
                </label>
                <label className="switch-row">
                  <span>
                    <PixelIcon name="moon" size={12} /> Sky and telescope tools
                  </span>
                  <input type="checkbox" className="switch" checked={chat.useTools} onChange={(e) => chat.setUseTools(e.target.checked)} />
                </label>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
        {chat.streaming ? (
          <button type="button" className="send-btn stop" title="Stop" aria-label="Stop answer" onClick={chat.stop}>
            <Square size={13} fill="currentColor" />
          </button>
        ) : (
          <button type="button" className="send-btn" title="Send" aria-label="Send message" disabled={!input.trim()} onClick={submit}>
            <ArrowUp size={17} />
          </button>
        )}
      </div>
    </div>
  );
}

export default function ChatView({
  chat,
  location,
  onUpdateLocation,
  sidebarHidden,
  onShowSidebar,
  models,
  model,
  onChooseModel,
  webAvailable = false,
}) {
  const scrollRef = useRef(null);
  const stickRef = useRef(true);
  const { messages, streaming } = chat;
  const empty = messages.length === 0;

  function onScroll() {
    const el = scrollRef.current;
    if (!el) return;
    stickRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 120;
  }

  // Follow the answer while it streams, unless the user scrolled up to read.
  useEffect(() => {
    const el = scrollRef.current;
    if (el && stickRef.current) el.scrollTop = el.scrollHeight;
  }, [messages]);

  useEffect(() => {
    stickRef.current = true;
  }, [chat.activeChatId]);

  return (
    <section className="chat">
      <header className="chat-top">
        <div className="chat-top-left">
          <button
            type="button"
            className={clsx("icon-btn", !sidebarHidden && "mobile-only")}
            title="Open sidebar"
            aria-label="Open sidebar"
            onClick={onShowSidebar}
          >
            <PanelLeftOpen size={17} />
          </button>
          <ModelPicker models={models} model={model} onChoose={onChooseModel} disabled={chat.streaming} />
          {!empty && (
            <span className="chat-title" title={chat.activeTitle}>
              <TextSwap text={chat.activeTitle} distance={4} duration={0.16} className="chat-title-text" />
            </span>
          )}
        </div>
        <div className="chat-top-right">
          {!empty && (
            <button
              type="button"
              className="icon-btn"
              title="Export chat as Markdown"
              aria-label="Export chat as Markdown"
              onClick={() => exportChatMarkdown(chat.activeTitle, messages)}
            >
              <Download size={16} />
            </button>
          )}
          <LocationChip location={location} onUpdateLocation={onUpdateLocation} />
        </div>
      </header>

      <div ref={scrollRef} className="chat-scroll" onScroll={onScroll}>
        {empty ? (
          <div className="welcome">
            <motion.div
              className="welcome-inner"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ duration: 0.22, ease: EASE }}
            >
              <img src={BRAND.logo} alt={`${BRAND.name} logo`} className="welcome-logo" />
              <h1 className="welcome-title" aria-label={WELCOME_TITLE}>
                <SplitWordReveal text={WELCOME_TITLE} />
              </h1>
              <p className="welcome-sub">Planets, stars, deep-sky objects, telescopes and astrophotography. Runs fully offline.</p>
              <Composer chat={chat} autoFocus />
              <div className="starters">
                {STARTERS.map((q) => (
                  <button key={q} type="button" className="starter" onClick={() => chat.send(q)}>
                    {q}
                  </button>
                ))}
              </div>
            </motion.div>
          </div>
        ) : (
          <div className="thread">
            {messages.map((msg, idx) => {
              const animate = idx >= chat.liveStartIdx;
              if (msg.role === "user") {
                return (
                  <motion.div
                    key={`${chat.activeChatId || "live"}-${idx}`}
                    className="msg user"
                    initial={animate ? { opacity: 0, y: 6 } : false}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.18, ease: EASE }}
                  >
                    <div className="bubble">{msg.content}</div>
                  </motion.div>
                );
              }
              if (msg.role !== "assistant") return null;
              return (
                <AssistantMessage
                  key={`${chat.activeChatId || "live"}-${idx}`}
                  msg={msg}
                  idx={idx}
                  isLast={idx === messages.length - 1}
                  streaming={streaming}
                  statusText={chat.statusText}
                  onRegenerate={chat.regenerate}
                  onSearchWeb={chat.searchWeb}
                  webAvailable={webAvailable}
                  animate={animate}
                />
              );
            })}
          </div>
        )}
      </div>

      {!empty && (
        <div className="dock">
          <Composer chat={chat} />
          <p className="disclaimer">Quasar is a small model and can make mistakes. Check important details.</p>
        </div>
      )}
    </section>
  );
}
