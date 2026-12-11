import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { Compass, MessageSquare, Telescope } from "lucide-react";
import { AnimatePresence, MotionConfig, motion } from "motion/react";
import { Toaster } from "sonner";
import "sonner/dist/styles.css";
import clsx from "clsx";
import { fetchHealth } from "./api";
import ChatView from "./components/ChatView";
import PointAndAsk from "./components/PointAndAsk";
import ToolsView from "./components/ToolsView";

const TABS = [
  { id: "chat", label: "Ask Sky", Icon: MessageSquare },
  { id: "point", label: "Point & Ask", Icon: Compass },
  { id: "tools", label: "Tools", Icon: Telescope },
];

export default function App() {
  const [tab, setTab] = useState("chat");
  const [location, setLocation] = useState({ lat: 18.5204, lon: 73.8567 });
  const [health, setHealth] = useState(null);
  const [clipInset, setClipInset] = useState("inset(4px 66% 4px 4px round 7px)");

  const wrapRef = useRef(null);
  const tabRefs = useRef({});

  useEffect(() => {
    fetchHealth()
      .then(setHealth)
      .catch(() => setHealth({ status: "offline", llm_reachable: false, rag_chunks: 0 }));
  }, []);

  const updateClip = useCallback((activeId) => {
    const wrap = wrapRef.current;
    const btn = tabRefs.current[activeId];
    if (!wrap || !btn) return;
    const wrapW = wrap.clientWidth;
    const left = btn.offsetLeft;
    const right = Math.max(4, wrapW - left - btn.offsetWidth);
    setClipInset(`inset(4px ${right}px 4px ${left}px round 7px)`);
  }, []);

  useLayoutEffect(() => {
    updateClip(tab);
    const wrap = wrapRef.current;
    if (!wrap || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => updateClip(tab));
    ro.observe(wrap);
    return () => ro.disconnect();
  }, [tab, updateClip]);

  return (
    <MotionConfig reducedMotion="user">
      <div className="app-shell">
        <header className="topbar">
          <div className="brand">
            <img src="/quasar-logo.jpg" alt="Quasar logo" className="brand-logo" />
            <div className="brand-text">
              <span className="brand-title">Quasar</span>
              <span className="brand-sub">Qwen3.5-2B · Offline Astronomy Guide</span>
            </div>
          </div>

          <nav ref={wrapRef} className="nav-tabs-wrap" aria-label="Primary views">
            <div className="nav-tabs-layer">
              {TABS.map(({ id, label, Icon }) => (
                <button
                  key={id}
                  ref={(el) => {
                    tabRefs.current[id] = el;
                  }}
                  type="button"
                  className={clsx("nav-tab", tab === id && "active")}
                  aria-current={tab === id ? "page" : undefined}
                  onClick={() => setTab(id)}
                >
                  <Icon size={15} /> {label}
                </button>
              ))}
            </div>

            <div
              className="nav-tabs-layer nav-tabs-active-layer"
              aria-hidden="true"
              style={{ clipPath: clipInset }}
            >
              {TABS.map(({ id, label, Icon }) => (
                <span key={id} className="nav-tab nav-tab-active-clone">
                  <Icon size={15} /> {label}
                </span>
              ))}
            </div>
          </nav>

          <div className="status-bar">
            <span className="status-pill">
              <span className={clsx("status-dot", health?.llm_reachable && "live")} />
              {health?.llm_reachable ? "2B LLM live" : "LLM offline (tool/RAG fallback)"}
            </span>
            <span className="status-pill num-readout">
              RAG {health ? `${health.rag_chunks.toLocaleString()} chunks` : "..."}
            </span>
          </div>
        </header>

        <main className="view-stage">
          <AnimatePresence mode="popLayout" initial={false}>
            <motion.div
              key={tab}
              initial={{ opacity: 0, scale: 0.992 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.992 }}
              transition={{ duration: 0.18, ease: [0.23, 1, 0.32, 1] }}
              style={{ flex: 1, minHeight: 0, display: "flex", flexDirection: "column" }}
            >
              {tab === "chat" && <ChatView location={location} onUpdateLocation={setLocation} />}
              {tab === "point" && <PointAndAsk location={location} onUpdateLocation={setLocation} />}
              {tab === "tools" && <ToolsView location={location} />}
            </motion.div>
          </AnimatePresence>
        </main>

        <Toaster position="bottom-right" theme="dark" richColors />
      </div>
    </MotionConfig>
  );
}
