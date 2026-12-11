import { useEffect, useState } from "react";
import { Compass, MessageSquare, Telescope } from "lucide-react";
import { fetchHealth } from "./api";
import ChatView from "./components/ChatView";
import PointAndAsk from "./components/PointAndAsk";
import ToolsView from "./components/ToolsView";

export default function App() {
  const [tab, setTab] = useState("chat");
  const [location, setLocation] = useState({ lat: 18.5204, lon: 73.8567 });
  const [health, setHealth] = useState(null);

  useEffect(() => {
    fetchHealth()
      .then(setHealth)
      .catch(() => setHealth({ status: "offline", llm_reachable: false, rag_chunks: 0 }));
  }, []);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <img src="/quasar-logo.jpg" alt="Quasar logo" className="brand-logo" />
          <div className="brand-text">
            <span className="brand-title">Quasar</span>
            <span className="brand-sub">Qwen3.5-2B · Offline Astronomy Guide</span>
          </div>
        </div>

        <nav className="nav-tabs" aria-label="Primary views">
          <button
            className={`nav-tab ${tab === "chat" ? "active" : ""}`}
            onClick={() => setTab("chat")}
          >
            <MessageSquare size={15} /> Ask Sky
          </button>
          <button
            className={`nav-tab ${tab === "point" ? "active" : ""}`}
            onClick={() => setTab("point")}
          >
            <Compass size={15} /> Point & Ask
          </button>
          <button
            className={`nav-tab ${tab === "tools" ? "active" : ""}`}
            onClick={() => setTab("tools")}
          >
            <Telescope size={15} /> Tools
          </button>
        </nav>

        <div className="status-bar">
          <span className="status-pill">
            <span className={`status-dot ${health?.llm_reachable ? "live" : ""}`} />
            {health?.llm_reachable ? "2B LLM live" : "LLM offline (tool/RAG fallback)"}
          </span>
          <span className="status-pill num-readout">
            RAG {health ? `${health.rag_chunks.toLocaleString()} chunks` : "..."}
          </span>
        </div>
      </header>

      {tab === "chat" && <ChatView location={location} />}
      {tab === "point" && <PointAndAsk location={location} onUpdateLocation={setLocation} />}
      {tab === "tools" && <ToolsView location={location} />}
    </div>
  );
}
