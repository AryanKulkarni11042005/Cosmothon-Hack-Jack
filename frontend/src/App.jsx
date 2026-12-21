import { useCallback, useEffect, useMemo, useState } from "react";
import { AnimatePresence, MotionConfig, motion } from "motion/react";
import { Toaster } from "sonner";
import "sonner/dist/styles.css";
import clsx from "clsx";
import { fetchHealth } from "./api";
import useChat from "./useChat";
import ChatSidebar from "./components/ChatSidebar";
import ChatView from "./components/ChatView";
import PointAndAsk from "./components/PointAndAsk";
import SpaceBackground from "./components/SpaceBackground";

// The Tools page (raw tool forms + JSON) is hidden for now; chat shows which tool was used instead.
// It still exists in components/ToolsView.jsx.

const MODEL_KEY = "quasar_model";
const HEALTH_EVERY_MS = 15000;

function readStored(key) {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

export default function App() {
  const [view, setView] = useState("chat");
  const [location, setLocation] = useState({ lat: 18.5204, lon: 73.8567, name: "Pune" });
  const [health, setHealth] = useState(null);
  const [sidebarHidden, setSidebarHidden] = useState(false);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [modelChoice, setModelChoice] = useState(() => readStored(MODEL_KEY));

  const refreshHealth = useCallback(() => {
    fetchHealth()
      .then(setHealth)
      .catch(() => setHealth({ status: "offline", llm_reachable: false, rag_chunks: 0, models: [] }));
  }, []);

  // Poll so the model picker notices when a llama-server is started or stopped.
  useEffect(() => {
    refreshHealth();
    const t = setInterval(refreshHealth, HEALTH_EVERY_MS);
    return () => clearInterval(t);
  }, [refreshHealth]);

  const models = useMemo(() => health?.models || [], [health]);
  // The saved choice if the backend knows it, else the backend's default.
  const model = useMemo(() => {
    if (modelChoice && models.some((m) => m.id === modelChoice)) return modelChoice;
    return health?.default_model || models[0]?.id || null;
  }, [modelChoice, models, health]);
  const activeModel = models.find((m) => m.id === model) || null;

  function chooseModel(id) {
    setModelChoice(id);
    try {
      localStorage.setItem(MODEL_KEY, id);
    } catch {
      // storage blocked: the choice still applies for this visit
    }
  }

  const chat = useChat({ location, model });

  function showSidebar() {
    setSidebarHidden(false);
    setMobileSidebarOpen(true);
  }

  return (
    <MotionConfig reducedMotion="user">
      <SpaceBackground />
      <div className={clsx("app", sidebarHidden && "sidebar-hidden")}>
        {!sidebarHidden && (
          <ChatSidebar
            chat={chat}
            view={view}
            onNavigate={setView}
            health={health}
            activeModel={activeModel}
            mobileOpen={mobileSidebarOpen}
            onCloseMobile={() => setMobileSidebarOpen(false)}
            onCollapse={() => setSidebarHidden(true)}
          />
        )}

        <main className="main">
          <AnimatePresence mode="wait" initial={false}>
            <motion.div
              key={view}
              className="view"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.14 }}
            >
              {view === "chat" ? (
                <ChatView
                  chat={chat}
                  location={location}
                  onUpdateLocation={setLocation}
                  sidebarHidden={sidebarHidden}
                  onShowSidebar={showSidebar}
                  models={models}
                  model={model}
                  onChooseModel={chooseModel}
                  webAvailable={Boolean(health?.web_available)}
                />
              ) : (
                <PointAndAsk
                  location={location}
                  onUpdateLocation={setLocation}
                  sidebarHidden={sidebarHidden}
                  onShowSidebar={showSidebar}
                  onAskInChat={(prompt) => {
                    setView("chat");
                    chat.askFresh(prompt);
                  }}
                />
              )}
            </motion.div>
          </AnimatePresence>
        </main>
      </div>
      <Toaster position="bottom-right" theme="dark" toastOptions={{ className: "toast" }} />
    </MotionConfig>
  );
}
