import { useEffect, useRef, useState } from "react";
import { Compass, Crosshair, MapPin, MessageSquare, Moon, PanelLeftOpen } from "lucide-react";
import clsx from "clsx";
import { motion, useSpring } from "motion/react";
import { toast } from "sonner";
import { callIdentify, callTool } from "../api";
import { EASE, ScrambleText, TextSwap } from "./TextMotion";

const DIAL_RADIUS_PX = 260 * 0.44; // Matches 44% sky-dome horizon radius inside 260px dial

export default function PointAndAsk({ location, onUpdateLocation, sidebarHidden, onShowSidebar, onAskInChat }) {
  const [rawAz, setRawAz] = useState(145);
  const [altDeg, setAltDeg] = useState(35);
  const [azOffset, setAzOffset] = useState(0);
  const [sensorsOn, setSensorsOn] = useState(false);
  const [sensorStatus, setSensorStatus] = useState("Drag the reticle or enter angles manually");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [calNote, setCalNote] = useState("");

  const dialRef = useRef(null);
  const draggingRef = useRef(false);
  const activePointerRef = useRef(null);
  const resultIdRef = useRef(0);

  const calibratedAz = ((rawAz + azOffset) % 360 + 360) % 360;
  const rPx = (1 - altDeg / 90) * DIAL_RADIUS_PX;
  const rad = ((calibratedAz - 90) * Math.PI) / 180;
  const targetX = rPx * Math.cos(rad);
  const targetY = rPx * Math.sin(rad);

  const springX = useSpring(targetX, { stiffness: 320, damping: 28, mass: 0.7 });
  const springY = useSpring(targetY, { stiffness: 320, damping: 28, mass: 0.7 });

  useEffect(() => {
    if (draggingRef.current) {
      springX.jump(targetX);
      springY.jump(targetY);
    } else {
      springX.set(targetX);
      springY.set(targetY);
    }
  }, [targetX, targetY, springX, springY]);

  useEffect(() => {
    if (!sensorsOn) return;
    function onOrientation(e) {
      let heading = null;
      if (typeof e.webkitCompassHeading === "number") {
        heading = e.webkitCompassHeading;
      } else if (typeof e.alpha === "number") {
        heading = (360 - e.alpha) % 360;
      }
      if (heading !== null && !Number.isNaN(heading)) {
        setRawAz(Math.round(heading * 10) / 10);
      }
      if (typeof e.beta === "number" && !Number.isNaN(e.beta)) {
        const pitch = Math.max(0, Math.min(90, Math.round((90 - Math.abs(90 - e.beta)) * 10) / 10));
        setAltDeg(pitch);
      }
    }
    window.addEventListener("deviceorientationabsolute", onOrientation, true);
    window.addEventListener("deviceorientation", onOrientation, true);
    return () => {
      window.removeEventListener("deviceorientationabsolute", onOrientation, true);
      window.removeEventListener("deviceorientation", onOrientation, true);
    };
  }, [sensorsOn]);

  function aimFromPointer(clientX, clientY) {
    const el = dialRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const dx = clientX - (rect.left + rect.width / 2);
    const dy = clientY - (rect.top + rect.height / 2);
    const maxR = rect.width * 0.44;
    const dist = Math.min(maxR, Math.hypot(dx, dy));
    const nextAlt = Math.max(0, Math.min(90, Math.round(90 * (1 - dist / maxR) * 10) / 10));
    const absAz = (((Math.atan2(dy, dx) * 180) / Math.PI + 90) % 360 + 360) % 360;
    const nextRaw = Math.round((((absAz - azOffset) % 360 + 360) % 360) * 10) / 10;
    setAltDeg(nextAlt);
    setRawAz(nextRaw);
  }

  function onDialPointerDown(e) {
    if (draggingRef.current) return; // Multi-touch protection
    draggingRef.current = true;
    activePointerRef.current = e.pointerId;
    e.currentTarget.setPointerCapture(e.pointerId);
    aimFromPointer(e.clientX, e.clientY);
  }

  function onDialPointerMove(e) {
    if (!draggingRef.current || e.pointerId !== activePointerRef.current) return;
    aimFromPointer(e.clientX, e.clientY);
  }

  function onDialPointerUp(e) {
    if (e.pointerId !== activePointerRef.current) return;
    draggingRef.current = false;
    activePointerRef.current = null;
  }

  async function enableSensors() {
    try {
      if (
        typeof DeviceOrientationEvent !== "undefined" &&
        typeof DeviceOrientationEvent.requestPermission === "function"
      ) {
        const perm = await DeviceOrientationEvent.requestPermission();
        if (perm !== "granted") {
          setSensorStatus("Compass permission denied.");
          toast.error("Compass permission denied");
          return;
        }
      }
      setSensorsOn(true);
      setSensorStatus("Live device compass & tilt active.");
      toast.success("Phone sensors enabled");
    } catch (err) {
      setSensorStatus(`Sensors unavailable: ${err.message}`);
      toast.error(`Sensors unavailable: ${err.message}`);
    }
  }

  function requestGPS() {
    if (!navigator.geolocation) {
      toast.error("Geolocation unsupported in this browser");
      return;
    }
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        const lat = Number(pos.coords.latitude.toFixed(4));
        const lon = Number(pos.coords.longitude.toFixed(4));
        onUpdateLocation({ lat, lon });
        toast.success(`Observer set to ${lat}, ${lon}`);
      },
      (err) => toast.error(`GPS error: ${err.message}`),
    );
  }

  async function calibrateOnMoon() {
    setCalNote("Computing Moon position...");
    try {
      const sky = await callTool("sky_now", { lat: location.lat, lon: location.lon });
      const moon = sky.moon;
      const diff = ((moon.az_deg - rawAz + 540) % 360) - 180;
      setAzOffset(Math.round(diff * 10) / 10);
      const msg = `Calibrated to Moon (${moon.phase_name}) at az ${moon.az_deg}°, alt ${moon.alt_deg}°. Offset: ${diff.toFixed(1)}°.`;
      setCalNote(msg);
      toast.success(`Calibrated to ${moon.phase_name}`);
    } catch (err) {
      setCalNote(`Calibration error: ${err.message}`);
      toast.error(`Calibration error: ${err.message}`);
    }
  }

  async function identifyTarget() {
    setLoading(true);
    try {
      const res = await callIdentify({
        alt_deg: altDeg,
        az_deg: calibratedAz,
        lat: location.lat,
        lon: location.lon,
        radius_deg: 20,
        explain: true,
      });
      setResult({ ...res, _id: ++resultIdRef.current });
    } catch (err) {
      setResult({ explanation: `Identification failed: ${err.message}`, _id: ++resultIdRef.current });
      toast.error(`Identification failed: ${err.message}`);
    } finally {
      setLoading(false);
    }
  }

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
          <span className="chat-title">Point & Ask</span>
        </div>
      </header>
    <div className="panel-page">
      <div className="point-grid">
        <div className="reticle-card">
          <h2 className="panel-title">
            Aim at the sky
          </h2>
          <div
            ref={dialRef}
            className="reticle-dial"
            role="slider"
            aria-label="Sky azimuth and altitude dial"
            onPointerDown={onDialPointerDown}
            onPointerMove={onDialPointerMove}
            onPointerUp={onDialPointerUp}
            onPointerCancel={onDialPointerUp}
          >
            {loading && <div className="reticle-sweep" />}
            <span className="reticle-cardinal n">N</span>
            <span className="reticle-cardinal e">E</span>
            <span className="reticle-cardinal s">S</span>
            <span className="reticle-cardinal w">W</span>
            <div className="reticle-ring" />
            <div className="reticle-ring-inner" />
            <div className="reticle-crosshair-h" />
            <div className="reticle-crosshair-v" />
            <div className="reticle-marker-anchor">
              <motion.div className="reticle-marker" style={{ x: springX, y: springY }} />
            </div>
          </div>

          <div className="field-row">
            <div className="field-group">
              <span>Azimuth (0–360°)</span>
              <input
                type="number"
                min={0}
                max={360}
                value={rawAz}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  setRawAz(Number.isFinite(v) ? v : 0);
                }}
              />
            </div>
            <div className="field-group">
              <span>Altitude (0–90°)</span>
              <input
                type="number"
                min={0}
                max={90}
                value={altDeg}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  setAltDeg(Number.isFinite(v) ? Math.max(0, Math.min(90, v)) : 0);
                }}
              />
            </div>
          </div>

          <p className="evidence-snippet" style={{ marginBottom: 12 }}>
            Aiming at{" "}
            <span className="num-readout">
              alt {altDeg.toFixed(1)}°, az {calibratedAz.toFixed(1)}°
            </span>{" "}
            (offset {azOffset >= 0 ? `+${azOffset}` : azOffset}°)
          </p>

          <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
            <button type="button" className="btn-ghost" onClick={enableSensors}>
              <Compass size={15} /> {sensorsOn ? "Sensors Active" : "Use Phone Sensors"}
            </button>
            <button type="button" className="btn-ghost" onClick={calibrateOnMoon}>
              <Moon size={15} /> Point at Moon & Calibrate
            </button>
            <button type="button" className="btn-ghost" onClick={requestGPS}>
              <MapPin size={15} /> Update GPS
            </button>
          </div>

          <p className="evidence-snippet" style={{ marginTop: 10 }}>
            {calNote || sensorStatus}
          </p>

          <button
            type="button"
            className="btn-primary"
            style={{ width: "100%", marginTop: 12 }}
            disabled={loading}
            onClick={identifyTarget}
          >
            <Crosshair size={16} />
            <TextSwap text={loading ? "Identifying..." : "Identify Object Here"} distance={4} duration={0.16} />
          </button>
        </div>

        <div className="surface-card">
          <h2 className="panel-title">
            What is there
          </h2>
          <p className="evidence-snippet">
            Observer: <span className="num-readout">{location.lat}, {location.lon}</span>. Drag the
            reticle circle directly, enable phone sensors, or enter coordinates—then tap Identify.
          </p>

          {result ? (
            <motion.div
              key={result._id}
              initial={{ opacity: 0, y: 6, scale: 0.985 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              transition={{ duration: 0.2, ease: EASE }}
            >
              <div className="result-box" style={{ fontSize: "0.95rem", marginBottom: 14 }}>
                {result.explanation}
              </div>

              {onAskInChat && result.identification?.best_match && (
                <button
                  type="button"
                  className="btn-ghost"
                  style={{ marginBottom: 10 }}
                  onClick={() => {
                    const bm = result.identification.best_match;
                    onAskInChat(
                      `Tell me more about ${bm.name} (${bm.kind}), which I spotted near alt ${altDeg.toFixed(1)}°, az ${calibratedAz.toFixed(1)}°. How can a beginner observe it?`,
                    );
                  }}
                >
                  <MessageSquare size={15} /> Ask Quasar about {result.identification.best_match.name}
                </button>
              )}

              {result.identification?.matches?.length > 0 && (
                <div>
                  <h3 className="drawer-heading">Nearby Objects (within 20°)</h3>
                  {result.identification.matches.map((m, i) => (
                    <div key={i} className="evidence-card">
                      <h4>
                        {i === 0 ? (
                          <ScrambleText text={`${m.name} (${m.kind})`} duration={0.38} />
                        ) : (
                          `${m.name} (${m.kind})`
                        )}
                      </h4>
                      <div className="evidence-meta num-readout">
                        Sep {m.angular_separation_deg}° · Alt {m.alt_deg}° · Az {m.az_deg}°
                        {m.magnitude !== null ? ` · Mag ${m.magnitude}` : ""}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </motion.div>
          ) : (
            <div className="result-box">
              No reading yet. Drag the dial or tap <strong>Identify Object Here</strong> to resolve
              the nearest bright sky target using Skyfield DE421, HYG v4.1, and OpenNGC.
            </div>
          )}
        </div>
      </div>
    </div>
    </section>
  );
}
