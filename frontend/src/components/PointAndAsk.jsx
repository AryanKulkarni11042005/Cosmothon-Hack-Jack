import { useEffect, useState } from "react";
import { Compass, Crosshair, MapPin, Moon } from "lucide-react";
import { callIdentify, callTool } from "../api";

export default function PointAndAsk({ location, onUpdateLocation }) {
  const [rawAz, setRawAz] = useState(145);
  const [altDeg, setAltDeg] = useState(35);
  const [azOffset, setAzOffset] = useState(0);
  const [sensorsOn, setSensorsOn] = useState(false);
  const [sensorStatus, setSensorStatus] = useState("Manual aim mode (enable sensors on mobile)");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [calNote, setCalNote] = useState("");

  const calibratedAz = ((rawAz + azOffset) % 360 + 360) % 360;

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
        // Holding phone vertically facing the sky: beta ~ 90 -> horizon (0 deg), beta ~ 0/180 -> tilt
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

  async function enableSensors() {
    try {
      if (
        typeof DeviceOrientationEvent !== "undefined" &&
        typeof DeviceOrientationEvent.requestPermission === "function"
      ) {
        const perm = await DeviceOrientationEvent.requestPermission();
        if (perm !== "granted") {
          setSensorStatus("Compass permission denied.");
          return;
        }
      }
      setSensorsOn(true);
      setSensorStatus("Live device compass & tilt active.");
    } catch (err) {
      setSensorStatus(`Sensors unavailable: ${err.message}`);
    }
  }

  function requestGPS() {
    if (!navigator.geolocation) return;
    navigator.geolocation.getCurrentPosition((pos) => {
      onUpdateLocation({
        lat: Number(pos.coords.latitude.toFixed(4)),
        lon: Number(pos.coords.longitude.toFixed(4)),
      });
    });
  }

  async function calibrateOnMoon() {
    setCalNote("Computing Moon position...");
    try {
      const sky = await callTool("sky_now", { lat: location.lat, lon: location.lon });
      const moon = sky.moon;
      const diff = ((moon.az_deg - rawAz + 540) % 360) - 180;
      setAzOffset(Math.round(diff * 10) / 10);
      setCalNote(
        `Calibrated to Moon (${moon.phase_name}) at az ${moon.az_deg}°, alt ${moon.alt_deg}°. Offset: ${diff.toFixed(1)}°.`,
      );
    } catch (err) {
      setCalNote(`Calibration error: ${err.message}`);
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
      setResult(res);
    } catch (err) {
      setResult({ explanation: `Identification failed: ${err.message}` });
    } finally {
      setLoading(false);
    }
  }

  // Project alt/az onto 260px sky dome reticle (zenith at center, horizon at rim)
  const rPct = (1 - altDeg / 90) * 44;
  const rad = ((calibratedAz - 90) * Math.PI) / 180;
  const markerLeft = 50 + rPct * Math.cos(rad);
  const markerTop = 50 + rPct * Math.sin(rad);

  return (
    <div className="panel-page">
      <div className="point-grid">
        <div className="reticle-card">
          <h2 style={{ marginTop: 0, fontFamily: "var(--font-display)" }}>Point & Ask Sky Reticle</h2>
          <div className="reticle-dial">
            <span className="reticle-cardinal n">N</span>
            <span className="reticle-cardinal e">E</span>
            <span className="reticle-cardinal s">S</span>
            <span className="reticle-cardinal w">W</span>
            <div className="reticle-ring" />
            <div className="reticle-crosshair-h" />
            <div className="reticle-crosshair-v" />
            <div
              className="reticle-marker"
              style={{ left: `${markerLeft}%`, top: `${markerTop}%` }}
            />
          </div>

          <div className="field-row">
            <div className="field-group">
              <span>Azimuth (0–360°)</span>
              <input
                type="number"
                min={0}
                max={360}
                value={rawAz}
                onChange={(e) => setRawAz(Number(e.target.value))}
              />
            </div>
            <div className="field-group">
              <span>Altitude (0–90°)</span>
              <input
                type="number"
                min={0}
                max={90}
                value={altDeg}
                onChange={(e) => setAltDeg(Number(e.target.value))}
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
            <button className="btn-ghost" onClick={enableSensors}>
              <Compass size={15} /> {sensorsOn ? "Sensors Active" : "Use Phone Sensors"}
            </button>
            <button className="btn-ghost" onClick={calibrateOnMoon}>
              <Moon size={15} /> Point at Moon & Calibrate
            </button>
            <button className="btn-ghost" onClick={requestGPS}>
              <MapPin size={15} /> Update GPS
            </button>
          </div>

          <p className="evidence-snippet" style={{ marginTop: 10 }}>
            {calNote || sensorStatus}
          </p>

          <button
            className="btn-primary"
            style={{ width: "100%", marginTop: 12 }}
            disabled={loading}
            onClick={identifyTarget}
          >
            <Crosshair size={16} />
            {loading ? "Identifying..." : "Identify Object Here"}
          </button>
        </div>

        <div className="surface-card">
          <h2 style={{ marginTop: 0, fontFamily: "var(--font-display)" }}>Sky Match & Guide</h2>
          <p className="evidence-snippet">
            Observer: <span className="num-readout">{location.lat}, {location.lon}</span>. Point
            your phone toward any bright star, planet, Moon, or Messier object—or adjust the sliders
            for a desktop preview—then tap Identify.
          </p>

          {result ? (
            <>
              <div className="result-box" style={{ fontSize: "0.95rem", marginBottom: 14 }}>
                {result.explanation}
              </div>

              {result.identification?.matches?.length > 0 && (
                <div>
                  <h3 className="drawer-heading">Nearby Objects (within 20°)</h3>
                  {result.identification.matches.map((m, i) => (
                    <div key={i} className="evidence-card">
                      <h4>
                        {m.name} ({m.kind})
                      </h4>
                      <div className="evidence-meta num-readout">
                        Sep {m.angular_separation_deg}° · Alt {m.alt_deg}° · Az {m.az_deg}°
                        {m.magnitude !== null ? ` · Mag ${m.magnitude}` : ""}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </>
          ) : (
            <div className="result-box">
              No reading yet. Tap <strong>Identify Object Here</strong> to resolve the nearest bright
              sky target using Skyfield DE421, HYG v4.1, and OpenNGC.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
