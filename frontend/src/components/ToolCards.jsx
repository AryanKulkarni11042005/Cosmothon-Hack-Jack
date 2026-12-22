import clsx from "clsx";
import { toolLabel } from "../brand";
import PixelIcon from "./PixelIcon";

function fmtPhase(phase) {
  if (!phase) return "";
  return String(phase).replace(/_/g, " ");
}

function SkyCard({ result }) {
  const moon = result.moon;
  const sun = result.sun;
  const planets = (result.planets || []).filter((p) => p.visible);
  const stars = result.bright_stars || [];
  return (
    <div className="tc-body">
      <div className="tc-stats">
        {moon && (
          <div className="tc-stat">
            <span className="tc-k">Moon</span>
            <span className="tc-v">
              {moon.phase_name} ({moon.illumination_pct}%)
            </span>
          </div>
        )}
        {sun && (
          <div className="tc-stat">
            <span className="tc-k">Sky</span>
            <span className="tc-v tc-cap">{fmtPhase(sun.twilight_phase)}</span>
          </div>
        )}
        <div className="tc-stat">
          <span className="tc-k">Visible planets</span>
          <span className="tc-v num-readout">{planets.length}</span>
        </div>
        {stars.length > 0 && (
          <div className="tc-stat">
            <span className="tc-k">Bright stars</span>
            <span className="tc-v num-readout">{stars.length}</span>
          </div>
        )}
      </div>
      {planets.length > 0 ? (
        <div className="tc-pills">
          {planets.map((p) => (
            <span key={p.name} className="tc-pill">
              <strong>{p.name}</strong>
              <span className="num-readout">
                {Math.round(p.alt_deg)}° {p.direction}
              </span>
            </span>
          ))}
        </div>
      ) : (
        <p className="tc-note">No major planets above the horizon at this time.</p>
      )}
    </div>
  );
}

function ScopeCard({ result }) {
  const items = [
    result.magnification != null && ["Magnification", `${result.magnification}x`],
    result.focal_ratio != null && ["Focal ratio", `f/${result.focal_ratio}`],
    result.exit_pupil_mm != null && ["Exit pupil", `${result.exit_pupil_mm} mm`],
    result.true_fov_deg != null && ["True FOV", `${result.true_fov_deg}°`],
    result.max_useful_magnification != null && ["Max useful", `${result.max_useful_magnification}x`],
    result.dawes_limit_arcsec != null && ["Dawes limit", `${result.dawes_limit_arcsec}"`],
    result.limiting_magnitude != null && ["Limiting mag", result.limiting_magnitude],
    result.rule_500_max_exposure_s != null && ["500-rule", `${result.rule_500_max_exposure_s}s`],
  ].filter(Boolean);

  return (
    <div className="tc-stats">
      {items.map(([k, v]) => (
        <div key={k} className="tc-stat">
          <span className="tc-k">{k}</span>
          <span className="tc-v num-readout">{v}</span>
        </div>
      ))}
    </div>
  );
}

function CatalogCard({ result }) {
  if (!result.found) {
    return <p className="tc-note">{result.notes || "No matching catalog entry found."}</p>;
  }
  const items = [
    ["Object", result.canonical_name],
    result.object_type && ["Type", result.object_type],
    result.constellation && ["Constellation", result.constellation],
    result.magnitude != null && ["Magnitude", `${result.magnitude}${result.mag_band ? ` (${result.mag_band})` : ""}`],
    result.ra_hms && ["RA", result.ra_hms],
    result.dec_dms && ["Dec", result.dec_dms],
    result.distance_pc != null && ["Distance", `${result.distance_pc} pc`],
  ].filter(Boolean);

  return (
    <div className="tc-body">
      <div className="tc-stats">
        {items.map(([k, v]) => (
          <div key={k} className="tc-stat">
            <span className="tc-k">{k}</span>
            <span className={clsx("tc-v", (k === "RA" || k === "Dec" || k === "Magnitude" || k === "Distance") && "num-readout")}>
              {v}
            </span>
          </div>
        ))}
      </div>
      {result.notes && <p className="tc-note">{result.notes}</p>}
    </div>
  );
}

function IdentifyCard({ result }) {
  const best = result.best_match;
  if (!best) return <p className="tc-note">No bright target matched within the search radius.</p>;
  return (
    <div className="tc-stats">
      <div className="tc-stat">
        <span className="tc-k">Best match</span>
        <span className="tc-v">{best.name}</span>
      </div>
      <div className="tc-stat">
        <span className="tc-k">Type</span>
        <span className="tc-v tc-cap">{String(best.kind || "").replace(/_/g, " ")}</span>
      </div>
      <div className="tc-stat">
        <span className="tc-k">Separation</span>
        <span className="tc-v num-readout">{best.angular_separation_deg}°</span>
      </div>
      <div className="tc-stat">
        <span className="tc-k">Alt / Az</span>
        <span className="tc-v num-readout">
          {best.alt_deg}° / {best.az_deg}°
        </span>
      </div>
    </div>
  );
}

export function ToolCard({ tool, result, compact = false }) {
  if (!result || typeof result !== "object") return null;
  const { label, icon } = toolLabel(tool);
  const hasError = Boolean(result.error);

  return (
    <div className={clsx("tool-card", compact && "compact")}>
      <div className="tc-head">
        <span className="tc-title">
          <PixelIcon name={icon} size={12} />
          {label}
        </span>
        <code className="step-code">{tool}</code>
      </div>
      {hasError ? (
        <p className="tc-note tc-err">{result.error}</p>
      ) : tool === "sky_now" ? (
        <SkyCard result={result} />
      ) : tool === "scope_calc" ? (
        <ScopeCard result={result} />
      ) : tool === "catalog" ? (
        <CatalogCard result={result} />
      ) : tool === "identify" ? (
        <IdentifyCard result={result} />
      ) : (
        <pre className="tc-raw">{JSON.stringify(result, null, 2)}</pre>
      )}
    </div>
  );
}

export default function ToolCards({ toolCalls }) {
  const valid = (toolCalls || []).filter((t) => t?.tool && t?.result && typeof t.result === "object");
  if (!valid.length) return null;
  return (
    <div className="tool-cards">
      {valid.map((t, i) => (
        <ToolCard key={`${t.tool}-${i}`} tool={t.tool} result={t.result} compact />
      ))}
    </div>
  );
}
