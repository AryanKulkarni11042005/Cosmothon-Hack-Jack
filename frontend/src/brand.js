// Brand assets in one place. To use a new logo, put the file in frontend/public/ and change `logo`
// (also update the <link rel="icon"> in index.html). Square images look best; a black or transparent
// background blends into the page.
export const BRAND = {
  name: "Quasar",
  logo: "/quasar-logo.jpg",
  tagline: "Offline astronomy guide",
  model: "Quasar 2B",
};

// What each backend tool is called in the UI. The raw tool name is shown next to it, like Claude's tool chips.
export const TOOL_LABELS = {
  sky_now: { label: "Sky tonight", icon: "moon" },
  scope_calc: { label: "Telescope maths", icon: "telescope" },
  catalog: { label: "Star catalog", icon: "star" },
  identify: { label: "Sky identify", icon: "crosshair" },
};

export function toolLabel(name) {
  return TOOL_LABELS[name] || { label: name, icon: "spark" };
}
