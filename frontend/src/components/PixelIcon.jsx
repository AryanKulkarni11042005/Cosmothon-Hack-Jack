// 8x8 pixel-art icons drawn as SVG squares (crisp at any size, colour from `currentColor`).
const ICONS = {
  moon: ["..XXX...", ".XX.....", "XX......", "XX......", "XX......", "XX......", ".XX.....", "..XXX..."],
  telescope: ["......XX", ".....XXX", "....XXX.", "...XXX..", "..XXX...", "...X....", "..X.X...", ".X...X.."],
  star: ["...XX...", "...XX...", "XXXXXXXX", ".XXXXXX.", "..XXXX..", ".XX..XX.", "XX....XX", "........"],
  crosshair: ["...XX...", "...XX...", "........", "XX.XX.XX", "XX.XX.XX", "........", "...XX...", "...XX..."],
  book: ["XXXXXXX.", "X.....XX", "X.XXX.XX", "X.....XX", "X.XXX.XX", "X.....XX", "XXXXXXXX", ".XXXXXXX"],
  spark: ["...X....", "...X....", "..XXX...", "XXXXXXX.", "..XXX...", "...X....", "...X....", "........"],
  check: ["........", "......XX", ".....XX.", "X...XX..", "XX.XX...", ".XXX....", "..X.....", "........"],
  warn: ["...XX...", "..XXXX..", "..X..X..", ".XX..XX.", ".XX..XX.", "XXXXXXXX", "XXX..XXX", "XXXXXXXX"],
};

export default function PixelIcon({ name, size = 14, className, title }) {
  const rows = ICONS[name] || ICONS.spark;
  const rects = [];
  rows.forEach((row, y) => {
    for (let x = 0; x < row.length; x++) {
      if (row[x] === "X") rects.push(<rect key={`${x}-${y}`} x={x} y={y} width="1" height="1" />);
    }
  });
  return (
    <svg
      className={className}
      width={size}
      height={size}
      viewBox="0 0 8 8"
      fill="currentColor"
      shapeRendering="crispEdges"
      role={title ? "img" : undefined}
      aria-hidden={title ? undefined : true}
      aria-label={title}
    >
      {rects}
    </svg>
  );
}
