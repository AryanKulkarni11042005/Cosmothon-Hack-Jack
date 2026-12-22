import { useMemo } from "react";

// Small Markdown renderer for model answers: paragraphs, **bold**, `code`, ``` blocks, lists, tables,
// headings, and [n] citations (clickable). Moved unchanged in behaviour from the old ChatView.

function renderInline(text, keyPrefix, onCiteClick) {
  const tokenRe = /(\*\*[^*]+\*\*|`[^`]+`|\[(\d+)\])/g;
  const parts = [];
  let last = 0;
  let match;
  let idx = 0;

  while ((match = tokenRe.exec(text)) !== null) {
    if (match.index > last) parts.push(text.slice(last, match.index));
    const raw = match[0];
    if (match[2]) {
      const n = Number(match[2]);
      parts.push(
        <button
          key={`${keyPrefix}-cite-${idx++}`}
          type="button"
          className="cite"
          title={`Source ${n}`}
          onClick={(e) => {
            e.stopPropagation();
            onCiteClick?.(n);
          }}
        >
          {n}
        </button>,
      );
    } else if (raw.startsWith("**") && raw.endsWith("**")) {
      parts.push(<strong key={`${keyPrefix}-b-${idx++}`}>{raw.slice(2, -2)}</strong>);
    } else if (raw.startsWith("`") && raw.endsWith("`")) {
      parts.push(
        <code key={`${keyPrefix}-c-${idx++}`} className="inline-code">
          {raw.slice(1, -1)}
        </code>,
      );
    }
    last = tokenRe.lastIndex;
  }
  if (last < text.length) parts.push(text.slice(last));
  return parts;
}

const UL_RE = /^\s*[-*]\s+/;
const OL_RE = /^\s*\d+\.\s+/;

function splitTableRow(line) {
  return line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((c) => c.trim());
}

export default function Markdown({ text, onCiteClick }) {
  const segments = useMemo(() => (text || "").split(/(```[\s\S]*?```)/g), [text]);

  return (
    <div className="md">
      {segments.map((seg, sIdx) => {
        if (!seg) return null;
        if (seg.startsWith("```") && seg.endsWith("```")) {
          const code = seg.replace(/^```[^\n]*\n?/, "").replace(/\n?```$/, "");
          return (
            <pre key={sIdx} className="code-block">
              <code>{code}</code>
            </pre>
          );
        }

        const blocks = seg.trim().split(/\n{2,}/);
        return blocks.map((block, bIdx) => {
          const lines = block.split("\n").filter((l) => l.trim().length > 0);
          if (!lines.length) return null;
          const key = `${sIdx}-${bIdx}`;

          if (lines.length === 1 && /^#{1,3}\s+/.test(lines[0])) {
            return (
              <h4 key={key} className="md-heading">
                {renderInline(lines[0].replace(/^#{1,3}\s+/, ""), `${key}-h`, onCiteClick)}
              </h4>
            );
          }

          if (lines.length >= 2 && lines[0].includes("|") && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[1])) {
            const headers = splitTableRow(lines[0]);
            const rows = lines.slice(2).map(splitTableRow);
            return (
              <div key={key} className="md-table-wrap">
                <table className="md-table">
                  <thead>
                    <tr>
                      {headers.map((h, hi) => (
                        <th key={hi}>{renderInline(h, `${key}-th-${hi}`, onCiteClick)}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((row, ri) => (
                      <tr key={ri}>
                        {headers.map((_, ci) => (
                          <td key={ci}>{renderInline(row[ci] || "", `${key}-td-${ri}-${ci}`, onCiteClick)}</td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            );
          }

          // A block can mix plain lines and list lines ("Here's what you can see:" then "- Saturn ...").
          // Split it into runs of the same kind so lists render as lists.
          const kindOf = (l) => (UL_RE.test(l) ? "ul" : OL_RE.test(l) ? "ol" : "p");
          const runs = [];
          for (const line of lines) {
            const kind = kindOf(line);
            if (runs.length && runs[runs.length - 1].kind === kind) runs[runs.length - 1].lines.push(line);
            else runs.push({ kind, lines: [line] });
          }

          return runs.map((run, ri) => {
            const rkey = `${key}-${ri}`;
            if (run.kind === "ul" || run.kind === "ol") {
              const Tag = run.kind;
              const re = run.kind === "ul" ? UL_RE : OL_RE;
              return (
                <Tag key={rkey}>
                  {run.lines.map((l, li) => (
                    <li key={li}>{renderInline(l.replace(re, ""), `${rkey}-${li}`, onCiteClick)}</li>
                  ))}
                </Tag>
              );
            }
            return (
              <p key={rkey}>
                {run.lines.map((line, li) => (
                  <span key={li}>
                    {li > 0 && <br />}
                    {renderInline(line, `${rkey}-${li}`, onCiteClick)}
                  </span>
                ))}
              </p>
            );
          });
        });
      })}
    </div>
  );
}
