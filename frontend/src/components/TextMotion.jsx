import { Fragment, useEffect, useRef, useState } from "react";
import { AnimatePresence, animate, motion, useReducedMotion } from "motion/react";
import clsx from "clsx";

export const EASE = [0.23, 1, 0.32, 1];

const SCRAMBLE_GLYPHS = "·:+*#0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const BRAND_SCRAMBLE_GLYPHS = "·:+*#0123456789AQRSU";
const PRESERVE_CHAR_RE = /[\s().,:;!?·°\-–—/]/;
const SCRAMBLE_TICK_MS = 32;

function randomGlyph(pool) {
  return pool[Math.floor(Math.random() * pool.length)];
}

/**
 * Word-by-word masked slide-up reveal for the welcome headline.
 * Parent heading should carry aria-label={text} so screen readers announce one sentence.
 */
export function SplitWordReveal({ text }) {
  const reduce = useReducedMotion();
  const words = text.split(" ");

  if (reduce) {
    return (
      <motion.span
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ duration: 0.16, ease: EASE }}
      >
        {text}
      </motion.span>
    );
  }

  return words.map((word, i) => (
    <Fragment key={`${word}-${i}`}>
      <span className="split-word-mask" aria-hidden="true">
        <motion.span
          className="split-word"
          initial={{ y: "105%", opacity: 0 }}
          animate={{ y: "0%", opacity: 1 }}
          transition={{ duration: 0.42, delay: i * 0.038, ease: EASE }}
        >
          {word}
        </motion.span>
      </span>
      {i < words.length - 1 ? " " : null}
    </Fragment>
  ));
}

/**
 * Vertical slide crossfade when an inline label changes state (status text, chat title, button label).
 */
export function TextSwap({ text, distance = 5, duration = 0.18, className }) {
  const reduce = useReducedMotion();
  const dy = reduce ? 0 : distance;

  return (
    <AnimatePresence mode="wait" initial={false}>
      <motion.span
        key={text}
        className={clsx("text-swap", className)}
        initial={{ opacity: 0, y: dy }}
        animate={{ opacity: 1, y: 0 }}
        exit={{ opacity: 0, y: -dy }}
        transition={{ duration: reduce ? 0.1 : duration, ease: EASE }}
      >
        {text}
      </motion.span>
    </AnimatePresence>
  );
}

/**
 * Left-to-right telemetry scramble decode using Motion's animate() clock.
 * trigger="mount" decodes once on mount; trigger="hover" decodes on pointer enter (fine hover pointers only).
 */
export function ScrambleText({ text, duration = 0.38, trigger = "mount", className }) {
  const safeText = String(text ?? "");
  const reduce = useReducedMotion();
  const [display, setDisplay] = useState(safeText);
  const elRef = useRef(null);
  const controlsRef = useRef(null);
  const lastTickRef = useRef(0);
  const activeRef = useRef(false);

  function stop() {
    if (controlsRef.current) {
      controlsRef.current.stop();
      controlsRef.current = null;
    }
    activeRef.current = false;
    if (elRef.current) elRef.current.style.width = "";
  }

  function run() {
    stop();
    if (reduce || !safeText) {
      setDisplay(safeText);
      return;
    }

    if (trigger === "hover" && elRef.current) {
      const width = elRef.current.getBoundingClientRect().width;
      if (width > 0) elRef.current.style.width = `${Math.ceil(width)}px`;
    }

    const pool = trigger === "hover" ? BRAND_SCRAMBLE_GLYPHS : SCRAMBLE_GLYPHS;
    activeRef.current = true;
    lastTickRef.current = 0;

    controlsRef.current = animate(0, 1, {
      duration,
      ease: EASE,
      onUpdate: (progress) => {
        const now = performance.now();
        if (progress < 1 && now - lastTickRef.current < SCRAMBLE_TICK_MS) return;
        lastTickRef.current = now;

        const resolved = Math.floor(progress * safeText.length);
        let next = "";
        for (let i = 0; i < safeText.length; i++) {
          const ch = safeText[i];
          next += i < resolved || PRESERVE_CHAR_RE.test(ch) ? ch : randomGlyph(pool);
        }
        setDisplay(next);
      },
      onComplete: () => {
        setDisplay(safeText);
        controlsRef.current = null;
        activeRef.current = false;
        if (elRef.current) elRef.current.style.width = "";
      },
    });
  }

  useEffect(() => {
    if (trigger === "mount") {
      run();
    } else {
      setDisplay(safeText);
    }
    return stop;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [safeText, duration, trigger, reduce]);

  function handlePointerEnter() {
    if (trigger !== "hover" || activeRef.current || reduce) return;
    if (typeof window === "undefined" || !window.matchMedia("(hover: hover) and (pointer: fine)").matches) {
      return;
    }
    run();
  }

  return (
    <span
      ref={elRef}
      className={clsx("scramble-text", trigger === "hover" && "fixed", className)}
      aria-label={safeText}
      onPointerEnter={trigger === "hover" ? handlePointerEnter : undefined}
    >
      <span aria-hidden="true">{display}</span>
    </span>
  );
}
