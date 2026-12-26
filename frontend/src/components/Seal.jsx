import { useEffect, useRef } from "react";
import { drawRosette, readInks, startCanvas } from "../utils/engraving";

export default function Seal({ risk = 0.25, theme }) {
  const ref = useRef(null);
  useEffect(() => {
    let inks = readInks(ref.current);
    const c = startCanvas(ref.current, (ctx, w, h, time) => drawRosette(ctx, { x: w / 2, y: h / 2, radius: w * 0.48, risk, time, inks, rings: 22 }));
    const id = requestAnimationFrame(() => { inks = readInks(ref.current); c.repaint(); });
    return () => { cancelAnimationFrame(id); c.stop(); };
  }, [risk, theme]);
  return <canvas ref={ref} className="hero-seal" aria-hidden="true" />;
}
