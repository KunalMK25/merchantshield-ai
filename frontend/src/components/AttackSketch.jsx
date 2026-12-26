import { attackName } from "../utils/names";

// Small track drawings of what each attack does to a payment. White is the payment, red is the attacker.
const S = {
  copied_payment: ["The same payment is sent twice", <><path className="ok" d="M14 34H146" /><path className="bad" d="M14 34h26l12 14h50l12-14h32" /></>],
  fake_request: ["A stranger asks for money", <><path className="bad dash" d="M146 58H70L46 34H14" /><circle className="node" cx="146" cy="58" r="7" /></>],
  changed_midway: ["The payment is changed on the way", <><path className="ok" d="M14 34h50" /><path className="bad" d="M64 34l24 24h52" /><circle className="node" cx="146" cy="58" r="7" /></>],
  unsafe_redirect: ["A look-alike page takes over", <><path className="ok" d="M14 34h34" /><path className="bad" d="M48 34l18-20h28l20 20h32" /><rect className="node" x="68" y="5" width="24" height="18" /></>],
  device_switch: ["Another device finishes it", <><path className="bad" d="M30 60V34H146" /><rect className="node" x="23" y="52" width="14" height="22" /></>],
};

export default function AttackSketches() {
  return (
    <ul className="sketches">
      {Object.entries(S).map(([id, [text, art]]) => (
        <li key={id}>
          <svg viewBox="0 0 160 78" aria-hidden="true"><path className="rail" d="M14 34H146" />{art}<circle className="person" cx="14" cy="34" r="7" /><rect className="shop" x="140" y="27" width="13" height="14" /></svg>
          <strong>{attackName(id)}</strong><span>{text}</span>
        </li>
      ))}
    </ul>
  );
}
