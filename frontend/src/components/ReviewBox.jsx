import { useState } from "react";
import { api, ApiError } from "../api/client";
import { DECISIONS, analystName, when } from "../utils/analyst";
import { actionLabel } from "../utils/verdict";

// The final say on a yellow or red payment. The system's own decision is only a recommendation.
export default function ReviewBox({ payment, review, onDecided }) {
  const [name, setName] = useState(analystName.get);
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const ready = name.trim().length >= 2;

  const decide = async (decision) => {
    setBusy(true); setError(null);
    try {
      await api.reviewPayment(payment.id, { decision, decided_by: name.trim(), note: note.trim() });
      setNote("");
      await onDecided();
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "The decision could not be saved.");
    } finally { setBusy(false); }
  };

  return (
    <section className="review-box" aria-label="Human review">
      <div className="review-now" role="status">
        <strong>Human review</strong>
        {review
          ? <span className={`tone-${DECISIONS[review.decision][2]}`}><b>{DECISIONS[review.decision][1]}</b> by {review.decided_by}, {when(review.decided_at)}{review.note && `: ${review.note}`}</span>
          : <span>The system says: {actionLabel(payment).toLowerCase()}. The final decision is yours.</span>}
      </div>
      <div className="review-form">
        <label><span>Your name</span><input className="field-input" value={name} maxLength={80} autoComplete="name" onChange={(e) => { setName(e.target.value); analystName.set(e.target.value); }} /></label>
        <label><span>Note (optional)</span><input className="field-input" value={note} maxLength={500} placeholder="What did you check?" onChange={(e) => setNote(e.target.value)} /></label>
        <div className="review-keys" role="group" aria-label="Decision">
          {Object.entries(DECISIONS).map(([id, [label, , tone]]) => (
            <button key={id} type="button" className={`tone-${tone}`} disabled={!ready || busy || review?.decision === id} onClick={() => decide(id)}>{label}</button>
          ))}
        </div>
      </div>
      {!ready && <p>Enter your name to decide. It is kept with the decision.</p>}
      {error && <p className="tone-bad" role="alert">{error}</p>}
    </section>
  );
}
