// The reviewer's name and optional token, remembered in this browser.
const stored = (key) => ({
  get: () => { try { return window.localStorage.getItem(key) || ""; } catch { return ""; } },
  set: (value) => { try { window.localStorage.setItem(key, value); } catch { /* private mode: lasts for this page only */ } },
});
export const analystName = stored("ms-analyst");
export const analystToken = stored("ms-analyst-token");

// What a person can decide about a payment: button, result, colour
export const DECISIONS = {
  approve: ["Approve", "Approved", "ok"],
  deny: ["Deny", "Denied", "bad"],
  investigate: ["Investigate further", "Under investigation", "mid"],
};
export const when = (iso) => (iso ? new Date(iso).toLocaleString("en-IN", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }) : "–");
