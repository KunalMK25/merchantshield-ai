const MODELS = { lightgbm: "LightGBM", xgboost: "XGBoost", catboost: "CatBoost", random_forest: "Random forest", logistic_regression: "Logistic regression" };
export const modelName = (id) => MODELS[id] || id || "None yet";

const ATTACKS = { copied_payment: "Copied payment", fake_request: "Fake request", changed_midway: "Man in the middle", unsafe_redirect: "Popup or redirect",
  device_switch: "Session takeover", takeover_burst: "Account takeover" };
export const attackName = (id) => ATTACKS[id] || id.replace(/_/g, " ");

export const day = (iso) => new Date(`${iso}T00:00:00`).toLocaleDateString("en-IN", { weekday: "short", day: "numeric", month: "short" });
export const count = (n) => (typeof n === "number" ? n.toLocaleString("en-IN") : "–");
export const percent = (v) => (typeof v === "number" ? `${(v * 100).toFixed(1)}%` : "–");

// Pages grouped under "Records"
export const RECORDS = [["monitor", "Model and decisions"], ["registry", "Contest history"], ["retrain", "Daily runs"]];
