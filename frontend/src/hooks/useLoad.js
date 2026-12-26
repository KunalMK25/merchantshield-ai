import { useEffect, useState } from "react";
import { ApiError } from "../api/client";

// Loads once. `load` must be a stable function.
export function useLoad(load) {
  const [state, setState] = useState({ data: null, error: null });
  useEffect(() => {
    let on = true;
    load().then((data) => on && setState({ data, error: null }))
      .catch((e) => on && setState({ data: null, error: e instanceof ApiError ? e.message : "Something went wrong." }));
    return () => { on = false; };
  }, [load]);
  return state;
}
