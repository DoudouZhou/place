// runs the calculation outside the page, so that the page stays responsive
import { load, fit, visualization, pca, tsne } from "./place.js";
const get = async f => { const r = await fetch(new URL(f, import.meta.url)); if (!r.ok) throw new Error(f); return r.arrayBuffer(); };
let model;
onmessage = async ({ data: { id, X } }) => {
  const say = (step, value) => postMessage({ id, step, value });
  try {
    model ??= load(await get("place.wasm"), await get("place.bin")); const m = await model;
    const Q = pca(m, X); say("pca", [Q[0], Q[1] ?? new Float64Array(Q[0].length)]);
    const t = performance.now(), r = fit(m, X, v => say("progress", .9 * v)), V = visualization(m, r, v => say("progress", .9 + .1 * v));
    say("place", { ...r, visualization: V, seconds: (performance.now() - t) / 1000 });
    say("tsne", tsne(m, Q)); say("done");
  } catch (e) { say("error", e.message); }
};
