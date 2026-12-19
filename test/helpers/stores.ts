import { onTestFinished } from "vitest";
import { setVectorStore, setVectorIndex } from "../../src/functions/search.js";
import { SqliteState } from "../../src/runtime/state.js";
import { SqliteVectorStore } from "../../src/runtime/vectors.js";
import { StateKV } from "../../src/state/kv.js";
import { VectorIndex } from "../../src/state/vector-index.js";

// A real store wired the way the daemon wires it: a StateKV over it, a vector
// store, and a VectorIndex backed by that store, all registered as the search
// module's stores. Embedding completions are revalidated against the memory
// rows of this store, so a test that saves through mem::remember reads and
// writes memories through `kv`. `close()` unregisters them and closes the store.
export function vectorStores(path = ":memory:") {
  const state = new SqliteState(path);
  const store = new SqliteVectorStore(state);
  const index = new VectorIndex();
  index.attachStore(store);
  setVectorStore(store);
  setVectorIndex(index);
  return {
    state,
    store,
    index,
    kv: new StateKV(state),
    close() {
      setVectorStore(null);
      setVectorIndex(null);
      state.close();
    },
  };
}

export function testKV(): StateKV {
  const stores = vectorStores();
  onTestFinished(stores.close);
  return stores.kv;
}
