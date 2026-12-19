import { defineConfig } from "tsdown";

export default defineConfig({
  entry: ["src/index.ts"],
  outDir: "dist",
  format: ["esm"],
  target: "node24.11",
  dts: false,
  clean: true,
  sourcemap: true,
});
