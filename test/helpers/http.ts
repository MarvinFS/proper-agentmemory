import { request } from "node:http";

// A raw request to 127.0.0.1, for what fetch cannot do: set Host, and declare a
// Content-Length longer than the bytes written (`complete: false` leaves the
// body open). It resolves with the response, so a server that answers before
// the body is complete is seen doing so. Several `chunks` without a
// Content-Length go out chunked.
export function send(
  port: number,
  init: { method?: string; path: string; headers?: Record<string, string>; chunks?: string[]; complete?: boolean },
): Promise<{ status: number; text: string }> {
  return new Promise((resolve, reject) => {
    const req = request({ host: "127.0.0.1", port, method: init.method ?? "GET", path: init.path, headers: init.headers }, (res) => {
      const parts: Buffer[] = [];
      res.on("data", (part: Buffer) => parts.push(part));
      res.on("end", () => {
        req.destroy();
        resolve({ status: res.statusCode ?? 0, text: Buffer.concat(parts).toString("utf8") });
      });
    });
    req.on("error", reject);
    for (const chunk of init.chunks ?? []) req.write(chunk);
    if (init.complete !== false) req.end();
  });
}
