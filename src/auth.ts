import { timingSafeEqual, createHmac, randomBytes } from "node:crypto";

const hmacKey = randomBytes(32);

export function timingSafeCompare(a: string, b: string): boolean {
  const hmacA = createHmac("sha256", hmacKey).update(a).digest();
  const hmacB = createHmac("sha256", hmacKey).update(b).digest();
  return timingSafeEqual(hmacA, hmacB);
}

// The `authorize` the server runs on every non-open route: the request must carry
// `Authorization: Bearer <secret>`. With no secret every request passes.
export function bearerAuthorizer(secret: string | undefined): (headers: Record<string, string>) => boolean {
  if (!secret) return () => true;
  const expected = `Bearer ${secret}`;
  return (headers) => {
    const auth = headers["authorization"];
    return typeof auth === "string" && timingSafeCompare(auth, expected);
  };
}
