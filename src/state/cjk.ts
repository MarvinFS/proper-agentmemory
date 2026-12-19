const CJK_RE = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]/u;
const CJK_RUN_RE = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]+/gu;

export function hasCjk(text: string): boolean {
  return CJK_RE.test(text);
}

// Each run of CJK characters becomes its overlapping two-character shingles (a
// run of one character stays that character), set apart by spaces; every other
// character is left as it is. Splitting the result on whitespace therefore
// yields the CJK terms in place among the plain words.
export function shingleCjk(text: string): string {
  return text.replace(CJK_RUN_RE, (run) => {
    const chars = Array.from(run);
    const shingles: string[] = [];
    for (let i = 0; i < chars.length - 1; i++) shingles.push(chars[i] + chars[i + 1]);
    return ` ${shingles.length > 0 ? shingles.join(" ") : run} `;
  });
}
