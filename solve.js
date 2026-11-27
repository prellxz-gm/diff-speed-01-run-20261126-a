// A fast drop-in for makefun-diff 1.0.0: run(input) returns make.fun's own patch of
// { old, new }, two texts, as one JSON string, byte-identical to the reference.
//
// How it works (own implementation of the rule in the kit's RULES.txt):
//  1. Cut each text into lines on "\n" only (a "\r" stays part of its line; a last
//     line with no "\n" is a line too; the empty text has no lines), by scanning
//     for each "\n" and slicing the line out (no per-line concatenation).
//  2. Keep the longest common prefix of lines, then the longest common suffix of
//     what is left, comparing raw lines with ===.
//  3. Intern the middle lines of both texts into integer ids through one shared
//     Map, so equal lines share an id and every later comparison is one int ===.
//     (String compares on fresh rope/slice strings are slow; one hash per line
//     here buys cheap int compares everywhere else.)
//  4. Run Myers's greedy search on the ids with flat typed-array rows, one row per
//     edit distance d, storing every row (no objects, no allocation in the hot
//     loop). Rows are Uint16Array when both middles are under 65535 lines (the
//     usual case: half the memory and less GC), Int32Array otherwise. On diagonal
//     k the furthest point is the deletion (one old line past the (d-1)-point on
//     k-1) or the insertion (one new line past the (d-1)-point on k+1), whichever
//     reaches further into the old text, deletion on ties; no move past either
//     text's end; no edge diagonal pruned; every run of equal lines followed as
//     far as it goes. The first path to reach both ends wins. The two edge
//     diagonals of each d have a single candidate each and are handled apart, so
//     the interior loop carries no edge tests.
//  5. Walk the stored rows backwards from (D, oldLen - newLen), re-deriving each
//     step's deletion/insertion choice with the same validity and tie-break rules,
//     to recover the exact DELETE / INSERT / KEEP run sequence.
//  6. Build the patch from the runs with the reference's hunk rule: header
//     "makefun-diff/1 old=N new=M hunks=H deleted=D inserted=I", hunks
//     "@ os ol ns nl", "=" / "-" / "+" per line, deletions before insertions in
//     each run, up to 3 kept lines before and after each run, runs at most 6 kept
//     lines apart sharing a hunk, a "%" line after a line written with a newline
//     it did not have. Identical texts give the header alone.

const KEEP = 0;
const DELETE = 1;
const INSERT = 2;

const CONTEXT = 3;

/** A text's lines, each with its "\n" (the last one without, when the text ends so). */
function tokenize(text) {
  const lines = [];
  let start = 0;
  for (;;) {
    const idx = text.indexOf('\n', start);
    if (idx === -1) {
      if (start < text.length) lines.push(text.slice(start));
      break;
    }
    lines.push(text.slice(start, idx + 1));
    start = idx + 1;
  }
  return lines;
}

/** One line as the patch writes it: op, the line, a newline, and "%" when it had none. */
function written(op, line) {
  return line.charCodeAt(line.length - 1) === 10 ? op + line : op + line + '\n%\n';
}

/**
 * The edit runs of the middle (interned ids a into b): [{ kind, count }] in order.
 * Myers forward pass over flat typed-array rows, then a backtrack over the rows.
 * Row d holds one entry per diagonal k of depth d, at index i = (k + d) / 2
 * (only the diagonals of the right parity exist), so row d has d + 1 entries.
 */
function myersRuns(a, b) {
  const n = a.length;
  const m = b.length;
  // Rows hold furthest old-lines-consumed x per diagonal; NONE marks a diagonal
  // no path reached. Uint16 when x can never reach the sentinel (both middles
  // under 65535 lines), else Int32.
  const small = n < 65535 && m < 65535;
  const Row = small ? Uint16Array : Int32Array;
  const NONE = small ? 65535 : -1;

  const rows = [];
  let row = new Row(1);
  let x = 0;
  while (x < n && a[x] === b[x]) x++;
  row[0] = x;
  rows.push(row);
  if (x >= n && x >= m) return [];

  let D = -1;
  for (let d = 1; d <= n + m; d++) {
    const prev = rows[d - 1];
    const cur = new Row(d + 1);
    let done = false;
    // Edge diagonal k = -d (i = 0): insertion only, from prev[0].
    {
      const pv = prev[0];
      if (pv !== NONE && pv + d <= m) {
        let xx = pv;
        let y = xx + d;
        while (xx < n && a[xx] === b[y]) {
          xx++;
          y++;
        }
        cur[0] = xx;
        if (xx === n && y === m) {
          D = d;
          done = true;
        }
      } else {
        cur[0] = NONE;
      }
    }
    if (!done) {
      for (let i = 1, k = 2 - d; i < d; i++, k += 2) {
        const pd = prev[i - 1];
        const pi = prev[i];
        const byDel = pd !== NONE && pd < n ? pd + 1 : -2;
        const byIns = pi !== NONE && pi - k <= m ? pi : -2;
        if (byDel === -2 && byIns === -2) {
          cur[i] = NONE;
          continue;
        }
        let xx = byDel >= byIns ? byDel : byIns;
        let y = xx - k;
        while (xx < n && a[xx] === b[y]) {
          xx++;
          y++;
        }
        cur[i] = xx;
        if (xx === n && y === m) {
          D = d;
          done = true;
          break;
        }
      }
    }
    if (!done) {
      // Edge diagonal k = d (i = d): deletion only, from prev[d - 1].
      const pv = prev[d - 1];
      if (pv !== NONE && pv < n) {
        let xx = pv + 1;
        let y = xx - d;
        while (xx < n && a[xx] === b[y]) {
          xx++;
          y++;
        }
        cur[d] = xx;
        if (xx === n && y === m) {
          D = d;
          done = true;
        }
      } else {
        cur[d] = NONE;
      }
    }
    rows.push(cur);
    if (done) break;
  }
  if (D < 0) throw new Error('diff: the search ended without reaching both ends');

  // Backtrack from (D, k = n - m): re-derive each step's choice, recover the runs.
  const rev = [];
  let k = n - m;
  let xCur = rows[D][(k + D) / 2];
  for (let d = D; d >= 1; d--) {
    const prev = rows[d - 1];
    const i = (k + d) / 2;
    let byDel = -2;
    let byIns = -2;
    if (i >= 1) {
      const pv = prev[i - 1];
      if (pv !== NONE && pv + 1 <= n) byDel = pv + 1;
    }
    if (i <= d - 1) {
      const pv = prev[i];
      if (pv !== NONE && pv - k <= m) byIns = pv;
    }
    const del = byDel >= byIns;
    const xPre = del ? byDel : byIns;
    const keep = xCur - xPre;
    if (keep > 0) rev.push({ kind: KEEP, count: keep });
    rev.push({ kind: del ? DELETE : INSERT, count: 1 });
    xCur = del ? xPre - 1 : xPre;
    k = del ? k - 1 : k + 1;
  }
  if (xCur > 0) rev.push({ kind: KEEP, count: xCur });

  rev.reverse();
  const runs = [];
  for (const r of rev) {
    const lastR = runs[runs.length - 1];
    if (lastR !== undefined && lastR.kind === r.kind) lastR.count += r.count;
    else runs.push({ kind: r.kind, count: r.count });
  }
  return runs;
}

/** make.fun's own patch of input.old into input.new. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('diff: the input is { old, new }, two strings');
  }
  const a = tokenize(input.old);
  const b = tokenize(input.new);
  const n = a.length;
  const m = b.length;

  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  while (prefix < n && prefix < m && a[prefix] === b[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && a[n - 1 - suffix] === b[m - 1 - suffix]) suffix++;

  // Intern the middle lines of both texts into shared integer ids.
  const midA = a.slice(prefix, n - suffix);
  const midB = b.slice(prefix, m - suffix);
  const ids = new Map();
  const aIds = new Int32Array(midA.length);
  const bIds = new Int32Array(midB.length);
  let nextId = 0;
  for (let i = 0; i < midA.length; i++) {
    const s = midA[i];
    let id = ids.get(s);
    if (id === undefined) {
      id = nextId++;
      ids.set(s, id);
    }
    aIds[i] = id;
  }
  for (let i = 0; i < midB.length; i++) {
    const s = midB[i];
    let id = ids.get(s);
    if (id === undefined) {
      id = nextId++;
      ids.set(s, id);
    }
    bIds[i] = id;
  }

  const runs = [];
  if (prefix > 0) runs.push({ kind: KEEP, count: prefix });
  runs.push(...myersRuns(aIds, bIds));
  if (suffix > 0) runs.push({ kind: KEEP, count: suffix });

  // The change runs: each a stretch of deletions and insertions between two kept
  // lines, at old line o and new line p.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (const r of runs) {
    if (r.kind === KEEP) {
      o += r.count;
      p += r.count;
      continue;
    }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (r.kind === DELETE) {
      c.dels += r.count;
      o += r.count;
      deleted += r.count;
    } else {
      c.ins += r.count;
      p += r.count;
      inserted += r.count;
    }
  }

  // The hunks: change runs at most 2 * CONTEXT kept lines apart share one.
  const hunks = [];
  for (const c of changes) {
    const h = hunks[hunks.length - 1];
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 2 * CONTEXT) h.push(c);
    else hunks.push([c]);
  }

  const out = [`makefun-diff/1 old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - CONTEXT);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(CONTEXT, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const c of h) {
      for (; at < c.o; at++) out.push(written('=', a[at]));
      for (let i = 0; i < c.dels; i++) out.push(written('-', a[c.o + i]));
      for (let i = 0; i < c.ins; i++) out.push(written('+', b[c.p + i]));
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) out.push(written('=', a[at]));
  }
  return out.join('');
}
