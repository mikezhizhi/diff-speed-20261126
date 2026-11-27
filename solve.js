// Fast drop-in replacement for makefun-diff 1.0.0's diffPatch.
//
// run(input) returns exactly makefun-diff 1.0.0's answer for { old, new }:
// the same patch string, produced by the same rule (longest common prefix,
// then longest common suffix of what is left, then Myers's greedy search
// with make.fun's deletion-wins tie-break and no pruning of edge diagonals,
// then the same hunk layout with 3 lines of context). It is faster because
// the search runs on integer line ids held in typed arrays and keeps, per
// edit count d and diagonal k, only the furthest reach (one flat Int32Array
// for all d), instead of allocating a linked path object per diagonal per
// edit count and comparing line strings in every snake step. The stored
// reaches are then walked back to the same edit script the reference's
// paths carry.
//
// Lines: a text is cut after every "\n" (the only separator; a "\r" is part
// of its line), and a last line with no "\n" is a line too. Two lines are
// equal only when they are the same code units, newline or its absence
// included, so each distinct line string maps to one integer id shared by
// both texts. Nothing is kept from one run() call to the next.

const FORMAT = 'makefun-diff/1';
const CONTEXT = 3;

const KEEP = 0;
const DELETE = 1;
const INSERT = 2;

/** A line as the patch writes it: its op, the line, a newline, and "%" on a line of its own when it had none. */
function written(op, line) {
  return line.endsWith('\n') ? `${op}${line}` : `${op}${line}\n%\n`;
}

/**
 * Splits text after every "\n" (the last line without one is a line too),
 * appending each line's string to `lines` and its integer id to `ids`.
 * The empty text has no lines; "\n" has one, an empty line.
 */
function tokenize(text, ids, lines, idOf) {
  let start = 0;
  const n = text.length;
  while (start < n) {
    const nl = text.indexOf('\n', start);
    const end = nl === -1 ? n : nl + 1;
    const line = text.slice(start, end);
    lines.push(line);
    let id = idOf.get(line);
    if (id === undefined) {
      id = idOf.size;
      idOf.set(line, id);
    }
    ids.push(id);
    start = end;
  }
}

/**
 * The runs of the edit script of a into b: [{ kind, count }], in order.
 * a and b are Int32Array views of line ids, n and m their lengths. This is
 * the reference's Myers search, step for step: for d = 0, 1, 2, ... edits
 * and each diagonal k = x - y from -d to d in steps of 2, the furthest point
 * a path of d edits reaches on k is either one old line past the furthest
 * (d-1)-point on diagonal k - 1 (a deletion) or one new line past the
 * furthest (d-1)-point on diagonal k + 1 (an insertion), whichever lies
 * further into the old text, and the deletion when both reach the same
 * point; a move past the end of either text is no candidate; from that
 * point the path follows every run of lines equal in both as far as it
 * goes. The first path to reach both ends is the script, and the stored
 * furthest reaches are walked back to it.
 *
 * The reaches live in one flat Int32Array: row d starts at offset d * d
 * (the rows before it hold d * d entries), cell k at d * d + (k + d) holds
 * x + 2 (x the last old line consumed, -1 for none), or 0 when no path of
 * d edits reaches that diagonal.
 */
function myersRuns(a, b, n, m) {
  let cap = 512;
  let V = new Int32Array(cap * cap);
  let x = -1;
  let y = -1;
  while (x + 1 < n && y + 1 < m && a[x + 1] === b[y + 1]) {
    x++;
    y++;
  }
  V[0] = x + 2;
  let D = 0;
  let kEnd = 0;
  if (x + 1 < n || y + 1 < m) {
    outer: for (let d = 1; d <= n + m; d++) {
      if ((d + 1) * (d + 1) > V.length) {
        let nc = cap;
        while (nc * nc < (d + 1) * (d + 1)) nc *= 2;
        const NV = new Int32Array(nc * nc);
        NV.set(V.subarray(0, cap * cap));
        V = NV;
        cap = nc;
      }
      const base = d * d;
      const pbase = (d - 1) * (d - 1);
      const last = 2 * d;
      // k = -d: only the insertion candidate, from the (d-1)-point on k + 1.
      // xi is that point's x; it is usable when it is a real point (xi >= -1)
      // and the insertion stays inside the new text (xi + d < m).
      {
        let xi = V[pbase] - 2;
        if (xi < -1 || xi + d >= m) xi = -2;
        if (xi !== -2) {
          let xx = xi;
          let yy = xx + d;
          while (xx + 1 < n && yy + 1 < m && a[xx + 1] === b[yy + 1]) {
            xx++;
            yy++;
          }
          V[base] = xx + 2;
          if (xx + 1 >= n && yy + 1 >= m) {
            D = d;
            kEnd = -d;
            break outer;
          }
        }
      }
      // Interior diagonals: both candidates. The insertion candidate of one
      // cell is the deletion candidate of the next, so it is carried over
      // (rm) and only one value is read per cell; k steps by 2 with it.
      // xd is the deletion's x, usable when 0 <= xd < n; xi the insertion's
      // x, usable when xi >= -1 and xi - k < m; either is -2 when unusable.
      let rm = V[pbase];
      let rp = pbase;
      let wp = base + 2;
      for (let k = -d + 2; k <= d - 2; k += 2) {
        const ad = V[rp + 2];
        let xd = rm - 1;
        if (xd < 0 || xd >= n) xd = -2;
        let xi = ad - 2;
        if (xi < -1 || xi - k >= m) xi = -2;
        if (xd !== -2 || xi !== -2) {
          // Further into the old text wins; the deletion wins a tie.
          let xx = xd >= xi ? xd : xi;
          let yy = xx - k;
          while (xx + 1 < n && yy + 1 < m && a[xx + 1] === b[yy + 1]) {
            xx++;
            yy++;
          }
          V[wp] = xx + 2;
          if (xx + 1 >= n && yy + 1 >= m) {
            D = d;
            kEnd = k;
            break outer;
          }
        }
        rm = ad;
        rp += 2;
        wp += 2;
      }
      // k = d: only the deletion candidate, from the (d-1)-point on k - 1,
      // which the interior loop carried over in rm.
      {
        let xd = rm - 1;
        if (xd < 0 || xd >= n) xd = -2;
        if (xd !== -2) {
          let xx = xd;
          let yy = xx - d;
          while (xx + 1 < n && yy + 1 < m && a[xx + 1] === b[yy + 1]) {
            xx++;
            yy++;
          }
          V[base + last] = xx + 2;
          if (xx + 1 >= n && yy + 1 >= m) {
            D = d;
            kEnd = d;
            break outer;
          }
        }
      }
    }
  }

  // Walk the stored reaches back from (D, kEnd): at each d the step is the
  // same candidate the forward pass chose, then the snake it followed.
  // Segments are collected in reverse: the snake, then the edit, per d.
  const rev = [];
  let k = kEnd;
  x = V[D * D + (k + D)] - 2;
  for (let d = D; d >= 1; d--) {
    const pbase = (d - 1) * (d - 1);
    let xDel = -2;
    let xIns = -2;
    let rm = 0;
    let ad = 0;
    if (k >= -d + 2) {
      rm = V[pbase + k + d - 2];
      if (rm !== 0 && rm <= n) xDel = rm - 1;
    }
    if (k <= d - 2) {
      ad = V[pbase + k + d];
      if (ad !== 0 && ad - 2 - k < m) xIns = ad - 2;
    }
    const isDel = xDel >= xIns;
    const xStep = isDel ? xDel : xIns;
    const snake = x - xStep;
    if (snake > 0) rev.push(KEEP, snake);
    rev.push(isDel ? DELETE : INSERT, 1);
    if (isDel) {
      k = k - 1;
      x = rm - 2;
    } else {
      k = k + 1;
      x = ad - 2;
    }
  }
  const snake0 = x + 1;
  if (snake0 > 0) rev.push(KEEP, snake0);

  // Reverse into forward order, merging runs of the same kind.
  const runs = [];
  for (let i = rev.length - 2; i >= 0; i -= 2) {
    const kind = rev[i];
    const count = rev[i + 1];
    const last = runs[runs.length - 1];
    if (last !== undefined && last.kind === kind) last.count += count;
    else runs.push({ kind, count });
  }
  return runs;
}

/** makefun-diff 1.0.0's answer for one case's input. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const idOf = new Map();
  const aLines = [];
  const aIds = [];
  tokenize(input.old, aIds, aLines, idOf);
  const bLines = [];
  const bIds = [];
  tokenize(input.new, bIds, bLines, idOf);
  const a = Int32Array.from(aIds);
  const b = Int32Array.from(bIds);
  const n = a.length;
  const m = b.length;

  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  while (prefix < n && prefix < m && a[prefix] === b[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && a[n - 1 - suffix] === b[m - 1 - suffix]) suffix++;
  const runs = [];
  if (prefix > 0) runs.push({ kind: KEEP, count: prefix });
  runs.push(
    ...myersRuns(
      a.subarray(prefix, n - suffix),
      b.subarray(prefix, m - suffix),
      n - prefix - suffix,
      m - prefix - suffix,
    ),
  );
  if (suffix > 0) runs.push({ kind: KEEP, count: suffix });

  // The change runs: each a stretch of deletions and insertions between two kept lines, at old line o and new line p.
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
  const out = [`${FORMAT} old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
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
      for (; at < c.o; at++) out.push(written('=', aLines[at]));
      for (let i = 0; i < c.dels; i++) out.push(written('-', aLines[c.o + i]));
      for (let i = 0; i < c.ins; i++) out.push(written('+', bLines[c.p + i]));
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) out.push(written('=', aLines[at]));
  }
  return out.join('');
}
