#!/usr/bin/env python3
"""Compare two directories of YOLO detection label files.

Each directory holds one "<image_stem>.txt" per image with lines
"class cx cy w h [conf]" (normalized). Typically REF_DIR comes from Ultralytics
(yolo predict ... save_txt=True save_conf=True) and CPP_DIR from YoloV8Detect
--save-txt. Boxes are matched per image and class (same class and IoU >= --iou
or center distance <= --center); the report lists missing / extra boxes and the
largest coordinate and score drift. A mean center drift close to the max points
to a systematic offset, a mean far below the max to numeric jitter. With
--labels the mAP at --ap-iou is computed for both sides against ground truth
with the Ultralytics 8.4 definition (greedy confidence-ranked IoU matching,
COCO 101-point AP, P/R at the confidence maximizing mean F1), so the numbers
are directly comparable with a `yolo val` run on the same labels. For mAP
parity both sides must use the same low conf (for example 0.001).

IoU and drift are measured in normalized coordinates, so images of any size
work without reading them. A file present on one side only is treated as zero
boxes on the other side (Ultralytics does not write files for empty results),
and those stems are counted in the summary.

Exit code: 0 consistent, 1 differences found, 2 input error.
"""

import argparse
import bisect
import math
import sys
from pathlib import Path

kConfLevels = 1000
kEps = 1e-16


def read_labels(path, with_conf):
    """Return list of (cls, cx, cy, w, h, conf) or None per malformed line."""
    rows = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        parts = raw.split()
        if not parts:
            continue
        need = 6 if with_conf else 5
        if len(parts) != need:
            return None
        try:
            cls = int(float(parts[0]))
            values = [float(v) for v in parts[1:5]]
            conf = float(parts[5]) if with_conf else 1.0
        except ValueError:
            return None
        rows.append((cls, *values, conf))
    return rows


def read_dir(directory, with_conf, warn):
    """Return dict stem -> rows. Directories with GT (no conf) or predictions (conf)."""
    result = {}
    for path in sorted(Path(directory).glob("*.txt")):
        rows = read_labels(path, with_conf)
        if rows is None:
            if warn:
                print(f"warn: malformed or wrong column count, skipped: {path}", file=sys.stderr)
            continue
        result[path.stem] = rows
    return result


def read_any_dir(directory, warn):
    """Accept 5-column (ground truth) or 6-column (prediction) files."""
    result = {}
    for path in sorted(Path(directory).glob("*.txt")):
        rows = read_labels(path, True)
        if rows is None:
            rows = read_labels(path, False)
        if rows is None:
            if warn:
                print(f"warn: malformed file, skipped: {path}", file=sys.stderr)
            continue
        result[path.stem] = rows
    return result


def iou(a, b):
    ax1, ay1, ax2, ay2 = a[1] - a[3] / 2, a[2] - a[4] / 2, a[1] + a[3] / 2, a[2] + a[4] / 2
    bx1, by1, bx2, by2 = b[1] - b[3] / 2, b[2] - b[4] / 2, b[1] + b[3] / 2, b[2] + b[4] / 2
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0
    union = a[3] * a[4] + b[3] * b[4] - inter
    return inter / union


class Drift:
    def __init__(self):
        self.matched = 0
        self.missing = 0
        self.extra = 0
        self.score_over = 0
        self.min_iou = 1.0
        self.max_center = 0.0
        self.center_sum = 0.0
        self.max_score = 0.0
        self.score_sum = 0.0
        self.per_class_missing = {}
        self.per_class_extra = {}
        self.examples = []

    def merge(self, stem, ref_rows, cpp_rows, iou_thr, center_thr, score_thr, max_examples):
        """Same class and (IoU >= iou_thr or center distance <= center_thr) is a match."""
        used = set()
        for r in sorted(ref_rows, key=lambda d: -d[5]):
            best_j, best_rank = -1, (0.0, 0.0)
            for j, c in enumerate(cpp_rows):
                if j in used or c[0] != r[0]:
                    continue
                center = math.hypot(r[1] - c[1], r[2] - c[2])
                if center > center_thr and iou(r, c) < iou_thr:
                    continue
                rank = (iou(r, c), -center)
                if rank > best_rank:
                    best_j, best_rank = j, rank
            if best_j < 0:
                self.missing += 1
                self.per_class_missing[r[0]] = self.per_class_missing.get(r[0], 0) + 1
                if len(self.examples) < max_examples:
                    nearest = max((iou(r, c) for c in cpp_rows if c[0] == r[0]), default=0.0)
                    self.examples.append(f"{stem}: missing cls {r[0]} conf {r[5]:.5f} (nearest IoU {nearest:.3f})")
                continue
            used.add(best_j)
            c = cpp_rows[best_j]
            self.matched += 1
            self.min_iou = min(self.min_iou, best_rank[0])
            center = math.hypot(r[1] - c[1], r[2] - c[2])
            self.max_center = max(self.max_center, center)
            self.center_sum += center
            score = abs(r[5] - c[5])
            self.max_score = max(self.max_score, score)
            self.score_sum += score
            if score > score_thr:
                self.score_over += 1
                if len(self.examples) < max_examples:
                    self.examples.append(f"{stem}: cls {r[0]} score {r[5]:.5f} vs {c[5]:.5f}")
        for j, c in enumerate(cpp_rows):
            if j not in used:
                self.extra += 1
                self.per_class_extra[c[0]] = self.per_class_extra.get(c[0], 0) + 1
                if len(self.examples) < max_examples:
                    self.examples.append(f"{stem}: extra cls {c[0]} conf {c[5]:.5f}")


def compare(ref, cpp, iou_thr, center_thr, score_thr, max_examples):
    """Missing file on one side counts as zero boxes (Ultralytics skips empty results)."""
    drift = Drift()
    ref_total = cpp_total = 0
    only_ref = sorted(set(ref) - set(cpp))
    only_cpp = sorted(set(cpp) - set(ref))
    for stem in sorted(set(ref) & set(cpp)):
        ref_total += len(ref[stem])
        cpp_total += len(cpp[stem])
        drift.merge(stem, ref[stem], cpp[stem], iou_thr, center_thr, score_thr, max_examples)
    for stem in only_ref:
        drift.missing += len(ref[stem])
    for stem in only_cpp:
        drift.extra += len(cpp[stem])
    return drift, ref_total, cpp_total, only_ref, only_cpp


def match_ranked(dets, gts, iou_thr, n_gt):
    """Confidence-ranked greedy matching as Ultralytics _match_iou: every detection takes the
    unmatched ground truth with the highest IoU when it reaches iou_thr. Returns cumulative
    recall and precision per detection. dets: [(stem, conf, box)], gts: stem -> [box]."""
    dets = sorted(dets, key=lambda d: -d[1])
    seen = {stem: set() for stem in gts}
    recall, precision = [], []
    tp_cum = 0
    for rank, (stem, _conf, box) in enumerate(dets, 1):
        best_k, best_iou = -1, 0.0
        for k, gt in enumerate(gts.get(stem, [])):
            if k in seen[stem]:
                continue
            v = iou(box, gt)
            if v > best_iou:
                best_k, best_iou = k, v
        if best_k >= 0 and best_iou >= iou_thr:
            seen[stem].add(best_k)
            tp_cum += 1
        recall.append(tp_cum / n_gt)
        precision.append(tp_cum / rank)
    return recall, precision


def average_precision(recall, precision):
    """COCO 101-point AP as Ultralytics compute_ap: precision of the first detection reaching
    each recall level 0.00 .. 1.00, zero past the highest recall reached."""
    envelope = [1.0] + precision + [0.0, 0.0]
    for i in range(len(envelope) - 2, -1, -1):
        envelope[i] = max(envelope[i], envelope[i + 1])
    total = 0.0
    for k in range(101):
        total += envelope[1 + bisect.bisect_left(recall, k * 0.01)]
    return total / 101


def interp_at(x, xp, fp, left):
    """np.interp for increasing xp: left below xp[0], fp[-1] above xp[-1], linear in between."""
    i = bisect.bisect_left(xp, x)
    if i == len(xp):
        return fp[-1]
    if xp[i] == x:
        return fp[i]
    if i == 0:
        return left
    t = (x - xp[i - 1]) / (xp[i] - xp[i - 1])
    return fp[i - 1] + (fp[i] - fp[i - 1]) * t


def box_smooth(values, fraction):
    """Centered moving average over round(n * fraction * 2) // 2 + 1 samples as Ultralytics smooth()."""
    width = round(len(values) * fraction * 2) // 2 + 1
    half = width // 2
    padded = [values[0]] * half + values + [values[-1]] * half
    total = sum(padded[:width])
    out = [total / width]
    for i in range(len(values) - 1):
        total += padded[i + width] - padded[i]
        out.append(total / width)
    return out


def class_stats(dets, gts, iou_thr, levels):
    """AP and recall/precision over the confidence levels of one class, as ap_per_class does."""
    n_gt = sum(len(rows) for rows in gts.values())
    recall, precision = match_ranked(dets, gts, iou_thr, n_gt)
    ap = average_precision(recall, precision)
    if not dets:
        return ap, [0.0] * len(levels), [0.0] * len(levels)
    neg_conf = [-d[1] for d in dets]
    r_curve = [interp_at(-x, neg_conf, recall, 0.0) for x in levels]
    p_curve = [interp_at(-x, neg_conf, precision, 1.0) for x in levels]
    return ap, r_curve, p_curve


def max_f1_index(r_curves, p_curves):
    """Confidence level index maximizing the smoothed mean F1 over all classes."""
    mean_f1 = [0.0] * len(r_curves[0])
    for r, p in zip(r_curves, p_curves):
        for i, (rv, pv) in enumerate(zip(r, p)):
            mean_f1[i] += 2 * pv * rv / (pv + rv + kEps)
    smoothed = box_smooth(mean_f1, 0.1)
    return max(range(len(smoothed)), key=smoothed.__getitem__)


def map_report(ref, cpp, gt, iou_thr, names):
    """Per-class AP and P/R at the max-F1 confidence, laid out like the Ultralytics val table."""
    classes = sorted({row[0] for rows in gt.values() for row in rows})
    n_gt_total = sum(len(rows) for rows in gt.values())
    print(f"\n==== mAP@{iou_thr} against {n_gt_total} GT boxes in {len(gt)} label files "
          f"(Ultralytics 101-point AP, P/R at max-F1 confidence) ====")
    if not classes:
        print("no GT boxes")
        return 0.0, 0.0
    levels = [k * 0.001 for k in range(kConfLevels)]
    levels[-1] = 1.0
    table = []
    for c in classes:
        gt_c = {stem: [row for row in rows if row[0] == c] for stem, rows in gt.items()}
        gt_c = {stem: rows for stem, rows in gt_c.items() if rows}
        dets_ref = [(stem, row[5], row) for stem, rows in ref.items() for row in rows if row[0] == c]
        dets_cpp = [(stem, row[5], row) for stem, rows in cpp.items() for row in rows if row[0] == c]
        ap_r, rc_r, pc_r = class_stats(dets_ref, gt_c, iou_thr, levels)
        ap_c, rc_c, pc_c = class_stats(dets_cpp, gt_c, iou_thr, levels)
        table.append((c, sum(len(rows) for rows in gt_c.values()), ap_r, rc_r, pc_r, ap_c, rc_c, pc_c))
    i_ref = max_f1_index([t[3] for t in table], [t[4] for t in table])
    i_cpp = max_f1_index([t[6] for t in table], [t[7] for t in table])
    print(f"{'class':>5}  {'name':<20} {'inst':>4}  {'P_ref':>6} {'R_ref':>6} {'AP_ref':>7}  "
          f"{'P_cpp':>6} {'R_cpp':>6} {'AP_cpp':>7}")
    for c, inst, ap_r, rc_r, pc_r, ap_c, rc_c, pc_c in table:
        print(f"{c:>5}  {names.get(c, f'class {c}'):<20} {inst:>4}  {pc_r[i_ref]:6.3f} {rc_r[i_ref]:6.3f} "
              f"{ap_r:7.3f}  {pc_c[i_cpp]:6.3f} {rc_c[i_cpp]:6.3f} {ap_c:7.3f}")
    n = len(table)
    m_ref = sum(t[2] for t in table) / n
    m_cpp = sum(t[5] for t in table) / n
    print(f"{'all':>5}  {'':<20} {n_gt_total:>4}  {sum(t[4][i_ref] for t in table) / n:6.3f} "
          f"{sum(t[3][i_ref] for t in table) / n:6.3f} {m_ref:7.3f}  "
          f"{sum(t[7][i_cpp] for t in table) / n:6.3f} {sum(t[6][i_cpp] for t in table) / n:6.3f} {m_cpp:7.3f}")
    print(f"max-F1 confidence: ref {levels[i_ref]:.3f}, cpp {levels[i_cpp]:.3f}")
    return m_ref, m_cpp


def load_names(yaml_path):
    """Read the names entry of a dataset yaml: inline list, multi-line list or 0: name dict."""
    names = {}
    lines = Path(yaml_path).read_text(encoding="utf-8").splitlines()
    in_names, index = False, 0
    for raw in lines:
        line = raw.split("#", 1)[0].rstrip()
        if not in_names:
            if line.startswith("names:"):
                body = line[len("names:"):].strip()
                in_names = True
                if body.startswith("["):
                    items = body.strip("[]").split(",")
                    if body.endswith("]"):
                        return {i: v.strip().strip("'\"") for i, v in enumerate(items) if v.strip()}
                    index = 0
                    for item in items:
                        if item.strip():
                            names[index] = item.strip().strip("'\"")
                            index += 1
                    continue
            continue
        if line and not line.startswith(" "):
            break
        stripped = line.strip()
        if not stripped or stripped in ("]", "-"):
            continue
        if stripped.startswith("-"):
            names[index] = stripped[1:].strip().strip("'\"")
            index += 1
            continue
        key, sep, value = stripped.partition(":")
        if sep and key.strip().isdigit():
            names[int(key)] = value.strip().strip("'\"")
            index = int(key) + 1
        else:
            names[index] = stripped.strip(",").strip("'\"")
            index += 1
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ref_dir", help="reference label directory (Ultralytics save_txt output)")
    parser.add_argument("cpp_dir", help="label directory written by YoloV8Detect --save-txt")
    parser.add_argument("--iou", type=float, default=0.90, help="IoU threshold to call a box matched, default 0.90")
    parser.add_argument("--center", type=float, default=0.005,
                        help="normalized center distance that also counts as matched (large boxes), default 0.005")
    parser.add_argument("--score", type=float, default=0.03, help="max score drift of a matched box, default 0.03")
    parser.add_argument("--labels", help="ground truth label directory (YOLO format, 5 columns) to compute mAP")
    parser.add_argument("--ap-iou", type=float, default=0.5, help="IoU threshold for mAP, default 0.5")
    parser.add_argument("--names", help="dataset yaml with a names list, used for the mAP table")
    parser.add_argument("--max-report", type=int, default=20, help="max example lines, default 20")
    args = parser.parse_args()

    if not Path(args.ref_dir).is_dir() or not Path(args.cpp_dir).is_dir():
        print("error: ref_dir and cpp_dir must be directories", file=sys.stderr)
        return 2

    ref = read_dir(args.ref_dir, True, True)
    cpp = read_dir(args.cpp_dir, True, True)
    if not ref or not cpp:
        print(f"error: no prediction files (ref {len(ref)}, cpp {len(cpp)})", file=sys.stderr)
        return 2

    drift, ref_total, cpp_total, only_ref, only_cpp = compare(
        ref, cpp, args.iou, args.center, args.score, args.max_report)
    consistent = drift.missing == 0 and drift.extra == 0 and drift.score_over == 0
    print(f"images: ref {len(ref)}, cpp {len(cpp)}, compared {len(set(ref) & set(cpp))}, "
          f"only ref {len(only_ref)} (counted as 0 boxes in cpp), only cpp {len(only_cpp)} (counted as 0 boxes in ref)")
    print(f"boxes : ref {ref_total}, cpp {cpp_total}, matched {drift.matched}, "
          f"missing {drift.missing}, extra {drift.extra}")
    if drift.matched:
        print(f"drift : min IoU {drift.min_iou:.5f}, center max {drift.max_center:.5f} mean {drift.center_sum / drift.matched:.6f} "
              f"(normalized), score max {drift.max_score:.5f} mean {drift.score_sum / drift.matched:.6f}")
    print(f"score over {args.score}: {drift.score_over}")
    if drift.per_class_missing or drift.per_class_extra:
        print("missing per class:", dict(sorted(drift.per_class_missing.items())))
        print("extra per class:  ", dict(sorted(drift.per_class_extra.items())))
    for line in drift.examples[:args.max_report]:
        print("  " + line)
    print("result: " + ("CONSISTENT" if consistent else "DIFFERENT"))

    if args.labels:
        gt_all = read_any_dir(args.labels, True)
        stems = set(ref) | set(cpp)
        gt = {stem: rows for stem, rows in gt_all.items() if stem in stems}
        orphans = sum(len(rows) for stem, rows in gt_all.items() if stem not in stems)
        if orphans:
            print(f"note: {orphans} GT boxes in {len(gt_all) - len(gt)} label files without a prediction "
                  f"file are ignored (yolo val only scores the images it was given)")
        names = load_names(args.names) if args.names else {}
        map_report(ref, cpp, gt, args.ap_iou, names)

    return 0 if consistent else 1


if __name__ == "__main__":
    sys.exit(main())
