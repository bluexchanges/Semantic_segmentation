"""Constrained selection from original VOC train masks; no area threshold."""
import random

VOC_CLASSES = (5, 9, 11, 16, 18, 20)
SIZES = {"train": 140, "val": 30, "test": 30}
QUOTAS = {"train": 20, "val": 5, "test": 4}


def _mapped(row):
    counts = row["pixel_counts"]
    result = [sum(v for c, v in counts.items() if c not in VOC_CLASSES and c != 255)]
    return result + [counts.get(c, 0) for c in VOC_CLASSES]


def validate_splits(splits, records, allowed_ids):
    if set(splits) != set(SIZES):
        raise ValueError("Exactly train/val/test are required")
    by_id = {r["image_id"]: r for r in records}
    if len(by_id) != len(records):
        raise ValueError("Duplicate source record IDs")
    seen, stats = set(), {}
    for name, size in SIZES.items():
        ids = splits[name]
        if len(ids) != size or len(set(ids)) != size:
            raise ValueError(f"{name}: wrong size or duplicate IDs")
        if seen.intersection(ids):
            raise ValueError(f"{name}: split overlap")
        seen.update(ids)
        images, pixels, void = [0] * 7, [0] * 7, 0
        for image_id in ids:
            if image_id not in allowed_ids or image_id not in by_id:
                raise ValueError(f"ID outside official train: {image_id}")
            row = by_id[image_id]
            counts = _mapped(row)
            if not any(counts[1:]):
                raise ValueError(f"No target object: {image_id}")
            for c, value in enumerate(counts):
                if value < 0:
                    raise ValueError("Negative pixel count")
                images[c] += value > 0
                pixels[c] += value
            void += row["pixel_counts"].get(255, 0)
        if any(n < QUOTAS[name] for n in images[1:]) or any(n == 0 for n in pixels):
            raise ValueError(f"{name}: class coverage/quota violated: {images}")
        stats[name] = dict(size=len(ids), image_counts=images, pixel_counts=pixels,
                           void_pixels=void)
    return stats


def make_splits(records, seed=42):
    ids = [r["image_id"] for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate source IDs")
    eligible = sorted([r for r in records if any(_mapped(r)[1:])],
                      key=lambda r: r["image_id"])
    if len(eligible) < 200:
        raise ValueError(f"Need 200 eligible images; found {len(eligible)}")
    present = {r["image_id"]: tuple(v > 0 for v in _mapped(r)[1:]) for r in eligible}
    totals = [sum(p[c] for p in present.values()) for c in range(6)]
    needed = sum(QUOTAS.values())
    if any(n < needed for n in totals):
        raise ValueError(f"Insufficient class images: {dict(zip(VOC_CLASSES, totals))}; need {needed}")
    rng = random.Random(seed)
    # Reserve quotas before filling spare slots, so filling one split cannot steal
    # the only examples needed by a later split. Retries never relax constraints.
    for _ in range(500):
        remaining = list(present)
        rng.shuffle(remaining)
        result = {name: [] for name in SIZES}
        feasible = True
        for name in ("test", "val", "train"):
            counts = [0] * 6
            while any(n < QUOTAS[name] for n in counts):
                if len(result[name]) >= SIZES[name] or not remaining:
                    feasible = False
                    break
                availability = [sum(present[i][c] for i in remaining) for c in range(6)]
                deficit = [max(0, QUOTAS[name] - counts[c]) for c in range(6)]
                if any(d and a == 0 for d, a in zip(deficit, availability)):
                    feasible = False
                    break
                def score(image_id):
                    return sum(present[image_id][c] * deficit[c] / max(1, availability[c])
                               for c in range(6))
                chosen = max(remaining, key=score)
                remaining.remove(chosen)
                result[name].append(chosen)
                counts = [n + p for n, p in zip(counts, present[chosen])]
            if not feasible:
                break
        if not feasible:
            continue
        rng.shuffle(remaining)
        for name, size in SIZES.items():
            extra = size - len(result[name])
            result[name].extend(remaining[:extra])
            del remaining[:extra]
            result[name].sort()
        try:
            validate_splits(result, records, set(ids))
            return result
        except ValueError:
            continue
    raise ValueError("Could not satisfy simultaneous quotas after 500 deterministic attempts")
