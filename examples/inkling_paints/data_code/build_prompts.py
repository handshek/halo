#!/usr/bin/env python3
"""Build train/eval picture-prompt sets for inkling-paints.

Deterministic and re-runnable. Dependencies: stdlib + rapidfuzz.

Inputs : prompts/raw/PartiPrompts.tsv (google-research/parti, Apache-2.0,
         pinned commit, see SOURCES.md). Download it with:
           mkdir -p prompts/raw && curl -sL -o prompts/raw/PartiPrompts.tsv \
             https://raw.githubusercontent.com/google-research/parti/5a657978134374ce28973948331b319adef164bd/PartiPrompts.tsv
Outputs: prompts/train.jsonl, prompts/eval.jsonl, prompts/REPORT.md

Pipeline
  1. Filter PartiPrompts for paintability (no rendered text/numbers, no
     proper-noun / landmark world knowledge, <= 40 words).
  2. Exact dedupe (normalized) + near-dedupe within the Parti pool.
  3. Stratified eval sample (~150, by Category, fixed seed); eval is Parti only.
  4. Train = remaining Parti, minus anything near-dup to an eval prompt.
  5. Top up TRAIN only with programmatic template prompts (generic word
     lists) for landscapes / cities / seasons / fantasy, deduped against
     both splits.
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import random
import re
from collections import Counter, OrderedDict
from pathlib import Path

from rapidfuzz import fuzz, process

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw" / "PartiPrompts.tsv"
SEED = 20261213
EVAL_TARGET = 150
TRAIN_TARGET = 1000          # minimum train size; templates top up to this
TEMPLATE_MIN = 300           # always add at least this many template prompts
MAX_WORDS = 40

# Near-duplicate rule (see REPORT.md for the examples behind these):
#   word-3gram Jaccard on style-stripped text >= JACCARD_T
#   OR rapidfuzz token_sort_ratio on normalized text >= TSORT_T
JACCARD_T = 0.5
TSORT_T = 90

KEEP_CATEGORIES = {
    "Animals", "Artifacts", "Arts", "Food & Beverage", "Indoor Scenes",
    "Outdoor Scenes", "People", "Produce & Plants", "Vehicles",
    "Illustrations", "Abstract", "World Knowledge",  # WK kept only if it passes proper-noun filter
}

# ---------------------------------------------------------------- filters
TEXT_RE = re.compile(
    r"\b(says?|saying|said|written|writing|writes|spell\w*|words?|letters?|"
    r"text|sign|signs|logo|logos|alphabet|numbers?|numerals?|digits?|font|"
    r"caption\w*|label\w*|title[sd]?|typography|newspaper|hieroglyph\w*|"
    r"symbols?|equation|emoji|calligraphy|graffiti|menu|poster|map)\b"
)
QUOTE_RE = re.compile(r"\"|(^|\s)'[^']+'|“|”|‘")
DIGIT_RE = re.compile(r"\d|\$")

# Capitalised words mid-sentence that are fine to draw (not proper nouns of
# real places/people/brands).
CAP_ALLOW = {
    "I", "Earth", "Moon", "Sun", "Mars", "Jupiter", "Saturn", "Christmas",
    "Easter", "Halloween", "Tyrannosaurus", "Rex", "Stegasaurus",
    "Triceratops", "Styracosaurus", "Diplodocus", "Saint", "Bernard", "Koala",
    "TV", "DSLR", "Grand", "Canyon",
}
# Lower-case landmark / place / person references (proper nouns typed in
# lower case slip past the capitalisation test).
PLACE_RE = re.compile(
    r"\b(great pyramid|pyramids? of giza|great wall|eiffel|statue of liberty|"
    r"golden gate|empire state|kremlin|parthenon|opera house|big ben|"
    r"taj mahal|times square|rushmore|new york|nyc|manhattan|san francisco|"
    r"london|paris|los angeles|seattle|sydney|shanghai|singapore|beijing|"
    r"saigon|austin|downtown la|rio de janeiro|venice|tokyo|hokusai|"
    r"van gogh|rembrandt|dal[ií]|picasso|monet|minecraft|athenian|anubis|"
    r"mona lisa|starry night|vw|porsche|corvette|ford|lincoln|u\.?s\.?)\b"
)


# ------------------------------------------------------- watercolor refine
# Prompts that ask for another medium or a non-picture (diagram, icon, pixel art...) clash with
# "paint a watercolor": drop them. Prompts that only name a photo/oil-painting framing around a
# drawable subject are reworded to the subject itself. Brands and toy trademarks are dropped too,
# since the dataset goes public.
CLASH_RE = re.compile(
    r"\b(diagram|thumbnail|pixel art|vector|icon|cartoon\w*|anime|pop art|cubism|selfie|"
    r"cross-section|x-ray|infographic|screenshot|3d|render(ed|ing)?|lego|frisbee|"
    r"in the style of|black and white|framed (oil painting|sketch\w*|photo\w*))\b"
)
REWORD = [
    (re.compile(r"^(a |an )?(high[- ]quality |high resolution |professional |dslr |aerial )?"
                r"(photo(graph)?|picture|image) of (a |an |the )?", re.I), "a "),
    (re.compile(r"^(an? )?(abstract )?oil painting of (a |an |the )?", re.I), "a "),
    (re.compile(r"[,.]? *(richly textured )?(abstract )?(anime )?(landscape )?oil painting\.?$", re.I), ""),
    (re.compile(r"[,.]? *painting in the style of watercolou?r\.?$", re.I), ""),
]


LEFTOVER_RE = re.compile(r"photo\w*|oil painting|satellite|mixed media|\bimage\b|\bpainting of\b")
# Abstract prompts of one or two words ("gravity", "hope") have no subject to paint and make a noisy score.
ONE_WORD_ABSTRACT = 2


def refine(prompt: str) -> str | None:
    low = prompt.lower()
    if CLASH_RE.search(low):
        return None
    aerial = re.match(r"^(a |an )?aerial (photo|photograph|picture|image) of", low) is not None
    out = prompt
    for rx, rep in REWORD:
        out = rx.sub(rep, out).strip()
    out = re.sub(r"^a (a|an|the) ", r"\1 ", out)
    out = re.sub(r"^a ([aeiou])", r"an \1", out)
    if aerial:
        out = "an aerial view of " + out
    out = out.strip(" ,.")
    if LEFTOVER_RE.search(out.lower()):  # still names another medium after rewording
        return None
    return out or None


def mid_sentence_caps(p: str) -> list[str]:
    out = []
    for sent in re.split(r"(?<=[.!?:;])\s+", p.strip()):
        for tok in sent.split()[1:]:
            t = tok.strip("\"'(),.!?;:")
            if t[:1].isupper() and t not in CAP_ALLOW:
                out.append(t)
    return out


def drop_reason(row: dict) -> str | None:
    p, low = row["Prompt"].strip(), row["Prompt"].strip().lower()
    if row["Category"] not in KEEP_CATEGORIES:
        return "category"
    if len(p.split()) > MAX_WORDS:
        return "too_long"
    if QUOTE_RE.search(p) or TEXT_RE.search(low) or DIGIT_RE.search(p):
        return "text_or_numbers"
    if PLACE_RE.search(low) or mid_sentence_caps(p):
        return "proper_noun"
    return None


# ------------------------------------------------------------- similarity
STYLE_PREFIX = re.compile(
    r"^(a |an |the )?((close up|closeup|portrait|photo|photograph|picture|"
    r"painting|drawing|sketch|illustration|watercolor|watercolour|oil painting|"
    r"cartoon|comic|digital art|3d render|render|image)( of)? )+"
)


def norm(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s.lower()).split())


def content(s: str) -> str:
    n = norm(s)
    c = re.sub(r"^(a|an|the) ", "", STYLE_PREFIX.sub("", n))
    return c or n


def grams(s: str) -> frozenset:
    w = content(s).split()
    return frozenset(tuple(w[i:i + 3]) for i in range(len(w) - 2)) or frozenset([tuple(w)])


def jacc(a: frozenset, b: frozenset) -> float:
    i = len(a & b)
    return i / len(a | b) if i else 0.0


class Sim:
    """Pairwise similarity over a list of prompts (precomputed)."""

    def __init__(self, texts: list[str]):
        self.n = [content(t) for t in texts]
        self.g = [grams(t) for t in texts]

    def ts_matrix(self, other: "Sim"):
        return process.cdist(self.n, other.n, scorer=fuzz.token_sort_ratio, workers=1)


def is_near(j: float, ts: float) -> bool:
    return j >= JACCARD_T or ts >= TSORT_T


# Stricter rule used only between train and eval: the judges check near duplicates, and dropping a train
# prompt costs little. Compares bags of content words (stopwords and counts removed, crude singular).
STOP = set("a an the of in on at with and to by for from is are its it two three four five six many some "
           "made very next near under over".split())


def bag(s: str) -> frozenset:
    return frozenset(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
                     for w in content(s).split() if w not in STOP)


def is_near_cross(a: str, b: str, j: float, ts: float) -> bool:
    if is_near(j, ts):
        return True
    x, y = bag(a), bag(b)
    if not x or not y:
        return False
    if (x <= y or y <= x) and min(len(x), len(y)) >= 2:
        return True
    return len(x & y) / len(x | y) >= 0.5


def greedy_dedupe(items: list[dict], against: list[dict] | None = None):
    """Keep items in order, dropping any near-dup of an already-kept item
    (and of any item in `against`). Returns (kept, dropped_pairs)."""
    texts = [x["prompt"] for x in items]
    S = Sim(texts)
    M = S.ts_matrix(S)
    if against:
        A = Sim([x["prompt"] for x in against])
        MA = S.ts_matrix(A)
    kept_idx, dropped = [], []
    seen_exact = {norm(x["prompt"]) for x in (against or [])}
    for i, it in enumerate(items):
        key = norm(it["prompt"])
        if key in seen_exact:
            dropped.append((it["prompt"], "(exact)", 1.0, 100.0))
            continue
        hit = None
        if against:
            for k in range(len(against)):
                j, ts = jacc(S.g[i], A.g[k]), float(MA[i][k])
                if is_near_cross(it["prompt"], against[k]["prompt"], j, ts):
                    hit = (against[k]["prompt"], j, ts)
                    break
        if hit is None:
            for k in kept_idx:
                j, ts = jacc(S.g[i], S.g[k]), float(M[i][k])
                if is_near(j, ts):
                    hit = (items[k]["prompt"], j, ts)
                    break
        if hit:
            dropped.append((it["prompt"], hit[0], hit[1], hit[2]))
        else:
            kept_idx.append(i)
            seen_exact.add(key)
    return [items[i] for i in kept_idx], dropped


# --------------------------------------------------------------- templates
# Small generic word lists; prompts are mechanical combinations of them.
T_SUBJECTS = {
    "Landscapes": ["a lone tree", "a wooden cabin", "a winding river", "a small lighthouse",
                   "a stone bridge", "a red barn", "a quiet lake", "rolling hills",
                   "a mountain range", "a waterfall", "a sailboat", "a field of wildflowers"],
    "Cities": ["a narrow city street", "a row of townhouses", "a busy market square",
               "a harbor with fishing boats", "a city skyline", "a canal with small boats",
               "a cafe with outdoor tables", "a tram on a hill", "rooftops and chimneys",
               "a train station platform"],
    "Seasons": ["a cherry tree", "a pumpkin patch", "a snowy pine forest", "a sunflower field",
                "a frozen pond", "an apple orchard", "a garden path", "a park bench under maple trees"],
    "Fantasy": ["a small dragon", "a castle on a cliff", "a floating island", "a wizard's tower",
                "a glowing mushroom forest", "a unicorn", "a fairy cottage", "a sea serpent",
                "a giant tortoise carrying a village", "a hot air balloon shaped like a fish"],
}
T_SUBJECTS.update({
    "Moody": ["a hooded traveler with a lantern", "a ruined abbey", "a shipwreck on a reef", "a lone wolf",
              "an old windmill", "a crow on a fence post", "a knight resting by a campfire",
              "a ferry crossing dark water", "a stone angel statue", "a watchtower on a ridge"],
    "Creatures": ["a heron in the reeds", "a sleeping fox", "an owl on a branch", "a snow leopard on a rock",
                  "a family of ducks", "a moth near a candle", "a red squirrel", "a hare in tall grass",
                  "a pair of swans", "a stag in the mist"],
    "Botanical": ["a branch of plum blossoms", "a cluster of wild mushrooms", "a single red poppy",
                  "a jar of wildflowers", "an iris in bloom", "a fern unfurling", "a bowl of lemons",
                  "a climbing rose on a wall"],
})
T_SETTINGS = {
    "Landscapes": ["in a misty valley", "by the sea", "on a hillside", "in the desert",
                   "beside a pine forest", "on a wide plain"],
    "Cities": ["in an old town", "by a river", "on a hillside", "near the coast", "in the rain"],
    "Seasons": ["in early spring", "in high summer", "in autumn", "in deep winter"],
    "Fantasy": ["above the clouds", "in an enchanted forest", "beside a moonlit lake",
                "among ancient ruins", "in a crystal cave"],
}
T_SETTINGS.update({
    "Moody": ["on a windswept moor", "in a fog-filled valley", "at the edge of a dark forest",
              "on a rain-soaked coast", "beneath towering cliffs"],
    "Creatures": ["by a quiet stream", "in a snowy clearing", "beside a mossy log", "among autumn leaves",
                  "in a meadow"],
    "Botanical": ["on a sunny windowsill", "against a pale wall", "in a shaded garden", "on a wooden table"],
})
# Wide scenes with tiny elements, and scenes with several things in frame (mechanical combinations).
VISTA_BIG = ["a huge mountain", "a vast frozen lake", "an endless dune sea", "a towering sea cliff", "a wide river delta",
             "a deep forested valley", "an open moor under a big sky", "a storm rolling over the plains",
             "a glacier between dark peaks", "a terraced hillside", "a calm sea at the edge of the world",
             "a canyon with layered walls"]
VISTA_TINY = ["a few lit windows at its right edge and little sheep around it", "a single red tent far below",
              "a line of tiny walkers on the ridge", "a lone boat with a lantern", "a small train crossing a bridge",
              "a village of tiny roofs at its foot", "a flock of birds turning", "two riders on the path",
              "a lighthouse blinking on the far point", "a campfire glowing in the dark",
              "a cluster of tiny houses with smoking chimneys", "a herd of deer in the distance"]
ENSEMBLE = ["three boats moored at a jetty", "a table set with bread, pears and a jug", "a market stall with baskets of fruit",
            "a row of umbrellas on a rainy street", "kites over a beach with small figures below",
            "a cat, a teapot and a stack of books by a window", "geese crossing a pond with reeds",
            "laundry lines between old houses", "fishermen pulling nets at dawn", "a cluster of lanterns over a night market",
            "an orchard with ladders and baskets", "musicians on a small stage under string lights",
            "a dock with cranes, gulls and a cargo ship", "children flying paper planes in a park"]
VISTA_N = 140
ENSEMBLE_N = 60


def vista_prompts(rng):
    combos = [(b, t, l) for b in VISTA_BIG for t in VISTA_TINY for l in T_TIMES]
    rng.shuffle(combos)
    out = [{"prompt": " ".join(x for x in (f"{b} with {t}", l) if x), "category": "Vistas", "source": "template:v2"}
           for b, t, l in combos[:VISTA_N]]
    ens = [(e, l) for e in ENSEMBLE for l in T_TIMES]
    rng.shuffle(ens)
    out += [{"prompt": " ".join(x for x in (e, l) if x), "category": "Ensembles", "source": "template:v2"}
            for e, l in ens[:ENSEMBLE_N]]
    return out


# Art-direction cues (light, palette) appended by code to a share of the PartiPrompts train items, so the
# student also sees mood and colour requests. The eval keeps the plain human-written prompts.
CUE_SHARE = 0.4
CUE_LIGHT = ["at golden hour", "at dusk", "on a misty morning", "under moonlight", "in soft overcast light",
             "lit by a warm lamp", "under a stormy sky", "in bright midday sun"]
CUE_PALETTE = ["indigo and amber", "sage green and ochre", "crimson and slate blue", "teal and burnt orange",
               "violet and gold", "rose and grey-green", "sepia and turquoise", "deep blue and cream"]
T_TIMES = ["at sunrise", "at sunset", "at night", "under a full moon", "on a foggy morning",
           "after the rain", "in golden afternoon light", "under a stormy sky", ""]


def template_prompts(rng: random.Random) -> list[dict]:
    pool = []
    for cat in T_SUBJECTS:
        combos = list(itertools.product(T_SUBJECTS[cat], T_SETTINGS[cat], T_TIMES))
        rng.shuffle(combos)
        for s, st, t in combos:
            pool.append((cat, " ".join(x for x in (s, st, t) if x)))
    # interleave categories so a top-up of any size stays balanced
    by_cat = OrderedDict((c, [p for c2, p in pool if c2 == c]) for c in T_SUBJECTS)
    out = []
    for row in itertools.zip_longest(*by_cat.values()):
        for cat, p in zip(by_cat.keys(), row):
            if p:
                out.append({"prompt": p, "category": cat, "source": "template:v1"})
    return out


# -------------------------------------------------------------------- main
def stratified_eval(items: list[dict], k: int, rng: random.Random):
    cats = Counter(x["category"] for x in items)
    total = sum(cats.values())
    quota = {c: k * n / total for c, n in cats.items()}
    alloc = {c: max(1, int(q)) for c, q in quota.items()}
    rest = k - sum(alloc.values())
    for c in sorted(quota, key=lambda c: (-(quota[c] - int(quota[c])), c))[:max(rest, 0)]:
        alloc[c] += 1
    chosen = set()
    for c in sorted(cats):
        idx = [i for i, x in enumerate(items) if x["category"] == c]
        chosen.update(rng.sample(idx, alloc[c]))
    ev = [x for i, x in enumerate(items) if i in chosen]
    tr = [x for i, x in enumerate(items) if i not in chosen]
    return ev, tr


def pid(prefix: str, prompt: str) -> str:
    return f"{prefix}-{hashlib.sha1(norm(prompt).encode()).hexdigest()[:10]}"


def closest_pairs(train: list[dict], ev: list[dict], top: int = 20):
    T, E = Sim([x["prompt"] for x in train]), Sim([x["prompt"] for x in ev])
    M = T.ts_matrix(E)
    pairs = []
    for i in range(len(train)):
        for k in range(len(ev)):
            j, ts = jacc(T.g[i], E.g[k]), float(M[i][k])
            # rank on whichever criterion is closer to its threshold
            pairs.append((max(j / JACCARD_T, ts / TSORT_T), j, ts, train[i]["prompt"], ev[k]["prompt"]))
    pairs.sort(key=lambda p: (-p[0], p[3], p[4]))
    return pairs[:top]


def md_counts(title: str, *cols: tuple[str, Counter]) -> str:
    cats = sorted(set().union(*[c for _, c in cols]))
    head = "| Category | " + " | ".join(n for n, _ in cols) + " |"
    sep = "|---|" + "---:|" * len(cols)
    rows = [f"| {c} | " + " | ".join(str(cn.get(c, 0)) for _, cn in cols) + " |" for c in cats]
    tot = "| **Total** | " + " | ".join(f"**{sum(cn.values())}**" for _, cn in cols) + " |"
    return f"### {title}\n\n" + "\n".join([head, sep, *rows, tot]) + "\n"


def esc(s: str) -> str:
    return s.replace("|", "\\|")


def main():
    rng = random.Random(SEED)
    with RAW.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    before = Counter(r["Category"] for r in rows)

    reasons, kept = Counter(), []
    reason_by_cat = Counter()
    for r in rows:
        why = drop_reason(r)
        if why:
            reasons[why] += 1
            reason_by_cat[(r["Category"], why)] += 1
        else:
            new = refine(" ".join(r["Prompt"].split()))
            if new is not None and r["Category"] == "Abstract" and len(new.split()) <= ONE_WORD_ABSTRACT:
                new = None
            if new is None:
                reasons["clashes_with_watercolor"] += 1
                reason_by_cat[(r["Category"], "clashes_with_watercolor")] += 1
                continue
            kept.append({"prompt": new, "category": r["Category"], "source": "parti",
                         "original": " ".join(r["Prompt"].split())})
    after_filter = Counter(x["category"] for x in kept)

    parti, parti_drops = greedy_dedupe(kept)
    after_dedupe = Counter(x["category"] for x in parti)

    ev, tr = stratified_eval(parti, EVAL_TARGET, rng)
    gallery = [json.loads(x) for x in (HERE / "gallery.jsonl").read_text().splitlines() if x.strip()]
    tr_kept, cross_drops = greedy_dedupe(tr, against=ev + gallery)

    need = max(TEMPLATE_MIN, TRAIN_TARGET - len(tr_kept))
    tpl_all, tpl_drops = greedy_dedupe(template_prompts(rng), against=tr_kept + ev + gallery)
    tpl = tpl_all[:need]
    vis, _ = greedy_dedupe(vista_prompts(random.Random(SEED + 2)), against=tr_kept + ev + gallery + tpl)
    tpl = tpl + vis
    cue_rng = random.Random(SEED + 1)
    for x in tr_kept:
        if cue_rng.random() < CUE_SHARE:
            light, pal = cue_rng.choice(CUE_LIGHT), cue_rng.choice(CUE_PALETTE)
            x["base_prompt"] = x["prompt"]
            has_light = re.search(r"\b(sunrise|sunset|night|moon\w*|dusk|dawn|morning|evening|storm\w*|"
                                  r"rain\w*|fog\w*|mist\w*|snow\w*|sun|lamp|light)\b", x["prompt"].lower())
            cue = f"{pal} palette" if has_light else f"{light}, {pal} palette"
            x["prompt"] = f"{x['prompt'].rstrip('. ')}, {cue}"
    train = tr_kept + tpl

    for x in train:
        x["id"] = pid("tr", x["prompt"])
    for x in ev:
        x["id"] = pid("ev", x["prompt"])
    assert len({x["id"] for x in train + ev}) == len(train) + len(ev)

    for name, data in (("train.jsonl", train), ("eval.jsonl", ev)):
        with (HERE / name).open("w", encoding="utf-8") as f:
            for x in data:
                f.write(json.dumps({k: x[k] for k in ("id", "prompt", "category", "source")},
                                   ensure_ascii=False) + "\n")

    top = closest_pairs(train, ev)
    print("closest remaining train<->eval pairs (jaccard, token_sort):")
    for _, j, ts, a, b in top:
        print(f"  J={j:.2f} ts={ts:.0f} | {a} || {b}")

    # ---------------------------------------------------------- report
    L = ["# Prompt sets report", "",
         "Generated by `prompts/build_prompts.py` (deterministic, seed "
         f"{SEED}). Source details in `SOURCES.md`.", "",
         "## Totals", "",
         f"- PartiPrompts rows: {len(rows)}",
         f"- After paintability filter: {len(kept)} (dropped: "
         + ", ".join(f"{k}={v}" for k, v in sorted(reasons.items())) + ")",
         f"- After exact + near dedupe within Parti: {len(parti)} ({len(parti_drops)} removed)",
         f"- Eval (Parti only, stratified by category): **{len(ev)}**",
         f"- Train Parti after removing near-dups of eval: {len(tr_kept)} "
         f"({len(cross_drops)} removed)",
         f"- Train template top-up: {len(tpl)} (of {len(tpl_all)} distinct candidates; "
         f"{len(tpl_drops)} candidates dropped as near-dup)",
         f"- Train total: **{len(train)}**", "",
         "## Filter rules", "",
         "- Category `World Knowledge` is kept only when it passes the proper-noun test; all other categories kept.",
         f"- Too long: more than {MAX_WORDS} words.",
         "- Text/numbers: any digit or `$`, any quoted span, or words like says/written/word/letter/"
         "sign/logo/number/symbol/emoji/newspaper/map/poster (regex `TEXT_RE`).",
         "- Proper nouns: any capitalised word mid-sentence not in a small allowlist (Earth, Moon, "
         "Christmas, dinosaur names, ...), or a lower-case landmark/city/artist/brand list (`PLACE_RE`).", "",
         md_counts("Category counts through the pipeline",
                   ("PartiPrompts", before), ("after filter", after_filter),
                   ("after dedupe", after_dedupe)),
         "### Drops by category and reason", "",
         "| Category | reason | n |", "|---|---|---:|",
         *[f"| {c} | {w} | {n} |" for (c, w), n in sorted(reason_by_cat.items())], "",
         "## Near-duplicate thresholds", "",
         f"A pair is a near-duplicate if **word 3-gram Jaccard >= {JACCARD_T}** (computed after "
         "stripping leading medium words such as 'a photo of', 'a watercolor painting of', since the "
         f"model paints everything as watercolor) **or rapidfuzz token_sort_ratio >= {TSORT_T}** on "
         "the same lowercased, punctuation-stripped, medium/article-stripped text. Exact duplicates are caught on the same normalisation.", "",
         "Why these and not token_set_ratio >= 85: token_set_ratio scores 100 whenever one prompt's "
         "words are a subset of another's, so on PartiPrompts it flagged ~2,600 pairs including "
         "unrelated ones ('a large blue box' vs 'a white background with a large blue circle and a "
         "small green square' = 85; 'a horse standing on an elephant' vs 'a tv on a horse' = 86). "
         "Character ratios are also unreliable on short prompts: 'a pig in a field' vs 'a tiger in a "
         "field' scores token_sort 88 but is a different picture, so the ratio cut sits at 90. "
         "At token_sort >= 90 the pairs are template variants ('portrait of a gecko wearing a train "
         "conductor's hat ...' with only the style suffix changed; 'a dog gives an apple to a squirrel' "
         "vs 'to a squirrel a dog gives an apple'). Jaccard 0.5-0.6 examples that should be caught: "
         "'a drawing of the skyline of ...' vs 'a painting of the skyline of ...', 'an owl standing on "
         "a telephone wire' vs 'an owl standing on a wire'; Jaccard 0.4-0.5 pairs ('red apples on a "
         "tree with green leaves' vs 'square red apples on a tree with circular green leaves') are "
         "genuinely different compositions and are kept.", "",
         "Dedupe is greedy in PartiPrompts file order: the first prompt of a near-dup cluster is kept. "
         "Within-split dedupe runs on the whole Parti pool before the split, then any train prompt "
         "near-dup to an eval prompt is removed from train, then template prompts are deduped against "
         "both splits.", "",
         "## 20 closest train <-> eval pairs remaining", "",
         "Ranked by max(Jaccard/0.5, token_sort/90); all are below both thresholds.", "",
         "| # | Jaccard | token_sort | train | eval |", "|---:|---:|---:|---|---|",
         *[f"| {i+1} | {j:.2f} | {ts:.0f} | {esc(a)} | {esc(b)} |" for i, (_, j, ts, a, b) in enumerate(top)], "",
         "## Split category mix", "",
         md_counts("Train vs eval", ("train", Counter(x["category"] for x in train)),
                   ("eval", Counter(x["category"] for x in ev))),
         "Train sources: " + ", ".join(f"{k}={v}" for k, v in sorted(Counter(x['source'] for x in train).items()))
         + ". Eval sources: " + ", ".join(f"{k}={v}" for k, v in sorted(Counter(x['source'] for x in ev).items())) + ".", "",
         "## Things to check", "",
         "- Many PartiPrompts name a medium ('a photo of', 'an oil painting of', 'in the style of ...'). "
         "They are kept verbatim; the trainer should decide whether to strip them.",
         "- Margin: a few remaining train/eval pairs are arguably the same picture but sit just under "
         "the thresholds (e.g. 'an owl standing on a wire' vs '... on a telephone wire', J=0.40). "
         "Lowering Jaccard to 0.4 would catch them but also merge distinct compositions; review the table above.",
         "- Abstract single-word prompts ('hope', 'love', 'infinity') are kept as abstract paintings.",
         "- Sample of near-dups removed within Parti:", "",
         *[f"  - `{esc(a)}` ~ `{esc(b)}` (J={j:.2f}, ts={ts:.0f})" for a, b, j, ts in parti_drops[:15]], "",
         "- Sample of train prompts removed for being near an eval prompt:", "",
         *[f"  - `{esc(a)}` ~ `{esc(b)}` (J={j:.2f}, ts={ts:.0f})" for a, b, j, ts in cross_drops[:15]], "",
         ]
    (HERE / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print(f"train={len(train)} (parti={len(tr_kept)}, template={len(tpl)}) eval={len(ev)}")


if __name__ == "__main__":
    main()
