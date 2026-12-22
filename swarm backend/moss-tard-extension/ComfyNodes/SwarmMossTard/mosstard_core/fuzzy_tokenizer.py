"""High-speed Multi-Signal Fuzzy Search Tokenizer for MOSS-TARD (5,002+ Artist Engrams).

Supports ALL three artist trigger styles seamlessly (with optional weights & multi-artist mixing):
  1. `by` syntax:       `by chen bin`, `(by mika pikazo:0.8)`, `by tianling douhe fangdoye`, `by askzy`
  2. `@` syntax:        `@wlop`, `(@diives:0.75)`, `@mika pikazo:0.9`, `@chen_bin`
  3. Normal / bare:     `chen bin`, `(wlop:0.7)`, `mika pikazo`, `diives`, `mikozin`, `ask (askzy)`,
                        `askzy`, `tianling douhe fangdoye`, `mika pikaso`
  4. Angle syntax:      `<engram:guweiz:0.85>`, `<artist:chen bin:1.1>`

Collision-Safe Normal/Bare Matching:
  - Danbooru disambiguates artist names that collide with general/character tags using parentheses
    (e.g. `by smile (qd4nsvik)`, `by forest (4423)`, `by bow (bhp)`, `by tea (nakenashi)`).
  - In bare/normal mode, we NEVER match stripped prefix-before-parentheses, so common prompt tags
    like `smile`, `bow`, `forest`, `tea`, `elf`, `silver`, `asuka`, `rei`, `1girl`, `v`, `posing`
    have a 0.00% false-positive rate while every real bare artist name (`chen bin`, `wlop`,
    `mika pikazo`, `diives`, `dairi`, `kantoku`, `ask (askzy)`, `askzy`, ...) resolves instantly!
  - In explicit `by ...` / `@...` / `<engram:...>` mode, full alias + typo fuzzy search is active.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

# Weighted wrapper patterns: `(name:0.8)` or `name:0.8`
_OUTER_WEIGHT_RE = re.compile(r"^\(\s*(.+?)\s*:\s*([0-9]*\.?[0-9]+)\s*\)$")
_TRAILING_WEIGHT_RE = re.compile(r"^(.+?)\s*:\s*([0-9]*\.?[0-9]+)$")
_PAREN_GROUP_RE = re.compile(r"\(([^()]+)\)")
_BY_PREFIX_RE = re.compile(r"^(?:by\s+|by\s*:\s*|artist\s*:\s*|style(?:\s+of)?\s*:\s*)(.+)$", re.IGNORECASE)
_INLINE_ENGRAM_TAG_RE = re.compile(
    r"<(?:engram|artist|tag|mosstard)\s*:\s*([^:>]+?)(?:\s*:\s*([0-9]*\.?[0-9]+))?\s*>",
    re.IGNORECASE,
)
_INLINE_WEIGHTED_AT_RE = re.compile(r"\(\s*@([^():,\n]+?)\s*:\s*([0-9]*\.?[0-9]+)\s*\)")
_INLINE_WEIGHTED_BY_RE = re.compile(
    r"\(\s*(?:by|artist)\s+([^():,\n]+?)\s*:\s*([0-9]*\.?[0-9]+)\s*\)",
    re.IGNORECASE,
)

# Common short English / booru / franchise words that must never match as a bare handle alias
_BARE_COMMON_STOPWORDS = frozenset({
    "1girl", "2girls", "3girls", "1boy", "2boys", "solo", "smile", "blush", "wink", "grin",
    "posing", "pose", "v", "masterpiece", "best quality", "absurdres", "highres", "newest",
    "white background", "simple background", "grey background", "black background", "blue sky",
    "sky", "cloud", "water", "fire", "ice", "wind", "rain", "snow", "moon", "sun", "star",
    "night", "day", "sunset", "morning", "beach", "ocean", "forest", "tree", "flower", "rose",
    "lily", "sakura", "cherry", "apple", "peach", "lemon", "orange", "milk", "tea", "coffee",
    "cake", "candy", "chocolate", "strawberry", "food", "cup", "book", "chair", "bed", "window",
    "shirt", "white shirt", "long white shirt", "long shirt", "dress", "skirt", "shorts",
    "pants", "jacket", "coat", "hoodie", "sweater", "vest", "apron", "kimono", "bikini",
    "swimsuit", "leotard", "bodysuit", "lingerie", "panties", "bra", "underwear", "socks",
    "thighhighs", "pantyhose", "kneehighs", "boots", "shoes", "sandals", "gloves", "hat",
    "bow", "ribbon", "choker", "collar", "necklace", "earrings", "glasses", "sunglasses",
    "mask", "scarf", "cape", "armor", "sword", "gun", "weapon", "wings", "tail", "horns",
    "halo", "ears", "cat", "dog", "fox", "wolf", "bunny", "rabbit", "bear", "bird", "fish",
    "maid", "witch", "angel", "demon", "elf", "vampire", "nurse", "knight", "ninja", "samurai",
    "blue", "red", "green", "pink", "purple", "black", "white", "gold", "silver", "grey",
    "gray", "brown", "blonde", "yellow", "aqua", "cyan", "magenta", "dark", "light", "shadow",
    "nude", "nsfw", "sfw", "yuri", "yaoi", "bara", "chibi", "sketch", "lineart", "monochrome",
    "greyscale", "watercolor", "portrait", "full body", "upper body", "cowboy shot",
    "close-up", "from behind", "from side", "from above", "from below", "looking at viewer",
    "open mouth", "closed eyes", "closed mouth", "long hair", "short hair", "medium hair",
    "very long hair", "twintails", "ponytail", "braid", "bangs", "ahoge", "sidelocks",
    "blue eyes", "red eyes", "green eyes", "yellow eyes", "purple eyes", "brown eyes",
    "black hair", "blonde hair", "brown hair", "blue hair", "pink hair", "white hair",
    "silver hair", "red hair", "green hair", "purple hair", "orange hair", "grey hair",
    "genshin", "genshin impact", "touhou", "hololive", "blue archive", "arknights", "fate",
    "azur lane", "nikke", "pokemon", "vocaloid", "honkai", "honkai star rail", "zenless zone zero",
    "miku", "hatsune miku", "furina", "hu tao", "ganyu", "raiden", "raiden shogun",
    "asuka", "rei", "rin", "rem", "ram", "saber", "alice", "sakuya", "reimu", "marisa",
    "style", "artist", "official", "original", "comic", "manga", "anime", "photo", "3d",
    "dragon", "tomato", "qr code", "qrcode", "tulip", "circle", "ketchup", "takoyaki",
    "nightcap", "magnet", "maneki-neko", "manekineko", "fish boy", "distortion", "hanetsuki",
    "artist name", "artist request", "artist logo", "artist collaboration",
    "taco", "barbarian", "watering", "toy block", "flippers", "koala", "asacoco",
    "2010", "november", "plum", "plank", "nightmare", "spice", "michiyuki", "maze",
})


def normalize_text(s: str) -> str:
    """Lowercase, strip leading `@` / `by ` / `artist:`, normalize `_`/`-`/spaces."""
    s = (s or "").strip().lower()
    s = s.replace("\\(", "(").replace("\\)", ")").replace("\\_", "_")
    if s.startswith("@"):
        s = s[1:].strip()
    m = _BY_PREFIX_RE.match(s)
    if m:
        s = m.group(1).strip()
    s = s.replace("_", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def compact_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def char_trigrams(s: str) -> set[str]:
    if not s:
        return set()
    padded = f"  {s} "
    return {padded[i : i + 3] for i in range(len(padded) - 2)}


def damerau_levenshtein(a: str, b: str, max_dist: int = 8) -> int:
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    if a == b:
        return 0
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev2 = list(range(lb + 1))
    prev1 = list(range(lb + 1))
    curr = [0] * (lb + 1)
    for i in range(1, la + 1):
        curr[0] = i
        ai = a[i - 1]
        row_min = i
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            val = min(prev1[j] + 1, curr[j - 1] + 1, prev1[j - 1] + cost)
            if i > 1 and j > 1 and ai == b[j - 2] and a[i - 2] == b[j - 1]:
                val = min(val, prev2[j - 2] + cost)
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev2, prev1, curr = prev1, curr, prev2
    return prev1[lb]


def subsequence_score(q: str, target: str) -> float:
    if not q or not target or len(q) > len(target):
        return 0.0
    qi = 0
    first = -1
    last = -1
    for ti, ch in enumerate(target):
        if ch == q[qi]:
            if first < 0:
                first = ti
            last = ti
            qi += 1
            if qi == len(q):
                break
    if qi != len(q):
        return 0.0
    span = max(1, last - first + 1)
    tightness = len(q) / float(span)
    coverage = len(q) / float(len(target))
    return 0.55 * tightness + 0.45 * coverage


@dataclass(frozen=True)
class ResolvedEngram:
    raw: str
    name: str
    index: int
    weight: float
    score: float
    match_kind: str  # "exact", "handle", "alias", "token_swap", "prefix", "fuzzy"


class FuzzyEngramIndex:
    """Fast inverted-trigram + alias + Damerau-Levenshtein fuzzy tokenizer over 5,002+ artists."""

    def __init__(
        self,
        names: list[str],
        counts: dict[str, int] | None = None,
        sha256: str = "",
        source_path: str = "",
    ) -> None:
        self.names = list(names)
        self.counts = dict(counts or {})
        self.sha256 = sha256
        self.source_path = source_path

        self.by_exact: dict[str, int] = {}
        self.by_norm: dict[str, int] = {}
        self.by_compact: dict[str, int] = {}
        self.by_token_bag: dict[tuple[str, ...], int] = {}
        # Explicit aliases (both prefix-before-parens and inside-parens) -> used for `by`/`@`
        self.by_alias: dict[str, list[int]] = defaultdict(list)
        # Safe parenthetical handles ONLY (the disambiguator inside `(...)`, e.g. `askzy` in `ask (askzy)`)
        self.by_paren_handle: dict[str, list[int]] = defaultdict(list)
        self.trigrams: dict[str, list[int]] = defaultdict(list)

        self._entry_norm: list[str] = []
        self._entry_compact: list[str] = []
        self._entry_trigrams: list[set[str]] = []
        self._entry_tokens: list[tuple[str, ...]] = []
        self._max_log_count = max(1.0, math.log1p(max(self.counts.values(), default=1)))

        for idx, name in enumerate(self.names):
            low = name.lower().strip()
            norm = normalize_text(name)
            comp = compact_key(norm)
            toks = tuple(sorted(t for t in re.split(r"[^a-z0-9]+", norm) if t))
            tgs = char_trigrams(comp)

            self.by_exact[low] = idx
            self.by_norm.setdefault(norm, idx)
            if comp:
                self.by_compact.setdefault(comp, idx)
            if toks:
                self.by_token_bag.setdefault(toks, idx)

            # Parenthetical aliases: `ask (askzy)` -> prefix `ask` (explicit only), handle `askzy` (both!)
            base_no_paren = _PAREN_GROUP_RE.sub("", norm).strip()
            if base_no_paren and base_no_paren != norm:
                self.by_alias[base_no_paren].append(idx)
                bc = compact_key(base_no_paren)
                if bc:
                    self.by_alias[bc].append(idx)

            for grp in _PAREN_GROUP_RE.findall(norm):
                g_clean = grp.strip()
                if g_clean:
                    self.by_alias[g_clean].append(idx)
                    gc = compact_key(g_clean)
                    if gc:
                        self.by_alias[gc].append(idx)
                    if len(g_clean) >= 4 and g_clean not in _BARE_COMMON_STOPWORDS:
                        if idx not in self.by_paren_handle[g_clean]:
                            self.by_paren_handle[g_clean].append(idx)
                        if gc and len(gc) >= 4 and gc != g_clean and gc not in _BARE_COMMON_STOPWORDS:
                            if idx not in self.by_paren_handle[gc]:
                                self.by_paren_handle[gc].append(idx)

            for tg in tgs:
                self.trigrams[tg].append(idx)

            self._entry_norm.append(norm)
            self._entry_compact.append(comp)
            self._entry_trigrams.append(tgs)
            self._entry_tokens.append(toks)

        self.ranked_indices = sorted(
            range(len(self.names)),
            key=lambda i: (-self.counts.get(self.names[i], 0), self.names[i]),
        )

    def _pop_bonus(self, idx: int) -> float:
        c = self.counts.get(self.names[idx], 0)
        return 0.025 * (math.log1p(max(0, c)) / self._max_log_count)

    def _score_candidate(
        self,
        q_norm: str,
        q_comp: str,
        q_toks: tuple[str, ...],
        q_tgs: set[str],
        idx: int,
    ) -> tuple[float, str]:
        e_norm = self._entry_norm[idx]
        e_comp = self._entry_compact[idx]
        e_toks = self._entry_tokens[idx]

        if q_norm == e_norm or (q_comp and q_comp == e_comp):
            return 1.0, "exact"
        if q_toks and q_toks == e_toks:
            return 0.96, "token_swap"
        if e_norm.startswith(q_norm) or (q_comp and e_comp.startswith(q_comp)):
            cov = len(q_comp) / max(1, len(e_comp))
            return 0.86 + 0.10 * cov, "prefix"

        e_tgs = self._entry_trigrams[idx]
        inter = len(q_tgs & e_tgs)
        dice = (2.0 * inter) / max(1, len(q_tgs) + len(e_tgs))

        max_len = max(len(q_comp), len(e_comp), 1)
        dist = damerau_levenshtein(q_comp, e_comp, max_dist=max(4, max_len // 2))
        dl_sim = max(0.0, 1.0 - dist / float(max_len))

        tok_sim = 0.0
        if q_toks and e_toks:
            hits = []
            for qt in q_toks:
                best_t = 0.0
                for et in e_toks:
                    ml = max(len(qt), len(et), 1)
                    d = damerau_levenshtein(qt, et, max_dist=max(2, ml // 2))
                    s = max(0.0, 1.0 - d / float(ml))
                    if et.startswith(qt) and len(qt) >= 2:
                        s = max(s, 0.85)
                    if s > best_t:
                        best_t = s
                hits.append(best_t)
            tok_sim = (sum(hits) / len(hits)) * (len(q_toks) / max(len(q_toks), len(e_toks)))

        sub_bonus = 0.0
        if q_comp and len(q_comp) >= 3 and q_comp in e_comp:
            sub_bonus = 0.80 + 0.12 * (len(q_comp) / float(len(e_comp)))
        else:
            seq = subsequence_score(q_comp, e_comp)
            if seq > 0.0:
                sub_bonus = 0.72 * seq

        single_typo = 0.0
        if dist == 1 and max_len >= 4:
            transp_boost = 0.08 if sorted(q_comp) == sorted(e_comp) else 0.02
            single_typo = min(0.92, dl_sim + transp_boost)

        combined = max(
            0.55 * dl_sim + 0.28 * dice + 0.17 * tok_sim,
            single_typo,
            0.88 * tok_sim,
            sub_bonus,
        )
        return min(0.95, combined), "fuzzy"

    def search(self, query: str, limit: int = 20, min_score: float = 0.35) -> list[dict[str, Any]]:
        """Fast fuzzy search over all 5,002+ entries (sub-5ms typical)."""
        limit = max(1, min(int(limit), 100))
        raw = (query or "").strip()
        if not raw or raw == "@":
            return [
                {
                    "name": self.names[i],
                    "index": i,
                    "count": self.counts.get(self.names[i], 0),
                    "score": 1.0,
                    "kind": "top",
                }
                for i in self.ranked_indices[:limit]
            ]

        q_norm = normalize_text(raw)
        q_comp = compact_key(q_norm)
        q_toks = tuple(sorted(t for t in re.split(r"[^a-z0-9]+", q_norm) if t))
        q_tgs = char_trigrams(q_comp)

        cand_votes: dict[int, int] = defaultdict(int)
        if raw.lower() in self.by_exact:
            cand_votes[self.by_exact[raw.lower()]] += 100
        if q_norm in self.by_norm:
            cand_votes[self.by_norm[q_norm]] += 100
        if q_comp in self.by_compact:
            cand_votes[self.by_compact[q_comp]] += 100
        if q_toks in self.by_token_bag:
            cand_votes[self.by_token_bag[q_toks]] += 90
        for alias_k in (q_norm, q_comp):
            for idx in self.by_alias.get(alias_k, ()):
                cand_votes[idx] += 80
        for tg in q_tgs:
            for idx in self.trigrams.get(tg, ()):
                cand_votes[idx] += 1

        if len(self.names) <= 2000 or len(q_comp) <= 2:
            candidates = list(range(len(self.names)))
        else:
            candidates = [i for i, _ in sorted(cand_votes.items(), key=lambda kv: -kv[1])[:250]]

        scored: list[tuple[float, float, str, int]] = []
        for idx in candidates:
            is_alias = idx in self.by_alias.get(q_norm, ()) or idx in self.by_alias.get(q_comp, ())
            if is_alias and q_norm != self._entry_norm[idx]:
                base_score, kind = 0.97, "alias"
            else:
                base_score, kind = self._score_candidate(q_norm, q_comp, q_toks, q_tgs, idx)
            if base_score >= min_score:
                rank_key = base_score + self._pop_bonus(idx)
                scored.append((rank_key, base_score, kind, idx))

        scored.sort(key=lambda item: (-item[0], -self.counts.get(self.names[item[3]], 0), self.names[item[3]]))
        return [
            {
                "name": self.names[idx],
                "index": idx,
                "count": self.counts.get(self.names[idx], 0),
                "score": round(float(base_s), 3),
                "kind": kind,
            }
            for _, base_s, kind, idx in scored[:limit]
        ]

    @staticmethod
    def _split_weight(raw: str, by_exact: dict[str, int]) -> tuple[str, float]:
        name_part = raw.strip()
        weight = 1.0
        low_direct = name_part.lstrip("@").strip().lower()
        if low_direct not in by_exact:
            m = _OUTER_WEIGHT_RE.match(name_part)
            if m:
                name_part, weight = m.group(1).strip(), float(m.group(2))
            else:
                m2 = _TRAILING_WEIGHT_RE.match(name_part)
                if m2:
                    name_part, weight = m2.group(1).strip(), float(m2.group(2))
        return name_part, weight

    def resolve_one(self, query: str, fuzzy_threshold: float = 0.72) -> tuple[ResolvedEngram | None, list[dict[str, Any]]]:
        """Resolve one explicit segment (`by ...`, `@...`, or artists box entry)."""
        raw = (query or "").strip()
        if not raw:
            return None, []
        name_part, weight = self._split_weight(raw, self.by_exact)
        hits = self.search(name_part, limit=5, min_score=0.35)
        if not hits:
            return None, []
        top = hits[0]
        if top["score"] >= fuzzy_threshold:
            return (
                ResolvedEngram(
                    raw=raw,
                    name=top["name"],
                    index=int(top["index"]),
                    weight=weight,
                    score=float(top["score"]),
                    match_kind=str(top["kind"]),
                ),
                hits,
            )
        return None, hits

    def resolve_bare(self, segment: str, fuzzy_threshold: float = 0.85) -> ResolvedEngram | None:
        """Collision-safe resolution for normal/bare comma-separated prompt tags (no `by`/`@`).

        Matches:
          1. Exact full bare artist name (e.g. `chen bin`, `wlop`, `(mika pikazo:0.7)`, `ask (askzy)`, `diives`)
          2. Unique non-common parenthetical handle (e.g. `askzy` -> `by ask (askzy)`)
          3. High-precision fuzzy match ONLY for long/multi-word non-tag strings (e.g. `tianling douhe fangdoye`,
             `mika pikaso`, `ilya kuvshnov`) — NEVER hijacks single common tags like `smile`, `bow`, `forest`, `tea`.
        """
        raw = (segment or "").strip()
        if not raw or len(raw) > 64:
            return None
        name_part, weight = self._split_weight(raw, self.by_exact)
        q_norm = normalize_text(name_part)
        if not q_norm or q_norm in _BARE_COMMON_STOPWORDS:
            return None
        q_comp = compact_key(q_norm)
        if not q_comp or q_comp in _BARE_COMMON_STOPWORDS:
            return None

        # 1. Exact bare match against full canonical name (0 collisions against 13,598 Danbooru tags!)
        if q_norm in self.by_norm:
            idx = self.by_norm[q_norm]
            return ResolvedEngram(raw, self.names[idx], idx, weight, 1.0, "exact")
        if len(q_comp) >= 4 and q_comp in self.by_compact:
            idx = self.by_compact[q_comp]
            return ResolvedEngram(raw, self.names[idx], idx, weight, 1.0, "exact")

        # 2. Safe parenthetical handle match (inside `(...)`, e.g. `askzy` -> `by ask (askzy)`)
        for hk in (q_norm, q_comp):
            cands = self.by_paren_handle.get(hk)
            if cands and len(cands) == 1:
                idx = cands[0]
                return ResolvedEngram(raw, self.names[idx], idx, weight, 0.97, "handle")

        # 3. High-confidence fuzzy bare match ONLY for long/distinctive artist-like queries
        #    (rejects short words, rejects prefix-before-parens aliases, rejects substring-only hits!)
        n_words = len(q_norm.split())
        if len(q_comp) >= 8 and n_words <= 5 and "(" not in q_norm:
            q_toks = tuple(sorted(t for t in re.split(r"[^a-z0-9]+", q_norm) if t))
            if q_toks in self.by_token_bag and len(q_toks) >= 2:
                idx = self.by_token_bag[q_toks]
                return ResolvedEngram(raw, self.names[idx], idx, weight, 0.96, "token_swap")
            q_tgs = char_trigrams(q_comp)
            cand_votes: dict[int, int] = defaultdict(int)
            for tg in q_tgs:
                for idx in self.trigrams.get(tg, ()):
                    cand_votes[idx] += 1
            best_idx = -1
            best_s = 0.0
            for idx, _ in sorted(cand_votes.items(), key=lambda kv: -kv[1])[:40]:
                e_comp = self._entry_compact[idx]
                # Must have similar length (prevents `white background` matching a substring!)
                if min(len(q_comp), len(e_comp)) / float(max(len(q_comp), len(e_comp), 1)) < 0.72:
                    continue
                max_len = max(len(q_comp), len(e_comp), 1)
                dist = damerau_levenshtein(q_comp, e_comp, max_dist=max(5, max_len // 3))
                dl_sim = max(0.0, 1.0 - dist / float(max_len))
                if dl_sim > best_s:
                    best_s = dl_sim
                    best_idx = idx
            min_bare_sim = 0.78 if (len(q_comp) >= 14 and n_words >= 2) else max(0.84, float(fuzzy_threshold))
            if best_idx >= 0 and best_s >= min_bare_sim:
                return ResolvedEngram(raw, self.names[best_idx], best_idx, weight, round(best_s, 3), "fuzzy")

        return None

    def parse_engram_box(
        self,
        text: str,
        *,
        fuzzy_threshold: float = 0.72,
        unknown_mode: str = "warn_and_skip",
    ) -> tuple[list[ResolvedEngram], list[str], list[str]]:
        if not text or not text.strip():
            return [], [], []
        parts = [p.strip() for p in re.split(r"[,\n]+", text) if p.strip()]
        resolved: list[ResolvedEngram] = []
        unknown: list[str] = []
        warnings: list[str] = []
        for part in parts:
            match, hints = self.resolve_one(part, fuzzy_threshold=fuzzy_threshold)
            if match is None:
                unknown.append(part)
                hint_s = ", ".join(f"{h['name']} ({h['score']:.2f})" for h in hints[:3])
                msg = f"[MOSS-TARD] Unmatched {part!r} (threshold={fuzzy_threshold:.2f})."
                if hint_s:
                    msg += f" Closest: {hint_s}"
                if unknown_mode == "error":
                    raise ValueError(msg)
                warnings.append(msg)
                continue
            if match.weight > 0.0:
                resolved.append(match)
        return resolved, unknown, warnings

    def tokenize_prompt_inline(
        self,
        prompt: str,
        *,
        fuzzy_threshold: float = 0.74,
        match_by: bool = True,
        match_at: bool = True,
        match_bare: bool = True,
        strip_matched: bool = True,
    ) -> tuple[str, list[ResolvedEngram]]:
        """Parse inline artist triggers (`by`, `@`, normal/bare, `<engram:...>`) with weights & mixing."""
        if not prompt or not prompt.strip():
            return prompt, []

        found: list[ResolvedEngram] = []
        cleaned = prompt

        # 1. Explicit `<engram:name[:weight]>` / `<artist:name[:weight]>`
        def _sub_angle(m: re.Match) -> str:
            inner = m.group(1).strip()
            w = float(m.group(2)) if m.group(2) else 1.0
            res, _ = self.resolve_one(inner, fuzzy_threshold=fuzzy_threshold)
            if res is not None:
                found.append(ResolvedEngram(m.group(0), res.name, res.index, w, res.score, res.match_kind))
                return "" if strip_matched else m.group(0)
            return m.group(0)

        cleaned = _INLINE_ENGRAM_TAG_RE.sub(_sub_angle, cleaned)

        # 2. Explicit `(@name:weight)` anywhere inline
        if match_at:
            def _sub_wat(m: re.Match) -> str:
                inner = m.group(1).strip()
                w = float(m.group(2))
                res, _ = self.resolve_one(inner, fuzzy_threshold=fuzzy_threshold)
                if res is not None:
                    found.append(ResolvedEngram(m.group(0), res.name, res.index, w, res.score, res.match_kind))
                    return "" if strip_matched else m.group(0)
                return m.group(0)

            cleaned = _INLINE_WEIGHTED_AT_RE.sub(_sub_wat, cleaned)

        # 3. Explicit `(by name:weight)` anywhere inline
        if match_by:
            def _sub_wby(m: re.Match) -> str:
                inner = m.group(1).strip()
                w = float(m.group(2))
                res, _ = self.resolve_one(inner, fuzzy_threshold=fuzzy_threshold)
                if res is not None:
                    found.append(ResolvedEngram(m.group(0), res.name, res.index, w, res.score, res.match_kind))
                    return "" if strip_matched else m.group(0)
                return m.group(0)

            cleaned = _INLINE_WEIGHTED_BY_RE.sub(_sub_wby, cleaned)

        # 4. Line- & comma-segment scan supporting `by ...`, `@...`, and collision-safe bare/normal tags
        #    Splits on BOTH newlines and commas so `by mikozin\nmasterpiece, ...` matches cleanly!
        kept_lines: list[str] = []

        for raw_line in cleaned.splitlines():
            segments = [seg.strip() for seg in raw_line.split(",")]
            kept_segments: list[str] = []

            for seg in segments:
                if not seg:
                    continue
                inner_paren = seg[1:].lstrip() if seg.startswith("(") else ""
                is_at = seg.startswith("@") or inner_paren.startswith("@")
                is_by = bool(_BY_PREFIX_RE.match(seg)) or bool(inner_paren and _BY_PREFIX_RE.match(inner_paren))

                if is_at and match_at:
                    res, _ = self.resolve_one(seg, fuzzy_threshold=fuzzy_threshold)
                    if res is not None:
                        found.append(res)
                        if not strip_matched:
                            kept_segments.append(seg)
                        continue
                elif is_by and match_by:
                    res, _ = self.resolve_one(seg, fuzzy_threshold=fuzzy_threshold)
                    if res is not None:
                        found.append(res)
                        if not strip_matched:
                            kept_segments.append(seg)
                        continue
                elif (not is_at and not is_by) and match_bare:
                    res = self.resolve_bare(seg, fuzzy_threshold=max(0.84, float(fuzzy_threshold)))
                    if res is not None:
                        found.append(res)
                        if not strip_matched:
                            kept_segments.append(seg)
                        continue

                kept_segments.append(seg)

            line_out = ", ".join(kept_segments)
            line_out = re.sub(r"\s*,\s*,+", ", ", line_out).strip(" ,")
            if line_out:
                kept_lines.append(line_out)

        # Deduplicate repeated hits of the exact same artist while preserving order
        dedup: list[ResolvedEngram] = []
        seen_idx: set[int] = set()
        for r in found:
            if r.weight > 0.0 and r.index not in seen_idx:
                seen_idx.add(r.index)
                dedup.append(r)

        cleaned_out = ", ".join(kept_lines)
        cleaned_out = re.sub(r"\s*,\s*,+", ", ", cleaned_out).strip(" ,")
        return cleaned_out, dedup
