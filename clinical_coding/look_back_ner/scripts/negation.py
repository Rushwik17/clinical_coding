"""Explicit negation / assertion handling.

Two complementary components, combined per mention:

1. `RuleAssertion` - a NegEx / ConText style engine with
     * pre-negation triggers   ("no", "denies", "negative for", "without", ...)
     * post-negation triggers  ("... was ruled out", "... negative", "(-)", ...)
     * pseudo-negations that must NOT trigger ("no change", "not only",
       "gram negative", "no further", ...)
     * scope terminators       ("but", "however", "except", "aside from", ...)
     * a sentence splitter that respects wrapped lines in discharge summaries
     * historical / hypothetical / possible / family context
   Scope is limited to the same sentence and at most `max_scope` words, so a
   list like "Denies fever, chills, nausea or vomiting" is fully negated while
   the next sentence is not.

2. `ModelAssertion` - the pretrained clinical assertion classifier
   `bvanaken/clinical-assertion-negation-bert` (PRESENT / ABSENT / POSSIBLE,
   trained on i2b2-2010 assertions).  The entity is wrapped in `[entity]`
   markers inside its sentence, exactly as the model card prescribes.

Combination: when the rules find a negation cue the mention is negated unless
the model clearly disagrees (p_absent < `veto`=0.2); when the rules are silent
the model alone negates only if very confident (p_absent >= `solo`=0.95).
Without the model the rules are used alone.  Mentions that are *intrinsically* negative findings
("no acute distress", "afebrile", "non-tender", "No abnormality detected")
are flagged `intrinsic_negative=True` and are NOT treated as negated: the
finding of absence itself is present (and that is how the gold SNOMED codes
annotate them).

IMPORTANT for evaluation: the gold annotations of this dataset link negated
mentions ("no [chest pain]") to the positive finding code, so negated
mentions are kept and *tagged*, never dropped, when scoring.  For downstream
use each negated finding also gets a SNOMED CT post-coordinated expression
with Finding context = Known absent.
"""
from __future__ import annotations

import re

from common import sentence_bounds

PRE_NEG = [
    "no", "not", "denies", "denied", "deny", "denying", "without", "w/o", "negative for",
    "neg for", "no evidence of", "no evidence for", "no sign of", "no signs of", "free of",
    "absence of", "absent", "never had", "never", "ruled out for",
    "r/o", "no history of", "no h/o", "no hx of", "no complaints of", "not have", "did not have",
    "does not have", "no new", "no further evidence of", "fails to reveal", "failed to reveal",
    "unremarkable for", "none", "nor", "no acute", "no significant", "no obvious",
    "no recent", "not demonstrate", "did not demonstrate", "negative", "(-)", "non",
]
POST_NEG = [
    "ruled out", "was ruled out", "were ruled out", "is ruled out", "unlikely", "was negative",
    "were negative", "is negative", "are negative", "negative", "neg", "(-)", "absent",
    "not seen", "not present", "not identified", "not visualized", "not appreciated",
    "not detected", "resolved", "has resolved", "have resolved", "free", "none",
]
PSEUDO = [
    "no increase", "no change", "no interval change", "no significant change", "not only",
    "gram negative", "gram-negative", "not necessarily", "no further", "not certain if",
    "not ruled out", "without difficulty", "not drain", "no longer", "not cause",
    "not been ruled out", "can not rule out", "cannot rule out", "cannot be ruled out",
    "could not rule out", "negative pressure", "not clear", "no suspicious change",
    "no acute distress", "in no distress", "no apparent distress",
]
TERMINATE = [
    "but", "however", "although", "though", "except", "aside from", "apart from", "yet",
    "which", "who", "still", "nevertheless", "secondary to", "due to",
    "cause of", "source of", "reason for", "presenting", "presented", "complains",
    "complaining", "reports", "reported", "with",
]
HIST = ["history of", "h/o", "hx of", "hx", "past medical history", "pmh", "prior", "previous",
        "previously", "status post", "s/p", "remote", "in the past"]
HYPO = ["if", "in case", "should", "return if", "call if", "come back if", "watch for",
        "monitor for", "return to the ed if", "seek medical attention"]
POSSIBLE = ["possible", "possibly", "probable", "probably", "suspected", "suspicious for",
            "concern for", "concerning for", "may have", "might have", "may be", "questionable",
            "question of", "likely", "r/o", "rule out", "differential", "versus", "cannot rule out",
            "can not rule out", "could not rule out", "cannot be ruled out", "not ruled out",
            "consistent with", "compatible with", "suggestive of", "worrisome for"]
FAMILY = ["family history of", "family hx of", "fhx of", "fhx", "fh of",
          "mother with", "mother had", "mother has", "father with", "father had", "father has",
          "brother with", "brother had", "sister with", "sister had", "maternal", "paternal"]

INTRINSIC_NEG = re.compile(
    r"^(no|non|not|un|in|a|without|absent|absence|negative|neg|normal|nl|nad|afebrile|asymptomatic|"
    r"nontender|non-tender|nondistended|non-distended|atraumatic|anicteric|unremarkable|"
    r"wnl|within normal limits)\b|^(no|non)[- ]|^nt\b|^nd\b|abnormality detected",
    re.I,
)
INTRINSIC_WORDS = {"afebrile", "nontender", "nondistended", "atraumatic", "anicteric", "asymptomatic",
                   "unremarkable", "nad", "nt", "nd", "ntnd", "wnl", "normocephalic", "nontoxic",
                   "non-toxic", "no acute distress", "aaox3", "a&ox3"}

KNOWN_ABSENT = "410516002"          # |Known absent (qualifier value)|
FINDING_CONTEXT = "408729009"       # |Finding context (attribute)|
ASSOCIATED_FINDING = "246090004"    # |Associated finding (attribute)|
FINDING_WITH_CONTEXT = "413350009"  # |Finding with explicit context (situation)|


def _phrase_re(phrases):
    ps = sorted(set(phrases), key=len, reverse=True)
    body = "|".join(re.escape(p) for p in ps)
    return re.compile(rf"(?<![\w])({body})(?![\w])", re.I)


_PRE = _phrase_re(PRE_NEG)
_POST = _phrase_re(POST_NEG)
_PSEUDO = _phrase_re(PSEUDO)
_TERM = _phrase_re(TERMINATE)
_HIST = _phrase_re(HIST)
_HYPO = _phrase_re(HYPO)
_POSS = _phrase_re(POSSIBLE)
_FAM = _phrase_re(FAMILY)
_WORD = re.compile(r"\w+")


def is_intrinsic_negative(mention: str) -> bool:
    m = mention.strip().lower()
    return m in INTRINSIC_WORDS or bool(INTRINSIC_NEG.search(m))


class RuleAssertion:
    def __init__(self, max_scope: int = 8, post_scope: int = 4):
        self.max_scope = max_scope
        self.post_scope = post_scope

    @staticmethod
    def _mask(pattern, s: str) -> list[tuple[int, int]]:
        return [(m.start(), m.end()) for m in pattern.finditer(s)]

    def _pre_trigger(self, pre: str, trig_re) -> str | None:
        """Is there a trigger in `pre` whose scope reaches the end of `pre`?"""
        pseudo = self._mask(_PSEUDO, pre)
        best = None
        for m in trig_re.finditer(pre):
            if any(a <= m.start() < b for a, b in pseudo):
                continue
            tail = pre[m.end():]
            if _TERM.search(tail):
                continue
            if len(_WORD.findall(tail)) > self.max_scope:
                continue
            best = m.group(0).lower()
        return best

    def _post_trigger(self, post: str, trig_re) -> str | None:
        pseudo = self._mask(_PSEUDO, post)
        for m in trig_re.finditer(post):
            if any(a <= m.start() < b for a, b in pseudo):
                continue
            if post[m.end():].lstrip().lower().startswith("for"):
                continue  # "X was negative for Y" negates Y, not X
            head = post[:m.start()]
            if _TERM.search(head):
                return None
            if len(_WORD.findall(head)) > self.post_scope:
                return None
            return m.group(0).lower()
        return None

    def __call__(self, text: str, start: int, end: int, section: str = "") -> dict:
        s, e = sentence_bounds(text, start, end)
        pre = text[s:start]
        post = text[end:e]
        mention = text[start:end]
        intrinsic = is_intrinsic_negative(mention)

        neg_cue = None
        if not intrinsic:
            neg_cue = self._pre_trigger(pre, _PRE) or self._post_trigger(post, _POST)
        poss_cue = self._pre_trigger(pre, _POSS) or self._post_trigger(post, _POSS)
        hist = bool(self._pre_trigger(pre, _HIST)) or section in (
            "past medical history", "past surgical history", "pmh", "psh", "past history")
        hypo = bool(self._pre_trigger(pre, _HYPO)) or section in (
            "discharge instructions", "followup instructions")
        fam = bool(_FAM.search(pre)) or section.startswith("family history")
        return {
            "rule_negated": bool(neg_cue),
            "neg_cue": neg_cue,
            "possible": bool(poss_cue) and not neg_cue,
            "historical": hist,
            "hypothetical": hypo,
            "family": fam,
            "intrinsic_negative": intrinsic,
        }


class ModelAssertion:
    """Wrapper around bvanaken/clinical-assertion-negation-bert."""

    def __init__(self, name: str = "bvanaken/clinical-assertion-negation-bert", device="cuda",
                 batch_size: int = 64, max_length: int = 192):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
        if str(device).startswith("cuda"):
            self.model.half()
        self.device = device
        self.bs = batch_size
        self.max_length = max_length
        id2label = {int(k): str(v).upper() for k, v in self.model.config.id2label.items()}
        # Model card order is PRESENT, ABSENT, POSSIBLE; config labels may be LABEL_0..2.
        default = {0: "PRESENT", 1: "ABSENT", 2: "POSSIBLE"}
        if not any(v in ("PRESENT", "ABSENT", "POSSIBLE") for v in id2label.values()):
            id2label = default
        self.id2label = id2label

    def __call__(self, items: list[tuple[str, int, int]]) -> list[dict]:
        """items: (text, start, end) -> [{'p_absent','p_possible','p_present'}]"""
        torch = self.torch
        inputs = []
        for text, s, e in items:
            a, b = sentence_bounds(text, s, e, max_chars=250)
            sent = text[a:s] + " [entity] " + text[s:e] + " [entity] " + text[e:b]
            inputs.append(" ".join(sent.split()))
        out = []
        for i in range(0, len(inputs), self.bs):
            enc = self.tok(inputs[i:i + self.bs], padding=True, truncation=True,
                           max_length=self.max_length, return_tensors="pt").to(self.device)
            with torch.no_grad():
                p = torch.softmax(self.model(**enc).logits.float(), -1).cpu().numpy()
            for row in p:
                d = {self.id2label[j]: float(row[j]) for j in range(len(row))}
                out.append({"p_present": d.get("PRESENT", 0.0), "p_absent": d.get("ABSENT", 0.0),
                            "p_possible": d.get("POSSIBLE", 0.0)})
        return out


def postcoordinate(code: str | None) -> str | None:
    """SNOMED CT compositional-grammar expression for a negated finding."""
    if not code:
        return None
    return (f"{FINDING_WITH_CONTEXT} : {{ {ASSOCIATED_FINDING} = {code} , "
            f"{FINDING_CONTEXT} = {KNOWN_ABSENT} }}")


class AssertionEngine:
    def __init__(self, use_model: bool = True, device="cuda", model_weight: float = 0.5,
                 model_name: str = "bvanaken/clinical-assertion-negation-bert",
                 veto: float = 0.2, solo: float = 0.95):
        self.rules = RuleAssertion()
        self.model = None
        self.w = model_weight      # only used for the reported negation_score
        self.veto, self.solo = veto, solo
        if use_model:
            try:
                self.model = ModelAssertion(model_name, device=device)
            except Exception as ex:  # offline / not downloadable -> rules only
                print(f"[assertion] could not load {model_name} ({ex}); using rules only")

    def annotate(self, text: str, ents: list[dict], sections_fn=None) -> None:
        """Adds assertion fields in place to each entity dict (needs start/end)."""
        if not ents:
            return
        rule_out = [self.rules(text, e["start"], e["end"], sections_fn(e["start"]) if sections_fn else "")
                    for e in ents]
        model_out = self.model([(text, e["start"], e["end"]) for e in ents]) if self.model else None
        for i, (e, r) in enumerate(zip(ents, rule_out)):
            p_rule = 1.0 if r["rule_negated"] else 0.0
            if model_out is not None:
                pm = model_out[i]
                p_neg = self.w * pm["p_absent"] + (1 - self.w) * p_rule
                possible = r["possible"] or pm["p_possible"] > 0.5
                if r["rule_negated"]:   # rule fires: keep unless the model clearly vetoes
                    negated = pm["p_absent"] >= self.veto
                else:                   # rule silent: model alone must be very confident
                    negated = pm["p_absent"] >= self.solo
            else:
                pm, p_neg, possible = None, p_rule, r["possible"]
                negated = r["rule_negated"]
            negated = negated and not r["intrinsic_negative"]
            if negated:
                assertion = "absent"
            elif r["family"]:
                assertion = "family"
            elif possible:
                assertion = "possible"
            elif r["hypothetical"]:
                assertion = "hypothetical"
            elif r["historical"]:
                assertion = "historical"
            else:
                assertion = "present"
            e.update({
                "negated": bool(negated),
                "negation_score": round(float(p_neg), 4),
                "neg_cue": r["neg_cue"],
                "intrinsic_negative": r["intrinsic_negative"],
                "historical": r["historical"],
                "hypothetical": r["hypothetical"],
                "possible": bool(possible),
                "family": r["family"],
                "assertion": assertion,
            })
            if pm is not None:
                e["model_p_absent"] = round(pm["p_absent"], 4)
            e["snomed_postcoordinated"] = postcoordinate(e.get("snomed_id")) if negated else None
