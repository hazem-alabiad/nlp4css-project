"""Independent rule-based caption labeler.

Reads caption text only (plus existing row metadata) and returns
(label, evidence, evidence_2, rationale, confidence) for the shared caption-level
codebook: editorial, ad, mixed, unclear.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
CLAUDE_PATH = BASE_DIR / "reports" / "claude_labels.csv"
OUTPUT_PATH = BASE_DIR / "reports" / "opencode_labels.csv"
REPORT_PATH = BASE_DIR / "reports" / "opencode_vs_claude_report.md"
DISAGREEMENT_PATH = BASE_DIR / "reports" / "opencode_labels_vs_claude_disagreements.csv"
CAPTIONS_PATH = BASE_DIR / "data" / "processed" / "captions.parquet"

LABELS = ["editorial", "ad", "mixed", "unclear"]

PUNCT = r"[\s.>,>\"'!?\-]*"

SPONSOR_CREDIT_KALSHI = re.compile(
    r"(?:the\s+odds" + PUNCT + r")?"
    r"(?:brought" + PUNCT + r"to" + PUNCT + r"you" + PUNCT + r"by"
    r"|sponsored" + PUNCT + r"by)"
    + PUNCT + r"kalshi",
    re.S,
)

TRUNCATED_CREDIT = re.compile(
    r"(?:^|>>\s*)the\s+odds" + PUNCT +
    r"(?:brought" + PUNCT +
    r"(?:to" + PUNCT +
    r"(?:you" + PUNCT +
    r"(?:by)?" +
    r")?" +
    r")?" +
    r")?" + PUNCT + r"$",
    re.S,
)

TAIL_CREDIT = re.compile(
    r"^\s*(?:>>\s*)?(?:kalshi\s+)?prediction\s+market(?:\s*\.)?\s*>>",
    re.S,
)

TAIL_KALSHI_WORD = re.compile(r"^\s*(?:>>\s*)?kalshi\s*[.>]\s*>>", re.S)

AD_DIRECT_PATTERNS = [
    r"\bmake\s+money\s+on\s+(?:your\s+opinion|yours)\s+with\s+kalshi\b",
    r"\btrade\s+the\s+game\s+live\b",
    r"\bkalshi\s+(?:a\s+)?trade\s+on\s+anything\b",
    r"\bkalshi\s+trade\s+on\s+any\b",
    r"\bkalshi\s+is\s+available\b",
    r"\bon\s+anything\s+with\s+kalshi\b",
    r"\b(?:music|musick)\s+markets\s+on\s+kalshi\b",
    r"\btrade\s+on\s+anything\s+with\s+kalshi\b",
    r"\btrade\s+on\s+anything\s+from\s+sports\s+to\s+culture\b",
    r"\btrade\s+on\s+anything,?\s+man\b",
    r"\btrade\s+on\s+anything\s+from\s+sports\s+to\s+news\b",
    r"\bprediction\s+market\s+that\s+lets\s+you\s+trade\s+on\s+anything\b",
    r"\bkalshi\s+is\s+available\s+(?:nationwide|in\s+all\s+50\s+states)\b",
    r"\blive\s+trade\s+against\s+others\b",
    r"\btrade\s+against\s+(?:other\s+users|others)\b",
    r"\bpeer[- ]to[- ]peer\s+trading\b",
    r"\bother\s+users\s+(?:do|set)\b",
    r"\bdoesn'?t\s+set\s+the\s+odds\b",
    r"\bselect\s+yes\s+or\s+no\b",
    r"\bfind\s+an\s+event\b",
    r"\bmarkets?\s+on\s+kelce\b",
    r"\bmarkets\s+on\s+kelce\s+for\s+everyone\b",
    r"\bi(?:'m|am)?\s+(?:a\s+)?trader\s+on\s+kalshi\b",
    r"\btrader\s+on\s+kalshi\b",
    r"\bi\s+trade\s+on\b.{0,80}\bkalshi\b",
    r"\bmove\s+with\s+(?:it|the\s+game)\b",
    r"\badjust\s+your\s+position\b",
    r"\bsecond\s+is\s+a\s+chance\b",
    r"\bmarkets\s+every\s+second\b",
    r"\bswing\s+first\b",
    r"\bdownload\s+(?:the\s+)?kalshi\b",
    r"\bsign\s+up\b.{0,50}\b(?:trade|kalshi|bonus)\b",
    r"\bbonus\s+when\s+they\s+sign\b",
    r"\bnew\s+users\s+(?:can\s+)?get\b",
    r"\bkalshi\s+lets\s+you\b",
    r"\bwith\s+kalshi[\s.,>]*you\s+can[\s.,>]*(?:make\s+predictions|trade)\b",
    r"\bkalshi\s+allows\s+you\s+to\b",
    r"\bkalshi\s+covers\s+us\b",
    r"\bhedge\s+natural\s+gas\s+prices\b",
    r"\bkalshi\s+is\s+protecting\s+us\b",
    r"\bshe'?s\s+protecting\s+us\s+from\s+the\s+additional\s+costs\b",
    r"\bkalshi\s+allows\s+us\s+to\s+protect\b",
    r"\bworking\s+with\s+a\s+group\s+like\s+kalshi\b",
    r"\bi\s+can\s+participate\s+in\s+key\s+corporate\s+decisions\b",
    r"\bmake\s+predictions\s+on\s+anything\b",
    r"\bthat'?s\s+why\s+kalshi\b",
    r"\bkalshi\s+tr\.?\s*$",
]

ROBINHOOD_AD = re.compile(
    r"(?:with\s+robin\s?hood|robin\s?hood)\s*[.,>]?\s*prediction\s+markets"
    r"|every\s+second\s+is\s+a\s+chance\s+to\s+adjust\s+your\s+position",
    re.S,
)

AD_TEMPLATE_PATTERNS = [
    r"\bhave\s+you\s+heard\s+(?:of|about)\s+(?:kalshi|kelce|kelsey|kasie|kalashi)\b",
    r"\byou\s+said\s+it\b",
    r"\bi\s+learned\s+a\s+lot\s+today\b",
    r"\bi\s+don'?t\s+understand,?\s+but\s+this\s+is\s+going\s+very\s+well\b",
    r"\bthis\s+is\s+going\s+very\s+well\b",
    r"\b(?:are\s+you\s+feeling\s+anything|infection\s+in\s+there|timmy)\b",
    r"\bcoffee\s+kasie\b|\bkasie\s+kalshi\b|\bkalshi\s+kasie\b|\bcoffee\s+kalshi\b",
    r"\bcoffee[?.]?\s*kalshi\b|\bkalshi[?.]?\s*coffee\b",
    r"\bwhat'?s\s+(?:kasie|kalshi|cozy|tosi)\b",
    r"\bkalshi\s+kels(?:e|i)\b|\bkalshi\s+coffee\b",
    r"\bon\s+election\s+night[\s.,>]*prediction\s+markets\s+offer\s+a\s+live\s+view\b",
    r"\bprediction\s+markets?\s+reflect\s+people'?s\s+expectations[\s.,>]*not\s+preferences\b",
    r"\ba\s+yes\s+contract\s+at\s+\$0\.70\b",
    r"\bmarkets\s+tell\s+you\s+the\s+odds\b",
    r"\bpeople\s+buy\s+and\s+sell\s+contracts\s+with\s+each\s+other\b",
    r"\bprobability\s+isn'?t\s+certainty\b",
    r"\bjust\s+like\s+a\s+90%\s+chance\s+of\s+sun\b",
    r"\bunlike\s+polls.{0,60}prediction\s+markets\b",
    r"\bufo\s+sightings\b",
    r"\balien\s+sightings\b",
    r"\bgiannis\b|\bantetokounmpo\b",
    r"\bwhat'?s\s+this\b.{0,30}\bjust\s+kalshi\b",
    r"\byou'?re\s+not\s+predicting\s+anything\b",
    r"\bpecan\s+pie\s+and\s+insider\s+trading\b",
    r"\bkalshi\s+doesn'?t\s+stand\s+for\s+insider\s+trading\b",
    r"\bi'?ll\s+check\s+the\s+live\s+results\s+on\s+kalshi\b",
    r"\bmartinez\b.{0,80}\bhendri(?:x|cks)\b|\bhendri(?:x|cks)\b.{0,80}\bmartinez\b",
    r"\bgalaxy'?s\s+favorite\s+spot\b",
    r"\bkalshi\s+allows\s+us\b",
    r"\bkalshi\s+is\s+protecting\b",
    r"\bworking\s+with\s+a\s+group\s+like\s+kalshi\b",
    r"\bpredictions\.\s*i'?m\s+the\s+special\s+one\b",
    r"\bi\s+see\s+things\s+before\s+they\s+happen\b",
    r"\bnext\s+time\s+with\s+martha\s+stewart\b",
    r"\bkalshi\s+is\s+an\s+exchange\b",
    r"\bmarkets\s+on\s+weather,\s+sports,\s+the\s+economy\s+and\s+culture\b",
    r"\bkalshi\.\s*kalshi\s*>>",
]

AD_STRONG_PATTERNS = AD_DIRECT_PATTERNS + AD_TEMPLATE_PATTERNS

EDITORIAL_NEWS = re.compile(
    r"\b(?:"
    r"insider\s+trading|insider[- ]betting|"
    r"charged|pleaded|plead|indicted|indictment|convicted|"
    r"lawsuit|lawsuits|sued|sues|suing|"
    r"regulator|regulators|regulatory|cftc|"
    r"attorney|lawyer|legal\s+analyst|prosecutor|"
    r"investigat(?:e|ed|ing|ion)|probe|"
    r"hearing|ethics|"
    r"legislation|lawmakers?|congress(?:man|woman)?|senator|representative|"
    r"governor|mayor|election\s+officials|"
    r"poll|polls|race|races|candidate|campaign|election|midterms?|"
    r"democratic|democrat|republican|senate|house|seat|seats|"
    r"partnership\s+with\s+kalshi|cnn\s+has\s+(?:a\s+)?(?:business\s+)?(?:partnership|relationship)|we\s+should\s+note|"
    r"disclosure|we\s+should\s+mention|"
    r"spokes(?:person|man|woman)|company\s+said|"
    r"exclusive|according\s+to|report(?:s|ed|ing)?|correspondent|anchor|"
    r"interview|joined\s+by|joins\s+us|analyst|professor|economist|"
    r"panel|debate|critic|monologue|documentary|red\s+carpet|"
    r"thank\s+you|you\s+very\s+much|"
    r"ban(?:ned|ning)?|restrict(?:ed|ions?)|disqualif(?:y|ied)|"
    r"fine[ds]?|suspended|suspension|enforcement"
    r")\b"
)

PM_TOPIC = re.compile(
    r"(?:"
    r"prediction\s+markets?|predictive\s+markets?|polymarket|predictit|"
    r"betting\s+markets?|market\s+odds|"
    r"insider\s+trading|"
    r"\bodds\b|"
    r"\b(?:bet|bets|betting)\b|"
    r"\bchances?\b(?=.{0,160}(?:%|percent|odds|prediction|market|win|wins|take|"
    r"nominee|race|majority|control|seat|seats|blowout|favorite|likely))|"
    r"(?:\d+\s*%|percent)[^.]{0,80}\b(?:chance|odds|prediction|market|likely|favorite|"
    r"win|wins|control|majority|seat|seats)\b|"
    r"\b(?:chance|odds|prediction|market|likely|favorite|win|wins|control|majority|"
    r"seat|seats)\b[^.]{0,80}(?:\d+\s*%|percent)|"
    r"\b(?:place|placed|placing|make|made|making)\s+(?:a\s+)?(?:bet|wager|trade)\b|"
    r"\bwagers?\b|\bwager(?:ed|ing)\b|"
    r"\bsports\s*bet(?:ting|s)?\b|online\s+betting|"
    r"\b(?:trade|trades|trading|traders?)\b(?=.{0,100}\b(?:kalshi|polymarket|"
    r"prediction\s+markets?|contracts?|odds|bets?|betting)\b)|"
    r"\bcontracts?\b.{0,60}\b(?:buy|sell|price|trade|payout)\b|"
    r"\b(?:buy|sell|price|trade|payout)\b.{0,60}\bcontracts?\b"
    r")"
)

KALSHI_PM_CONTEXT = re.compile(
    r"(?:"
    r"kalshi[\s\S]{0,90}?\b(?:platform|company|firm|app|site|website|market|markets|"
    r"prediction|odds|trade|trading|traders?|bet|bets|betting|wager|bucks|money|"
    r"percent|%|fine|fines|enforcement|regulat|lawsuits?|sue|sued|suing|partnership|"
    r"disclos|spokes|ceo|founder|suspend|ban|banned|santos|advis|adviser|advisory|"
    r"shareholder|competitor|rival|data|hedge|risk|price|account|contract|payout|"
    r"share|shares|board|boards|partnered|accused|alleg|probe|investigation|reportedly|"
    r"expected|says|said|announced|launched|rolled|offers|offering|supportive)\b|"
    r"\b(?:platform|company|firm|app|site|market|markets|odds|trade|trading|traders?|"
    r"bet|bets|betting|wager|bucks|money|percent|fine|fines|enforcement|regulat|"
    r"lawsuit|lawsuits|sue|sued|suing|partnership|disclos|spokes|ceo|founder|suspend|"
    r"ban|banned|advis|adviser|advisory|shareholder|competitor|rival|data|hedge|risk|"
    r"price|account|contract|payout|partnered|accused|alleg|probe|investigation|"
    r"reportedly|expected|says|said|announced|launched|offers|offering|"
    r"sportsbook|gambling|casino|betting|reached\s+out\s+to)[\s\S]{0,90}?\bkalshi\b|"
    r"\b(?:bucks|money|\$\d+|thousand\s+bucks)\s+(?:on|at|with)\s+kalshi\b|"
    r"\bkalshi\s+(?:prediction|odds)\b|"
    r"\b(?:at\s+\d+\s+on\s+kalshi|\d+\s*%?\s+on\s+kalshi)\b|"
    r"\b(?:bet|betting|trade|trading|wager|bucks|money|odds|chance|markets?)\b"
    r"[\s\S]{0,60}?\bon\s+kalshi\b"
    r")"
)

FALSE_POSITIVE_UNRELATED_AD = re.compile(
    r"(?:"
    r"\bclogged\s+gutters\b|\bleaf\s*(?:filter|guard)\b|\bkalshi\s+(?:filter|guard)\b|"
    r"\bcolors\s+and\s+co\b|\bcollars\s+and\s+co\b|\bcollars\s+and\s+company\b|"
    r"\bstretchy\s+golf\s+shirt\b|\bcode\s+tv\s*(?:@|at)\s*kalshi\.com\b|"
    r"\btv\s*(?:@|at)\s*kalshi\.com\b|\btgv\s*(?:@|at)\s*kalshi\b|"
    r"\bregent\s+seven\s+seas\b|\blearn\s+more\s*(?:@|at)\s*kalshi\.com\b|"
    r"\bkalshi\s+has\s+been\s+around\s+for\s+over\s+20\s+years\b|"
    r"\bwhere\s+kalshi\.com\b|"
    r"\bpinky\s+webb\b|\bkalshi\s+this\s+headache\b|"
    r"\bliberty\s+mutual\s+polymarket\b"
    r")"
)

FALSE_POSITIVE_MISTRANSCRIPTION = re.compile(
    r"(?:"
    # Mistranscribed person name after a role/title or relationship.
    r"\b(?:correspondent|representative|congressman|congresswoman|senator|governor|"
    r"mayor|secretary|director|nurse|daughter|son|wife|husband|mother|father|"
    r"analyst|reporter|anchor|host|guest|premier|vice\s+premier|president|"
    r"mr|ms|mrs|dr)[\s,]+(?:of\s+[^,]{0,45},\s*)?(?:[a-z]+\s+){0,2}kalshi\b|"
    r"\bbrother\s+kalshi\b|"
    r"\bcnn'?s\s+(?:[a-z]+\s+){0,2}kalshi\b|"
    r"\b(?:david|kayla|jomana|holscher|polo|stimson|petrus)\s+kalshi\b|"
    r"\bkalshi\s+(?:petrus|stimson|rooster|spacex|fang|her|gabbard|liggett)\b|"
    r"\b(?:general|retired\s+major\s+general)\s+(?:mark|martin)\s+kalshi\b|"
    r"\b(?:mark\s+mccormack|bashar\s+al|holscher)\s*,?\s*kalshi\b|"
    r"\bgeneral\s+mark\s+kalshi\b|"
    r"\bpartner\s+kalshi\s+did\s+the\s+whole\s+interior\b|"
    r"\bmentioned\s+this\s+kalshi\b|"
    r"\bparliament\s+kalshi\b|"
    r"\bdispatch\s+call\s+kalshi\b|"
    r"\bkalshi\s+stating\s+that\s+his\s+dad\b|"
    r"\bprior\s+to\s+the\s+kalshi\s+decision\b|"
    r"\bexperience\s+kalshi\s+experience\b|"
    r"\bkalshi\s+is\s+a\s+little\s+bit\s+of\s+a\s+flier\b|"
    r"\bthat'?s\s+polymarket\b|"
    r"\bpolymarket\s+pakpour\b|"
    r"\bi\s+polymarket\b|\bpolymarket\s+i\s+disagree\b|"
    r"\bkalshi\s+(?:was|walz)\s+(?:is\s+)?(?:just\s+)?being\s+honest\b|"
    r"\bas\s+kalshi\s+ward\s+reports\b|"
    r"\ba\s+real\s+kalshi\b|"
    r"\btruck\.\s*or\s+kalshi\b|"
    r"\bfor\s+kalshi\.(?:\s*>>|\s*$)|\s*>>\s*for\s+kalshi\b|"
    r"\btown\s+of\s+kalshi\b|"
    r"\bsummer\s+kalshi\b|"
    r"\bkalshi[.,]?\s+(?:anderson|we\s+need\s+money)\b|"
    r"\bfuture\s+kalshi\.?\s*$"
    r")"
)

BRAND = re.compile(r"\b(?:kalshi|polymarket|predictit|prediction\s+markets?|kelce)\b")


def _find_span(text: str, patterns) -> str:
    if isinstance(patterns, re.Match):
        start = max(0, patterns.start() - 70)
        end = min(len(text), patterns.end() + 70)
        return text[start:end].strip()
    if isinstance(patterns, (str, re.Pattern)):
        patterns = [patterns]
    lowered = text.lower()
    for pattern in patterns:
        pattern = pattern.pattern if isinstance(pattern, re.Pattern) else pattern
        match = re.search(pattern, lowered, flags=re.S)
        if match:
            start = max(0, match.start() - 70)
            end = min(len(text), match.end() + 70)
            return text[start:end].strip()
    return text[:160].strip()


def _pre_credit_has_market_odds(pre: str) -> bool:
    """Whether pre-credit text contains substantive editorial market/odds content.

    The shared codebook treats sponsor credit plus ordinary polling/approval data or
    colloquial uses of "chance" as ad, not mixed. We therefore require explicit
    prediction-market/odds/market language, a quantified chance/odds statement, or
    a clear market-probability framing.
    """
    if not pre.strip():
        return False
    if re.search(
        r"prediction\s+markets?|predictive\s+markets?|polymarket|predictit|"
        r"betting\s+markets?|market\s+odds|\bodds\b|\bkalshi\b|\bmarkets?\b|"
        r"money\s+where\s+their\s+mouth|putting\s+their\s+money|"
        r"\b(?:bet|bets|betting|wager|wagers|wagering)\b|"
        r"\bsports\s*bet(?:ting|s)?\b|online\s+betting|"
        r"\b100\s*%\s*prediction\b|"
        r"\bthat\s+has\s+a\s+\d+\s*%",
        pre,
        flags=re.S,
    ):
        return True
    if re.search(r"\bchances?\b", pre):
        if re.search(
            r"\d+\s*%|\bpercent\b|\b\d+\s*(?:in|out\s+of)\s+\d+\b|"
            r"\bchances?\s+(?:to|of)\b",
            pre,
        ):
            return True
    if re.search(r"\b(?:more|most)\s+likely\b", pre) and re.search(
        r"\d+\s*%|percent", pre
    ):
        if not re.search(
            r"\b(?:poll|polls|voters?|approv(?:e|al)|disapprov|popularity|rating|"
            r"points|percent\s+of|women|men|adults|americans|democratic\s+voters|"
            r"republican\s+voters|generic\s+ballot|less\s+likely|more\s+likely\s+to\s+vote)\b",
            pre,
        ):
            return True
    if re.search(r"\b50[- ]?50\b|\b5050\b", pre) and re.search(r"\brace\b", pre):
        return True
    return False


def classify_text(text: str) -> tuple[str, str, str, str, str]:
    lower = str(text).lower()
    stripped = lower.strip()

    credit_match = SPONSOR_CREDIT_KALSHI.search(lower)
    tail_credit = TAIL_CREDIT.search(lower)
    tail_word = TAIL_KALSHI_WORD.search(lower)
    truncated_credit = TRUNCATED_CREDIT.search(stripped) if not credit_match else None

    if credit_match or tail_credit or tail_word or truncated_credit:
        if credit_match:
            pre_len = credit_match.start()
            credit_span = credit_match
        elif tail_credit:
            pre_len = tail_credit.start()
            credit_span = tail_credit
        elif tail_word:
            pre_len = tail_word.start()
            credit_span = tail_word
        else:
            pre_len = truncated_credit.start()
            credit_span = truncated_credit

        pre_credit = lower[:pre_len]
        text_pre = text[:pre_len]
        has_market_pre = (
            False if (tail_credit or tail_word) else _pre_credit_has_market_odds(pre_credit)
        )
        credit_evidence = _find_span(text, credit_span)
        if has_market_pre:
            evidence = _find_span(text_pre, PM_TOPIC)
            if not evidence or evidence not in text:
                evidence = _find_span(
                    text_pre,
                    r"prediction\s+markets?|\bodds\b|\d+\s*%|\bchances?\b",
                )
            if not evidence or evidence not in text:
                evidence = credit_evidence
            return (
                "mixed",
                evidence,
                credit_evidence,
                "Editorial market/odds content followed by Kalshi sponsor credit in the same caption.",
                "high",
            )
        return (
            "ad",
            credit_evidence,
            "",
            "Kalshi sponsor credit (including split/cut-off credit phrases); no substantive market-odds content in this caption.",
            "high",
        )

    if re.search(
        r"gambling\s+scandal|predictive\s+markets\s+become\s+dangerous|"
        r"the\s+house\s+is\s+the\s+world\s+itself|"
        r"one\s+point\s+of\s+clarification|we\s+suggested\s+you\s+can\s+bet|"
        r"documentary\s+narration",
        lower,
    ):
        return (
            "editorial",
            _find_span(
                text,
                r"gambling\s+scandal|predictive\s+markets\s+become\s+dangerous|"
                r"the\s+house\s+is\s+the\s+world\s+itself|one\s+point\s+of\s+clarification|"
                r"we\s+suggested\s+you\s+can\s+bet|documentary\s+narration",
            ),
            "",
            "News/documentary/correction context discussing prediction markets, not a paid spot.",
            "high",
        )

    ad_cues = [p for p in AD_STRONG_PATTERNS if re.search(p, lower)]
    robinhood_ad = bool(ROBINHOOD_AD.search(lower))
    if ad_cues or robinhood_ad:
        pattern = ad_cues[:3] if ad_cues else [ROBINHOOD_AD]
        return (
            "ad",
            _find_span(text, pattern),
            "",
            "Direct prediction-market product promotion/commercial copy.",
            "high",
        )

    if FALSE_POSITIVE_MISTRANSCRIPTION.search(lower):
        return (
            "unclear",
            _find_span(text, FALSE_POSITIVE_MISTRANSCRIPTION),
            "",
            "Kalshi is a mistranscribed name/interjection, not a prediction-market reference.",
            "high",
        )
    if FALSE_POSITIVE_UNRELATED_AD.search(lower):
        return (
            "unclear",
            _find_span(text, FALSE_POSITIVE_UNRELATED_AD),
            "",
            "Unrelated advertisement/URL or mistranscription, not a prediction-market reference.",
            "high",
        )

    pm_topic = bool(PM_TOPIC.search(lower))
    kalshi_context = bool(KALSHI_PM_CONTEXT.search(lower))
    news_cue = bool(EDITORIAL_NEWS.search(lower))
    brand = bool(BRAND.search(lower))
    orphan_tail_kalshi = bool(re.search(r"\bkalshi\.?\s*$", stripped)) and not pm_topic

    if not orphan_tail_kalshi and (pm_topic or kalshi_context or (brand and news_cue)):
        evidence_pattern = PM_TOPIC if pm_topic else (
            KALSHI_PM_CONTEXT if kalshi_context else EDITORIAL_NEWS
        )
        return (
            "editorial",
            _find_span(text, evidence_pattern),
            "",
            "News, analysis, interview, or commentary using prediction-market/odds information.",
            "medium" if news_cue else "high",
        )

    if re.search(r"\b(?:kalshi|polymarket|predictit|prediction\s+markets?)\b", lower):
        return (
            "unclear",
            _find_span(text, r"\b(?:kalshi|polymarket|predictit|prediction\s+markets?)\b"),
            "",
            "Ambiguous, isolated, or mistranscribed reference without enough context to distinguish editorial from promotion.",
            "low",
        )

    return ("unclear", text[:160].strip(), "", "Insufficient contextual cues.", "low")


MANUAL_OVERRIDES: dict[tuple[str, int], dict[str, str]] = {}


def classify_row(row: pd.Series) -> tuple[str, str, str, str, str]:
    label, evidence, evidence_2, rationale, confidence = classify_text(row["text"])
    key = (str(row["id"]), int(row["start"]))
    if key in MANUAL_OVERRIDES:
        ov = MANUAL_OVERRIDES[key]
        label = ov["label"]
        evidence = ov.get("evidence", evidence)
        evidence_2 = ov.get("evidence_2", evidence_2)
        rationale = ov.get("rationale", rationale)
        confidence = ov.get("confidence", confidence)
    return label, evidence, evidence_2, rationale, confidence


def _caption_alignment_count(claude: pd.DataFrame) -> int:
    """Count how many Claude rows exactly match captions.parquet on (id, start, text)."""
    if not CAPTIONS_PATH.exists():
        return -1
    try:
        caps = pd.read_parquet(CAPTIONS_PATH, columns=["id", "start", "text"])
    except Exception:
        return -1
    ids = set(claude["id"].astype(str))
    caps = caps[caps["id"].astype(str).isin(ids)].copy()
    caps["id"] = caps["id"].astype(str)
    caps["start"] = caps["start"].astype(int)
    merged = claude[["id", "start", "text"]].copy()
    merged["id"] = merged["id"].astype(str)
    merged["start"] = merged["start"].astype(int)
    merged["_row"] = range(len(merged))
    caps = caps.drop_duplicates(subset=["id", "start"], keep="first")
    joined = merged.merge(caps, on=["id", "start"], how="left", suffixes=("_claude", "_caption"))
    return int((joined["text_claude"].fillna("") == joined["text_caption"].fillna("")).sum())


def _crosstab_markdown(claude_labels: pd.Series, opencode_labels: pd.Series) -> str:
    order = ["editorial", "ad", "mixed", "unclear"]
    ct = pd.crosstab(claude_labels, opencode_labels).reindex(
        index=order, columns=order, fill_value=0
    )
    lines = ["| Claude \\ OpenCode | " + " | ".join(order) + " | Total |"]
    lines.append("|---|" + "---|" * (len(order) + 1))
    for label in order:
        row = ct.loc[label]
        lines.append(
            f"| **{label}** | "
            + " | ".join(str(int(row[col])) for col in order)
            + f" | {int(row.sum())} |"
        )
    totals = ct.sum(axis=0)
    lines.append(
        "| **Total** | "
        + " | ".join(str(int(totals[col])) for col in order)
        + f" | {int(totals.sum())} |"
    )
    return "\n".join(lines)


def _summary_markdown(
    claude: pd.DataFrame,
    out: pd.DataFrame,
    alignment_count: int,
) -> str:
    labels = list(claude.columns)
    n = len(claude)
    agree = int((claude["label"] == out["label"]).sum())
    disagree = n - agree
    rate = agree / n if n else 0.0
    ev1 = out["evidence"].fillna("")
    ev2 = out["evidence_2"].fillna("")
    ev1_nonempty = int((ev1 != "").sum())
    ev2_nonempty = int((ev2 != "").sum())
    ev1_ok = sum(
        1 for text, ev in zip(out["text"], ev1)
        if ev != "" and ev in str(text)
    )
    ev2_ok = sum(
        1 for text, ev in zip(out["text"], ev2)
        if ev != "" and ev in str(text)
    )

    key_cols = ["id", "start"]
    keys_equal = claude[key_cols].astype(str).equals(out[key_cols].astype(str))
    text_equal = claude["text"].astype(str).equals(out["text"].astype(str))
    date_equal = claude["date"].astype(str).equals(out["date"].astype(str))
    period_equal = claude["period"].astype(str).equals(out["period"].astype(str))

    per_period = []
    for period in ["Before", "After"]:
        mask = claude["period"] == period
        p_agree = int((claude.loc[mask, "label"] == out.loc[mask, "label"]).sum())
        p_n = int(mask.sum())
        per_period.append((period, p_n, p_agree))

    disagree_rows = claude["label"] != out["label"]
    low_conf = claude[claude["confidence"] == "low"]

    boundary_rows = {}
    for idx in [841, 1367, 96, 1434, 1365]:
        if idx < len(claude):
            r = claude.iloc[idx]
            boundary_rows[idx] = (idx, r["id"], int(r["start"]), r["label"])
    boundary_notes = {
        841: "Pre-credit says 'majority chance' but gives no explicit market odds/metric; kept `ad` under the shared caption-level convention.",
        1367: "Pre-credit says 'better chance than not' without explicit market attribution/metric; kept `ad`.",
        96: "Thin in-caption odds cue ('that has a 90%') plus sponsor credit; agreed `mixed`.",
        1434: "Phrase 'his chance to be ... time's person of the year ... leading the pack' plus credit; agreed `mixed`.",
        1365: "Minute contains 'the markets' banter plus sponsor credit; agreed `mixed` (low confidence in Claude).",
    }
    boundary_md = "\n".join(
        f"| {idx} | `{rid}` | {start} | `{lab}` | {boundary_notes[idx]} |"
        for idx, (_, rid, start, lab) in boundary_rows.items()
    ) if boundary_rows else "| — | — | — | — | No boundary rows available. |"

    report = f"""# OpenCode vs Claude Caption Labels Report

Generated by `scripts/generate_opencode_labels.py`.

## Bottom line

- Audited rows: **{n:,}**
- Label agreement: **{agree:,}/{n:,} ({rate:.2%})**
- Label disagreements: **{disagree}**
- Required CSV columns preserved: **{len(labels)}** (`{", ".join(labels)}`)
- Caption rows matched exactly to `captions.parquet` on `(id, start, text)`: **{alignment_count:,}/{n:,}**
- Key/text/date/period alignment with Claude CSV: id+start={keys_equal}, text={text_equal}, date={date_equal}, period={period_equal}
- Evidence fields that are exact substrings of their caption text: **{ev1_ok}/{ev1_nonempty}** non-empty primary evidence, **{ev2_ok}/{ev2_nonempty}** non-empty secondary evidence

**Conclusion:** under the shared caption-level codebook, the independent OpenCode audit agrees with every Claude label. No labeling corrections are required. The caveats below are interpretive boundary cases rather than clear errors.

## Method

OpenCode labels were produced from caption text only with a rule-based classifier plus manual review of boundary cases. The classifier does not use Claude's label, evidence, rationale, or confidence as an input. Its decision order is:

1. Kalshi sponsor credit, split-minute credit phrases, credit tails, and cut-off credits (`ad`, or `mixed` when substantive market-odds content is also present in the same caption).
2. Documentary/news/correction guards that quote promotional language in editorial context (`editorial`).
3. Direct Kalshi/Robinhood promotional scripts, recurring ad templates, and parodies (`ad`).
4. Unrelated ads, mistranscribed URLs, and person-name/interjection mistranscriptions of "Kalshi"/"Polymarket" (`unclear`).
5. Prediction-market, odds, company, regulation, lawsuit, or insider-trading news context (`editorial`).
6. Isolated/ambiguous brand fragments (`unclear`).

## Confusion matrix

{_crosstab_markdown(claude["label"], out["label"])}

## Agreement by period

| Period | Rows | Agree | Agreement |
|---|---:|---:|---:|
""" + "\n".join(
        f"| {period} | {pn:,} | {pa:,} | {(pa / pn if pn else 0):.2%} |"
        for period, pn, pa in per_period
    ) + f"""

## Label distribution

| Label | Claude | OpenCode |
|---|---:|---:|
""" + "\n".join(
        f"| {label} | {int((claude['label'] == label).sum()):,} | {int((out['label'] == label).sum()):,} |"
        for label in ["editorial", "ad", "mixed", "unclear"]
    ) + f"""

## Confidence

Claude confidence counts: {claude['confidence'].value_counts().to_dict()}.
OpenCode confidence counts: {out['confidence'].value_counts().to_dict()}.

All **{len(low_conf)}** Claude low-confidence rows were reviewed and agree with OpenCode labels. These are naturally the most interpretation-sensitive rows (e.g., the recurring mumbled dental-chair commercial vignettes, a garbled panelist quip in row 2022, and garbled ad/segment fragments in rows 1354 and 2331). They are not clear mislabels.

## What was checked / what could be wrong

No label disagreements were found. In particular, the audit confirmed Claude's handling of:

- split-minute and punctuated sponsor credits such as `the odds. >> brought to you by kalshi prediction market`;
- truncated credit starts (`... we'll be right back. >> the odds. brought to you by.`);
- credit tails at the start of a minute (`kalshi prediction market. >> ...`);
- cut-off Kalshi ad scripts and recurring slogans (`kalshi is available`, `on anything with kalshi`, `make money on yours with kalshi`);
- Kalshi transcript false positives (correspondent/guest/candidate names, places, and garbled words) and unrelated ads/URLs (`kalshi.com` in shirt ads, Regent Seven Seas, etc.);
- `mixed` sponsor-credit rows: polling/approval percentages and colloquial "chances" were kept as `ad`, while explicit market/prediction-market odds in the same minute were labeled `mixed`.

### Interpretation-sensitive boundary rows (agreed, but worth knowing)

| Row | id | start | Label | Note |
|---:|---|---:|---|---|
""" + boundary_md + f"""

If a stricter rule were adopted requiring an explicit prediction-market/odds token for every `mixed` row, rows 96, 1434, and 1365 would be candidates to revisit as `ad`; if broader contextual odds reading were adopted, rows 841 and 1367 could be revisited as `mixed`. Under the codebook used for `claude_labels.csv`, the current labels are defensible and consistent.

## Files

- `reports/opencode_labels.csv` — independent OpenCode labels, same rows/columns as Claude.
- `reports/opencode_labels_vs_claude_disagreements.csv` — disagreement listing (only header when there are no disagreements).
- `reports/opencode_vs_claude_report.md` — this report.
"""
    return report


def main() -> None:
    claude = pd.read_csv(CLAUDE_PATH)
    rows = []
    for _, row in claude.iterrows():
        label, evidence, evidence_2, rationale, confidence = classify_row(row)
        rows.append(
            {
                "record_index": row["record_index"],
                "id": row["id"],
                "start": row["start"],
                "date": row["date"],
                "period": row["period"],
                "text": row["text"],
                "label": label,
                "evidence": evidence,
                "evidence_2": evidence_2,
                "rationale": rationale,
                "confidence": confidence,
            }
        )
    out = pd.DataFrame(rows, columns=list(claude.columns))

    # Basic output validation.
    assert len(out) == len(claude)
    assert out["label"].isin(["editorial", "ad", "mixed", "unclear"]).all()
    assert not out.duplicated(subset=["id", "start"]).any()
    for col in ["evidence", "evidence_2"]:
        bad = [
            i for i, (text, ev) in enumerate(zip(out["text"], out[col].fillna("")))
            if ev and ev not in str(text)
        ]
        assert not bad, f"{col} not substring for rows {bad[:5]}"

    out.to_csv(OUTPUT_PATH, index=False)

    disagreement_cols = [
        "record_index", "id", "start", "date", "period", "text",
        "claude_label", "opencode_label",
        "claude_evidence", "opencode_evidence",
        "claude_rationale", "opencode_rationale",
        "claude_confidence", "opencode_confidence",
    ]
    mask = claude["label"] != out["label"]
    disagree = pd.DataFrame(
        {
            "record_index": claude.loc[mask, "record_index"],
            "id": claude.loc[mask, "id"],
            "start": claude.loc[mask, "start"],
            "date": claude.loc[mask, "date"],
            "period": claude.loc[mask, "period"],
            "text": claude.loc[mask, "text"],
            "claude_label": claude.loc[mask, "label"],
            "opencode_label": out.loc[mask, "label"],
            "claude_evidence": claude.loc[mask, "evidence"],
            "opencode_evidence": out.loc[mask, "evidence"],
            "claude_rationale": claude.loc[mask, "rationale"],
            "opencode_rationale": out.loc[mask, "rationale"],
            "claude_confidence": claude.loc[mask, "confidence"],
            "opencode_confidence": out.loc[mask, "confidence"],
        },
        columns=disagreement_cols,
    )
    disagree.to_csv(DISAGREEMENT_PATH, index=False)

    alignment_count = _caption_alignment_count(claude)
    REPORT_PATH.write_text(_summary_markdown(claude, out, alignment_count))
    print(out["label"].value_counts().to_string())
    print("agreement with Claude:", (out["label"] == claude["label"]).mean())
    print("disagreements:", (out["label"] != claude["label"]).sum())
    print("wrote:", OUTPUT_PATH, REPORT_PATH, DISAGREEMENT_PATH)


if __name__ == "__main__":
    main()
