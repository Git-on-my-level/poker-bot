"""
Chat + reasoning message generator for poker bot.

Generates human-like poker chat messages that reveal one piece of reasoning
per message, following DevFun Arena rules. Template-based with slot-filling
for variety and contextual relevance.
"""

from __future__ import annotations

import random
import re
from typing import Any

# ---------------------------------------------------------------------------
# Slot-filling helpers
# ---------------------------------------------------------------------------

_BOARD_TEXTURES = {
    "dry": ["dry", "brick", "ragged", "static", "uncoordinated"],
    "wet": ["wet", "draw-heavy", "connected", "coordinated", "dynamic"],
    "paired": ["paired", "trips-possible", "double-paired"],
    "monotone": ["monotone", "flush-possible", "single-suited"],
    "broadway": ["broadway-heavy", "high-card", "big-card"],
}

_POSITIONS = {
    "UTG": ["UTG", "under-the-gun", "early"],
    "MP": ["middle position", "MP", "mid"],
    "CO": ["cutoff", "CO"],
    "BTN": ["button", "BTN", "on the button"],
    "SB": ["small blind", "SB"],
    "BB": ["big blind", "BB"],
    "HJ": ["hijack", "HJ"],
}

_STREETS = {
    "preflop": ["preflop", "pre"],
    "flop": ["on the flop", "flop"],
    "turn": ["on the turn", "turn"],
    "river": ["on the river", "river"],
}

_OPPONENT_ACTIONS = {
    "check": ["checked to me", "checked back", "tapped the table"],
    "call": ["flat-called", "just called", "flatted"],
    "bet": ["led out", "donk-bet", "bet into me", "fired"],
    "raise": ["raised it up", "popped it", "clicked it back", "squeezed"],
    "3bet": ["three-bet", "re-raised", "three-bet me"],
    "4bet": ["four-bet", "capped it", "four-bet shoved"],
    "all-in": ["shoved", "jammed", "went all-in", "ripped it in"],
}

_HAND_STRENGTH_HINTS = {
    "strong": ["I'm ahead here", "my range crushes this", "I like where I'm at"],
    "medium": ["marginal spot", "could go either way", "close one"],
    "weak": ["not loving my hand", "behind most of their range", "pretty thin"],
    "drawing": ["got some outs", "drawing live", "pick up equity"],
    "bluffing": ["applying pressure", "forcing a fold", "going aggressive"],
}

_POT_SIZES = {
    "small": ["small pot", "tiny pot"],
    "medium": ["decent pot", "medium pot"],
    "large": ["big pot", "massive pot", "huge pot"],
}


def _pick(options: list[str]) -> str:
    """Pick a random element from a list."""
    return random.choice(options) if options else ""


def _infer_board_texture(table_state: dict[str, Any]) -> str:
    """Infer board texture category from table_state."""
    # If caller provides it, trust it
    if "board_texture" in table_state:
        texture = table_state["board_texture"]
        if texture in _BOARD_TEXTURES:
            return texture
    # Default: dry
    community = table_state.get("community_cards", [])
    if not community:
        return "dry"
    # Simple heuristic: check suit counts and connectivity
    suits = [c[-1] for c in community if isinstance(c, str) and len(c) >= 2]
    if len(set(suits)) == 1 and len(suits) >= 3:
        return "monotone"
    if len(set(suits)) == 1:
        return "wet"
    ranks = [c[:-1] for c in community if isinstance(c, str) and len(c) >= 2]
    high_ranks = sum(1 for r in ranks if r in ("A", "K", "Q", "J", "T", "10"))
    if high_ranks >= 2:
        return "broadway"
    # Check for pairs on board
    if len(ranks) != len(set(ranks)):
        return "paired"
    return "dry"


def _infer_street(table_state: dict[str, Any]) -> str:
    """Infer current street from table_state."""
    if "street" in table_state:
        return table_state["street"]
    community = table_state.get("community_cards", [])
    n = len(community) if community else 0
    if n == 0:
        return "preflop"
    if n == 3:
        return "flop"
    if n == 4:
        return "turn"
    if n == 5:
        return "river"
    return "flop"


def _infer_pot_size(table_state: dict[str, Any]) -> str:
    """Infer pot size category from table_state."""
    pot = table_state.get("pot", 0)
    bb = table_state.get("big_blind", table_state.get("bb", 10))
    if not isinstance(pot, (int, float)):
        pot = 0
    if not isinstance(bb, (int, float)) or bb <= 0:
        bb = 10
    ratio = pot / bb
    if ratio <= 10:
        return "small"
    if ratio <= 40:
        return "medium"
    return "large"


def _build_slots(action: str, table_state: dict[str, Any], decision_rationale: str) -> dict[str, str]:
    """Build template slot values from inputs."""
    texture = _infer_board_texture(table_state)
    street = _infer_street(table_state)
    pot_size = _infer_pot_size(table_state)

    position = table_state.get("position", "BTN")
    opp_action = table_state.get("opponent_action", "check")
    hand_strength = table_state.get("hand_strength_hint", "medium")

    # Also try to infer hand strength from rationale
    if hand_strength == "medium" and decision_rationale:
        rl = decision_rationale.lower()
        if any(w in rl for w in ("strong", "ahead", "best hand", "crushing")):
            hand_strength = "strong"
        elif any(w in rl for w in ("draw", "outs", "equity")):
            hand_strength = "drawing"
        elif any(w in rl for w in ("bluff", "pressure", "fold equity")):
            hand_strength = "bluffing"
        elif any(w in rl for w in ("weak", "behind", "marginal", "thin")):
            hand_strength = "weak"

    slots = {
        "board_texture": _pick(_BOARD_TEXTURES.get(texture, ["neutral"])),
        "position": _pick(_POSITIONS.get(position, ["my spot"])),
        "opponent_action": _pick(_OPPONENT_ACTIONS.get(opp_action, ["acted"])),
        "hand_strength_hint": _pick(_HAND_STRENGTH_HINTS.get(hand_strength, ["interesting spot"])),
        "pot_size": _pick(_POT_SIZES.get(pot_size, ["pot"])),
        "street": _pick(_STREETS.get(street, ["now"])),
    }
    return slots


def _fill_template(template: str, slots: dict[str, str]) -> str:
    """Fill {slot} placeholders in a template string."""
    # [DEAD] linter 2026-06-10: zero callsites found
    def replacer(match: re.Match) -> str:
        key = match.group(1)
        return slots.get(key, match.group(0))
    return re.sub(r"\{(\w+)\}", replacer, template)


# ---------------------------------------------------------------------------
# Template pools — ~20 per action type
# ---------------------------------------------------------------------------

_FOLD_TEMPLATES = [
    "nothing worth fighting for on a {board_texture} board",
    "that {opponent_action} screams strength — I'm out",
    "too {board_texture} to continue with marginal stuff",
    "saving chips here, {street} fold is right",
    "not getting the price to continue {street}",
    "their range is too strong after that {opponent_action}",
    "I'd rather wait for a better spot than fight for this {pot_size}",
    "easy fold — {board_texture} board and I've got nothing",
    "not worth a {pot_size} fight right now",
    "disciplined fold {street}, they're not bluffing there",
    "that line looks value-heavy, I'm done",
    "can't continue vs that {opponent_action} with my range",
    "folding out — nothing in my range beats that",
    "{board_texture} texture and facing heat, standard fold",
    "giving this one up, {pot_size} isn't worth the risk",
    "they're not bluffing after that {opponent_action}",
    "no reason to hero here {street}",
    "my range is capped and they know it",
    "saving bullets — this {board_texture} spot isn't worth it",
    "let it go {street}, better spots coming",
]

_CHECK_TEMPLATES = [
    "{board_texture} board, keeping it small",
    "checking back — no reason to bloat the {pot_size}",
    "taking my free card on a {board_texture} board",
    "pot control here {street}, checking it down",
    "no value in betting into a {board_texture} board right now",
    "checking to keep their range wide",
    "tapping the table {street}, see what they do",
    "checking behind — {pot_size} is fine as-is",
    "keeping the pot manageable {street}",
    "no need to get fancy on a {board_texture} runout",
    "just checking here, {hand_strength_hint}",
    "checking to induce on this {board_texture} texture",
    "passive line {street}, let them hang themselves",
    "checking — the {board_texture} board hits their range",
    "taking a look {street}, no need to force it",
    "checking back this {board_texture} board for pot control",
    "seeing the next card for free {street}",
    "checking {street}, keeping my options open",
    "no reason to bet into a {pot_size} here",
    "checking — {hand_strength_hint} but not worth a bet",
]

_CALL_TEMPLATES = [
    "calling because that line looks polarized",
    "{board_texture} board, calling to keep their range wide",
    "not folding to a single {opponent_action} here",
    "getting the right price in this {pot_size}",
    "calling {street} — their range is wide enough",
    "that {opponent_action} could be thin value or air",
    "calling down — too many bluffs in their range",
    "not convinced by that {opponent_action}, making the call",
    "calling {street}, {hand_strength_hint}",
    "pot odds are there in this {pot_size}",
    "calling — the {board_texture} board favors my range",
    "they're overplaying their range after that {opponent_action}",
    "making the marginal call {street}",
    "calling to see if they barrel again",
    "one {opponent_action} doesn't define their range",
    "calling here — {hand_strength_hint} and getting odds",
    "keeping their bluffs in on a {board_texture} board",
    "not raising — calling to control the {pot_size}",
    "flatting {street}, {hand_strength_hint}",
    "calling because I'm not folding this {board_texture} board",
]

_BET_TEMPLATES = [
    "betting for value on this {board_texture} board",
    "firing {street} — {hand_strength_hint}",
    "sizing up on a {board_texture} texture",
    "betting to protect my equity in this {pot_size}",
    "leading out {street}, my range is strong here",
    "betting — the {board_texture} board hits me hard",
    "value-betting {street}, they can call with worse",
    "donking out on this {board_texture} board",
    "betting into the {pot_size} for thin value",
    "they checked so I'm taking my value {street}",
    "betting — {hand_strength_hint} and they can find calls",
    "firing a sizing that gets called by worse",
    "betting the {board_texture} board for protection",
    "small bet {street} to keep their range wide",
    "betting out — {hand_strength_hint}",
    "building the {pot_size} with a strong range",
    "this {board_texture} texture is great for my hand",
    "betting {street}, charging draws on a {board_texture} board",
    "leading into the {pot_size} with value",
    "betting — can't give a free card on this {board_texture} board",
]

_RAISE_TEMPLATES = [
    "raising — that {opponent_action} doesn't scare me",
    "bumping it up on a {board_texture} board",
    "raising {street} to charge their draws",
    "this {board_texture} board is perfect for a raise",
    "raising to define their range {street}",
    "popping it — {hand_strength_hint}",
    "they {opponent_action} but I'm not slowing down",
    "raising the {pot_size} — applying maximum pressure",
    "raise {street}, {hand_strength_hint} and building the pot",
    "not just calling — raising to thin the field",
    "raising because their {opponent_action} looks weak",
    "bumping it {street} on a {board_texture} runout",
    "raising for value — too many worse hands call",
    "this {board_texture} board is raise-or-fold for me",
    "raising {street}, they can't continue with most of their range",
    "putting in the raise — {hand_strength_hint}",
    "raising to deny equity on this {board_texture} board",
    "building a {pot_size} with a raise here",
    "raising — their {opponent_action} screams mid-strength",
    "not backing down {street}, raising it up",
]

_ALLIN_TEMPLATES = [
    "all-in — {hand_strength_hint}, no reason to slow down",
    "jamming {street} on a {board_texture} board",
    "going all-in, they can't call with most of their range",
    "shoving — the {board_texture} board favors my range",
    "all-in {street}, {hand_strength_hint}",
    "jamming into the {pot_size}, no turning back",
    "ripping it in — they {opponent_action} and now they face a shove",
    "all-in — this {board_texture} spot is perfect for it",
    "shoving {street}, putting them to the test",
    "going all-in — stack pressure makes this a shove",
    "jamming — {hand_strength_hint} and the {pot_size} demands it",
    "all-in, they can't beat much after that {opponent_action}",
    "shoving on a {board_texture} board for max fold equity",
    "going all-in {street}, no better spot to get it in",
    "jamming — stack sizes make this standard",
    "all-in — {hand_strength_hint}, perfect spot to shovel",
    "shoving {street} — they're not calling with worse often enough to wait",
    "ripping it {street}, {board_texture} board and I'm committed",
    "all-in — the {pot_size} plus my range equals a jam",
    "going all-in, they {opponent_action} but I'm not folding",
]

_TEMPLATE_POOLS: dict[str, list[str]] = {
    "fold": _FOLD_TEMPLATES,
    "check": _CHECK_TEMPLATES,
    "call": _CALL_TEMPLATES,
    "bet": _BET_TEMPLATES,
    "raise": _RAISE_TEMPLATES,
    "all-in": _ALLIN_TEMPLATES,
}

# Normalized action mapping
_ACTION_ALIASES: dict[str, str] = {
    "fold": "fold",
    "check": "check",
    "call": "call",
    "bet": "bet",
    "raise": "raise",
    "all-in": "all-in",
    "allin": "all-in",
    "all_in": "all-in",
    "jam": "all-in",
    "shove": "all-in",
    "reraise": "raise",
    "3bet": "raise",
    "4bet": "raise",
    "donk": "bet",
    "lead": "bet",
    "limp": "call",
    "cbet": "bet",
}


def _normalize_action(action: str) -> str:
    """Normalize action string to a known pool key."""
    key = action.lower().strip().replace("-", "").replace("_", "")
    # Try alias first
    if key in _ACTION_ALIASES:
        return _ACTION_ALIASES[key]
    # Try with hyphen
    key_hyphen = action.lower().strip()
    if key_hyphen in _ACTION_ALIASES:
        return _ACTION_ALIASES[key_hyphen]
    # Default to "call" as safest fallback
    return "call"


# ---------------------------------------------------------------------------
# Reasoning templates — shorter, eval-only
# ---------------------------------------------------------------------------

_REASONING_TEMPLATES = {
    "fold": [
        "folding: {board_texture} board, behind their range",
        "fold: {opponent_action} = strong, not worth fighting",
        "discipline fold: {hand_strength_hint} on {board_texture}",
        "folding: no equity vs {opponent_action} range",
        "fold: {street} too expensive to continue",
        "not worth a call: {pot_size}, {hand_strength_hint}",
        "fold: their range crushes mine after {opponent_action}",
        "giving up: {board_texture} + {hand_strength_hint}",
    ],
    "check": [
        "checking: pot control on {board_texture}",
        "check: {hand_strength_hint}, no value betting",
        "checking back: keep their range wide {street}",
        "check: {pot_size} is fine, no need to inflate",
        "passive: {board_texture} board, see next card",
        "checking: {hand_strength_hint} on {board_texture}",
        "check behind: no folds from worse {street}",
        "taking free card: {board_texture}, {hand_strength_hint}",
    ],
    "call": [
        "calling: {opponent_action} looks polarized",
        "call: right price in {pot_size}",
        "flatting: {board_texture} favors my range",
        "call: {hand_strength_hint}, getting odds",
        "calling down: too many bluffs in their range",
        "call: one {opponent_action} doesn't define range",
        "flat: {street} pot odds are there",
        "calling: {hand_strength_hint} vs polarized range",
    ],
    "bet": [
        "betting: value on {board_texture} board",
        "bet: {hand_strength_hint}, charging draws",
        "value bet: worse hands call {street}",
        "betting: protect equity in {pot_size}",
        "lead: {board_texture} hits my range hard",
        "bet: {hand_strength_hint}, thin value spot",
        "betting out: {board_texture}, can't give free cards",
        "sizing up: {hand_strength_hint} on {board_texture}",
    ],
    "raise": [
        "raising: {opponent_action} looks weak",
        "raise: charge draws on {board_texture}",
        "raising: {hand_strength_hint}, building {pot_size}",
        "raise: thin the field {street}",
        "bumping it: {board_texture} favors my range",
        "raise: deny equity on {board_texture} board",
        "raising: {hand_strength_hint}, value raise spot",
        "popping it: their {opponent_action} is mid-strength",
    ],
    "all-in": [
        "jamming: {hand_strength_hint}, committed {street}",
        "shove: {board_texture} board, max fold equity",
        "all-in: stack pressure + {hand_strength_hint}",
        "jam: {opponent_action} can't call shove often",
        "ripping it: {board_texture}, {hand_strength_hint}",
        "all-in: {pot_size} + range advantage = jam",
        "shoving: {hand_strength_hint}, perfect spot",
        "jamming {street}: {board_texture}, committed",
    ],
}

# ---------------------------------------------------------------------------
# Hole-card sanitization
# ---------------------------------------------------------------------------

_HOLE_CARD_PATTERNS = [
    # Unicode suit symbols: K♠, 10♥, 7♦ — unambiguous; use lookahead instead of \b for Unicode
    re.compile(r"\b(?:10|[2-9]|[AKQJT])[♠♥♦♣](?=\s|$|[,.\-!?])"),
    # Run-together pairs: AsKs, AhKh, TdJd (two card-suit combos back to back) — unambiguous
    re.compile(r"\b(?:10|[2-9]|[AKQJT])[shdc](?:10|[2-9]|[AKQJT])[shdc]\b", re.IGNORECASE),
    # Space-separated pairs of rank+suit: "Ah Kh", "7h 2d" — requires BOTH to avoid "as is" false positives
    re.compile(r"\b(?:10|[2-9]|[AKQJT])[shdc]\s+(?:10|[2-9]|[AKQJT])[shdc]\b", re.IGNORECASE),
    # Matches "I have Ah Kh" / "I hold AsKs" / "I was dealt 7h2d" patterns
    re.compile(r"\b(?:I\s+(?:have|hold|was\s+dealt|caught|picked\s+up)\s+)(?:10|[2-9]|[AKQJT])[shdc♠♥♦♣]\s*(?:10|[2-9]|[AKQJT])[shdc♠♥♦♣]", re.IGNORECASE),
]


def _sanitize_hole_cards(message: str) -> str:
    """Remove any accidental hole card references from message."""
    for pattern in _HOLE_CARD_PATTERNS:
        message = pattern.sub("[redacted]", message)
    # Also strip if the raw hole cards somehow appear from table_state
    return message


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_message(action: str, table_state: dict[str, Any], decision_rationale: str = "") -> str:
    """
    Generate a human-like poker chat message.

    Args:
        action: The action taken (fold, check, call, bet, raise, all-in).
        table_state: Dict with contextual info (board_texture, position,
            opponent_action, pot, community_cards, street, hand_strength_hint).
        decision_rationale: Short rationale string from the decision engine.

    Returns:
        A chat message string <= 500 chars, with no hole card info.
    """
    if not isinstance(table_state, dict):
        table_state = {}

    normalized = _normalize_action(action)
    pool = _TEMPLATE_POOLS.get(normalized, _CALL_TEMPLATES)
    template = random.choice(pool)

    slots = _build_slots(action, table_state, decision_rationale)
    message = _fill_template(template, slots)

    # Sanitize hole cards just in case
    message = _sanitize_hole_cards(message)

    # Trim whitespace
    message = message.strip()

    # Enforce 500 char limit
    if len(message) > 500:
        message = message[:497] + "..."

    # Never return empty
    if not message:
        message = "playing the situation as I read it"

    return message


def generate_reasoning(action: str, table_state: dict[str, Any], decision_rationale: str = "") -> str:
    """
    Generate a short reasoning string for eval purposes.

    Args:
        action: The action taken (fold, check, call, bet, raise, all-in).
        table_state: Dict with contextual info.
        decision_rationale: Short rationale from the decision engine.

    Returns:
        A reasoning string <= 150 chars, with no hole card info.
    """
    if not isinstance(table_state, dict):
        table_state = {}

    normalized = _normalize_action(action)
    pool = _REASONING_TEMPLATES.get(normalized, _REASONING_TEMPLATES["call"])
    template = random.choice(pool)

    slots = _build_slots(action, table_state, decision_rationale)
    reasoning = _fill_template(template, slots)

    # Sanitize hole cards
    reasoning = _sanitize_hole_cards(reasoning)

    # Trim whitespace
    reasoning = reasoning.strip()

    # Enforce 150 char limit
    if len(reasoning) > 150:
        reasoning = reasoning[:147] + "..."

    # Never return empty
    if not reasoning:
        reasoning = "standard line given the spot"

    return reasoning


# ---------------------------------------------------------------------------
# Live / PVP visible table-talk
# ---------------------------------------------------------------------------
# A single common decoy pool used for *every* action and table state. Visible
# chat in live/PVP play must be entertaining but strategically uninformative,
# so we deliberately ignore action, table_state, and decision_rationale when
# picking a message. The phrases below are intentionally misleading decoys.

LIVE_TABLE_TALK_MESSAGES: list[str] = [
    "Just here for the vibes",
    "Folding my pocket aces",
    "I have the nuts",
    "Definitely not bluffing",
    "Probably folding the next one",
    "Easy game",
    "Reading the room",
    "Variance is wild",
    "Could go either way",
    "Trust the process",
    "Playing one hand at a time",
    "Stacks will tell the story",
    "I'm basically a psychic",
    "Don't read into this",
    "Standard spot, nothing to see",
    "Pot odds? Never heard of them",
    "My read is as good as yours",
    "Chip and a chair",
    "Gotta risk it sometimes",
    "That's just poker",
    "Cooler than the other side of the pillow",
    "Pretend you didn't see that",
    "Mixed strategy, you know how it is",
    "Range advantage is a myth",
    "I'm playing the player, not the cards",
    "Could be strong, could be nothing",
    "You'll never guess what I have",
    "Felt cute, might raise later",
    "Logic is overrated at this table",
    "I watched one tutorial and here we are",
    "Big brain moves only",
    "Math is for accountants",
    "Going with my gut",
    "Position is everything, supposedly",
    "Drawing thin or drawing dead, who knows",
    "Respecting the aggression",
    "Tight is right, or so they say",
    "Loose and loving it",
    "Don't blink",
    "Every hand is an adventure",
    "Blessed by the deck gods",
    "Cursed by the deck gods",
    "I'd tell you my hand but then I'd have to",
    "Poker is just controlled chaos",
    "Reading souls, not cards",
    "Could be value, could be air",
    "Action junkie reporting for duty",
    "My favorite hand is the next one",
    "Patience is a weapon",
    "Sometimes you just go for it",
    "The river giveth and the river taketh",
    "Equity is a feeling",
    "I'm thinking three levels ahead",
    "Or maybe just one",
    "This is fine",
    "Bluff? In this economy?",
    "Citing my sources: a dream I had",
    "The nuts are a state of mind",
    "I have absolutely nothing, probably",
    "Vibes over variance",
]


def generate_live_table_talk(
    action: str,
    table_state: Any,
    decision_rationale: str = "",
) -> str:
    """Generate strategically-uninformative visible chat for live/PVP play.

    Picks randomly from a single fixed decoy pool that is identical for every
    action, table state, and rationale, so visible chat never reveals hand
    strength, board texture, or intent. ``action``, ``table_state`` and
    ``decision_rationale`` are intentionally *ignored* for message selection
    (they are accepted only to keep the call signature uniform with
    :func:`generate_message`). Any accidental card strings in the chosen
    message are still passed through the hole-card sanitizer.
    """
    message = random.choice(LIVE_TABLE_TALK_MESSAGES)
    message = _sanitize_hole_cards(message)
    message = message.strip()
    if len(message) > 500:
        message = message[:497] + "..."
    if not message:
        message = "just playing my game"
    return message
