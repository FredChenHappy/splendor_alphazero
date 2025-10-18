# test_take_actions_supply.py
from splendor_game import (
    SplendorGame, COLORS, GOLD,
    A_TAKE3_START, A_TAKE3_END,
    A_TAKE2D_START, A_TAKE2D_END,
    A_TAKE1D_START, A_TAKE1D_END,
)

def has_any(legal, start, end):
    return any(start <= a < end for a in legal)

def count_in(legal, start, end):
    return sum(1 for a in legal if start <= a < end)

def take_flags(legal):
    return {
        "TAKE3" : has_any(legal, A_TAKE3_START,  A_TAKE3_END),
        "TAKE2D": has_any(legal, A_TAKE2D_START, A_TAKE2D_END),
        "TAKE1D": has_any(legal, A_TAKE1D_START, A_TAKE1D_END),
        "n_TAKE3" : count_in(legal, A_TAKE3_START,  A_TAKE3_END),
        "n_TAKE2D": count_in(legal, A_TAKE2D_START, A_TAKE2D_END),
        "n_TAKE1D": count_in(legal, A_TAKE1D_START, A_TAKE1D_END),
    }

def set_colors(S, counts):
    S.bank[:COLORS] = counts
    S.bank[GOLD] = 0     # gold doesn’t affect TAKE-different legality

game = SplendorGame(seed=0)
S = game.initial_state()

# --- Case A: exactly 3 colors available (k=3) -> TAKE3 only
set_colors(S, [1,1,1,0,0])
legal = set(game.legal_actions(S))
fa = take_flags(legal)
print("k=3:", fa)
assert fa["TAKE3"] and not fa["TAKE2D"] and not fa["TAKE1D"]

# --- Case B: exactly 2 colors available (k=2) -> TAKE2D only (one specific pair)
set_colors(S, [2,1,0,0,0])  # two colors >0
legal = set(game.legal_actions(S))
fb = take_flags(legal)
print("k=2:", fb)
assert not fb["TAKE3"] and fb["TAKE2D"] and not fb["TAKE1D"]
# should be exactly one TAKE2D action (the pair that exists)
assert fb["n_TAKE2D"] == 1

# --- Case C: exactly 1 color available (k=1) -> TAKE1D only (that one color)
set_colors(S, [3,0,0,0,0])
legal = set(game.legal_actions(S))
fc = take_flags(legal)
print("k=1:", fc)
assert not fc["TAKE3"] and not fc["TAKE2D"] and fc["TAKE1D"]
# should be exactly one TAKE1D action (that color)
assert fc["n_TAKE1D"] == 1

print("✅ Supply-gating of take actions works as expected.")
