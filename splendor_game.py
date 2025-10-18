# splendor_game.py
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Optional
import numpy as np
import hashlib

# ----- Constants -----
COLORS = 5  # W,U,G,R,B  (no gold here)
GOLD = 5    # index for gold in tokens arrays of length 6
MAX_TOKENS_PER_PLAYER = 10
TOKENS_2P = 4
GOLD_BANK = 5
TIERS = 3
SLOTS_PER_TIER = 4
BOARD_SLOTS = TIERS * SLOTS_PER_TIER
RESERVED_MAX = 3
NOBLES_SHOW = 3

# Action layout (fixed)
A_TAKE3_START = 0                      # size 10
A_TAKE3_END   = A_TAKE3_START + 10
A_TAKE2_START = A_TAKE3_END            # size 5
A_TAKE2_END   = A_TAKE2_START + 5
A_RSV_UP_START= A_TAKE2_END            # reserve face-up 12
A_RSV_UP_END  = A_RSV_UP_START + BOARD_SLOTS
A_RSV_T_START = A_RSV_UP_END           # reserve from tier top 3
A_RSV_T_END   = A_RSV_T_START + TIERS
A_BUY_UP_START= A_RSV_T_END            # buy face-up 12
A_BUY_UP_END  = A_BUY_UP_START + BOARD_SLOTS
A_BUY_R_START = A_BUY_UP_END           # buy reserved up to 3
A_BUY_R_END   = A_BUY_R_START + RESERVED_MAX
A_DISCARD_START = A_BUY_R_END          # discard one token [5 colors + gold]
A_DISCARD_END   = A_DISCARD_START + 6
A_TAKE2D_START = A_DISCARD_END         # take 2 different colors (C(5,2)=10)
A_TAKE2D_END   = A_TAKE2D_START + 10

A_TAKE1D_START = A_TAKE2D_END          # take 1 color (5 options)
A_TAKE1D_END   = A_TAKE1D_START + 5

ACTION_SIZE = A_TAKE1D_END   # new total = 51 + 10 + 5 = 66

# Precompute 10 combos of take-3-different (indices into 0..4 colors)
_TAKE3 = np.array([(i,j,k) for i in range(COLORS)
                          for j in range(i+1, COLORS)
                          for k in range(j+1, COLORS)], dtype=np.int8)

_TAKE2D = np.array([(i, j) for i in range(COLORS) for j in range(i+1, COLORS)], dtype=np.int8)

@dataclass
class Card:
    points: int
    bonus: int          # 0..4 color index
    cost: np.ndarray    # shape (5,), nonnegative ints

@dataclass
class PlayerState:
    tokens: np.ndarray      # shape (6,) colors+gold
    bonuses: np.ndarray     # shape (5,)
    points: int
    reserved: List[Card]

@dataclass
class SplendorState:
    bank: np.ndarray                    # (6,) colors+gold
    board: List[Optional[Card]]         # len 12, None for empty (should refill when possible)
    decks: List[List[Card]]             # 3 tier decks (face-down)
    nobles: List[np.ndarray]            # each (5,) requirements; assume 3 points each (MVP)
    players: Tuple[PlayerState, PlayerState]
    to_play: int                        # +1 or -1 (current player)
    phase: int                          # 0=main, 1=discard
    # (MVP) End as soon as someone reaches >=15


class SplendorGame:
    def __init__(self, seed: int = 42):
        self.rng = np.random.RandomState(seed)
        self.action_size = ACTION_SIZE
        # Deck generation (MVP: small synthetic set; later replace with real Splendor decks)
        self.decks = self._make_synthetic_decks(self.rng)
        self.nobles = self._make_synthetic_nobles(self.rng)

    # ----- Public API expected by your MCTS/training code -----
    def initial_state(self) -> SplendorState:
        bank = np.zeros(6, dtype=np.int8)
        bank[:COLORS] = TOKENS_2P
        bank[GOLD] = GOLD_BANK
        decks = [list(d) for d in self.decks]  # deep-ish copy
        board = []
        for t in range(TIERS):
            for _ in range(SLOTS_PER_TIER):
                board.append(decks[t].pop() if decks[t] else None)
        p0 = PlayerState(tokens=np.zeros(6, dtype=np.int8),
                         bonuses=np.zeros(5, dtype=np.int8),
                         points=0, reserved=[])
        p1 = PlayerState(tokens=np.zeros(6, dtype=np.int8),
                         bonuses=np.zeros(5, dtype=np.int8),
                         points=0, reserved=[])
        return SplendorState(bank=bank, board=board, decks=decks,
                             nobles=list(self.nobles), players=(p0,p1),
                             to_play=1, phase=0)
    
    def legal_actions(self, S: SplendorState) -> np.ndarray:
        pl = S.players[0] if S.to_play == 1 else S.players[1]
        legal = []
        avail = (S.bank[:COLORS] > 0)
        k = int(avail.sum())
        if S.phase == 1:
            # discard phase: can drop any color you hold (>0)
            for c in range(6):
                if pl.tokens[c] > 0:
                    legal.append(A_DISCARD_START + c)
            return np.array(legal, dtype=np.int32)

        # main phase
        # Take-3-diff (need >=1 available of each chosen color)
        if k >=3:
            for i, (a,b,c) in enumerate(_TAKE3):
                if S.bank[a]>0 and S.bank[b]>0 and S.bank[c]>0:
                    legal.append(A_TAKE3_START + i)
        elif k == 2:
            # NEW: allow "take 2 different" among the two remaining colors
            # (do NOT allow take-3-diff)
            idxs = np.where(avail)[0]
            a, b = int(idxs[0]), int(idxs[1])
            # find the pair index in _TAKE2D
            # (faster way: compute rank via formula; simple way: loop)
            for i, (x,y) in enumerate(_TAKE2D):
                if (x==a and y==b) or (x==b and y==a):
                    legal.append(A_TAKE2D_START + i)
                    break
        elif k == 1:
            # NEW: allow "take 1" (the only remaining color)
            c = int(np.where(avail)[0][0])
            legal.append(A_TAKE1D_START + c)

        # Take-2-same (need bank[color] >= 4)
        for color in range(COLORS):
            if S.bank[color] >= 4:
                legal.append(A_TAKE2_START + color)
        # Reserve face-up (slot has a card AND you have <3 reserved)
        if len(pl.reserved) < RESERVED_MAX:
            for idx in range(BOARD_SLOTS):
                if S.board[idx] is not None:
                    legal.append(A_RSV_UP_START + idx)
            # Reserve from tier top if deck non-empty
            for tier in range(TIERS):
                if len(S.decks[tier]) > 0:
                    legal.append(A_RSV_T_START + tier)
        # Buy face-up (if affordable)
        for idx in range(BOARD_SLOTS):
            card = S.board[idx]
            if card is not None and self._can_afford(pl, card):
                legal.append(A_BUY_UP_START + idx)
        # Buy from reserved
        for ridx in range(min(len(pl.reserved), RESERVED_MAX)):
            if self._can_afford(pl, pl.reserved[ridx]):
                legal.append(A_BUY_R_START + ridx)

        # If no legal, allow no-op? In Splendor there is always at least one legal (e.g., take less),
        # but our MVP doesn't include "take fewer than 3 diff". As a safety, if legal is empty,
        # fall back to any discard (if you hold anything) else any reserve-from-top.
        if not legal:
            if pl.tokens.sum() > 0:
                for c in range(6):
                    if pl.tokens[c] > 0:
                        legal.append(A_DISCARD_START + c)
            else:
                for tier in range(TIERS):
                    if len(S.decks[tier]) > 0 and len(pl.reserved) < RESERVED_MAX:
                        legal.append(A_RSV_T_START + tier)

        return np.array(legal, dtype=np.int32)
    
    def next_state(self, S: SplendorState, action: int) -> SplendorState:
        S = self._copy_state(S)
        me = 0 if S.to_play == 1 else 1
        pl = S.players[me]

        if S.phase == 1:
            # Discard one token
            c = action - A_DISCARD_START
            assert 0 <= c < 6 and pl.tokens[c] > 0
            pl.tokens[c] -= 1
            S.bank[c] += 1
            if pl.tokens.sum() <= MAX_TOKENS_PER_PLAYER:
                S.phase = 0
                S.to_play = -S.to_play
            return S

        # ----- Main phase actions -----
        if A_TAKE3_START <= action < A_TAKE3_END:
            i = action - A_TAKE3_START
            a,b,c = _TAKE3[i]
            for col in (a,b,c):
                S.bank[col] -= 1
                pl.tokens[col] += 1
            if pl.tokens.sum() > MAX_TOKENS_PER_PLAYER:
                S.phase = 1
            else:
                S.to_play = -S.to_play
            return S

        if A_TAKE2_START <= action < A_TAKE2_END:
            col = action - A_TAKE2_START
            assert S.bank[col] >= 4
            S.bank[col] -= 2
            pl.tokens[col] += 2
            if pl.tokens.sum() > MAX_TOKENS_PER_PLAYER:
                S.phase = 1
            else:
                S.to_play = -S.to_play
            return S

        if A_RSV_UP_START <= action < A_RSV_UP_END:
            idx = action - A_RSV_UP_START
            card = S.board[idx]; assert card is not None and len(pl.reserved) < RESERVED_MAX
            pl.reserved.append(card)
            S.board[idx] = self._draw_from_tier(S, idx // SLOTS_PER_TIER)
            # gold if available
            if S.bank[GOLD] > 0:
                S.bank[GOLD] -= 1; pl.tokens[GOLD] += 1
            if pl.tokens.sum() > MAX_TOKENS_PER_PLAYER:
                S.phase = 1
            else:
                S.to_play = -S.to_play
            return S

        if A_RSV_T_START <= action < A_RSV_T_END:
            tier = action - A_RSV_T_START
            assert len(pl.reserved) < RESERVED_MAX and len(S.decks[tier]) > 0
            pl.reserved.append(S.decks[tier].pop())
            if S.bank[GOLD] > 0:
                S.bank[GOLD] -= 1; pl.tokens[GOLD] += 1
            if pl.tokens.sum() > MAX_TOKENS_PER_PLAYER:
                S.phase = 1
            else:
                S.to_play = -S.to_play
            return S

        if A_BUY_UP_START <= action < A_BUY_UP_END:
            idx = action - A_BUY_UP_START
            card = S.board[idx]; assert card is not None
            self._buy(pl, S, card)
            S.board[idx] = self._draw_from_tier(S, idx // SLOTS_PER_TIER)
            self._maybe_assign_noble(pl, S)
            S.to_play = -S.to_play
            return S

        if A_BUY_R_START <= action < A_BUY_R_END:
            ridx = action - A_BUY_R_START
            assert ridx < len(pl.reserved)
            card = pl.reserved.pop(ridx)
            self._buy(pl, S, card)
            self._maybe_assign_noble(pl, S)
            S.to_play = -S.to_play
            return S
        
        if A_TAKE2D_START <= action < A_TAKE2D_END:
            i = action - A_TAKE2D_START
            a, b = _TAKE2D[i]
            assert S.bank[a] > 0 and S.bank[b] > 0
            S.bank[a] -= 1; S.players[me].tokens[a] += 1
            S.bank[b] -= 1; S.players[me].tokens[b] += 1
            if S.players[me].tokens.sum() > MAX_TOKENS_PER_PLAYER:
                S.phase = 1
            else:
                S.to_play = -S.to_play
            return S

        if A_TAKE1D_START <= action < A_TAKE1D_END:
            c = action - A_TAKE1D_START
            assert S.bank[c] > 0
            S.bank[c] -= 1; S.players[me].tokens[c] += 1
            if S.players[me].tokens.sum() > MAX_TOKENS_PER_PLAYER:
                S.phase = 1
            else:
                S.to_play = -S.to_play
            return S

        raise ValueError("Unknown action")

    def is_terminal(self, S: SplendorState) -> bool:
        return self._winner_now(S) is not None

    def outcome(self, S: SplendorState) -> Optional[int]:
        w = self._winner_now(S)
        if w is None:
            return None
        # Map to {1,0,-1} from the perspective of current to_play (like your TTT)
        return 1 if w == S.to_play else -1

    def encode(self, S: SplendorState) -> np.ndarray:
        # Build a compact [C,H,W] tensor. For MVP we’ll use H=8, W=6.
        H, W = 8, 6
        chans = []

        # Board: lay out 3x4 grid into first rows
        # Per-slot features: [points, bonus_one_hot(5), cost(5)] -> 11 channels
        for t in range(TIERS):
            for c in range(SLOTS_PER_TIER):
                idx = t*SLOTS_PER_TIER + c
                slot = S.board[idx]
                p = np.zeros((11,1,1), dtype=np.float32)
                if slot is not None:
                    p[0,0,0] = slot.points / 20.0
                    p[1+slot.bonus,0,0] = 1.0
                    p[6:11,0,0] = slot.cost / 7.0
                chans.append(self._tile(p, 1, 1, H, W, row=t*2 + (c//2), col=(c%2)*3))

        # Bank: colors+gold
        bank = S.bank.astype(np.float32) / 7.0
        bank_block = np.zeros((6,1,1), dtype=np.float32); bank_block[:,0,0] = bank
        chans.append(self._tile(bank_block, 1, 1, H, W, row=6, col=0))

        # Players (current first)
        me_idx = 0 if S.to_play == 1 else 1
        opp_idx = 1 - me_idx
        for who, row in [(me_idx, 5), (opp_idx, 7)]:
            P = S.players[who]
            tks = (P.tokens.astype(np.float32) / 7.0).reshape(6,1,1)
            bns = P.bonuses.astype(np.float32).reshape(5,1,1) / 5.0
            pts = np.array([[ [P.points/20.0] ]], dtype=np.float32)
            rsv = np.array([[ [len(P.reserved)/3.0] ]], dtype=np.float32)
            chans.append(self._tile(tks, 1,1,H,W,row=row, col=0))
            chans.append(self._tile(bns, 1,1,H,W,row=row, col=2))
            chans.append(self._tile(pts, 1,1,H,W,row=row, col=4))
            chans.append(self._tile(rsv, 1,1,H,W,row=row, col=5))

        # Turn & phase flags
        turn = np.array([[[1.0]]], dtype=np.float32 if S.to_play==1 else np.float32)
        turn[0,0,0] = 1.0 if S.to_play==1 else 0.0
        phase = np.array([[[1.0 if S.phase==1 else 0.0]]], dtype=np.float32)
        chans.append(self._tile(turn, 1,1,H,W,row=0,col=5))
        chans.append(self._tile(phase,1,1,H,W,row=1,col=5))

        X = np.concatenate(chans, axis=0)  # [C,H,W]
        return X

    def key(self, S: SplendorState) -> bytes:
        # Cheap deterministic hash for MCTS dicts
        m = hashlib.sha256()
        m.update(S.bank.tobytes())
        for slot in S.board:
            if slot is None:
                m.update(b'\xff')
            else:
                m.update(np.array([slot.points, slot.bonus], dtype=np.int8).tobytes())
                m.update(slot.cost.tobytes())
        for t in range(TIERS):
            m.update(np.array([len(S.decks[t])], dtype=np.int16).tobytes())
        for n in S.nobles:
            m.update(n.tobytes())
        for p in S.players:
            m.update(p.tokens.tobytes()); m.update(p.bonuses.tobytes())
            m.update(np.array([p.points, len(p.reserved)], dtype=np.int8).tobytes())
        m.update(np.array([S.to_play, S.phase], dtype=np.int8).tobytes())
        return m.digest()

    # ----- Helpers -----
    def _make_synthetic_decks(self, rng) -> List[List[Card]]:
        # MVP synthetic decks: random-ish costs/bonuses/points per tier
        decks = []
        for tier in range(TIERS):
            d = []
            for _ in range(20):
                bonus = rng.randint(0, COLORS)
                base = rng.randint(0, 3 + tier)  # higher tiers cost more
                cost = rng.randint(0, 4 + 2*tier, size=(COLORS,))
                cost[bonus] = max(0, cost[bonus]-1)
                points = int(max(0, rng.randint(0, 2) + tier))
                d.append(Card(points=points, bonus=bonus, cost=cost))
            rng.shuffle(d)
            decks.append(d)
        return decks

    def _make_synthetic_nobles(self, rng) -> List[np.ndarray]:
        nobles = []
        for _ in range(NOBLES_SHOW):
            req = np.zeros(COLORS, dtype=np.int8)
            colors = rng.choice(COLORS, size=3, replace=False)
            req[colors] = 3  # MVP: need 3 of three colors
            nobles.append(req)
        return nobles

    def _can_afford(self, P: PlayerState, card: Card) -> bool:
        need = np.maximum(card.cost - P.bonuses, 0)
        short = need - P.tokens[:COLORS]
        short = np.maximum(short, 0)
        return P.tokens[GOLD] >= int(short.sum())

    def _buy(self, P: PlayerState, S: SplendorState, card: Card):
        need = np.maximum(card.cost - P.bonuses, 0).astype(int)
        pay_colors = np.minimum(P.tokens[:COLORS], need)
        P.tokens[:COLORS] -= pay_colors
        S.bank[:COLORS] += pay_colors
        need -= pay_colors
        gold_needed = int(need.sum())
        if gold_needed > 0:
            P.tokens[GOLD] -= gold_needed
            S.bank[GOLD] += gold_needed
        P.bonuses[card.bonus] += 1
        P.points += card.points

    def _maybe_assign_noble(self, P: PlayerState, S: SplendorState):
        for i,req in enumerate(S.nobles):
            if np.all(P.bonuses >= req):
                P.points += 3
                S.nobles.pop(i)
                break

    def _draw_from_tier(self, S: SplendorState, tier: int) -> Optional[Card]:
        return S.decks[tier].pop() if S.decks[tier] else None

    def _winner_now(self, S: SplendorState) -> Optional[int]:
        # MVP: immediate end when someone reaches 15+
        p0p = S.players[0].points
        p1p = S.players[1].points
        if p0p >= 15 or p1p >= 15:
            if p0p > p1p: return +1  # player index 0 corresponds to to_play=+1 perspective?
            if p1p > p0p: return -1
            # tie -> draw (0). We map draws to 0 by returning None here,
            # letting outcome() handle it if you prefer draws.
            return 0
        return None

    def _tile(self, patch: np.ndarray, h: int, w: int, H: int, W: int, row: int, col: int) -> np.ndarray:
        out = np.zeros((patch.shape[0], H, W), dtype=np.float32)
        out[:, row, col] = patch[:,0,0]
        return out

    def _copy_state(self, S: SplendorState) -> SplendorState:
        board = [None if c is None else Card(c.points, c.bonus, c.cost.copy()) for c in S.board]
        decks = [[Card(c.points, c.bonus, c.cost.copy()) for c in d] for d in S.decks]
        nobles = [n.copy() for n in S.nobles]
        players = tuple(
            PlayerState(tokens=p.tokens.copy(),
                        bonuses=p.bonuses.copy(),
                        points=p.points,
                        reserved=[Card(c.points, c.bonus, c.cost.copy()) for c in p.reserved])
            for p in S.players
        )
        return SplendorState(bank=S.bank.copy(), board=board, decks=decks, nobles=nobles,
                             players=players, to_play=S.to_play, phase=S.phase)