"""
Overhauled AlphaZero-lite TicTacToe (generic N x N, win K-in-a-row)
- PyTorch policy+value net (small CNN)
- MCTS with PUCT + Dirichlet root noise (self-play)
- Replay buffer + minibatch SGD
- Self-play training loop with temperature scheduling
- Evaluation vs random or perfect minimax (3x3 only)

Quickstart (CPU friendly):
  python -u az_tictactoe.py --train --iters 2 --games-per-iter 20 --sims 50 --epochs 4
Evaluate:
  python -u az_tictactoe.py --eval --episodes 200 --vs random
  python -u az_tictactoe.py --eval --vs minimax  # only for 3x3 K=3
Play (human vs AI):
  python -u az_tictactoe.py --play
"""
from __future__ import annotations
import argparse
import math
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

# ----------------------------
# Game: Generic TicTacToe
# ----------------------------
@dataclass
class GameConfig:
    n: int = 3          # board size N x N
    k: int = 3          # win K-in-a-row


class TicTacToe:
    def __init__(self, cfg: GameConfig):
        assert 2 <= cfg.k <= cfg.n
        self.n = cfg.n
        self.k = cfg.k
        self.action_size = self.n * self.n

    # State is (board:int8[n,n] in {-1,0,1}, to_play:int in {1,-1})
    def initial_state(self) -> Tuple[np.ndarray, int]:
        return np.zeros((self.n, self.n), dtype=np.int8), 1

    def legal_actions(self, state: Tuple[np.ndarray, int]) -> np.ndarray:
        board, _ = state
        return np.nonzero((board.reshape(-1) == 0))[0]

    def next_state(self, state: Tuple[np.ndarray, int], action: int) -> Tuple[np.ndarray, int]:
        board, to_play = state
        r, c = divmod(action, self.n)
        if board[r, c] != 0:
            raise ValueError("Illegal action")
        nb = board.copy()
        nb[r, c] = to_play
        return nb, -to_play

    def is_terminal(self, state: Tuple[np.ndarray, int]) -> bool:
        return self.outcome(state) is not None

    def outcome(self, state: Tuple[np.ndarray, int]) -> int | None:
        b, _ = state
        w = self._check_winner(b)
        if w != 0:
            return w
        if (b == 0).any():
            return None
        return 0

    def _check_winner(self, b: np.ndarray) -> int:
        n, k = self.n, self.k
        lines = []
        # rows/cols windows
        for i in range(n):
            lines.append(b[i, :])
            lines.append(b[:, i])
        # diagonals
        for d in range(-(n - k), n - k + 1):
            lines.append(np.diag(b, k=d))
            lines.append(np.diag(np.fliplr(b), k=d))
        for arr in lines:
            if len(arr) < k:
                continue
            for p in (1, -1):
                if self._has_k(arr, p, k):
                    return p
        return 0

    @staticmethod
    def _has_k(arr: np.ndarray, p: int, k: int) -> bool:
        c = 0
        for v in arr:
            if v == p:
                c += 1
                if c >= k:
                    return True
            else:
                c = 0
        return False

    def encode(self, state: Tuple[np.ndarray, int]) -> np.ndarray:
        b, to_play = state
        cur = (b == to_play).astype(np.float32)
        opp = (b == -to_play).astype(np.float32)
        return np.stack([cur, opp], axis=0)  # [2,n,n]

    def key(self, state: Tuple[np.ndarray, int]) -> bytes:
        b, to_play = state
        return b.tobytes() + bytes([1 if to_play > 0 else 0])


# ----------------------------
# Neural Net (tiny CNN)
# ----------------------------
class AZNet(nn.Module):
    def __init__(self, n: int):
        super().__init__()
        self.n = n
        self.body = nn.Sequential(
            nn.Conv2d(2, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
        )
        # policy head
        self.p_head = nn.Sequential(nn.Conv2d(64, 2, 1), nn.ReLU(inplace=True))
        self.p_fc = nn.Linear(2 * n * n, n * n)
        # value head
        self.v_head = nn.Sequential(nn.Conv2d(64, 1, 1), nn.ReLU(inplace=True))
        self.v_fc1 = nn.Linear(1 * n * n, 64)
        self.v_fc2 = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.body(x)
        p = self.p_head(h)
        p = p.view(p.size(0), -1)
        p = self.p_fc(p)  # logits
        v = self.v_head(h)
        v = v.view(v.size(0), -1)
        v = F.relu(self.v_fc1(v))
        v = torch.tanh(self.v_fc2(v)).squeeze(-1)
        return p, v


# ----------------------------
# MCTS with PUCT
# ----------------------------
@dataclass
class MCTSConfig:
    sims: int = 100
    cpuct: float = 1.25
    dirichlet_alpha: float = 0.3
    dirichlet_eps: float = 0.25


class MCTS:
    def __init__(self, game: TicTacToe, net: AZNet, cfg: MCTSConfig, device: str = "cpu"):
        self.game = game
        self.net = net
        self.cfg = cfg
        self.device = device
        # statistics
        self.P: Dict[bytes, np.ndarray] = {}
        self.Ns: Dict[bytes, int] = {}
        self.Nsa: Dict[Tuple[bytes, int], int] = {}
        self.Wsa: Dict[Tuple[bytes, int], float] = {}
        self.Qsa: Dict[Tuple[bytes, int], float] = {}

    def _policy_value(self, state: Tuple[np.ndarray, int], legal: np.ndarray) -> Tuple[np.ndarray, float]:
        x = torch.from_numpy(self.game.encode(state)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits, v = self.net(x)
        logits = logits.cpu().numpy()[0]
        v = float(v.cpu().numpy()[0])
        # mask illegal
        masked = np.full(self.game.action_size, -np.inf, dtype=np.float32)
        masked[legal] = logits[legal]
        # softmax over legal
        maxl = np.max(masked[legal]) if len(legal) else 0.0
        exp = np.exp(masked - maxl)
        p = exp / np.sum(exp[legal])
        return p, v

    def search(self, state: Tuple[np.ndarray, int]) -> float:
        g = self.game
        key = g.key(state)
        outcome = g.outcome(state)
        if outcome is not None:
            if outcome == 0:
                return 0.0
            _, to_play = state
            return 1.0 if outcome == to_play else -1.0

        legal = g.legal_actions(state)
        if key not in self.P:
            P, v = self._policy_value(state, legal)
            P = P.copy()
            P[np.setdiff1d(np.arange(g.action_size), legal, assume_unique=True)] = 0.0
            s = P.sum()
            if s > 0:
                P /= s
            else:
                P[legal] = 1.0 / len(legal)
            self.P[key] = P
            self.Ns[key] = 0
            return v

        # select
        best_a = -1
        best_score = -1e9
        sqrtN = math.sqrt(self.Ns[key] + 1e-8)
        for a in legal:
            q = self.Qsa.get((key, a), 0.0)
            nsa = self.Nsa.get((key, a), 0)
            u = self.cfg.cpuct * self.P[key][a] * sqrtN / (1 + nsa)
            score = q + u
            if score > best_score:
                best_score, best_a = score, a

        child = g.next_state(state, best_a)
        v = -self.search(child)

        self.Nsa[(key, best_a)] = self.Nsa.get((key, best_a), 0) + 1
        self.Wsa[(key, best_a)] = self.Wsa.get((key, best_a), 0.0) + v
        self.Qsa[(key, best_a)] = self.Wsa[(key, best_a)] / self.Nsa[(key, best_a)]
        self.Ns[key] += 1
        return v

    def get_action_probs(self, state: Tuple[np.ndarray, int], temperature: float = 1.0, add_dirichlet: bool = True) -> np.ndarray:
        for _ in range(self.cfg.sims):
            self.search(state)
        key = self.game.key(state)
        legal = self.game.legal_actions(state)
        counts = np.zeros(self.game.action_size, dtype=np.float32)
        for a in legal:
            counts[a] = self.Nsa.get((key, a), 0)
        if add_dirichlet and len(legal) > 1:
            alpha = self.cfg.dirichlet_alpha
            noise = np.random.dirichlet([alpha] * len(legal)).astype(np.float32)
            eps = self.cfg.dirichlet_eps
            prior = self.P[key].copy()
            mixed = (1 - eps) * prior[legal] + eps * noise
            counts[legal] = counts[legal] + mixed * np.sum(counts[legal] + 1e-8)
        if temperature <= 1e-6:
            pi = np.zeros_like(counts)
            if counts.sum() == 0:
                pi[legal] = 1.0 / len(legal)
            else:
                pi[np.argmax(counts)] = 1.0
            return pi
        counts = counts ** (1.0 / temperature)
        if counts.sum() == 0:
            pi = np.zeros_like(counts)
            pi[legal] = 1.0 / len(legal)
            return pi
        return counts / counts.sum()


# ----------------------------
# Replay Buffer
# ----------------------------
class ReplayBuffer:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.S: List[np.ndarray] = []  # [2,n,n]
        self.PI: List[np.ndarray] = [] # [n*n]
        self.Z: List[float] = []       # scalar

    def push(self, s: np.ndarray, pi: np.ndarray, z: float):
        if len(self.S) >= self.capacity:
            self.S.pop(0); self.PI.pop(0); self.Z.pop(0)
        self.S.append(s.astype(np.float32))
        self.PI.append(pi.astype(np.float32))
        self.Z.append(float(z))

    def __len__(self):
        return len(self.S)

    def sample(self, batch: int):
        idx = np.random.choice(len(self.S), size=batch, replace=False)
        s = torch.from_numpy(np.stack([self.S[i] for i in idx], axis=0))
        pi = torch.from_numpy(np.stack([self.PI[i] for i in idx], axis=0))
        z = torch.from_numpy(np.array([self.Z[i] for i in idx], dtype=np.float32))
        return s, pi, z


# ----------------------------
# Self-Play
# ----------------------------
@dataclass
class TrainConfig:
    iters: int = 5
    games_per_iter: int = 50
    sims: int = 100
    temperature_turns: int = 6
    buffer_size: int = 10000
    batch_size: int = 128
    epochs: int = 5
    lr: float = 1e-3
    weight_decay: float = 1e-4
    device: str = "cpu"
    seed: int = 42
    checkpoint: str = "az_ttt.pth"
    log_every: int = 5
    quiet: bool = False


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def play_self_play_game(game: TicTacToe, net: AZNet, cfg: TrainConfig) -> List[Tuple[np.ndarray, np.ndarray, int]]:
    mcts = MCTS(game, net, MCTSConfig(sims=cfg.sims), device=cfg.device)
    data: List[Tuple[np.ndarray, np.ndarray, int]] = []
    state = game.initial_state()
    turn = 0
    while True:
        temp = 1.0 if turn < cfg.temperature_turns else 0.0
        pi = mcts.get_action_probs(state, temperature=temp, add_dirichlet=(turn==0))
        enc = game.encode(state)
        _, to_play = state
        data.append((enc, pi, to_play))
        a = int(np.random.choice(game.action_size, p=pi))
        state = game.next_state(state, a)
        turn += 1
        if game.is_terminal(state):
            break
    outcome = game.outcome(state)
    assert outcome is not None
    examples = []
    for enc, pi, to_play in data:
        z = 0.0 if outcome == 0 else (1.0 if outcome == to_play else -1.0)
        examples.append((enc, pi, z))
    return examples


# ----------------------------
# Training & Evaluation
# ----------------------------

def loss_fn(policy_logits: torch.Tensor, value_pred: torch.Tensor, pi_target: torch.Tensor, z_target: torch.Tensor) -> torch.Tensor:
    logp = F.log_softmax(policy_logits, dim=1)
    policy_loss = -(pi_target * logp).sum(dim=1).mean()
    value_loss = F.mse_loss(value_pred, z_target)
    return policy_loss + value_loss


def train(cfg_game: GameConfig, cfg_train: TrainConfig, resume: bool = False):
    set_seed(cfg_train.seed)
    device = torch.device(cfg_train.device)
    game = TicTacToe(cfg_game)
    net = AZNet(game.n).to(device)

    if resume and os.path.exists(cfg_train.checkpoint):
        net.load_state_dict(torch.load(cfg_train.checkpoint, map_location=device))
        print(f"Loaded checkpoint from {cfg_train.checkpoint}", flush=True)

    opt = optim.AdamW(net.parameters(), lr=cfg_train.lr, weight_decay=cfg_train.weight_decay)
    buffer = ReplayBuffer(cfg_train.buffer_size)

    print(
        f"[Setup] n={cfg_game.n} k={cfg_game.k} iters={cfg_train.iters} "
        f"games/iter={cfg_train.games_per_iter} sims={cfg_train.sims} epochs={cfg_train.epochs} batch={cfg_train.batch_size}",
        flush=True,
    )

    total_examples = 0
    for it in range(cfg_train.iters):
        t0 = time.time()
        # self-play
        for gidx in range(cfg_train.games_per_iter):
            examples = play_self_play_game(game, net, cfg_train)
            for s, pi, z in examples:
                buffer.push(s, pi, z)
            total_examples += len(examples)
            if not cfg_train.quiet and ((gidx+1) % cfg_train.log_every == 0 or (gidx+1) == cfg_train.games_per_iter):
                print(f"[Iter {it+1}] Self-play {gidx+1}/{cfg_train.games_per_iter} games... ({time.time()-t0:.1f}s)", flush=True)
        t_sp = time.time() - t0

        # train
        if len(buffer) < cfg_train.batch_size:
            print(f"[Iter {it+1}] Buffer warmup: {len(buffer)} < batch_size", flush=True)
        else:
            net.train()
            batches = max(1, len(buffer) // cfg_train.batch_size)
            for epoch in range(cfg_train.epochs):
                epoch_loss = 0.0
                for _ in range(batches):
                    s, pi, z = buffer.sample(cfg_train.batch_size)
                    s, pi, z = s.to(device), pi.to(device), z.to(device)
                    logits, v = net(s)
                    loss = loss_fn(logits, v, pi, z)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    epoch_loss += float(loss.item())
                epoch_loss /= batches
                print(f"[Iter {it+1}] Epoch {epoch+1}/{cfg_train.epochs} loss={epoch_loss:.4f}", flush=True)
        torch.save(net.state_dict(), cfg_train.checkpoint)
        print(f"[Iter {it+1}] Saved checkpoint to {cfg_train.checkpoint}; self-play={t_sp:.1f}s; buffer={len(buffer)}; total_examples={total_examples}", flush=True)
    print("Training complete.")


def choose_mcts_move(game: TicTacToe, net: AZNet, sims: int, state: Tuple[np.ndarray, int], temperature: float=0.0) -> int:
    m = MCTS(game, net, MCTSConfig(sims=sims), device=next(net.parameters()).device.type)
    pi = m.get_action_probs(state, temperature=temperature, add_dirichlet=False)
    return int(np.argmax(pi))


def random_player(game: TicTacToe):
    def f(state):
        return int(np.random.choice(game.legal_actions(state)))
    return f

# perfect minimax for 3x3 only

def minimax_player(game: TicTacToe):
    assert game.n == 3 and game.k == 3
    memo: Dict[bytes, int] = {}
    def evaluate(state: Tuple[np.ndarray, int]) -> int:
        key = game.key(state)
        if key in memo:
            return memo[key]
        oc = game.outcome(state)
        if oc is not None:
            if oc == 0:
                memo[key] = 0; return 0
            _, to_play = state
            memo[key] = 1 if oc == to_play else -1
            return memo[key]
        best = -2
        for a in game.legal_actions(state):
            score = -evaluate(game.next_state(state, a))
            if score > best:
                best = score
                if best == 1:
                    break
        memo[key] = best
        return best
    def policy(state):
        best = -2; best_a = None
        for a in game.legal_actions(state):
            score = -evaluate(game.next_state(state, a))
            if score > best:
                best, best_a = score, a
                if best == 1: break
        return int(best_a)
    return policy


def play_game(game: TicTacToe, p1, p2) -> int:
    state = game.initial_state()
    while True:
        _, to_play = state
        a = p1(state) if to_play == 1 else p2(state)
        state = game.next_state(state, a)
        oc = game.outcome(state)
        if oc is not None:
            return oc


def evaluate(cfg_game: GameConfig, checkpoint: str, episodes: int = 200, sims: int = 100, vs: str = "random"):
    device = torch.device("cpu")
    game = TicTacToe(cfg_game)
    net = AZNet(game.n).to(device)
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    net.load_state_dict(torch.load(checkpoint, map_location=device))
    net.eval()

    agent = lambda s: choose_mcts_move(game, net, sims, s, temperature=0.0)
    opp = random_player(game) if vs == "random" else minimax_player(game)

    wins = draws = losses = 0
    for i in range(episodes):
        if i % 2 == 0:
            r = play_game(game, agent, opp)
            if   r == 1: wins += 1
            elif r == 0: draws += 1
            else: losses += 1
        else:
            r = play_game(game, opp, agent)
            if   r == -1: wins += 1
            elif r == 0:  draws += 1
            else: losses += 1
    print(f"Results vs {vs}: W {wins} / D {draws} / L {losses} (out of {episodes})")


# ----------------------------
# Simple CLI play (human vs AI)
# ----------------------------

def play_human(cfg_game: GameConfig, checkpoint: str | None, sims: int = 100):
    game = TicTacToe(cfg_game)
    device = torch.device("cpu")
    net = AZNet(game.n).to(device)
    if checkpoint and os.path.exists(checkpoint):
        net.load_state_dict(torch.load(checkpoint, map_location=device))
        print(f"Loaded {checkpoint}")
    else:
        print("No checkpoint provided; playing with randomly initialized net.")
    state = game.initial_state()
    symbols = {0:'.', 1:'X', -1:'O'}
    def render():
        b, _ = state
        for i in range(game.n):
            row = ' '.join(symbols[int(b[i,j])] for j in range(game.n))
            print(row)
        print()
    while True:
        b, to_play = state
        render()
        if to_play == 1:
            # human X
            legal = game.legal_actions(state)
            print(f"Your move (0..{game.action_size-1}), legal={list(map(int,legal))}")
            while True:
                try:
                    a = int(input('> '))
                    if a in legal: break
                    print('Illegal, try again')
                except KeyboardInterrupt:
                    print('\nBye'); return
                except Exception:
                    print('Enter an integer index')
        else:
            print('AI thinking...')
            a = choose_mcts_move(game, net, sims, state, temperature=0.0)
            print(f'AI plays {a}')
        state = game.next_state(state, a)
        oc = game.outcome(state)
        if oc is not None:
            render()
            if oc == 1: print('You (X) win!')
            elif oc == -1: print('AI (O) wins!')
            else: print("Draw!")
            return


# ----------------------------
# CLI
# ----------------------------

def main():
    p = argparse.ArgumentParser(description="AlphaZero-lite TicTacToe")
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--train", action="store_true")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--play", action="store_true")
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--games-per-iter", type=int, default=50)
    p.add_argument("--sims", type=int, default=100)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--buffer-size", type=int, default=10000)
    p.add_argument("--temperature-turns", type=int, default=6)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint", type=str, default="az_ttt.pth")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--vs", type=str, default="random", choices=["random","minimax"])
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()

    cfg_game = GameConfig(n=args.n, k=args.k)
    cfg_train = TrainConfig(
        iters=args.iters,
        games_per_iter=args.games_per_iter,
        sims=args.sims,
        temperature_turns=args.temperature_turns,
        buffer_size=args.buffer_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=args.device,
        seed=args.seed,
        checkpoint=args.checkpoint,
        log_every=args.log_every,
        quiet=args.quiet,
    )

    if not (args.train or args.eval or args.play):
        print("Specify an action: --train or --eval or --play\nExample: python -u az_tictactoe.py --train --iters 1 --games-per-iter 2 --sims 5")
        return

    if args.train:
        train(cfg_game, cfg_train, resume=args.resume)
    if args.eval:
        evaluate(cfg_game, args.checkpoint, episodes=args.episodes, sims=args.sims, vs=args.vs)
    if args.play:
        play_human(cfg_game, args.checkpoint, sims=args.sims)


if __name__ == "__main__":
    main()
