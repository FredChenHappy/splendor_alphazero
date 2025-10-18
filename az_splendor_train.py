# az_splendor_train.py
from __future__ import annotations
import os, time, torch, torch.nn as nn, torch.nn.functional as F, torch.optim as optim
import numpy as np
from dataclasses import dataclass
from typing import Tuple
from splendor_game import SplendorGame, ACTION_SIZE
# Reuse these from your az_tictactoe.py:
from az_tictactoe import MCTS, MCTSConfig, ReplayBuffer, TrainConfig, loss_fn

class SplendorNet(nn.Module):
    def __init__(self, in_ch: int = 40, H: int = 8, W: int = 6, action_size: int = ACTION_SIZE):
        super().__init__()
        self.H, self.W = H, W
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True),
        )
        # policy head
        self.p_head = nn.Sequential(nn.Conv2d(128, 4, 1), nn.ReLU(inplace=True))
        self.p_fc = nn.Linear(4*H*W, action_size)
        # value head
        self.v_head = nn.Sequential(nn.Conv2d(128, 2, 1), nn.ReLU(inplace=True))
        self.v_fc1 = nn.Linear(2*H*W, 128)
        self.v_fc2 = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.body(x)
        p = self.p_head(h).view(x.size(0), -1)
        p = self.p_fc(p)  # logits
        v = self.v_head(h).view(x.size(0), -1)
        v = F.relu(self.v_fc1(v))
        v = torch.tanh(self.v_fc2(v)).squeeze(-1)
        return p, v

def encode_batch(states, game: SplendorGame):
    X = np.stack([game.encode(s) for s in states], axis=0).astype(np.float32)
    return torch.from_numpy(X)

def play_self_play_game(game: SplendorGame, net: SplendorNet, sims: int, temperature_turns: int, device: str):
    mcts = MCTS(game, net, MCTSConfig(sims=sims), device=device)
    data = []
    S = game.initial_state()
    turn = 0
    while True:
        temp = 1.0 if turn < temperature_turns else 0.0
        pi = mcts.get_action_probs(S, temperature=temp, add_dirichlet=(turn==0))
        enc = game.encode(S)
        _, to_play = (None, S.to_play)
        data.append((enc, pi, to_play))
        a = int(np.random.choice(ACTION_SIZE, p=pi))
        S = game.next_state(S, a)
        turn += 1
        if game.is_terminal(S):
            break
    oc = game.outcome(S)   # {1,0,-1} from current to_play
    # turn the to_play-signed returns into z in {-1,0,1} relative to each stored to_play
    examples = []
    for enc, pi, to_play in data:
        z = 0.0 if oc == 0 else (1.0 if oc == to_play else -1.0)
        examples.append((enc, pi, z))
    return examples

def train_splendor(iters=3, games_per_iter=20, sims=150, epochs=4, batch_size=128,
                   lr=1e-3, weight_decay=1e-4, buffer_size=20000, temperature_turns=10,
                   device="cpu", checkpoint="az_splendor.pth", seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    game = SplendorGame(seed=seed)
    # Infer input channels from one encode call
    tmp = game.encode(game.initial_state())
    C,H,W = tmp.shape
    net = SplendorNet(in_ch=C, H=H, W=W, action_size=game.action_size).to(device)
    with torch.no_grad():
        dummy = torch.zeros(1, C, H, W).to(device)
        logits, v = net(dummy)
    assert logits.shape[-1] == game.action_size, (
        f"Policy head ({logits.shape[-1]}) != game.action_size ({game.action_size})"
    )
    opt = optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    buf = ReplayBuffer(buffer_size)

    print(f"[Setup] Splendor: iters={iters} games/iter={games_per_iter} sims={sims} epochs={epochs} batch={batch_size}")

    for it in range(iters):
        t0 = time.time()
        # self-play
        for gidx in range(games_per_iter):
            examples = play_self_play_game(game, net, sims=sims,
                                           temperature_turns=temperature_turns,
                                           device=device)
            for s,pi,z in examples:
                buf.push(s, pi, z)
            if (gidx+1) % 5 == 0:
                print(f"[Iter {it+1}] self-play {gidx+1}/{games_per_iter}")
        print(f"[Iter {it+1}] self-play time {time.time()-t0:.1f}s, buffer={len(buf)}")

        # train
        if len(buf) >= batch_size:
            net.train()
            batches = max(1, len(buf)//batch_size)
            for ep in range(epochs):
                ep_loss = 0.0
                for _ in range(batches):
                    # sample
                    s, pi, z = buf.sample(batch_size)
                    s, pi, z = s.to(device), pi.to(device), z.to(device)
                    logits, v = net(s)
                    loss = loss_fn(logits, v, pi, z)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    ep_loss += float(loss.item())
                print(f"[Iter {it+1}] epoch {ep+1}/{epochs} loss={ep_loss/batches:.4f}")

        torch.save(net.state_dict(), checkpoint)
        print(f"[Iter {it+1}] saved {checkpoint}")

    print("Training complete.")

if __name__ == "__main__":
    train_splendor()
