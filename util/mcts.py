"""Measuring tools for the Monte Carlo Tree Search notebook.

The notebook builds the games (`TicTacToeGame`, `Connect4Game`), MCTS and AlphaZero itself. This
module holds what only looks at them from the outside: a perfect Tic-Tac-Toe player that searches
the whole game tree, a comparison of the notebook's players against it, and a picture of what the
AlphaZero network learned next to what its search makes of it.

Every function takes the game, the network and the search class as arguments: it relies only on the
notebook's `Game` interface (`start_state`, `get_transitions`, `canonicalize`), on the network
returning `(probs, values)` for a list of states, and on the search's `search` and
`get_action_probs` methods.
"""

import random

import numpy as np
import torch

import matplotlib.pyplot as plt

# Three Tic-Tac-Toe positions, as the actions that lead to them from the empty board.
TICTACTOE_POSITIONS = [
    ("Empty board, X to move", []),
    ("X to move: a win in one", [0, 4, 3, 8]),
    ("O to move: a forced block", [0, 2, 4]),
]


def perfect_player(game):
    """Returns a player (a function from state to action) that never loses.

    It searches the whole game tree (negamax): the value of a state, for the player to move, is the
    outcome if the game is over, and otherwise the best of the negated values of the next states.
    Among the moves with the best value it picks one at random. Values are cached per state, which
    makes this cheap for Tic-Tac-Toe (4,520 positions that are not over), and hopeless for
    Connect4.
    """
    cache = {}

    def value(state) -> float:
        if state not in cache:
            transitions, outcome = game.get_transitions(state)
            if transitions:
                outcome = max(-value(s) for s in transitions.values())
            cache[state] = outcome
        return cache[state]

    def play(state):
        transitions, _ = game.get_transitions(state)
        values = {action: -value(s) for action, s in transitions.items()}
        best = max(values.values())
        return random.choice([action for action, v in values.items() if v == best])

    return play


def play_game(game, first, second) -> float:
    """Plays one game between two players (functions from state to action). Returns +1 if `first`
    wins, -1 if `second` wins, and 0 for a draw."""
    state = game.start_state()
    first_player = game.get_player(state)
    while True:
        transitions, outcome = game.get_transitions(state)
        if not transitions:
            # The outcome is from the point of view of the player to move.
            return outcome if game.get_player(state) == first_player else -outcome
        player = first if game.get_player(state) == first_player else second
        state = transitions[int(player(state))]


@torch.no_grad()
def compare_with_perfect_player(game, players: dict, n_games: int = 50):
    """Each player plays `n_games` games as X (moving first) and `n_games` as O against
    `perfect_player(game)`, and the wins / draws / losses are printed as a table."""
    perfect = perfect_player(game)
    print(f"{'Player':<28} {'as X: W / D / L':>18} {'as O: W / D / L':>18}")
    results = {}
    for name, player in players.items():
        row = []
        for seat in ("X", "O"):
            if seat == "X":
                outcomes = [play_game(game, player, perfect) for _ in range(n_games)]
            else:
                outcomes = [-play_game(game, perfect, player) for _ in range(n_games)]
            row.append([outcomes.count(1), outcomes.count(0), outcomes.count(-1)])
        results[name] = row
        x, o = (" / ".join(f"{n:2d}" for n in r) for r in row)
        print(f"{name:<28} {x:>18} {o:>18}")
    return results


@torch.no_grad()
def plot_tictactoe_search(game, policy, search_class, n_sims=150):
    """For three Tic-Tac-Toe positions, draws the network's move probabilities p and value v (top
    row) next to the share of visits of each move after `n_sims` simulations of
    `search_class(game, state, policy)` (bottom row), with the board's marks on top.

    The board is shown as PettingZoo draws it: `board[x, y]` has x as the column.
    """
    _, axes = plt.subplots(2, 3, figsize=(9, 6.2))
    for col, (title, actions) in enumerate(TICTACTOE_POSITIONS):
        state = game.start_state()
        for action in actions:
            state = game.get_transitions(state)[0][action]
        probs, value = policy([game.canonicalize(state)])
        search = search_class(game, state, policy)
        search.search(n_sims)
        shares = np.array(search.get_action_probs(1.0))
        rows = [
            (probs[0].numpy(), f"network: p,  v = {value.item():+.2f}"),
            (shares, f"search ({n_sims} simulations): visit shares"),
        ]
        board = state.board.T
        for row, (move_probs, label) in enumerate(rows):
            ax, grid = axes[row, col], move_probs.reshape(3, 3).T
            ax.imshow(grid, cmap="Blues", vmin=0, vmax=1)
            for r in range(3):
                for c in range(3):
                    mark = {1: "X", -1: "O"}.get(int(board[r, c]), "")
                    if mark:
                        ax.text(c, r, mark, ha="center", va="center", fontsize=16, weight="bold")
                    else:
                        color = "white" if grid[r, c] > 0.5 else "dimgray"
                        ax.text(c, r, f"{grid[r, c]:.2f}", ha="center", va="center", color=color)
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_title((title + "\n" if row == 0 else "") + label, fontsize=9)
    plt.tight_layout()
    return plt.show()
