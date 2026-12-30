"""
Player history: Elo (overall and per surface), recent form, workload and
head-to-head record.

Every value attached to a match is computed from the matches that came before
it only, so the features never see the result they are meant to predict.
"""

from collections import defaultdict, deque

import pandas as pd

START_ELO = 1500.0
FORM_WINDOW = 10       # last N matches used for the win rate
FATIGUE_DAYS = 14      # workload window

SIDE_STATS = ("elo", "surface_elo", "form", "recent_matches", "matches", "h2h_wins")
HISTORY_COLS = [f"p{side}_{stat}" for side in (1, 2) for stat in SIDE_STATS]


def _k_factor(n_matches: int) -> float:
    """Ratings move fast for new players and slowly for established ones."""
    return 250.0 / (n_matches + 5) ** 0.4


class PlayerHistory:
    """Running state of every player, updated one match at a time."""

    def __init__(self) -> None:
        self.elo = defaultdict(lambda: START_ELO)
        self.surface_elo = defaultdict(lambda: START_ELO)   # (player, surface)
        self.matches = defaultdict(int)
        self.surface_matches = defaultdict(int)             # (player, surface)
        self.form = defaultdict(lambda: deque(maxlen=FORM_WINDOW))
        self.dates = defaultdict(deque)
        self.h2h = defaultdict(int)                         # (winner, loser)

    def _side(self, player: str, opponent: str, surface: str, date) -> dict:
        results = self.form.get(player)
        since = date - pd.Timedelta(days=FATIGUE_DAYS)
        return {
            "elo": self.elo.get(player, START_ELO),
            "surface_elo": self.surface_elo.get((player, surface), START_ELO),
            "form": sum(results) / len(results) if results else 0.5,
            "recent_matches": sum(d >= since for d in self.dates.get(player, ())),
            "matches": self.matches.get(player, 0),
            "h2h_wins": self.h2h.get((player, opponent), 0),
        }

    def snapshot(self, player1: str, player2: str, surface: str, date) -> dict:
        """Pre-match values for both players, keyed like ``HISTORY_COLS``."""
        sides = (self._side(player1, player2, surface, date),
                 self._side(player2, player1, surface, date))
        return {f"p{i}_{k}": v for i, side in enumerate(sides, 1) for k, v in side.items()}

    def update(self, winner: str, loser: str, surface: str, date) -> None:
        """Record the result of one match."""
        for ratings, counts, w, l in (
            (self.elo, self.matches, winner, loser),
            (self.surface_elo, self.surface_matches, (winner, surface), (loser, surface)),
        ):
            expected = 1.0 / (1.0 + 10 ** ((ratings[l] - ratings[w]) / 400.0))
            gain_w = _k_factor(counts[w]) * (1.0 - expected)
            loss_l = _k_factor(counts[l]) * (1.0 - expected)
            ratings[w] += gain_w
            ratings[l] -= loss_l
            counts[w] += 1
            counts[l] += 1

        self.form[winner].append(1)
        self.form[loser].append(0)
        for player in (winner, loser):
            dates = self.dates[player]
            dates.append(date)
            while dates and dates[0] < date - pd.Timedelta(days=FATIGUE_DAYS):
                dates.popleft()
        self.h2h[(winner, loser)] += 1


def add_history_features(df: pd.DataFrame) -> tuple[pd.DataFrame, PlayerHistory]:
    """Attach ``HISTORY_COLS`` to *df*, which must be in chronological order.

    Returns the enriched copy and the final state of all players, used to
    predict matches that have not been played yet.
    """
    history = PlayerHistory()
    rows = []
    for p1, p2, winner, surface, date in zip(
        df["Player_1"], df["Player_2"], df["Winner"], df["Surface"], df["Date"]
    ):
        rows.append(history.snapshot(p1, p2, surface, date))
        loser = p2 if winner == p1 else p1
        history.update(winner, loser, surface, date)

    features = pd.DataFrame(rows, index=df.index, columns=HISTORY_COLS)
    return pd.concat([df, features], axis=1), history
