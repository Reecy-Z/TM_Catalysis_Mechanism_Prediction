"""Remove balanced inverse actions only when legal source replay preserves the end.

At most six edits: enumerate <=64 order-preserving subsequences, shortest first.
This is exact among balanced deletions of this history, not a search for an
arbitrary alternative chemical path. Replay uses the original chemistry/locality
rules, never the exploration STOP threshold or an ILP/geometry calculation.
"""

from collections import Counter
from itertools import combinations


def terminal_signature(draft):
    return (
        frozenset(draft.ordinary),
        frozenset((u, n) for u, n in draft.units.items() if n),
        frozenset(
            (draft.sites[i].kind, draft.sites[i].atoms, draft.sites[i].metal) for i in draft.bound_sites
        ),
    )


def effective_edit_report(draft):
    from EditTMC.model.connectivity_rl_state import ConnectionAction

    actions = [
        ConnectionAction(a["verb"], a["kind"], tuple(a["atoms"]))
        for a in draft.history
        if a["verb"] != "STOP"
    ]
    n = len(actions)
    if n > 6 or n != draft.edits:
        raise ValueError("Effective-edit accounting requires the complete <=6-edit history")
    target = terminal_signature(draft)
    attempts = 0
    for length in range(n % 2, n, 2):
        for keep in combinations(range(n), length):
            retained = set(keep)
            balance = Counter()
            for i, a in enumerate(actions):
                if i not in retained:
                    balance[(a.kind, a.atoms)] += 1 if a.verb == "ADD" else -1
            if any(balance.values()):
                continue
            attempts += 1
            replay = type(draft).from_source(draft.source, initial_radius=draft.initial_radius)
            # Reconstruct active atoms, ring vacancies and protection by replay.
            # Do not copy the terminal active set: that could legalize shortcuts.
            valid = True
            for i in keep:
                if not replay.action_allowed(actions[i]):
                    valid = False
                    break
                replay.apply(actions[i])
            if valid and terminal_signature(replay) == target:
                return dict(
                    effective_edits=length,
                    raw_edits=n,
                    kept_indices=list(keep),
                    removed_indices=[i for i in range(n) if i not in retained],
                    replay_attempts=attempts,
                )
    return dict(
        effective_edits=n,
        raw_edits=n,
        kept_indices=list(range(n)),
        removed_indices=[],
        replay_attempts=attempts,
    )


def exploration_outcome(draft, physical_reward):
    effective = draft.effective_edit_count()
    target = draft.target_effective_edits
    met = effective == target if target is not None else effective >= draft.min_edits
    # Physics labels/pool admission remain governed by the physical evaluator.
    actor_reward = float(physical_reward)
    if draft.use_effective_edits and not met:
        actor_reward = min(actor_reward, -1.0)
    return dict(
        effective_edits=effective,
        minimum_edits=draft.min_edits,
        target_effective_edits=target,
        termination_reason=draft.termination_reason,
        depth_requirement_met=met,
        physical_reward=float(physical_reward),
        actor_reward=actor_reward,
    )
