import random


def epoch_batches(rows, indices, batch_size, seed, window_size=0):
    """Shuffle globally, then form similarly sized batches inside random windows."""
    order = list(indices)
    rng = random.Random(seed)
    rng.shuffle(order)
    if not window_size:
        return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    window_size = max(1, window_size // batch_size) * batch_size
    batches = []
    for start in range(0, len(order), window_size):
        window = sorted(order[start : start + window_size], key=lambda i: rows[i]["n"])
        batches.extend(window[i : i + batch_size] for i in range(0, len(window), batch_size))
    rng.shuffle(batches)
    return batches


def rank_groups(rows, indices, rank, world, pair_budget, micro_limit):
    batch = sorted((rows[i] for i in indices), key=lambda r: -r["n"])
    local = batch[rank::world]
    groups = []
    for row in local:
        if (
            not groups
            or len(groups[-1]) >= micro_limit
            or (len(groups[-1]) + 1) * groups[-1][0]["n"] ** 2 > pair_budget
        ):
            groups.append([])
        groups[-1].append(row)
    return groups
