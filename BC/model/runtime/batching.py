"""Budget-based microbatches for connectivity-edit transitions."""


def pack_microbatches(drafts, max_batch=32, pair_budget=120000, action_budget=6000000):
    """Bucket by size; each transition appears once. Not a dataset exclusion."""
    result = []
    group = []
    actions = 0
    for i in sorted(range(len(drafts)), key=lambda k: drafts[k].source.n_atoms):
        n = drafts[i].source.n_atoms
        count = drafts[i].action_count()
        if group and (
            len(group) >= max_batch
            or (len(group) + 1) * n * n > pair_budget
            or actions + count > action_budget
        ):
            result.append(group)
            group = []
            actions = 0
        group.append(i)
        actions += count
    if group:
        result.append(group)
    return result
