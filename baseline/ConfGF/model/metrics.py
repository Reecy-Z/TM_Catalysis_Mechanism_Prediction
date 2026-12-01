"""Detached per-noise-level DSM diagnostics; never used in optimization."""

import torch


@torch.no_grad()
def noise_loss_statistics(output, condition, sigmas, anneal_power=2.0):
    levels = output["noise_level"]
    graph = condition.batch[condition.edge_index[0]]
    sigma = sigmas[levels][graph]
    zero_edge = 0.5 * output["target"].flatten().double().square() * sigma.double().pow(anneal_power)
    zero_complex = zero_edge.new_zeros(len(levels)).index_add_(0, graph, zero_edge)
    rows = torch.stack(
        [output["per_complex"].detach().double(), zero_complex, torch.ones_like(zero_complex)], dim=1
    )
    return rows.new_zeros((len(sigmas), 3)).index_add_(0, levels, rows)


def summarize_noise_statistics(statistics, sigmas, bin_size=10):
    values = statistics.detach().cpu()
    sigma_values = sigmas.detach().cpu()

    def row(start, end):
        loss, zero, count = values[start:end].sum(0).tolist()
        return dict(
            level_start=start,
            level_end=end - 1,
            sigma_max=float(sigma_values[start]),
            sigma_min=float(sigma_values[end - 1]),
            complexes=int(count),
            loss=loss / count if count else None,
            zero_score_loss=zero / count if count else None,
            loss_to_zero_ratio=loss / zero if zero else None,
        )

    return dict(
        overall=row(0, len(values)),
        noise_bins=[row(i, min(i + bin_size, len(values))) for i in range(0, len(values), bin_size)],
        noise_levels=[row(i, i + 1) for i in range(len(values))],
    )
