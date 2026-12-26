"""Bounded-memory validation of occupancy on dynamic and fixed regions."""
import torch
import torch.nn.functional as F

from .loss import future_region


def _ratio(a, b):
    return a / b if b else None


def _scores(counts):
    """Approximate PR using descending probability bins, with ties grouped."""
    fp, tp = counts.flip(-1).cumsum(-1).unbind()
    pos, valid = int(tp[-1]), int(counts.sum())
    precision = tp.double() / (tp + fp).clamp_min(1)
    at_half = counts.shape[-1] // 2 - 1
    correct, predicted = int(tp[at_half]), int(tp[at_half] + fp[at_half])
    return dict(valid=valid, occupied=pos, prevalence=_ratio(pos, valid),
                predicted_occupied=predicted, precision=_ratio(correct, predicted),
                recall=_ratio(correct, pos),
                ap=_ratio(float((precision * counts[1].flip(-1)).sum()), pos))


class OccupancyMetrics:
    bins = 4096

    def __init__(self, anchors, kernel_size):
        self.fixed = future_region(anchors[None], kernel_size)
        device = anchors.device
        self.hist = torch.zeros((2, 8, 2, self.bins), device=device, dtype=torch.long)
        self.bce = torch.zeros((2, 8), device=device, dtype=torch.float64)
        self.counts = torch.zeros((8, 9), device=device, dtype=torch.long)
        self.samples = 0

    @torch.no_grad()
    def update(self, logits, targets, result):
        state = targets["ff_state"][:, 1:]
        z = logits[:, 1:].float()
        known, occupied = state != 0, state == 1
        region, dynamic = result.region, result.mask[:, 1:]
        fixed = known & self.fixed
        if not torch.isfinite(z[dynamic | fixed]).all():
            raise ValueError("Non-finite FF validation logits")
        # Logits predict free space. Occupancy is the complementary event.
        prob = torch.sigmoid(-z)
        k = torch.arange(8, device=z.device)[None, :, None, None]
        index = (k * 2 + occupied.long()) * self.bins + (prob * self.bins).long().clamp_max(self.bins - 1)
        raw = F.binary_cross_entropy_with_logits(z, (state == -1).float(), reduction="none")
        for i, mask in enumerate((dynamic, fixed)):
            hist = torch.bincount(index[mask], minlength=16 * self.bins)
            self.hist[i] += hist.view(8, 2, self.bins)
            self.bce[i] += raw.masked_fill(~mask, 0).sum((0, 2, 3), dtype=torch.float64)
        self.samples += len(state)
        self.counts[:, 0] += targets["ff_readable_mask"][:, 1:].sum(0)
        self.counts[:, 1] += dynamic.flatten(2).any(2).sum(0)
        self.counts[:, 2] += fixed.flatten(2).any(2).sum(0)
        for j, mask in enumerate((region & self.fixed, region | self.fixed,
                                  dynamic & fixed, dynamic | fixed,
                                  occupied & dynamic & ~fixed, occupied & fixed & ~dynamic), 3):
            self.counts[:, j] += mask.sum((0, 2, 3))

    def report(self):
        hist, raw = self.hist.cpu(), self.bce.cpu()
        rows = []
        for k, (readable, dyn, static, inter, union, ki, ku, added, removed) in enumerate(self.counts.tolist()):
            row = dict(seconds=(k + 1) * .5, samples=self.samples, readable=readable,
                       region_iou=_ratio(inter, union), known_iou=_ratio(ki, ku),
                       occupied_added=added, occupied_removed=removed)
            for i, (name, n) in enumerate((("dynamic", dyn), ("fixed", static))):
                stats = _scores(hist[i, k])
                row[name] = dict(stats, nonempty=n, bce=_ratio(float(raw[i, k]), stats["valid"]))
            rows.append(row)
        return rows
