"""Bounded diagonal input moments collected only during the frozen teacher's training-data cache pass."""
import torch


class InputMoments:
    def __init__(self, model, names, max_rows: int=32768, chunk_rows: int=1024):
        if max_rows < 1 or chunk_rows < 1:
            raise ValueError('moment row limits must be positive')
        self.max_rows, self.chunk_rows = max_rows, chunk_rows
        self.sums, self.counts, self.handles = {}, {}, []
        self.row_indices = None
        for name in names:
            layer = model.get_submodule(name[:-len('.weight')])
            self.handles.append(layer.register_forward_pre_hook(self._hook(name)))

    def set_positions(self, row_indices):
        if row_indices.ndim != 1 or row_indices.dtype != torch.long:
            raise ValueError('moment positions must be flat int64 training indices')
        self.row_indices = row_indices

    def _hook(self, name):
        @torch.no_grad()
        def collect(_layer, args):
            remaining = self.max_rows - self.counts.get(name, 0)
            if remaining <= 0 or not args or not torch.is_tensor(args[0]):
                return
            x = args[0].detach()
            flat = x.reshape(-1, x.shape[-1])
            flat = flat[:remaining] if self.row_indices is None else flat.index_select(0, self.row_indices[:remaining].to(flat.device))
            if name not in self.sums:
                self.sums[name] = torch.zeros(flat.shape[-1], dtype=torch.float32, device=flat.device)
                self.counts[name] = 0
            for start in range(0, len(flat), self.chunk_rows):
                part = flat[start:start + self.chunk_rows].float()
                self.sums[name].add_(part.square().sum(0))
                self.counts[name] += len(part)
        return collect

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.row_indices = None

    def result(self):
        return {n: (total / self.counts[n]).cpu() for n, total in self.sums.items() if self.counts[n]}
