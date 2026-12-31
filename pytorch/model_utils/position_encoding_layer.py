from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import math

import torch


class PositionEncoding(torch.nn.Module):
    def __init__(self, hidden_size, is_encoding):
        super().__init__()
        self.hidden_size = hidden_size
        self.is_encoding = is_encoding
        num_timescales = hidden_size // 2
        log_timescale_increment = (math.log(1.0e4 / 1.0) / (num_timescales - 1))
        inv_timescales = 1.0 * torch.exp(
            torch.arange(num_timescales, dtype=torch.float32) * -log_timescale_increment)
        self.register_buffer("inv_timescales", inv_timescales)

    def forward(self, position, min_timescale=1.0, max_timescale=1.0e4):
        # position: integer tensor [batch_size, n_visits]
        if self.is_encoding:
            mask = (position != 0).to(torch.float32)
        else:
            mask = torch.zeros_like(position, dtype=torch.float32)
        position = position.to(torch.float32)
        scaled_time = position.unsqueeze(-1) * self.inv_timescales
        signal = torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=-1)
        signal = signal * mask.unsqueeze(-1)
        return signal
