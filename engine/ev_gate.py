"""EV gate — opens the AI-model fallback only when it pays for itself.

EV = P(hit) * tokens_saved * price_per_token - cost_per_call > 0
(and P(hit) >= min_p_hit — never open the model on hopeless guesses).

Defaults priced for a 3B FP8 model on 1x L4 (~$0.80/h amortized, ~300ms/call,
~3e-6 $/token context pricing). All knobs are constructor-injected; the eval
harness measures the REAL hit rate and latency and can re-price.
"""
from __future__ import annotations


class EVGate:
    def __init__(self, price_per_token=3e-6, cost_per_call=7e-5,
                 min_p_hit=0.25):
        self.price = price_per_token
        self.cost = cost_per_call
        self.min_p = min_p_hit

    def open(self, p_hit: float, tokens_saved: int) -> bool:
        if p_hit < self.min_p:
            return False
        return p_hit * tokens_saved * self.price > self.cost
