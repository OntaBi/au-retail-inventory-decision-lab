# Inventory & Decision Engine

## Risk
Projected shortfall = max(7-day forecast - usable stock, 0)

Usable stock = closing SOH + known inbound.

## Action hierarchy
1. transfer from a feasible regional donor
2. replenish from assigned CFC
3. expedite when commercially justified
4. monitor / accept low-value risk
5. no action when supply covers demand

## Transfer safeguards
A donor must:
- be in the same CFC service region
- preserve minimum forecast cover
- have at least one pack of transferable stock
- pass a commercial transfer-cost threshold

The engine is intentionally explainable rather than a black-box optimiser.
