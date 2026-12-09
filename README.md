# LEACH Protocol Implementation

A Python simulation of the baseline LEACH (Low-Energy Adaptive Clustering Hierarchy) routing protocol for wireless sensor networks.

## Simulation

- Deploys 100 sensor nodes in a 100 × 100 m area
- Starts each node with 0.5 J of energy
- Selects cluster heads probabilistically, rotating across 20-round epochs
- Assigns each regular node to its nearest cluster head
- Models data transmission, reception, and aggregation energy
- Tracks live nodes and remaining network energy over 500 rounds

## Requirements

- Python 3
- Matplotlib

## Run

```bash
python -m pip install matplotlib
python leach.py
```

The simulation uses randomness, so results can vary between runs. The report’s example run kept all nodes alive until about round 290, with around 40 alive at round 500.

## Scope

This implementation is a baseline for evaluating future LEACH improvements. It does not document a modified protocol.
