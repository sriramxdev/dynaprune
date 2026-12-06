# DynaPrune

**DynaPrune** is a real-time, camera-agnostic skeletal landmark pruning and kinematic decimation engine written in Rust with zero-copy Python (`PyO3` + `NumPy`) bindings.

Designed for edge computer-vision and sign-language recognition pipelines, DynaPrune filters redundant pose/hand/face landmark frames before expensive downstream neural inference (such as ST-GCN or Transformer models), cutting compute load while preserving micro-movements.

## Features

- **Stateful Reference-Anchor Tracking:** Compares incoming frames against the *last passed* frame rather than adjacent frames, capturing both rapid gestures and cumulative slow drift without temporal lag.
- **Scale-Invariant Motion Scoring:** Normalizes Euclidean displacement against an optional anatomical anchor pair (such as shoulder width), keeping thresholds consistent regardless of camera distance or subject size.
- **Sub-Region OR-Gating:** Evaluates dedicated vertex groups (e.g., left hand, right hand, torso) independently with per-group threshold overrides so subtle finger articulation is never diluted by a stationary torso.
- **Occlusion & Heartbeat Guards:** Ignores low-confidence/occluded landmarks and supports a configurable `max_consecutive_drops` heartbeat to prevent downstream sequence starvation.
- **Zero-Allocation Hot Path:** Operates over contiguous `f32` memory (`(V, C)` tensors) in sub-microsecond latency on standard x86-64 and ARM CPUs.

## Rust Usage

Add `dynaprune` to your `Cargo.toml`:

```bash
cargo add dynaprune

```

```rust
use dynaprune::{DynaPruneEngine, PruneConfig, VertexGroup};

fn main() -> Result<(), &'static str> {
    let config = PruneConfig {
        num_vertices: 75,
        channels: 4, // [x, y, z, confidence]
        threshold: 0.05,
        min_confidence: 0.3,
        scale_anchor_pair: Some((11, 12)), // Normalize by shoulder span
        groups: vec![
            VertexGroup {
                name: "left_hand".to_string(),
                indices: (25..46).collect(),
                weight: 1.5,
                threshold_override: Some(0.03),
            },
            VertexGroup {
                name: "right_hand".to_string(),
                indices: (46..67).collect(),
                weight: 1.5,
                threshold_override: Some(0.03),
            },
        ],
        max_consecutive_drops: 15,
    };

    let mut engine = DynaPruneEngine::new(config)?;
    let frame = vec![0.0_f32; 75 * 4];
    let decision = engine.evaluate(&frame)?;

    println!("keep={}, score={:.4}", decision.keep, decision.global_score);
    Ok(())
}

```

## Python Usage

Build locally with `maturin` or install via `pip`:

```bash
pip install dynaprune

```

```python
import numpy as np
from dynaprune import DynaPrune, VertexGroup

pruner = DynaPrune(
    num_vertices=75,
    channels=4,
    threshold=0.05,
    min_confidence=0.3,
    scale_anchor_pair=(11, 12),
    groups=[
        VertexGroup("left_hand", list(range(25, 46)), weight=1.5, threshold_override=0.03),
        VertexGroup("right_hand", list(range(46, 67)), weight=1.5, threshold_override=0.03),
    ],
    max_consecutive_drops=15,
)

landmarks = np.zeros((75, 4), dtype=np.float32)
decision = pruner.evaluate(landmarks)
print(decision.keep, decision.global_score)

```

## License

Dual-licensed under either of [Apache License, Version 2.0](https://www.google.com/search?q=LICENSE-APACHE) or [MIT License](https://www.google.com/search?q=LICENSE-MIT) at your option.