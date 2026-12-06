// tests/engine_tests.rs
use dynaprune::{DynaPruneEngine, PruneConfig, VertexGroup};

/// Helper to build a flat (V * 4) frame initialized to zeros with confidence = 1.0
fn make_frame(num_vertices: usize) -> Vec<f32> {
    let mut frame = vec![0.0_f32; num_vertices * 4];
    for v in 0..num_vertices {
        frame[v * 4 + 3] = 1.0; // confidence
    }
    frame
}

#[test]
fn test_first_frame_unconditional_anchor() {
    let config = PruneConfig {
        num_vertices: 4,
        channels: 4,
        threshold: 0.5,
        min_confidence: 0.3,
        scale_anchor_pair: None,
        groups: vec![],
        max_consecutive_drops: 0,
    };
    let mut engine = DynaPruneEngine::new(config).unwrap();

    let f0 = make_frame(4);
    let d0 = engine.evaluate(&f0).unwrap();
    assert!(
        d0.keep,
        "Frame 0 must always pass as initial reference anchor"
    );
    assert!(d0.global_score.is_infinite());

    // Identical second frame must be dropped
    let d1 = engine.evaluate(&f0).unwrap();
    assert!(!d1.keep, "Identical frame should be dropped");
    assert_eq!(d1.global_score, 0.0);
}

#[test]
fn test_scale_invariance_near_vs_far() {
    // 3 vertices: 0 & 1 are shoulder anchors, 2 is a moving hand joint
    let make_config = || PruneConfig {
        num_vertices: 3,
        channels: 4,
        threshold: 0.25,
        min_confidence: 0.3,
        scale_anchor_pair: Some((0, 1)),
        groups: vec![VertexGroup {
            name: "hand".to_string(),
            indices: vec![2],
            weight: 1.0,
            threshold_override: None,
        }],
        max_consecutive_drops: 0,
    };

    // Case A: Person CLOSE to camera (shoulder span = 0.40)
    let mut engine_close = DynaPruneEngine::new(make_config()).unwrap();
    let mut f0_close = make_frame(3);
    f0_close[1 * 4] = 0.40; // vertex 1 at x = 0.40
    engine_close.evaluate(&f0_close).unwrap();

    let mut f1_close = f0_close.clone();
    f1_close[2 * 4] = 0.12; // vertex 2 moves by 0.12 (0.12 / 0.40 = 0.30 shoulder-widths)
    let dec_close = engine_close.evaluate(&f1_close).unwrap();

    // Case B: Person FAR from camera (half the apparent size: shoulder span = 0.20)
    let mut engine_far = DynaPruneEngine::new(make_config()).unwrap();
    let mut f0_far = make_frame(3);
    f0_far[1 * 4] = 0.20; // vertex 1 at x = 0.20
    engine_far.evaluate(&f0_far).unwrap();

    let mut f1_far = f0_far.clone();
    f1_far[2 * 4] = 0.06; // vertex 2 moves by 0.06 (0.06 / 0.20 = 0.30 shoulder-widths)
    let dec_far = engine_far.evaluate(&f1_far).unwrap();

    assert!(dec_close.keep);
    assert!(dec_far.keep);
    assert!(
        (dec_close.global_score - dec_far.global_score).abs() < 1e-5,
        "Normalized scores should match regardless of camera distance: {} vs {}",
        dec_close.global_score,
        dec_far.global_score
    );
}

#[test]
fn test_finger_group_or_gate_prevents_dilution() {
    // 10 torso vertices (0..10) + 2 finger vertices (10..12)
    let config = PruneConfig {
        num_vertices: 12,
        channels: 4,
        threshold: 0.10,
        min_confidence: 0.3,
        scale_anchor_pair: None,
        groups: vec![
            VertexGroup {
                name: "torso".to_string(),
                indices: (0..10).collect(),
                weight: 1.0,
                threshold_override: None,
            },
            VertexGroup {
                name: "fingers".to_string(),
                indices: vec![10, 11],
                weight: 1.0,
                threshold_override: None,
            },
        ],
        max_consecutive_drops: 0,
    };
    let mut engine = DynaPruneEngine::new(config).unwrap();

    let f0 = make_frame(12);
    engine.evaluate(&f0).unwrap();

    // Torso stays 100% frozen; only fingers move by 0.14 (> 0.10 threshold)
    let mut f1 = f0.clone();
    f1[10 * 4] = 0.14;
    f1[11 * 4] = 0.14;

    let decision = engine.evaluate(&f1).unwrap();
    assert!(
        decision.keep,
        "Finger motion must pass via local group OR-gate even when torso is still"
    );
    assert_eq!(decision.triggered_by_group, Some(1));
    assert!(
        decision.global_score < 0.10,
        "Global average alone was diluted below threshold"
    );
}

#[test]
fn test_cumulative_slow_drift_against_pinned_anchor() {
    let config = PruneConfig {
        num_vertices: 1,
        channels: 4,
        threshold: 0.10,
        min_confidence: 0.3,
        scale_anchor_pair: None,
        groups: vec![],
        max_consecutive_drops: 0,
    };
    let mut engine = DynaPruneEngine::new(config).unwrap();

    // Frame 0: x = 0.0 (sets reference anchor)
    let f0 = make_frame(1);
    assert!(engine.evaluate(&f0).unwrap().keep);

    // Frame 1: slow step to x = 0.04 (< 0.10 -> dropped, anchor stays at 0.0)
    let mut f1 = make_frame(1);
    f1[0] = 0.04;
    assert!(!engine.evaluate(&f1).unwrap().keep);

    // Frame 2: slow step to x = 0.08 (< 0.10 -> dropped, anchor stays at 0.0)
    let mut f2 = make_frame(1);
    f2[0] = 0.08;
    assert!(!engine.evaluate(&f2).unwrap().keep);

    // Frame 3: slow step to x = 0.11 (>= 0.10 against f0 -> PASSES, anchor updates to 0.11)
    let mut f3 = make_frame(1);
    f3[0] = 0.11;
    let d3 = engine.evaluate(&f3).unwrap();
    assert!(
        d3.keep,
        "Cumulative slow movement must eventually pass against pinned anchor"
    );

    // Frame 4: small jitter to x = 0.13 (delta from new anchor 0.11 is only 0.02 -> dropped)
    let mut f4 = make_frame(1);
    f4[0] = 0.13;
    assert!(!engine.evaluate(&f4).unwrap().keep);
}
