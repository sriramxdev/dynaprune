// src/lib.rs
use std::f32;

/// Defines a logical sub-region of vertices (e.g., LeftHand, RightHand, Pose, Face).
#[derive(Debug, Clone)]
pub struct VertexGroup {
    pub name: String,
    pub indices: Vec<usize>,
    /// Weight of this group in the global combined score.
    pub weight: f32,
    /// Optional group-specific threshold override; falls back to global threshold if None.
    pub threshold_override: Option<f32>,
}

/// Output decision for an incoming landmark frame.
#[derive(Debug, Clone)]
pub struct PruneDecision {
    /// True if the frame passed and updated the reference anchor.
    pub keep: bool,
    /// Combined weighted scale-normalized displacement score.
    pub global_score: f32,
    /// Per-group displacement scores in the order groups were configured.
    pub group_scores: Vec<f32>,
    /// Index of the group that triggered the pass, if triggered locally.
    pub triggered_by_group: Option<usize>,
}

/// Configuration for the DynaPrune kinematic filter.
#[derive(Debug, Clone)]
pub struct PruneConfig {
    pub num_vertices: usize,
    pub channels: usize,
    /// Global user-pickable pruning threshold (scale-normalized if scale_anchor is set).
    pub threshold: f32,
    /// Minimum joint confidence [0.0, 1.0] required to include a vertex.
    pub min_confidence: f32,
    /// Optional pair of vertex indices (e.g., left & right shoulder) used to normalize
    /// distances so camera proximity does not skew threshold sensitivity.
    pub scale_anchor_pair: Option<(usize, usize)>,
    /// Sub-groups evaluated independently (OR-gated) as well as combined globally.
    pub groups: Vec<VertexGroup>,
    /// Optional heartbeat: force-keep after N consecutive drops (0 disables heartbeat).
    pub max_consecutive_drops: usize,
}

pub struct DynaPruneEngine {
    config: PruneConfig,
    /// Last PASSED frame used as the cumulative comparison anchor.
    reference_frame: Option<Vec<f32>>,
    consecutive_drops: usize,
    total_frames: u64,
    kept_frames: u64,
}

impl DynaPruneEngine {
    pub fn new(mut config: PruneConfig) -> Result<Self, &'static str> {
        if config.num_vertices == 0 || config.channels < 2 {
            return Err("Invalid vertex or channel dimensions");
        }
        if let Some((a, b)) = config.scale_anchor_pair
            && (a >= config.num_vertices || b >= config.num_vertices || a == b)
        {
            return Err("Invalid scale_anchor_pair indices");
        }
        // If no groups provided, default to a single group covering all vertices
        if config.groups.is_empty() {
            config.groups.push(VertexGroup {
                name: "default".to_string(),
                indices: (0..config.num_vertices).collect(),
                weight: 1.0,
                threshold_override: None,
            });
        }
        for g in &config.groups {
            for &idx in &g.indices {
                if idx >= config.num_vertices {
                    return Err("Group vertex index out of bounds");
                }
            }
        }

        Ok(Self {
            config,
            reference_frame: None,
            consecutive_drops: 0,
            total_frames: 0,
            kept_frames: 0,
        })
    }

    /// Dynamically update the global pruning threshold at runtime.
    pub fn set_threshold(&mut self, threshold: f32) {
        self.config.threshold = threshold.max(0.0);
    }

    pub fn threshold(&self) -> f32 {
        self.config.threshold
    }

    pub fn reset(&mut self) {
        self.reference_frame = None;
        self.consecutive_drops = 0;
    }

    pub fn drop_ratio(&self) -> f32 {
        if self.total_frames == 0 {
            0.0
        } else {
            1.0 - (self.kept_frames as f32 / self.total_frames as f32)
        }
    }

    #[inline]
    fn euclidean_dist(frame: &[f32], ref_frame: &[f32], v: usize, channels: usize) -> f32 {
        let base = v * channels;
        let dx = frame[base] - ref_frame[base];
        let dy = frame[base + 1] - ref_frame[base + 1];
        let dz = if channels >= 3 {
            frame[base + 2] - ref_frame[base + 2]
        } else {
            0.0
        };
        (dx * dx + dy * dy + dz * dz).sqrt()
    }

    #[inline]
    fn compute_scale_factor(&self, frame: &[f32]) -> f32 {
        let Some((a, b)) = self.config.scale_anchor_pair else {
            return 1.0;
        };
        let c = self.config.channels;
        if c >= 4 {
            let conf_a = frame[a * c + 3];
            let conf_b = frame[b * c + 3];
            if conf_a < self.config.min_confidence || conf_b < self.config.min_confidence {
                return 1.0;
            }
        }
        let base_a = a * c;
        let base_b = b * c;
        let dx = frame[base_a] - frame[base_b];
        let dy = frame[base_a + 1] - frame[base_b + 1];
        let dz = if c >= 3 {
            frame[base_a + 2] - frame[base_b + 2]
        } else {
            0.0
        };
        let span = (dx * dx + dy * dy + dz * dz).sqrt();
        span.max(1e-4)
    }

    /// Evaluates incoming frame against the LAST PASSED reference frame.
    pub fn evaluate(&mut self, frame: &[f32]) -> Result<PruneDecision, &'static str> {
        let expected_len = self.config.num_vertices * self.config.channels;
        if frame.len() != expected_len {
            return Err("Input slice length does not match num_vertices * channels");
        }

        self.total_frames += 1;

        // First frame becomes the initial reference anchor
        let Some(ref_frame) = &self.reference_frame else {
            self.reference_frame = Some(frame.to_vec());
            self.kept_frames += 1;
            return Ok(PruneDecision {
                keep: true,
                global_score: <f32>::INFINITY,
                group_scores: vec![<f32>::INFINITY; self.config.groups.len()],
                triggered_by_group: None,
            });
        };

        let c = self.config.channels;
        let scale = self.compute_scale_factor(frame);

        let mut group_scores = Vec::with_capacity(self.config.groups.len());
        let mut triggered_by_group: Option<usize> = None;

        let mut weighted_global_sum = 0.0_f32;
        let mut total_group_weight = 0.0_f32;

        for (g_idx, group) in self.config.groups.iter().enumerate() {
            let mut disp_sum = 0.0_f32;
            let mut valid_count = 0_usize;

            for &v in &group.indices {
                if c >= 4 {
                    let conf_curr = frame[v * c + 3];
                    let conf_ref = ref_frame[v * c + 3];
                    if conf_curr < self.config.min_confidence
                        || conf_ref < self.config.min_confidence
                    {
                        continue;
                    }
                }
                let raw_dist = Self::euclidean_dist(frame, ref_frame, v, c);
                disp_sum += raw_dist / scale;
                valid_count += 1;
            }

            let g_score = if valid_count > 0 {
                disp_sum / (valid_count as f32)
            } else {
                0.0
            };

            group_scores.push(g_score);

            let local_thresh = group.threshold_override.unwrap_or(self.config.threshold);
            if triggered_by_group.is_none() && g_score >= local_thresh {
                triggered_by_group = Some(g_idx);
            }

            if valid_count > 0 && group.weight > 0.0 {
                weighted_global_sum += g_score * group.weight;
                total_group_weight += group.weight;
            }
        }

        let global_score = if total_group_weight > 0.0 {
            weighted_global_sum / total_group_weight
        } else {
            0.0
        };

        let heartbeat = self.config.max_consecutive_drops > 0
            && self.consecutive_drops >= self.config.max_consecutive_drops;

        let keep =
            triggered_by_group.is_some() || global_score >= self.config.threshold || heartbeat;

        // Update reference anchor ONLY when the current frame passes
        if keep {
            self.reference_frame = Some(frame.to_vec());
            self.consecutive_drops = 0;
            self.kept_frames += 1;
        } else {
            self.consecutive_drops += 1;
        }

        Ok(PruneDecision {
            keep,
            global_score,
            group_scores,
            triggered_by_group,
        })
    }
}

#[cfg(feature = "python")]
mod python;
