struct Distance {
    value: f32,
};

// Input: Query vector (read-only)
@group(0) @binding(0) var<storage, read> query_vector: array<f32>;

// Input: Candidate vectors (read-only)
@group(0) @binding(1) var<storage, read> candidate_vectors: array<f32>;

// Output: Distances (write)
@group(0) @binding(2) var<storage, read_write> output_distances: array<Distance>;

const VECTOR_SIZE: u32 = 384u;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let candidate_index = global_id.x;

    // Prevent out-of-bounds access
    let num_candidates = arrayLength(&candidate_vectors) / VECTOR_SIZE;
    if (candidate_index >= num_candidates) {
        return;
    }

    var sum_of_squares: f32 = 0.0;
    let candidate_offset = candidate_index * VECTOR_SIZE;

    for (var i: u32 = 0u; i < VECTOR_SIZE; i = i + 1u) {
        let diff = query_vector[i] - candidate_vectors[candidate_offset + i];
        sum_of_squares = sum_of_squares + (diff * diff);
    }

    output_distances[candidate_index].value = sqrt(sum_of_squares);
}
