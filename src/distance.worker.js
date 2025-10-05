// Helper function for Euclidean distance
function euclideanDistance(v1, v2) {
    let sum = 0;
    for (let i = 0; i < v1.length; i++) {
        sum += (v1[i] - v2[i]) ** 2;
    }
    return Math.sqrt(sum);
}

self.onmessage = (event) => {
    const { queryVector, candidates } = event.data;

    const distances = candidates.map(candidate => {
        return {
            // Pass through the original vector ID (fileName)
            id: candidate.id,
            // Calculate the distance
            distance: euclideanDistance(queryVector, candidate.vector)
        };
    });

    // Send the result back to the main thread
    self.postMessage(distances);
};