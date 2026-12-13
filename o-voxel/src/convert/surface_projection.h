#pragma once
#include <Eigen/Dense>
#include <algorithm>
#include <limits>

// A voxel center may project outside a triangle that intersects that voxel.
// Sample that triangle's closest actual surface point, never its extrapolated
// UV/shading field. Cross-product barycentrics avoid Gram-determinant cancellation.
inline Eigen::Vector4f project_onto_surface_triangle(
    const Eigen::Vector3f& query, const Eigen::Vector3f& a,
    const Eigen::Vector3f& b, const Eigen::Vector3f& c,
    const Eigen::Vector3f& normal) {
    const Eigen::Vector3d p = query.cast<double>();
    const Eigen::Vector3d vertices[] = {a.cast<double>(), b.cast<double>(), c.cast<double>()};
    const Eigen::Vector3d ab = vertices[1] - vertices[0];
    const Eigen::Vector3d ac = vertices[2] - vertices[0];
    const Eigen::Vector3d ap = p - vertices[0];
    const Eigen::Vector3d cross = ab.cross(ac);
    const double denominator = cross.squaredNorm();
    const double v = ap.cross(ac).dot(cross) / denominator;
    const double w = ab.cross(ap).dot(cross) / denominator;
    Eigen::Vector3d barycentric(1.0-v-w, v, w);
    if (denominator <= 0 || !barycentric.allFinite() || barycentric.minCoeff() < 0) {
        double best_distance = std::numeric_limits<double>::infinity();
        for (int edge = 0; edge < 3; ++edge) {
            const int next = (edge+1)%3;
            const Eigen::Vector3d delta = vertices[next]-vertices[edge];
            const double length2 = delta.squaredNorm();
            const double t = length2 > 0 ? std::clamp((p-vertices[edge]).dot(delta)/length2, 0.0, 1.0) : 0.0;
            const double distance = (p-vertices[edge]-t*delta).squaredNorm();
            if (distance < best_distance) {
                best_distance = distance;
                barycentric.setZero();
                barycentric[edge] = 1.0-t;
                barycentric[next] = t;
            }
        }
    }
    // Retain the historical plane-distance weighting to isolate sampling location.
    return Eigen::Vector4f(float(barycentric[0]), float(barycentric[1]),
                          float(barycentric[2]), (query-a).dot(normal));
}
