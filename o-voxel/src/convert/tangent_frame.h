#pragma once
#include <torch/extension.h>
#include <Eigen/Dense>
#include <limits>

inline void validate_corner_tensors(const torch::Tensor& p, const torch::Tensor& n,
    const torch::Tensor& uv, const torch::Tensor& t) {
    TORCH_CHECK(p.dim()==3 && p.size(1)==3 && p.size(2)==3 && p.size(0)>0,
        "positions require F,3,3");
    TORCH_CHECK(n.sizes()==p.sizes() && uv.dim()==3 && uv.size(0)==p.size(0) &&
        uv.size(1)==3 && uv.size(2)==2 && t.dim()==3 && t.size(0)==p.size(0) &&
        t.size(1)==3 && t.size(2)==4, "strict corner correspondence shape");
    for (const auto& a : {p,n,uv,t}) {
        TORCH_CHECK(a.device().is_cpu() && a.scalar_type()==torch::kFloat32 &&
            a.is_contiguous() && torch::isfinite(a).all().item<bool>(),
            "strict corner buffers require finite contiguous CPU float32");
    }
    for(int i=0;i<t.size(0)*3;++i) {
        Eigen::Map<const Eigen::Vector3f> normal(n.data_ptr<float>()+i*3);
        Eigen::Map<const Eigen::Vector3f> tangent(t.data_ptr<float>()+i*4);
        float w=t.data_ptr<float>()[i*4+3];
        TORCH_CHECK(std::abs(normal.norm()-1)<0.002 && std::abs(tangent.norm()-1)<0.002 &&
            std::abs(normal.dot(tangent))<0.002 && std::abs(w)==1 &&
            w==t.data_ptr<float>()[(i/3)*12+3], "invalid strict tangent frame");
    }
}

// Shared by the actual voxel sampling loop and the sample-level renderer gate.
inline Eigen::Vector3f corner_normal(const float* normals, const float* tangents,
    const Eigen::Vector3f& bary, const Eigen::Vector3f& decoded,
    const bool ws_perturbation_v1 = false,
    const bool ws_surface_gradient_v1 = false, float* cosine = nullptr) {
    TORCH_CHECK(!(ws_perturbation_v1 && ws_surface_gradient_v1), "conflicting normal encodings");
    Eigen::Vector3f n=Eigen::Vector3f::Zero(), t=Eigen::Vector3f::Zero();
    for(int c=0;c<3;++c) {
        n += bary[c]*Eigen::Map<const Eigen::Vector3f>(normals+c*3);
        t += bary[c]*Eigen::Map<const Eigen::Vector3f>(tangents+c*4);
    }
    TORCH_CHECK(n.allFinite() && n.norm()>1e-8f, "zero interpolated shading normal");
    n.normalize(); t-=n*n.dot(t);
    TORCH_CHECK(t.allFinite() && t.norm()>1e-8f, "zero interpolated tangent");
    t.normalize();
    Eigen::Vector3f out=decoded.x()*t+decoded.y()*tangents[3]*n.cross(t)+decoded.z()*n;
    TORCH_CHECK(out.allFinite() && out.norm()>1e-8f, "zero decoded normal");
    if (ws_surface_gradient_v1) {
        const Eigen::Vector3f d = out.normalized();
        const float c = n.dot(d);
        if (cosine) *cosine = c;
        if (!(c > 0) || !std::isfinite(c)) {
            // The voxel loop retains invalid query IDs/counts and fails the
            // artifact in Python. Direct sample callers fail immediately.
            TORCH_CHECK(cosine, "surface gradient requires c>0; c=", c);
            return Eigen::Vector3f::Constant(std::numeric_limits<float>::quiet_NaN());
        }
        if (decoded.x()==0 && decoded.y()==0 && decoded.z()>0)
            return Eigen::Vector3f::Zero();
        return (c*n-d)/c;  // Exact positive-hemisphere formula, BEFORE averaging.
    }
    if (ws_perturbation_v1) {
        // Analytic flat detail is exactly zero. An 8-bit 128,128,255 map is
        // slightly tilted and deliberately does not enter this branch.
        if (decoded.x()==0 && decoded.y()==0 && decoded.z()>0)
            return Eigen::Vector3f::Zero();
        return out.normalized()-n;  // Never normalize the residual/moment.
    }
    return out.normalized();
}
