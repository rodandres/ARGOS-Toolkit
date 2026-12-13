#pragma once

#include "argos/types.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace argos::gnc::math {

inline double dot(const Vec3& a, const Vec3& b) noexcept {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
    return {
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0]
    };
}

inline double norm(const Vec3& v) noexcept {
    return std::sqrt(dot(v, v));
}

inline Vec3 normalized(const Vec3& v) noexcept {
    const double n = norm(v);
    if (n == 0.0) {
        return {0.0, 0.0, 0.0};
    }
    return {v[0] / n, v[1] / n, v[2] / n};
}

inline Vec3 add(const Vec3& a, const Vec3& b) noexcept {
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}

inline Vec3 sub(const Vec3& a, const Vec3& b) noexcept {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

inline Vec3 scale(const Vec3& v, double s) noexcept {
    return {v[0] * s, v[1] * s, v[2] * s};
}

inline Vec3 hadamard(const Vec3& a, const Vec3& b) noexcept {
    return {a[0] * b[0], a[1] * b[1], a[2] * b[2]};
}

inline Vec3 mat3_vec3(const Mat3& m, const Vec3& v) noexcept {
    return {
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2]
    };
}

inline Mat3 mat3_mul(const Mat3& a, const Mat3& b) noexcept {
    Mat3 out{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    return out;
}

inline Mat3 mat3_transpose(const Mat3& m) noexcept {
    return {{
        {m[0][0], m[1][0], m[2][0]},
        {m[0][1], m[1][1], m[2][1]},
        {m[0][2], m[1][2], m[2][2]}
    }};
}

inline Vec3 clamp_vec3(const Vec3& v, double lo, double hi) noexcept {
    return {
        std::clamp(v[0], lo, hi),
        std::clamp(v[1], lo, hi),
        std::clamp(v[2], lo, hi)
    };
}

inline double quat_norm(const Quat& q) noexcept {
    return std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
}

inline Quat quat_normalize(const Quat& q) {
    const double n = quat_norm(q);
    if (n == 0.0) {
        throw std::invalid_argument("Found zero norm quaternion.");
    }
    return {q[0] / n, q[1] / n, q[2] / n, q[3] / n};
}

inline Quat quat_conjugate(const Quat& q) noexcept {
    return {-q[0], -q[1], -q[2], q[3]};
}

/**
 * Hamilton product of two scalar-last [qx, qy, qz, qw] quaternions.
 * Matches scipy.spatial.transform.Rotation composition.
 */
inline Quat quat_multiply(const Quat& q1, const Quat& q2) noexcept {
    const double x1 = q1[0], y1 = q1[1], z1 = q1[2], w1 = q1[3];
    const double x2 = q2[0], y2 = q2[1], z2 = q2[2], w2 = q2[3];
    return {
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    };
}

/**
 * Relative rotation quaternion: target.inv() * actual (scalar-last [qx, qy, qz, qw]).
 * Matches argos.math.quaternion_error(target, actual).
 */
inline Quat quat_error(const Quat& target, const Quat& actual) {
    const Quat t_unit = quat_normalize(target);
    const Quat a_unit = quat_normalize(actual);
    return quat_multiply(quat_conjugate(t_unit), a_unit);
}

/**
 * Convert scalar-last quaternion [qx, qy, qz, qw] to 3x3 Direction Cosine Matrix.
 * Matches argos.math.quaternion_to_DCM.
 */
inline Mat3 quat_to_dcm(const Quat& quaternion) {
    const Quat q = quat_normalize(quaternion);
    const double x = q[0], y = q[1], z = q[2], w = q[3];
    const double xx = x * x, yy = y * y, zz = z * z;
    const double xy = x * y, xz = x * z, yz = y * z;
    const double wx = w * x, wy = w * y, wz = w * z;

    return {{
        {1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)},
        {2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)},
        {2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)}
    }};
}

/**
 * Convert extrinsic XYZ Euler angles (roll, pitch, yaw) [rad] to scalar-last quaternion.
 * Matches scipy.spatial.transform.Rotation.from_euler("xyz", [roll, pitch, yaw]).as_quat().
 */
inline Quat quat_from_euler(double roll, double pitch, double yaw) noexcept {
    const double cr = std::cos(roll * 0.5), sr = std::sin(roll * 0.5);
    const double cp = std::cos(pitch * 0.5), sp = std::sin(pitch * 0.5);
    const double cy = std::cos(yaw * 0.5), sy = std::sin(yaw * 0.5);

    // Intrinsic zyx == extrinsic xyz: qz * qy * qx
    const Quat qx{sr, 0.0, 0.0, cr};
    const Quat qy{0.0, sp, 0.0, cp};
    const Quat qz{0.0, 0.0, sy, cy};
    return quat_multiply(qz, quat_multiply(qy, qx));
}

}  // namespace argos::gnc::math
