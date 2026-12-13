#pragma once

#include "argos/types.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace argos::gnc {

using ParamValue = std::variant<
    double,
    std::int64_t,
    bool,
    std::string,
    Vec3,
    Quat,
    Mat3,
    std::vector<double>
>;

/**
 * Typed key-value configuration container passed from Python to C++ GNC algorithms.
 */
class Params {
public:
    Params() = default;

    bool has(const std::string& key) const {
        return values_.find(key) != values_.end();
    }

    bool empty() const noexcept {
        return values_.empty();
    }

    std::size_t size() const noexcept {
        return values_.size();
    }

    void set(const std::string& key, ParamValue value) {
        values_[key] = std::move(value);
    }

    const std::unordered_map<std::string, ParamValue>& items() const noexcept {
        return values_;
    }

    double get_double(const std::string& key, double default_value) const {
        const auto it = values_.find(key);
        if (it == values_.end()) {
            return default_value;
        }
        return extract_double(key, it->second);
    }

    double require_double(const std::string& key) const {
        return extract_double(key, find_required(key));
    }

    std::int64_t get_int(const std::string& key, std::int64_t default_value) const {
        const auto it = values_.find(key);
        if (it == values_.end()) {
            return default_value;
        }
        return extract_int(key, it->second);
    }

    std::int64_t require_int(const std::string& key) const {
        return extract_int(key, find_required(key));
    }

    bool get_bool(const std::string& key, bool default_value) const {
        const auto it = values_.find(key);
        if (it == values_.end()) {
            return default_value;
        }
        if (const auto* b = std::get_if<bool>(&it->second)) {
            return *b;
        }
        throw std::invalid_argument("Parameter '" + key + "' must be a bool.");
    }

    bool require_bool(const std::string& key) const {
        const auto& val = find_required(key);
        if (const auto* b = std::get_if<bool>(&val)) {
            return *b;
        }
        throw std::invalid_argument("Parameter '" + key + "' must be a bool.");
    }

    std::string get_string(const std::string& key, const std::string& default_value) const {
        const auto it = values_.find(key);
        if (it == values_.end()) {
            return default_value;
        }
        if (const auto* s = std::get_if<std::string>(&it->second)) {
            return *s;
        }
        throw std::invalid_argument("Parameter '" + key + "' must be a string.");
    }

    std::string require_string(const std::string& key) const {
        const auto& val = find_required(key);
        if (const auto* s = std::get_if<std::string>(&val)) {
            return *s;
        }
        throw std::invalid_argument("Parameter '" + key + "' must be a string.");
    }

    Vec3 get_vec3(const std::string& key, const Vec3& default_value) const {
        const auto it = values_.find(key);
        if (it == values_.end()) {
            return default_value;
        }
        return extract_vec3(key, it->second);
    }

    Vec3 require_vec3(const std::string& key) const {
        return extract_vec3(key, find_required(key));
    }

    Quat get_quat(const std::string& key, const Quat& default_value) const {
        const auto it = values_.find(key);
        if (it == values_.end()) {
            return default_value;
        }
        return extract_quat(key, it->second);
    }

    Quat require_quat(const std::string& key) const {
        return extract_quat(key, find_required(key));
    }

    Mat3 get_mat3(const std::string& key, const Mat3& default_value) const {
        const auto it = values_.find(key);
        if (it == values_.end()) {
            return default_value;
        }
        if (const auto* m = std::get_if<Mat3>(&it->second)) {
            return *m;
        }
        throw std::invalid_argument("Parameter '" + key + "' must be a 3x3 matrix.");
    }

    Mat3 require_mat3(const std::string& key) const {
        const auto& val = find_required(key);
        if (const auto* m = std::get_if<Mat3>(&val)) {
            return *m;
        }
        throw std::invalid_argument("Parameter '" + key + "' must be a 3x3 matrix.");
    }

    std::vector<double> get_vector(
        const std::string& key,
        const std::vector<double>& default_value
    ) const {
        const auto it = values_.find(key);
        if (it == values_.end()) {
            return default_value;
        }
        return extract_vector(key, it->second);
    }

    std::vector<double> require_vector(const std::string& key) const {
        return extract_vector(key, find_required(key));
    }

private:
    std::unordered_map<std::string, ParamValue> values_;

    const ParamValue& find_required(const std::string& key) const {
        const auto it = values_.find(key);
        if (it == values_.end()) {
            throw std::invalid_argument("Missing required parameter '" + key + "'.");
        }
        return it->second;
    }

    static double extract_double(const std::string& key, const ParamValue& val) {
        if (const auto* d = std::get_if<double>(&val)) {
            return *d;
        }
        if (const auto* i = std::get_if<std::int64_t>(&val)) {
            return static_cast<double>(*i);
        }
        throw std::invalid_argument("Parameter '" + key + "' must be a number.");
    }

    static std::int64_t extract_int(const std::string& key, const ParamValue& val) {
        if (const auto* i = std::get_if<std::int64_t>(&val)) {
            return *i;
        }
        throw std::invalid_argument("Parameter '" + key + "' must be an integer.");
    }

    static Vec3 extract_vec3(const std::string& key, const ParamValue& val) {
        if (const auto* v = std::get_if<Vec3>(&val)) {
            return *v;
        }
        if (const auto* d = std::get_if<double>(&val)) {
            return {*d, *d, *d};
        }
        if (const auto* i = std::get_if<std::int64_t>(&val)) {
            const double dv = static_cast<double>(*i);
            return {dv, dv, dv};
        }
        if (const auto* vec = std::get_if<std::vector<double>>(&val)) {
            if (vec->size() == 3) {
                return {(*vec)[0], (*vec)[1], (*vec)[2]};
            }
        }
        throw std::invalid_argument("Parameter '" + key + "' must be a 3-element vector or scalar.");
    }

    static Quat extract_quat(const std::string& key, const ParamValue& val) {
        if (const auto* q = std::get_if<Quat>(&val)) {
            return *q;
        }
        if (const auto* vec = std::get_if<std::vector<double>>(&val)) {
            if (vec->size() == 4) {
                return {(*vec)[0], (*vec)[1], (*vec)[2], (*vec)[3]};
            }
        }
        throw std::invalid_argument("Parameter '" + key + "' must be a 4-element quaternion.");
    }

    static std::vector<double> extract_vector(const std::string& key, const ParamValue& val) {
        if (const auto* vec = std::get_if<std::vector<double>>(&val)) {
            return *vec;
        }
        if (const auto* v3 = std::get_if<Vec3>(&val)) {
            return {(*v3)[0], (*v3)[1], (*v3)[2]};
        }
        if (const auto* q4 = std::get_if<Quat>(&val)) {
            return {(*q4)[0], (*q4)[1], (*q4)[2], (*q4)[3]};
        }
        throw std::invalid_argument("Parameter '" + key + "' must be a 1D float vector.");
    }
};

}  // namespace argos::gnc
