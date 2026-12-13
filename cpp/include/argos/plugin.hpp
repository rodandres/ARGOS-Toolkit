#pragma once

#include "argos/gnc/allocator_base.hpp"
#include "argos/gnc/controller_base.hpp"
#include "argos/gnc/guidance_base.hpp"
#include "argos/gnc/navigation_base.hpp"
#include "argos/mission/transition_base.hpp"
#include "argos/params.hpp"

#include <cstring>
#include <exception>
#include <memory>
#include <string>

#define ARGOS_PLUGIN_ABI_VERSION 1

#if defined(_WIN32) || defined(__CYGWIN__)
    #define ARGOS_PLUGIN_EXPORT __declspec(dllexport)
#else
    #define ARGOS_PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

namespace argos::gnc::detail {

inline char* dup_error_message(const char* msg) noexcept {
    if (!msg) {
        return nullptr;
    }
    const std::size_t len = std::strlen(msg);
    char* copy = new (std::nothrow) char[len + 1];
    if (copy) {
        std::memcpy(copy, msg, len + 1);
    }
    return copy;
}

template <typename BaseType, typename DerivedType>
BaseType* create_plugin_instance(
    const Params* params,
    char** error_out
) noexcept {
    if (error_out) {
        *error_out = nullptr;
    }
    try {
        auto instance = std::make_unique<DerivedType>();
        if (params != nullptr) {
            instance->configure(*params);
        }
        return instance.release();
    } catch (const std::exception& ex) {
        if (error_out) {
            *error_out = dup_error_message(ex.what());
        }
        return nullptr;
    } catch (...) {
        if (error_out) {
            *error_out = dup_error_message("Unknown C++ exception while creating plugin instance.");
        }
        return nullptr;
    }
}

}  // namespace argos::gnc::detail

#define ARGOS_REGISTER_NAVIGATION(ClassName)                                   \
    extern "C" {                                                               \
    ARGOS_PLUGIN_EXPORT int argos_navigation_abi_version() {                   \
        return ARGOS_PLUGIN_ABI_VERSION;                                       \
    }                                                                          \
    ARGOS_PLUGIN_EXPORT void argos_free_navigation_error(char* msg) {          \
        delete[] msg;                                                          \
    }                                                                          \
    ARGOS_PLUGIN_EXPORT ::argos::gnc::NavigationBase* argos_create_navigation( \
        const ::argos::gnc::Params* params,                                    \
        char** error_out                                                       \
    ) {                                                                        \
        return ::argos::gnc::detail::create_plugin_instance<                   \
            ::argos::gnc::NavigationBase, ClassName>(params, error_out);       \
    }                                                                          \
    ARGOS_PLUGIN_EXPORT void argos_destroy_navigation(                         \
        ::argos::gnc::NavigationBase* ptr                                      \
    ) {                                                                        \
        delete ptr;                                                            \
    }                                                                          \
    }

#define ARGOS_REGISTER_GUIDANCE(ClassName)                                     \
    extern "C" {                                                               \
    ARGOS_PLUGIN_EXPORT int argos_guidance_abi_version() {                     \
        return ARGOS_PLUGIN_ABI_VERSION;                                       \
    }                                                                          \
    ARGOS_PLUGIN_EXPORT void argos_free_guidance_error(char* msg) {            \
        delete[] msg;                                                          \
    }                                                                          \
    ARGOS_PLUGIN_EXPORT ::argos::gnc::GuidanceBase* argos_create_guidance(     \
        const ::argos::gnc::Params* params,                                    \
        char** error_out                                                       \
    ) {                                                                        \
        return ::argos::gnc::detail::create_plugin_instance<                   \
            ::argos::gnc::GuidanceBase, ClassName>(params, error_out);         \
    }                                                                          \
    ARGOS_PLUGIN_EXPORT void argos_destroy_guidance(                           \
        ::argos::gnc::GuidanceBase* ptr                                        \
    ) {                                                                        \
        delete ptr;                                                            \
    }                                                                          \
    }

#define ARGOS_REGISTER_CONTROLLER(ClassName)                                   \
    extern "C" {                                                               \
    ARGOS_PLUGIN_EXPORT int argos_controller_abi_version() {                   \
        return ARGOS_PLUGIN_ABI_VERSION;                                       \
    }                                                                          \
    ARGOS_PLUGIN_EXPORT void argos_free_controller_error(char* msg) {          \
        delete[] msg;                                                          \
    }                                                                          \
    ARGOS_PLUGIN_EXPORT ::argos::gnc::ControllerBase* argos_create_controller( \
        const ::argos::gnc::Params* params,                                    \
        char** error_out                                                       \
    ) {                                                                        \
        return ::argos::gnc::detail::create_plugin_instance<                   \
            ::argos::gnc::ControllerBase, ClassName>(params, error_out);       \
    }                                                                          \
    ARGOS_PLUGIN_EXPORT void argos_destroy_controller(                         \
        ::argos::gnc::ControllerBase* ptr                                      \
    ) {                                                                        \
        delete ptr;                                                            \
    }                                                                          \
    }

#define ARGOS_REGISTER_ALLOCATOR(ClassName)                                    \
    extern "C" {                                                               \
    ARGOS_PLUGIN_EXPORT int argos_allocator_abi_version() {                    \
        return ARGOS_PLUGIN_ABI_VERSION;                                       \
    }                                                                          \
    ARGOS_PLUGIN_EXPORT void argos_free_allocator_error(char* msg) {           \
        delete[] msg;                                                          \
    }                                                                          \
    ARGOS_PLUGIN_EXPORT ::argos::gnc::ControlAllocatorBase*                    \
    argos_create_allocator(                                                    \
        const ::argos::gnc::Params* params,                                    \
        char** error_out                                                       \
    ) {                                                                        \
        return ::argos::gnc::detail::create_plugin_instance<                   \
            ::argos::gnc::ControlAllocatorBase, ClassName>(params, error_out); \
    }                                                                          \
    ARGOS_PLUGIN_EXPORT void argos_destroy_allocator(                          \
        ::argos::gnc::ControlAllocatorBase* ptr                                \
    ) {                                                                        \
        delete ptr;                                                            \
    }                                                                          \
    }

#define ARGOS_REGISTER_TRANSITION(ClassName)                                   \
    extern "C" {                                                               \
    ARGOS_PLUGIN_EXPORT int argos_transition_abi_version() {                   \
        return ARGOS_PLUGIN_ABI_VERSION;                                       \
    }                                                                          \
    ARGOS_PLUGIN_EXPORT void argos_free_transition_error(char* msg) {          \
        delete[] msg;                                                          \
    }                                                                          \
    ARGOS_PLUGIN_EXPORT ::argos::mission::TransitionConditionBase*             \
    argos_create_transition(                                                   \
        const ::argos::gnc::Params* params,                                    \
        char** error_out                                                       \
    ) {                                                                        \
        return ::argos::gnc::detail::create_plugin_instance<                   \
            ::argos::mission::TransitionConditionBase, ClassName>(             \
            params, error_out                                                  \
        );                                                                     \
    }                                                                          \
    ARGOS_PLUGIN_EXPORT void argos_destroy_transition(                         \
        ::argos::mission::TransitionConditionBase* ptr                         \
    ) {                                                                        \
        delete ptr;                                                            \
    }                                                                          \
    }
