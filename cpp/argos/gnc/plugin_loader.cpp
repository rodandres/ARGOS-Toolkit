#include "plugin_loader.hpp"

#include "argos/plugin.hpp"

#include <stdexcept>
#include <string>

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #include <windows.h>
#else
    #include <dlfcn.h>
#endif

namespace argos::gnc {

namespace {

class LoadedLibrary {
public:
    explicit LoadedLibrary(const std::string& path) : path_(path) {
#if defined(_WIN32)
        handle_ = LoadLibraryA(path.c_str());
        if (!handle_) {
            throw std::runtime_error(
                "Failed to load C++ plugin library '" + path + "' (Win32 error "
                + std::to_string(GetLastError()) + ")."
            );
        }
#else
        handle_ = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle_) {
            const char* err = dlerror();
            throw std::runtime_error(
                "Failed to load C++ plugin library '" + path + "': "
                + (err ? std::string(err) : std::string("unknown dlopen error"))
            );
        }
#endif
    }

    ~LoadedLibrary() {
        if (handle_) {
#if defined(_WIN32)
            FreeLibrary(static_cast<HMODULE>(handle_));
#else
            dlclose(handle_);
#endif
        }
    }

    LoadedLibrary(const LoadedLibrary&) = delete;
    LoadedLibrary& operator=(const LoadedLibrary&) = delete;

    void* get_symbol(const char* name) const {
#if defined(_WIN32)
        void* sym = reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle_), name));
        if (!sym) {
            throw std::runtime_error(
                "Symbol '" + std::string(name) + "' not found in C++ plugin '" + path_ + "'."
            );
        }
        return sym;
#else
        dlerror();  // Clear any existing error
        void* sym = dlsym(handle_, name);
        const char* err = dlerror();
        if (err != nullptr || sym == nullptr) {
            throw std::runtime_error(
                "Symbol '" + std::string(name) + "' not found in C++ plugin '" + path_ + "': "
                + (err ? std::string(err) : std::string("null symbol"))
            );
        }
        return sym;
#endif
    }

    const std::string& path() const noexcept { return path_; }

private:
    std::string path_;
    void* handle_ = nullptr;
};

template <typename BaseType>
struct PluginDeleter {
    std::shared_ptr<LoadedLibrary> library;
    void (*destroy_fn)(BaseType*) = nullptr;

    void operator()(BaseType* ptr) const noexcept {
        if (ptr != nullptr && destroy_fn != nullptr) {
            destroy_fn(ptr);
        }
    }
};

template <typename BaseType>
std::shared_ptr<BaseType> load_plugin_impl(
    const std::string& library_path,
    const Params& params,
    const char* abi_symbol,
    const char* create_symbol,
    const char* destroy_symbol,
    const char* free_error_symbol
) {
    auto lib = std::make_shared<LoadedLibrary>(library_path);

    using AbiFn = int (*)();
    using CreateFn = BaseType* (*)(const Params*, char**);
    using DestroyFn = void (*)(BaseType*);
    using FreeErrFn = void (*)(char*);

    auto abi_fn = reinterpret_cast<AbiFn>(lib->get_symbol(abi_symbol));
    const int abi_version = abi_fn();
    if (abi_version != ARGOS_PLUGIN_ABI_VERSION) {
        throw std::runtime_error(
            "ABI version mismatch in C++ plugin '" + library_path + "': expected "
            + std::to_string(ARGOS_PLUGIN_ABI_VERSION) + ", got "
            + std::to_string(abi_version) + ". Please recompile the plugin against the current ARGOS SDK."
        );
    }

    auto create_fn = reinterpret_cast<CreateFn>(lib->get_symbol(create_symbol));
    auto destroy_fn = reinterpret_cast<DestroyFn>(lib->get_symbol(destroy_symbol));
    auto free_err_fn = reinterpret_cast<FreeErrFn>(lib->get_symbol(free_error_symbol));

    char* error_msg = nullptr;
    BaseType* raw = create_fn(&params, &error_msg);
    if (raw == nullptr) {
        std::string message = error_msg ? std::string(error_msg)
                                        : std::string("Plugin factory returned null.");
        if (error_msg != nullptr) {
            free_err_fn(error_msg);
        }
        throw std::runtime_error(
            "Failed to instantiate C++ plugin from '" + library_path + "': " + message
        );
    }

    return std::shared_ptr<BaseType>(raw, PluginDeleter<BaseType>{std::move(lib), destroy_fn});
}

template <typename BaseType>
std::shared_ptr<BaseType> clone_impl(const std::shared_ptr<BaseType>& ptr) {
    if (!ptr) {
        return nullptr;
    }
    std::unique_ptr<BaseType> cloned = ptr->clone();
    if (const auto* deleter = std::get_deleter<PluginDeleter<BaseType>>(ptr)) {
        return std::shared_ptr<BaseType>(cloned.release(), *deleter);
    }
    return std::shared_ptr<BaseType>(std::move(cloned));
}

}  // namespace

std::shared_ptr<NavigationBase> load_navigation_plugin(
    const std::string& library_path,
    const Params& params
) {
    return load_plugin_impl<NavigationBase>(
        library_path,
        params,
        "argos_navigation_abi_version",
        "argos_create_navigation",
        "argos_destroy_navigation",
        "argos_free_navigation_error"
    );
}

std::shared_ptr<GuidanceBase> load_guidance_plugin(
    const std::string& library_path,
    const Params& params
) {
    return load_plugin_impl<GuidanceBase>(
        library_path,
        params,
        "argos_guidance_abi_version",
        "argos_create_guidance",
        "argos_destroy_guidance",
        "argos_free_guidance_error"
    );
}

std::shared_ptr<ControllerBase> load_controller_plugin(
    const std::string& library_path,
    const Params& params
) {
    return load_plugin_impl<ControllerBase>(
        library_path,
        params,
        "argos_controller_abi_version",
        "argos_create_controller",
        "argos_destroy_controller",
        "argos_free_controller_error"
    );
}

std::shared_ptr<ControlAllocatorBase> load_allocator_plugin(
    const std::string& library_path,
    const Params& params
) {
    return load_plugin_impl<ControlAllocatorBase>(
        library_path,
        params,
        "argos_allocator_abi_version",
        "argos_create_allocator",
        "argos_destroy_allocator",
        "argos_free_allocator_error"
    );
}

std::shared_ptr<argos::mission::TransitionConditionBase> load_transition_plugin(
    const std::string& library_path,
    const Params& params
) {
    return load_plugin_impl<argos::mission::TransitionConditionBase>(
        library_path,
        params,
        "argos_transition_abi_version",
        "argos_create_transition",
        "argos_destroy_transition",
        "argos_free_transition_error"
    );
}

std::shared_ptr<NavigationBase> clone_navigation(const std::shared_ptr<NavigationBase>& ptr) {
    return clone_impl(ptr);
}

std::shared_ptr<GuidanceBase> clone_guidance(const std::shared_ptr<GuidanceBase>& ptr) {
    return clone_impl(ptr);
}

std::shared_ptr<ControllerBase> clone_controller(const std::shared_ptr<ControllerBase>& ptr) {
    return clone_impl(ptr);
}

std::shared_ptr<ControlAllocatorBase> clone_allocator(const std::shared_ptr<ControlAllocatorBase>& ptr) {
    return clone_impl(ptr);
}

std::shared_ptr<argos::mission::TransitionConditionBase> clone_transition(
    const std::shared_ptr<argos::mission::TransitionConditionBase>& ptr
) {
    return clone_impl(ptr);
}

}  // namespace argos::gnc
