// SPDX-License-Identifier: Apache-2.0
// Thin C++ wire bridge between Android `libbinder`/`libvintf` and the Rust
// `libservicemanager_rs` core engine.

#include "binder_vintf_bridge.h"

#include <android-base/logging.h>
#include <android-base/properties.h>
#include <android/os/BnServiceManager.h>
#include <android/os/IClientCallback.h>
#include <android/os/IServiceCallback.h>
#include <binder/BpBinder.h>
#include <binder/IPCThreadState.h>
#include <binder/ProcessState.h>
#include <binder/Stability.h>
#include <binder/Status.h>
#include <selinux/android.h>
#include <selinux/selinux.h>

#include <cstdarg>
#include <cstdio>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#ifndef VENDORSERVICEMANAGER
#include <vintf/VintfObject.h>
#ifdef __ANDROID_RECOVERY__
#include <vintf/VintfObjectRecovery.h>
#endif
#include "../NameUtil.h"
#endif

namespace {

using ::android::BpBinder;
using ::android::IBinder;
using ::android::IInterface;
using ::android::IPCThreadState;
using ::android::ProcessState;
using ::android::sp;
using ::android::wp;
using ::android::binder::Status;
using ::android::internal::Stability;
using ::android::os::BnServiceManager;
using ::android::os::ConnectionInfo;
using ::android::os::IClientCallback;
using ::android::os::IServiceCallback;
using ::android::os::IServiceManager;
using ::android::os::Service;
using ::android::os::ServiceDebugInfo;
using ::android::os::ServiceWithMetadata;

thread_local bool tQuietSelinuxLog = false;
bool gIsVendor = false;

int bridgeSelinuxLogCb(int type, const char* fmt, ...) {
    if (tQuietSelinuxLog) {
        return 0;
    }
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    return gIsVendor ? selinux_vendor_log_callback(type, "%s", buf)
                     : selinux_log_callback(type, "%s", buf);
}

Status toBinderStatus(SmStatusOut st) {
    if (st.exception_code == 0) {
        if (st.message) sm_rs_free_string(st.message);
        return Status::ok();
    }
    std::string msg = st.message ? std::string(st.message) : std::string();
    if (st.message) sm_rs_free_string(st.message);
    return Status::fromExceptionCode(st.exception_code, msg.c_str());
}

void pushStdStringVec(void* ctx, const char* ptr, size_t len) {
    auto* vec = static_cast<std::vector<std::string>*>(ctx);
    vec->emplace_back(ptr, len);
}

void pushStdString(void* ctx, const char* ptr, size_t len) {
    auto* out = static_cast<std::string*>(ctx);
    out->assign(ptr, len);
}

void pushDebugInfoVec(void* ctx, const char* ptr, size_t len, int32_t pid) {
    auto* vec = static_cast<std::vector<ServiceDebugInfo>*>(ctx);
    ServiceDebugInfo info;
    info.name.assign(ptr, len);
    info.debugPid = pid;
    vec->push_back(std::move(info));
}

class RustServiceManagerBridge;
sp<RustServiceManagerBridge> gManager;

class RustServiceManagerBridge : public BnServiceManager, public IBinder::DeathRecipient {
public:
    explicit RustServiceManagerBridge(bool isVendor) : mRust(sm_rs_create(isVendor)) {}
    ~RustServiceManagerBridge() override {
        if (mRust) {
            sm_rs_destroy(mRust);
            mRust = nullptr;
        }
    }

    Status getService(const std::string& name, sp<IBinder>* outBinder) override {
        uintptr_t raw = 0;
        Status st = toBinderStatus(sm_rs_get_service(mRust, name.c_str(), true, &raw));
        if (raw != 0) {
            auto* b = reinterpret_cast<IBinder*>(raw);
            *outBinder = sp<IBinder>::fromExisting(b);
            b->decStrong(this);  // consume retain from Rust
        } else {
            *outBinder = nullptr;
        }
        return st;
    }

    Status getService2(const std::string& name, Service* outService) override {
        bool isAccessor = false;
        uintptr_t raw = 0;
        bool isLazy = false;
        Status st = toBinderStatus(
                sm_rs_get_service2(mRust, name.c_str(), true, &isAccessor, &raw, &isLazy));
        sp<IBinder> b;
        if (raw != 0) {
            auto* ptr = reinterpret_cast<IBinder*>(raw);
            b = sp<IBinder>::fromExisting(ptr);
            ptr->decStrong(this);
        }
        if (isAccessor) {
            *outService = Service::make<Service::Tag::accessor>(b);
        } else {
            ServiceWithMetadata meta;
            meta.service = b;
            meta.isLazyService = isLazy;
            *outService = Service::make<Service::Tag::serviceWithMetadata>(meta);
        }
        return st;
    }

    Status checkService(const std::string& name, sp<IBinder>* outBinder) override {
        uintptr_t raw = 0;
        Status st = toBinderStatus(sm_rs_get_service(mRust, name.c_str(), false, &raw));
        if (raw != 0) {
            auto* b = reinterpret_cast<IBinder*>(raw);
            *outBinder = sp<IBinder>::fromExisting(b);
            b->decStrong(this);
        } else {
            *outBinder = nullptr;
        }
        return st;
    }

    Status checkService2(const std::string& name, Service* outService) override {
        bool isAccessor = false;
        uintptr_t raw = 0;
        bool isLazy = false;
        Status st = toBinderStatus(
                sm_rs_get_service2(mRust, name.c_str(), false, &isAccessor, &raw, &isLazy));
        sp<IBinder> b;
        if (raw != 0) {
            auto* ptr = reinterpret_cast<IBinder*>(raw);
            b = sp<IBinder>::fromExisting(ptr);
            ptr->decStrong(this);
        }
        if (isAccessor) {
            *outService = Service::make<Service::Tag::accessor>(b);
        } else {
            ServiceWithMetadata meta;
            meta.service = b;
            meta.isLazyService = isLazy;
            *outService = Service::make<Service::Tag::serviceWithMetadata>(meta);
        }
        return st;
    }

    Status addService(const std::string& name, const sp<IBinder>& binder, bool allowIsolated,
                      int32_t dumpPriority) override {
        return toBinderStatus(sm_rs_add_service(
                mRust, name.c_str(), reinterpret_cast<uintptr_t>(binder.get()), allowIsolated,
                dumpPriority));
    }

    Status listServices(int32_t dumpPriority, std::vector<std::string>* outList) override {
        outList->clear();
        return toBinderStatus(
                sm_rs_list_services(mRust, dumpPriority, outList, pushStdStringVec));
    }

    Status registerForNotifications(const std::string& name,
                                    const sp<IServiceCallback>& callback) override {
        sp<IBinder> b = IInterface::asBinder(callback);
        return toBinderStatus(sm_rs_register_for_notifications(
                mRust, name.c_str(), reinterpret_cast<uintptr_t>(b.get())));
    }

    Status unregisterForNotifications(const std::string& name,
                                      const sp<IServiceCallback>& callback) override {
        sp<IBinder> b = IInterface::asBinder(callback);
        return toBinderStatus(sm_rs_unregister_for_notifications(
                mRust, name.c_str(), reinterpret_cast<uintptr_t>(b.get())));
    }

    Status isDeclared(const std::string& name, bool* outReturn) override {
        return toBinderStatus(sm_rs_is_declared(mRust, name.c_str(), outReturn));
    }

    Status getDeclaredInstances(const std::string& interface,
                                std::vector<std::string>* outReturn) override {
        outReturn->clear();
        return toBinderStatus(sm_rs_get_declared_instances(
                mRust, interface.c_str(), outReturn, pushStdStringVec));
    }

    Status updatableViaApex(const std::string& name,
                            std::optional<std::string>* outReturn) override {
        bool hasVal = false;
        std::string tmp;
        Status st = toBinderStatus(
                sm_rs_updatable_via_apex(mRust, name.c_str(), &hasVal, &tmp, pushStdString));
        if (st.isOk() && hasVal) {
            *outReturn = std::move(tmp);
        } else {
            *outReturn = std::nullopt;
        }
        return st;
    }

    Status getUpdatableNames(const std::string& apexName,
                             std::vector<std::string>* outReturn) override {
        outReturn->clear();
        return toBinderStatus(sm_rs_get_updatable_names(
                mRust, apexName.c_str(), outReturn, pushStdStringVec));
    }

    Status getConnectionInfo(const std::string& name,
                             std::optional<ConnectionInfo>* outReturn) override {
        bool hasVal = false;
        int32_t port = 0;
        std::string ip;
        Status st = toBinderStatus(sm_rs_get_connection_info(
                mRust, name.c_str(), &hasVal, &port, &ip, pushStdString));
        if (st.isOk() && hasVal) {
            ConnectionInfo info;
            info.ipAddress = std::move(ip);
            info.port = port;
            *outReturn = std::move(info);
        } else {
            *outReturn = std::nullopt;
        }
        return st;
    }

    Status registerClientCallback(const std::string& name, const sp<IBinder>& service,
                                  const sp<IClientCallback>& cb) override {
        sp<IBinder> cbBinder = IInterface::asBinder(cb);
        return toBinderStatus(sm_rs_register_client_callback(
                mRust, name.c_str(), reinterpret_cast<uintptr_t>(service.get()),
                reinterpret_cast<uintptr_t>(cbBinder.get())));
    }

    Status tryUnregisterService(const std::string& name, const sp<IBinder>& binder) override {
        return toBinderStatus(sm_rs_try_unregister_service(
                mRust, name.c_str(), reinterpret_cast<uintptr_t>(binder.get())));
    }

    Status getServiceDebugInfo(std::vector<ServiceDebugInfo>* outReturn) override {
        outReturn->clear();
        return toBinderStatus(
                sm_rs_get_service_debug_info(mRust, outReturn, pushDebugInfoVec));
    }

    Status checkServiceAccess(const IServiceManager::CallerContext& callerCtx,
                              const std::string& name, const std::string& permission,
                              bool* outReturn) override {
        return toBinderStatus(sm_rs_check_service_access(
                mRust, callerCtx.debugPid, callerCtx.uid, callerCtx.sidName.c_str(), name.c_str(),
                permission.c_str(), outReturn));
    }

    void binderDied(const wp<IBinder>& who) override {
        sm_rs_binder_died(mRust, reinterpret_cast<uintptr_t>(who.unsafe_get()));
    }

    void handleClientCallbacks() {
        sm_rs_handle_client_callbacks(mRust);
    }

private:
    SmHandle* mRust = nullptr;
};

#ifndef VENDORSERVICEMANAGER
struct AidlNameParts {
    std::string package;
    std::string iface;
    std::string instance;
    static bool fill(const std::string& name, AidlNameParts* out) {
        size_t firstSlash = name.find('/');
        size_t lastDot = name.rfind('.', firstSlash);
        if (firstSlash == std::string::npos || lastDot == std::string::npos) return false;
        out->package = name.substr(0, lastDot);
        out->iface = name.substr(lastDot + 1, firstSlash - lastDot - 1);
        out->instance = name.substr(firstSlash + 1);
        return true;
    }
};

std::vector<std::shared_ptr<const android::vintf::HalManifest>> getManifests() {
#ifdef __ANDROID_RECOVERY__
    auto v = android::vintf::VintfObjectRecovery::GetInstance();
    if (!v) return {};
    return {v->getRecoveryHalManifest()};
#else
    auto v = android::vintf::VintfObject::GetInstance();
    if (!v) return {};
    return {v->getDeviceHalManifest(), v->getFrameworkHalManifest()};
#endif
}
#endif

}  // namespace

extern "C" {

void sm_bridge_install_selinux_log_callback(bool is_vendor) {
    gIsVendor = is_vendor;
    union selinux_callback cb;
    cb.func_log = bridgeSelinuxLogCb;
    selinux_set_callback(SELINUX_CB_LOG, cb);
}

bool sm_bridge_set_quiet_selinux_log(bool quiet) {
    bool prev = tQuietSelinuxLog;
    tQuietSelinuxLog = quiet;
    return prev;
}

void sm_bridge_get_calling_context(int32_t* out_pid, uint32_t* out_uid, const char** out_sid) {
    IPCThreadState* ipc = IPCThreadState::self();
    *out_pid = ipc->getCallingPid();
    *out_uid = ipc->getCallingUid();
    *out_sid = ipc->getCallingSid();
}

void sm_bridge_binder_retain(uintptr_t h) {
    if (h != 0) reinterpret_cast<IBinder*>(h)->incStrong(gManager.get());
}

void sm_bridge_binder_release(uintptr_t h) {
    if (h != 0) reinterpret_cast<IBinder*>(h)->decStrong(gManager.get());
}

bool sm_bridge_binder_is_remote(uintptr_t h) {
    return h != 0 && reinterpret_cast<IBinder*>(h)->remoteBinder() != nullptr;
}

bool sm_bridge_binder_link_to_death(uintptr_t h) {
    if (h == 0 || gManager == nullptr) return false;
    return reinterpret_cast<IBinder*>(h)->linkToDeath(gManager) == android::OK;
}

ssize_t sm_bridge_binder_strong_ref_count(uintptr_t h) {
    if (h == 0) return -1;
    BpBinder* bp = reinterpret_cast<IBinder*>(h)->remoteBinder();
    if (bp == nullptr) return -1;
    return ProcessState::self()->getStrongRefCountForNode(sp<BpBinder>::fromExisting(bp));
}

bool sm_bridge_binder_requires_vintf(uintptr_t h) {
    if (h == 0) return false;
    return Stability::requiresVintfDeclaration(
            sp<IBinder>::fromExisting(reinterpret_cast<IBinder*>(h)));
}

void sm_bridge_notify_registration(uintptr_t cb, const char* name, uintptr_t service) {
    if (cb == 0 || service == 0) return;
    sp<IServiceCallback> iface = android::interface_cast<IServiceCallback>(
            sp<IBinder>::fromExisting(reinterpret_cast<IBinder*>(cb)));
    if (iface != nullptr) {
        iface->onRegistration(
                name, sp<IBinder>::fromExisting(reinterpret_cast<IBinder*>(service)));
    }
}

void sm_bridge_notify_clients(uintptr_t cb, uintptr_t service, bool has_clients) {
    if (cb == 0 || service == 0) return;
    sp<IClientCallback> iface = android::interface_cast<IClientCallback>(
            sp<IBinder>::fromExisting(reinterpret_cast<IBinder*>(cb)));
    if (iface != nullptr) {
        iface->onClients(
                sp<IBinder>::fromExisting(reinterpret_cast<IBinder*>(service)), has_clients);
    }
}

void sm_bridge_try_start_lazy_service(int32_t /*pid*/, uint32_t /*uid*/, const char* /*sid*/,
                                      const char* name) {
    std::string svcName(name);
    std::thread([svcName = std::move(svcName)] {
        android::base::SetProperty("ctl.interface_start", "aidl/" + svcName);
    }).detach();
}

bool sm_bridge_vintf_is_declared(int32_t /*pid*/, uint32_t /*uid*/, const char* /*sid*/,
                                 const char* name) {
#ifdef VENDORSERVICEMANAGER
    (void)name;
    return false;
#else
    std::string s(name);
    android::NativeName nname;
    if (android::NativeName::fill(s, &nname)) {
        for (const auto& m : getManifests()) {
            if (m && m->hasNativeInstance(nname.package, nname.instance)) return true;
        }
        return false;
    }
    AidlNameParts aname;
    if (!AidlNameParts::fill(s, &aname)) return false;
    for (const auto& m : getManifests()) {
        if (m && m->hasAidlInstance(aname.package, aname.iface, aname.instance)) return true;
    }
    return false;
#endif
}

void sm_bridge_vintf_get_instances(const char* iface, void* ctx, SmStringPushCb push) {
#ifdef VENDORSERVICEMANAGER
    (void)iface;
    (void)ctx;
    (void)push;
#else
    std::string s(iface);
    size_t lastDot = s.rfind('.');
    if (lastDot == std::string::npos) {
        for (const auto& m : getManifests()) {
            if (!m) continue;
            for (const auto& inst : m->getNativeInstances(s)) {
                push(ctx, inst.data(), inst.size());
            }
        }
        return;
    }
    std::string pkg = s.substr(0, lastDot);
    std::string ifc = s.substr(lastDot + 1);
    for (const auto& m : getManifests()) {
        if (!m) continue;
        for (const auto& inst : m->getAidlInstances(pkg, ifc)) {
            push(ctx, inst.data(), inst.size());
        }
    }
#endif
}

bool sm_bridge_vintf_get_updatable_apex(const char* name, void* ctx, SmStringPushCb push) {
#ifdef VENDORSERVICEMANAGER
    (void)name;
    (void)ctx;
    (void)push;
    return false;
#else
    std::string s(name);
    std::optional<std::string> res;
    android::NativeName nname;
    if (android::NativeName::fill(s, &nname)) {
        for (const auto& m : getManifests()) {
            if (!m) continue;
            m->forEachInstance([&](const auto& mi) {
                if (mi.format() != android::vintf::HalFormat::NATIVE) return true;
                if (mi.package() != nname.package || mi.instance() != nname.instance) return true;
                res = mi.updatableViaApex();
                return false;
            });
            if (res.has_value()) break;
        }
    } else {
        AidlNameParts aname;
        if (!AidlNameParts::fill(s, &aname)) return false;
        for (const auto& m : getManifests()) {
            if (!m) continue;
            m->forEachInstance([&](const auto& mi) {
                if (mi.format() != android::vintf::HalFormat::AIDL) return true;
                if (mi.package() != aname.package || mi.interface() != aname.iface ||
                    mi.instance() != aname.instance)
                    return true;
                res = mi.updatableViaApex();
                return false;
            });
            if (res.has_value()) break;
        }
    }
    if (res.has_value()) {
        push(ctx, res->data(), res->size());
        return true;
    }
    return false;
#endif
}

void sm_bridge_vintf_get_updatable_names(const char* apex_name, void* ctx, SmStringPushCb push) {
#ifdef VENDORSERVICEMANAGER
    (void)apex_name;
    (void)ctx;
    (void)push;
#else
    std::string apex(apex_name);
    for (const auto& m : getManifests()) {
        if (!m) continue;
        m->forEachInstance([&](const auto& mi) {
            if (mi.updatableViaApex().has_value() && mi.updatableViaApex().value() == apex) {
                std::string full;
                if (mi.format() == android::vintf::HalFormat::NATIVE) {
                    full = mi.package() + "/" + mi.instance();
                } else if (mi.format() == android::vintf::HalFormat::AIDL) {
                    full = mi.package() + "." + mi.interface() + "/" + mi.instance();
                }
                if (!full.empty()) push(ctx, full.data(), full.size());
            }
            return true;
        });
    }
#endif
}

bool sm_bridge_vintf_get_accessor_name(const char* name, void* ctx, SmStringPushCb push) {
#ifdef VENDORSERVICEMANAGER
    (void)name;
    (void)ctx;
    (void)push;
    return false;
#else
    std::string s(name);
    AidlNameParts aname;
    if (!AidlNameParts::fill(s, &aname)) return false;
    auto acc = android::vintf::VintfObject::GetAidlAccessorName(s);
    if (acc.has_value()) {
        push(ctx, acc->data(), acc->size());
        return true;
    }
    return false;
#endif
}

bool sm_bridge_vintf_get_connection_info(const char* name, int32_t* out_port, void* ctx,
                                         SmStringPushCb push_ip) {
#ifdef VENDORSERVICEMANAGER
    (void)name;
    (void)out_port;
    (void)ctx;
    (void)push_ip;
    return false;
#else
    std::string s(name);
    AidlNameParts aname;
    if (!AidlNameParts::fill(s, &aname)) return false;
    std::optional<std::string> ip;
    std::optional<uint64_t> port;
    for (const auto& m : getManifests()) {
        if (!m) continue;
        m->forEachInstance([&](const auto& mi) {
            if (mi.format() != android::vintf::HalFormat::AIDL) return true;
            if (mi.package() != aname.package || mi.interface() != aname.iface ||
                mi.instance() != aname.instance)
                return true;
            ip = mi.ip();
            port = mi.port();
            return false;
        });
    }
    if (ip.has_value() && port.has_value()) {
        *out_port = static_cast<int32_t>(*port);
        push_ip(ctx, ip->data(), ip->size());
        return true;
    }
    return false;
#endif
}

int sm_bridge_init_and_become_context_manager(const char* driver, bool is_vendor,
                                              int* out_binder_fd) {
    char argv0[] = "servicemanager";
    char* argv[] = {argv0, nullptr};
    android::base::InitLogging(argv, android::base::KernelLogger);

    LOG(INFO) << "Starting Yasvara Rust servicemanager on " << driver;

    sp<ProcessState> ps = ProcessState::initWithDriver(driver);
    ps->setThreadPoolMaxThreadCount(0);
    ps->setCallRestriction(ProcessState::CallRestriction::FATAL_IF_NOT_ONEWAY);

    IPCThreadState::self()->disableBackgroundScheduling(true);

    gManager = sp<RustServiceManagerBridge>::make(is_vendor);
    gManager->setRequestingSid(true);

    if (!gManager->addService("manager", gManager, false,
                              IServiceManager::DUMP_FLAG_PRIORITY_DEFAULT)
                 .isOk()) {
        LOG(ERROR) << "Could not self register servicemanager";
    }

    IPCThreadState::self()->setTheContextObject(gManager);
    if (!ps->becomeContextManager()) {
        LOG(FATAL) << "Could not become context manager";
        return -1;
    }

    int fd = -1;
    IPCThreadState::self()->setupPolling(&fd);
    if (fd < 0) {
        LOG(FATAL) << "Failed to setupPolling: " << fd;
        return -1;
    }
    *out_binder_fd = fd;
    return 0;
}

void sm_bridge_handle_polled_commands(void) {
    IPCThreadState::self()->handlePolledCommands();
}

void sm_bridge_handle_client_callbacks(void) {
    if (gManager != nullptr) {
        gManager->handleClientCallbacks();
    }
}

void sm_bridge_set_ready_property(void) {
    if (!android::base::SetProperty("servicemanager.ready", "true")) {
        LOG(ERROR) << "Failed to set servicemanager.ready property";
    }
}

}  // extern "C"
