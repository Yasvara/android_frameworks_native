// SPDX-License-Identifier: Apache-2.0
//! Standalone Yasvara Rust `servicemanager` / `vndservicemanager` entrypoint.
//!
//! Wired to the thin C++ `libbinder`/`libvintf` bridge when built with
//! `--cfg feature="binder_bridge"` in Soong (`Android.bp`).

fn main() {
    #[cfg(not(feature = "binder_bridge"))]
    {
        eprintln!("servicemanager_rs host binary built without binder_bridge feature");
    }

    #[cfg(feature = "binder_bridge")]
    {
        android_main();
    }
}

#[cfg(feature = "binder_bridge")]
fn android_main() {
    use servicemanager_rs::event_loop::linux_epoll::ServiceEventLoop;
    use std::ffi::{c_char, c_int, CString};

    extern "C" {
        fn sm_bridge_init_and_become_context_manager(
            driver: *const c_char,
            is_vendor: bool,
            out_binder_fd: *mut c_int,
        ) -> c_int;
        fn sm_bridge_handle_polled_commands();
        fn sm_bridge_handle_client_callbacks();
        fn sm_bridge_set_ready_property();
    }

    let is_vendor = cfg!(feature = "vendor");
    let args: Vec<String> = std::env::args().collect();
    if args.len() > 2 {
        eprintln!("usage: {} [binder driver]", args[0]);
        std::process::exit(1);
    }
    let driver = args
        .get(1)
        .map(String::as_str)
        .unwrap_or(if is_vendor {
            "/dev/vndbinder"
        } else {
            "/dev/binder"
        });
    let c_driver = CString::new(driver).expect("invalid binder driver path");

    let mut binder_fd: c_int = -1;
    let rc = unsafe {
        sm_bridge_init_and_become_context_manager(c_driver.as_ptr(), is_vendor, &mut binder_fd)
    };
    if rc != 0 || binder_fd < 0 {
        eprintln!("servicemanager: failed to become context manager (rc={rc}, fd={binder_fd})");
        std::process::exit(1);
    }

    let ev_loop = ServiceEventLoop::new(binder_fd, 5).expect("failed to create epoll/timerfd loop");

    if !is_vendor {
        unsafe { sm_bridge_set_ready_property() };
    }

    ev_loop.run(
        || unsafe { sm_bridge_handle_polled_commands() },
        || unsafe { sm_bridge_handle_client_callbacks() },
    );
}
