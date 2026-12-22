// SPDX-License-Identifier: Apache-2.0
//! Pure Rust Linux `epoll` + `timerfd` event loop replacing `libutils::Looper`.
//!
//! Multiplexes:
//! - Binder driver FD (`EPOLLIN` -> `handlePolledCommands`)
//! - 5-second `CLOCK_MONOTONIC` timerfd (`EPOLLIN` -> `handleClientCallbacks` +
//!   `EPOLL_CTL_MOD` repoll of binder FD per b/316829336)

#[cfg(any(target_os = "linux", target_os = "android"))]
pub mod linux_epoll {
    use std::ffi::c_int;
    use std::io;

    const EPOLL_CLOEXEC: c_int = 0o2000000;
    const EPOLL_CTL_ADD: c_int = 1;
    const EPOLL_CTL_MOD: c_int = 3;
    const EPOLLIN: u32 = 0x001;
    const CLOCK_MONOTONIC: c_int = 1;
    const TFD_CLOEXEC: c_int = 0o2000000;

    const TOKEN_BINDER: u64 = 1;
    const TOKEN_TIMER: u64 = 2;

    #[repr(C)]
    #[cfg_attr(target_arch = "x86_64", repr(packed))]
    #[derive(Clone, Copy)]
    struct EpollEvent {
        events: u32,
        data: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct TimeSpec {
        tv_sec: i64,
        tv_nsec: i64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ITimerSpec {
        it_interval: TimeSpec,
        it_value: TimeSpec,
    }

    extern "C" {
        fn epoll_create1(flags: c_int) -> c_int;
        fn epoll_ctl(epfd: c_int, op: c_int, fd: c_int, event: *mut EpollEvent) -> c_int;
        fn epoll_wait(epfd: c_int, events: *mut EpollEvent, maxevents: c_int, timeout: c_int) -> c_int;
        fn timerfd_create(clockid: c_int, flags: c_int) -> c_int;
        fn timerfd_settime(
            fd: c_int,
            flags: c_int,
            new_value: *const ITimerSpec,
            old_value: *mut ITimerSpec,
        ) -> c_int;
        fn read(fd: c_int, buf: *mut std::ffi::c_void, count: usize) -> isize;
        fn close(fd: c_int) -> c_int;
    }

    pub struct ServiceEventLoop {
        epfd: c_int,
        binder_fd: c_int,
        timer_fd: c_int,
    }

    impl ServiceEventLoop {
        pub fn new(binder_fd: c_int, client_cb_interval_secs: i64) -> io::Result<Self> {
            let epfd = unsafe { epoll_create1(EPOLL_CLOEXEC) };
            if epfd < 0 {
                return Err(io::Error::last_os_error());
            }

            let timer_fd = unsafe { timerfd_create(CLOCK_MONOTONIC, TFD_CLOEXEC) };
            if timer_fd < 0 {
                let err = io::Error::last_os_error();
                unsafe { close(epfd) };
                return Err(err);
            }

            let spec = ITimerSpec {
                it_interval: TimeSpec {
                    tv_sec: client_cb_interval_secs,
                    tv_nsec: 0,
                },
                it_value: TimeSpec {
                    tv_sec: client_cb_interval_secs,
                    tv_nsec: 0,
                },
            };
            if unsafe { timerfd_settime(timer_fd, 0, &spec, std::ptr::null_mut()) } < 0 {
                let err = io::Error::last_os_error();
                unsafe {
                    close(timer_fd);
                    close(epfd);
                }
                return Err(err);
            }

            let mut ev_binder = EpollEvent {
                events: EPOLLIN,
                data: TOKEN_BINDER,
            };
            if unsafe { epoll_ctl(epfd, EPOLL_CTL_ADD, binder_fd, &mut ev_binder) } < 0 {
                let err = io::Error::last_os_error();
                unsafe {
                    close(timer_fd);
                    close(epfd);
                }
                return Err(err);
            }

            let mut ev_timer = EpollEvent {
                events: EPOLLIN,
                data: TOKEN_TIMER,
            };
            if unsafe { epoll_ctl(epfd, EPOLL_CTL_ADD, timer_fd, &mut ev_timer) } < 0 {
                let err = io::Error::last_os_error();
                unsafe {
                    close(timer_fd);
                    close(epfd);
                }
                return Err(err);
            }

            Ok(Self {
                epfd,
                binder_fd,
                timer_fd,
            })
        }

        #[inline]
        fn repoll_binder(&self) {
            let mut ev = EpollEvent {
                events: EPOLLIN,
                data: TOKEN_BINDER,
            };
            let _ = unsafe { epoll_ctl(self.epfd, EPOLL_CTL_MOD, self.binder_fd, &mut ev) };
        }

        pub fn run<FBinder, FTimer>(&self, mut on_binder: FBinder, mut on_timer: FTimer) -> !
        where
            FBinder: FnMut(),
            FTimer: FnMut(),
        {
            let mut events = [EpollEvent { events: 0, data: 0 }; 8];
            loop {
                let n = unsafe { epoll_wait(self.epfd, events.as_mut_ptr(), 8, -1) };
                if n < 0 {
                    let err = io::Error::last_os_error();
                    if err.kind() == io::ErrorKind::Interrupted {
                        continue;
                    }
                    continue;
                }
                for ev in &events[..n as usize] {
                    let token = ev.data;
                    match token {
                        TOKEN_BINDER => on_binder(),
                        TOKEN_TIMER => {
                            let mut expirations: u64 = 0;
                            let _ = unsafe {
                                read(
                                    self.timer_fd,
                                    (&mut expirations as *mut u64).cast(),
                                    std::mem::size_of::<u64>(),
                                )
                            };
                            on_timer();
                            // b/316829336: repoll binder FD after timer callback
                            self.repoll_binder();
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    impl Drop for ServiceEventLoop {
        fn drop(&mut self) {
            unsafe {
                close(self.timer_fd);
                close(self.epfd);
            }
        }
    }
}
