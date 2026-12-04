//! Small unsafe helpers the PipeWire backend needs beyond the `pipewire` crate: an owned
//! `eventfd`, thread ids, the monotonic clock, and a non-blocking invoke on a stream's data loop.

use std::ffi::c_void;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

use pipewire::spa::sys as spa_sys;
use pipewire::sys as pw_sys;

/// An `eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)`: a counter any thread can bump to wake a loop.
pub(crate) struct EventFd(OwnedFd);

impl EventFd {
    pub fn new() -> Result<Self, String> {
        let fd = unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) };
        if fd < 0 {
            return Err(format!("eventfd: {}", std::io::Error::last_os_error()));
        }
        Ok(Self(unsafe { OwnedFd::from_raw_fd(fd) }))
    }

    /// Wakes the reader. Never blocks; a saturated counter (impossible in practice) is fine:
    /// the reader is already due to wake.
    pub fn signal(&self) {
        let one: u64 = 1;
        unsafe {
            libc::write(
                self.0.as_raw_fd(),
                (&one as *const u64).cast(),
                std::mem::size_of::<u64>(),
            );
        }
    }

    /// Resets the counter. Never blocks.
    pub fn drain(&self) {
        let mut v: u64 = 0;
        unsafe {
            libc::read(
                self.0.as_raw_fd(),
                (&mut v as *mut u64).cast(),
                std::mem::size_of::<u64>(),
            );
        }
    }

    pub fn try_clone(&self) -> Result<OwnedFd, String> {
        self.0.try_clone().map_err(|e| format!("eventfd dup: {e}"))
    }

    pub fn raw(&self) -> i32 {
        self.0.as_raw_fd()
    }
}

impl AsRawFd for EventFd {
    fn as_raw_fd(&self) -> i32 {
        self.0.as_raw_fd()
    }
}

/// The calling thread's kernel thread id.
pub(crate) fn gettid() -> i32 {
    unsafe { libc::gettid() }
}

/// `CLOCK_MONOTONIC` in nanoseconds, the clock PipeWire's `pw_time.now` uses. RT-safe.
pub(crate) fn monotonic_ns() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

/// `pw_stream_get_data_loop`, resolved at runtime: it exists since PipeWire 1.1.0 only, so
/// linking it directly would make the binary fail to load on Ubuntu 24.04 (PipeWire 1.0.5).
type GetDataLoop = unsafe extern "C" fn(*mut pw_sys::pw_stream) -> *mut pw_sys::pw_loop;

fn stream_get_data_loop() -> Option<GetDataLoop> {
    static SYM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let p = *SYM.get_or_init(|| unsafe {
        libc::dlsym(libc::RTLD_DEFAULT, c"pw_stream_get_data_loop".as_ptr()) as usize
    });
    (p != 0).then(|| unsafe { std::mem::transmute::<usize, GetDataLoop>(p) })
}

/// The loop that runs `stream`'s realtime callbacks: the stream's own data loop when the
/// library can tell (>= 1.1.0, and only once the stream is connected: it returns NULL before),
/// else the context's data loop (PipeWire 1.0 has exactly one).
///
/// # Safety
/// `stream` and `context` are live PipeWire objects used on this (their main loop's) thread.
pub(crate) unsafe fn data_loop(
    stream: *mut pw_sys::pw_stream,
    context: *mut pw_sys::pw_context,
) -> *mut pw_sys::pw_loop {
    if let Some(get) = stream_get_data_loop() {
        let l = unsafe { get(stream) };
        if !l.is_null() {
            return l;
        }
    }
    if context.is_null() {
        return std::ptr::null_mut();
    }
    let dl = unsafe { pw_sys::pw_context_get_data_loop(context) };
    if dl.is_null() {
        return std::ptr::null_mut();
    }
    unsafe { pw_sys::pw_data_loop_get_loop(dl) }
}

/// The function a non-blocking invoke runs on the data loop.
pub(crate) type InvokeFn = unsafe extern "C" fn(
    loop_: *mut spa_sys::spa_loop,
    async_: bool,
    seq: u32,
    data: *const c_void,
    size: usize,
    user_data: *mut c_void,
) -> i32;

/// Queues `f(user_data)` on `pw_loop` without waiting (`block = false`): never blocks the
/// caller, even if that loop is wedged. `pw_loop_invoke` is a `static inline` C wrapper, so this
/// calls the SPA method table directly.
///
/// # Safety
/// `pw_loop` is a live loop; `user_data` stays valid until `f` has run or is known never to run.
pub(crate) unsafe fn invoke_nonblocking(
    pw_loop: *mut pw_sys::pw_loop,
    f: InvokeFn,
    user_data: *mut c_void,
) -> Result<(), String> {
    if pw_loop.is_null() {
        return Err("no data loop".into());
    }
    let spa_loop = unsafe { (*pw_loop).loop_ };
    if spa_loop.is_null() {
        return Err("data loop has no SPA loop".into());
    }
    let cb = unsafe { &(*spa_loop).iface.cb };
    let methods = cb.funcs as *const spa_sys::spa_loop_methods;
    if methods.is_null() {
        return Err("data loop has no methods".into());
    }
    let Some(invoke) = (unsafe { (*methods).invoke }) else {
        return Err("data loop cannot invoke".into());
    };
    let r = unsafe {
        invoke(
            cb.data,
            Some(f),
            spa_sys::SPA_ID_INVALID,
            std::ptr::null(),
            0,
            false,
            user_data,
        )
    };
    if r < 0 {
        Err(format!("data loop invoke failed ({r})"))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eventfd_signals_and_drains() {
        let e = EventFd::new().unwrap();
        let mut p = libc::pollfd {
            fd: e.raw(),
            events: libc::POLLIN,
            revents: 0,
        };
        assert_eq!(unsafe { libc::poll(&mut p, 1, 0) }, 0);
        e.signal();
        e.signal();
        assert_eq!(unsafe { libc::poll(&mut p, 1, 0) }, 1);
        e.drain();
        assert_eq!(unsafe { libc::poll(&mut p, 1, 0) }, 0);
        // Close-on-exec, non-blocking.
        let fl = unsafe { libc::fcntl(e.raw(), libc::F_GETFD) };
        assert_ne!(fl & libc::FD_CLOEXEC, 0);
        let st = unsafe { libc::fcntl(e.raw(), libc::F_GETFL) };
        assert_ne!(st & libc::O_NONBLOCK, 0);
    }

    #[test]
    fn clocks_and_tids() {
        let a = monotonic_ns();
        let b = monotonic_ns();
        assert!(b >= a && a > 0);
        let me = gettid();
        assert!(me > 0);
        let other = std::thread::spawn(gettid).join().unwrap();
        assert_ne!(me, other);
    }
}
